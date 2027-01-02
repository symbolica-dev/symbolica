//! A flat bytecode evaluator for batches of points in double-double precision.
//!
//! A [`BytecodeEvaluator`] is lowered once from an
//! [`ExpressionEvaluator<DoubleFloat>`] or an
//! [`ExpressionEvaluator<Complex<DoubleFloat>>`] and evaluates many points at
//! once, several per vector lane. The lowering
//!
//! - stores the instructions and their operands in flat arrays,
//! - splits complex values into independent real and imaginary components, so
//!   that real and purely imaginary values take one component, and
//!   multiplications by `i`, negations and conjugations are free,
//! - fuses sums and products of many terms into single instructions, and
//! - reuses the slots of values that are no longer needed.
//!
//! The interpreter runs blocks of four or eight points in structure-of-arrays
//! layout. On `x86_64` CPUs with AVX2 and FMA, which are detected at run time,
//! the double-double arithmetic uses vector instructions; elsewhere a portable
//! implementation with the same results is used. Transcendental and external
//! functions are evaluated point by point with [`DoubleFloat`] or
//! [`Complex<DoubleFloat>`] arithmetic. Branches are exact: as long as all
//! points of a block take the same branch, the block runs on whole vectors,
//! and otherwise point by point.
//!
//! The semantics are documented at [`BytecodeEvaluator`].

mod dd;
mod kernel;
mod lower;
mod program;
#[cfg(test)]
mod tests;

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use crate::domains::float::{Complex, DoubleFloat, ElementaryFunctions};

use super::{EvaluationError, ExpressionEvaluator, ExternalFunction};
use dd::{dd_from, dd_parts};
use kernel::Ctx;
use program::{CallKind, NO_SLOT, Program};

pub(crate) mod sealed {
    use super::{CallKind, ExternalFunction};

    /// The scalar domain of a bytecode evaluator.
    pub trait Domain: Sized + Clone + Send + Sync + 'static {
        /// Whether values have an imaginary component.
        const COMPLEX: bool;

        /// The double-double components `[re, im]` of the value.
        fn to_parts(&self) -> [[f64; 2]; 2];

        /// Construct a value from its double-double components. Real domains
        /// ignore the imaginary component.
        fn from_parts(re: [f64; 2], im: [f64; 2]) -> Self;

        /// Evaluate a call on one point. `args` holds the components of every
        /// argument. If `complex` is unset, the function is evaluated in the
        /// real domain on the real components of the arguments.
        fn eval_call(
            kind: CallKind,
            complex: bool,
            args: &[[[f64; 2]; 2]],
            externals: &[Option<Box<dyn ExternalFunction<Self>>>],
            buffer: &mut Vec<Self>,
        ) -> [[f64; 2]; 2];
    }
}

use sealed::Domain;

/// A scalar type that a [`BytecodeEvaluator`] can evaluate:
/// [`DoubleFloat`] or [`Complex<DoubleFloat>`].
pub trait BytecodeDomain: Domain {}

impl BytecodeDomain for DoubleFloat {}
impl BytecodeDomain for Complex<DoubleFloat> {}

const REAL_ZERO: [f64; 2] = [0., 0.];

fn external<T>(
    externals: &[Option<Box<dyn ExternalFunction<T>>>],
    index: usize,
) -> &dyn ExternalFunction<T> {
    externals[index]
        .as_deref()
        .expect("the lowering checked that the external function has an implementation")
}

fn eval_real(kind: CallKind, args: &[DoubleFloat]) -> DoubleFloat {
    match kind {
        CallKind::Exp => args[0].exp(),
        CallKind::Log => args[0].log(),
        CallKind::Sin => args[0].sin(),
        CallKind::Cos => args[0].cos(),
        CallKind::Sqrt => args[0].sqrt(),
        CallKind::Norm => args[0].norm(),
        CallKind::Powf => args[0].powf(&args[1]),
        CallKind::External(_) => unreachable!(),
    }
}

impl Domain for DoubleFloat {
    const COMPLEX: bool = false;

    #[inline]
    fn to_parts(&self) -> [[f64; 2]; 2] {
        [dd_parts(*self), REAL_ZERO]
    }

    #[inline]
    fn from_parts(re: [f64; 2], _im: [f64; 2]) -> Self {
        dd_from(re)
    }

    fn eval_call(
        kind: CallKind,
        _complex: bool,
        args: &[[[f64; 2]; 2]],
        externals: &[Option<Box<dyn ExternalFunction<Self>>>],
        buffer: &mut Vec<Self>,
    ) -> [[f64; 2]; 2] {
        buffer.clear();
        buffer.extend(args.iter().map(|a| dd_from(a[0])));
        let r = match kind {
            CallKind::External(i) => external(externals, i)(buffer),
            _ => eval_real(kind, buffer),
        };
        [dd_parts(r), REAL_ZERO]
    }
}

impl Domain for Complex<DoubleFloat> {
    const COMPLEX: bool = true;

    #[inline]
    fn to_parts(&self) -> [[f64; 2]; 2] {
        [dd_parts(self.re), dd_parts(self.im)]
    }

    #[inline]
    fn from_parts(re: [f64; 2], im: [f64; 2]) -> Self {
        Complex::new(dd_from(re), dd_from(im))
    }

    fn eval_call(
        kind: CallKind,
        complex: bool,
        args: &[[[f64; 2]; 2]],
        externals: &[Option<Box<dyn ExternalFunction<Self>>>],
        buffer: &mut Vec<Self>,
    ) -> [[f64; 2]; 2] {
        if !complex {
            // Built-in functions of at most two real arguments; external
            // functions are always called in the complex domain.
            debug_assert!(args.len() <= 2 && !matches!(kind, CallKind::External(_)));
            let arg = |i: usize| args.get(i).map_or(DoubleFloat::from(0.), |a| dd_from(a[0]));
            let real = [arg(0), arg(1)];
            return [dd_parts(eval_real(kind, &real[..args.len()])), REAL_ZERO];
        }

        buffer.clear();
        buffer.extend(args.iter().map(|a| Self::from_parts(a[0], a[1])));
        let r = match kind {
            CallKind::Exp => buffer[0].exp(),
            CallKind::Log => buffer[0].log(),
            CallKind::Sin => buffer[0].sin(),
            CallKind::Cos => buffer[0].cos(),
            CallKind::Sqrt => buffer[0].sqrt(),
            CallKind::Norm => buffer[0].norm(),
            CallKind::Powf => buffer[0].powf(&buffer[1]),
            CallKind::External(i) => external(externals, i)(buffer),
        };
        r.to_parts()
    }
}

/// The interpreter of a [`BytecodeEvaluator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BytecodeKernel {
    /// The fastest kernel that the CPU supports.
    #[default]
    Auto,
    /// The portable kernel on blocks of four points.
    Portable,
    /// The AVX2 and FMA kernel on blocks of four points.
    Avx2,
    /// The AVX2 and FMA kernel on blocks of eight points, as two interleaved
    /// vectors of four points. Batches that end with four or fewer points
    /// evaluate those with [`BytecodeKernel::Avx2`].
    Avx2x2,
}

impl BytecodeKernel {
    /// Whether the CPU supports the kernel.
    pub fn is_available(self) -> bool {
        match self {
            BytecodeKernel::Auto | BytecodeKernel::Portable => true,
            BytecodeKernel::Avx2 | BytecodeKernel::Avx2x2 => has_avx2_fma(),
        }
    }

    /// Resolve [`BytecodeKernel::Auto`] to a specific kernel.
    pub fn resolve(self) -> BytecodeKernel {
        match self {
            BytecodeKernel::Auto => {
                if has_avx2_fma() {
                    BytecodeKernel::Avx2x2
                } else {
                    BytecodeKernel::Portable
                }
            }
            k => k,
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn has_avx2_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn has_avx2_fma() -> bool {
    false
}

/// The size of a lowered [`BytecodeEvaluator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BytecodeStatistics {
    /// The number of instructions of the source evaluator, counting inlined
    /// function bodies once per call.
    pub source_instructions: usize,
    /// The number of bytecode instructions.
    pub instructions: usize,
    /// The number of entries in the operand pool.
    pub operands: usize,
    /// The number of calls evaluated point by point.
    pub calls: usize,
    /// The number of real slots per point, including constants and parameters.
    pub slots: usize,
    /// The number of constant slots, including zero and one.
    pub constants: usize,
    /// The number of parameter slots: one per component of a parameter that
    /// the program reads.
    pub parameter_slots: usize,
    /// The number of bytes of the register file for one block of points with
    /// the kernel that is currently selected.
    pub scratch_bytes: usize,
}

/// The default of [`BytecodeOptions::max_instructions`].
pub const DEFAULT_MAX_BYTECODE_INSTRUCTIONS: usize = 1 << 26;

/// Options of the lowering of a [`BytecodeEvaluator`].
///
/// # Example
///
/// ```
/// use symbolica::evaluate::BytecodeOptions;
///
/// let options = BytecodeOptions::default().with_real_params([0, 2]);
/// assert_eq!(options.real_params, [0, 2]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct BytecodeOptions {
    /// The indices of the parameters whose values are real. They are stored
    /// in one component, and the imaginary parts of the values passed for them
    /// are ignored. Only used by complex evaluators.
    pub real_params: Vec<usize>,
    /// The maximal number of instructions of the evaluator when all bodies
    /// of the functions that it calls are inlined. Lowering a larger
    /// evaluator fails rather than exhausting the memory.
    pub max_instructions: usize,
}

impl Default for BytecodeOptions {
    fn default() -> Self {
        Self {
            real_params: Vec::new(),
            max_instructions: DEFAULT_MAX_BYTECODE_INSTRUCTIONS,
        }
    }
}

impl BytecodeOptions {
    /// Set [`BytecodeOptions::real_params`].
    pub fn with_real_params(mut self, real_params: impl IntoIterator<Item = usize>) -> Self {
        self.real_params = real_params.into_iter().collect();
        self
    }

    /// Set [`BytecodeOptions::max_instructions`].
    pub fn with_max_instructions(mut self, max_instructions: usize) -> Self {
        self.max_instructions = max_instructions;
        self
    }
}

static NEXT_PROGRAM_ID: AtomicU64 = AtomicU64::new(0);

/// Take the next identifier from `counter`, failing rather than reusing an
/// identifier once all are taken.
fn next_program_id(counter: &AtomicU64) -> Result<u64, String> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| "All bytecode program identifiers are in use".to_owned())
}

/// A batch evaluator in double-double precision, lowered from an
/// [`ExpressionEvaluator<DoubleFloat>`] or an
/// [`ExpressionEvaluator<Complex<DoubleFloat>>`]. It evaluates many points at
/// once, in blocks of four or eight points with vector instructions where the
/// CPU supports them.
///
/// The evaluator is immutable during evaluation: evaluate through a shared
/// reference with [`BytecodeEvaluator::evaluate_batch_with`] and one
/// [`BytecodeScratch`] per thread.
///
/// # Accuracy
///
/// The arithmetic is that of [`DoubleFloat`], operation by operation, so a
/// real evaluator produces the same values as the
/// [`ExpressionEvaluator<DoubleFloat>`] it was lowered from, including
/// infinities, NaNs and the signs of zeros.
///
/// A complex evaluator skips the operations of the scalar evaluator whose
/// result is known from the structure of the expression: products with and
/// sums of components that are structurally zero, such as the imaginary part
/// of a real constant, and multiplications by `±1` and `±i`. Real components
/// use real square roots, absolute values and inverses. The results agree with
/// the scalar evaluator to about the double-double precision, and the signs of
/// zero components that reach a function, a conjugation or an output are those
/// of the scalar evaluator, so that the branch cuts of `sqrt`, `log`, `powf`
/// and external functions are on the same side. Non-finite values may
/// propagate to fewer components: the imaginary part of `2 x` for a real
/// parameter `x = ∞` is zero rather than NaN.
///
/// # Real parameters and promises
///
/// The instructions that [`ExpressionEvaluator::set_real_params`] annotated as
/// real skip the imaginary arithmetic of their operands and produce a real
/// result, as in exported code: sums and products of several operands,
/// integer powers other than the first, `sin`, `cos`, `log` and `abs` use
/// the real parts of their operands. This keeps the promises of the
/// [`ComplexEvaluatorSettings`](crate::evaluate::ComplexEvaluatorSettings):
/// `sqrt_real` and `log_real` evaluate in the real domain, `powf_real` does
/// so for a base whose imaginary part is known to be `+0`, such as a
/// parameter declared in [`BytecodeOptions::real_params`] (otherwise `powf`
/// is evaluated in the complex domain, where a square root keeps the sign of
/// an imaginary zero), and the imaginary result of a call annotated by
/// `real_if_args_real` is dropped. Copies (sums and products of one operand,
/// first powers and branches), conjugations, `exp`, `sqrt` and calls of
/// external functions see the full operands, so that the sign of an imaginary
/// zero reaches branch cuts and outputs as in the scalar evaluator, also when
/// a branch selects it at run time; `exp` and `sqrt` pass the imaginary part
/// of their operand through. Branch conditions, outputs and the arguments of
/// other calls see the full complex values, as in the scalar evaluator, so a
/// complex value passed for a parameter that was declared real only affects
/// the annotated instructions.
///
/// The annotations follow the instructions in program order, regardless of
/// the branches. An operand that may differ from the last write to its stack
/// slot in program order, because a branch skipped that write or the lanes
/// merge values from different branches, and every value computed from it,
/// is evaluated with its full complex value, whatever the annotations.
///
/// To store real parameters in one component, which makes every value derived
/// from them cheaper, declare them in [`BytecodeOptions::real_params`]. The
/// imaginary parts of their values are then ignored everywhere, as if they
/// were zero.
///
/// # External functions
///
/// External functions must be pure: their result may only depend on their
/// arguments. The evaluator calls them point by point when an instruction
/// that calls them is reached, so for a batch of points, the calls of
/// different points and different call sites interleave in an order that
/// depends on the kernel and the block width. The calls of an evaluator that
/// is used from several threads may run concurrently.
///
/// # Example
///
/// ```
/// use symbolica::prelude::*;
/// use symbolica::domains::float::DoubleFloat;
/// use symbolica::evaluate::BytecodeEvaluator;
///
/// let ev = parse!("x^2 + 1")
///     .evaluator(&[parse!("x")])
///     .build()
///     .unwrap()
///     .map_coeff(&|c| DoubleFloat::from(c.re.to_f64()));
/// let bytecode = BytecodeEvaluator::new(&ev).unwrap();
/// let params: Vec<DoubleFloat> = (0..5).map(|x| DoubleFloat::from(x as f64)).collect();
/// let mut out = vec![DoubleFloat::from(0.); 5];
/// let mut scratch = bytecode.new_scratch();
/// bytecode
///     .evaluate_batch_with(&mut scratch, 5, &params, &mut out)
///     .unwrap();
/// assert_eq!(out[3], DoubleFloat::from(10.));
/// ```
pub struct BytecodeEvaluator<T: BytecodeDomain> {
    program: Arc<Program>,
    id: u64,
    externals: Vec<Option<Box<dyn ExternalFunction<T>>>>,
    kernel: BytecodeKernel,
    scratch: BytecodeScratch<T>,
}

impl<T: BytecodeDomain> Clone for BytecodeEvaluator<T> {
    fn clone(&self) -> Self {
        Self {
            program: self.program.clone(),
            id: self.id,
            externals: self.externals.clone(),
            kernel: self.kernel,
            scratch: BytecodeScratch::default(),
        }
    }
}

impl<T: BytecodeDomain> std::fmt::Debug for BytecodeEvaluator<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BytecodeEvaluator")
            .field("kernel", &self.kernel)
            .field("statistics", &self.statistics())
            .finish_non_exhaustive()
    }
}

impl<T: BytecodeDomain> ExpressionEvaluator<T> {
    /// Lower the evaluator to a [`BytecodeEvaluator`] for batches of points.
    pub fn bytecode_evaluator(&self) -> Result<BytecodeEvaluator<T>, String> {
        BytecodeEvaluator::new(self)
    }
}

impl<T: BytecodeDomain> BytecodeEvaluator<T> {
    /// Lower `evaluator` with the default [`BytecodeOptions`]. See
    /// [`BytecodeEvaluator::with_options`].
    pub fn new(evaluator: &ExpressionEvaluator<T>) -> Result<Self, String> {
        Self::with_options(evaluator, &BytecodeOptions::default())
    }

    /// Lower `evaluator`. This fails if the evaluator is malformed, calls a
    /// function without an implementation or recursively, nests more than
    /// 256 calls of function bodies, uses an unsupported built-in function,
    /// has more than [`BytecodeOptions::max_instructions`] instructions when
    /// its function bodies are inlined, or is too large to be addressed with
    /// 31-bit slot indices. Stack slots that branches write conditionally are
    /// selected per point. Like in the first evaluation of a newly built
    /// [`ExpressionEvaluator`], a stack slot other than a parameter or a
    /// constant that is read on a path that does not write it is zero, and
    /// unwritten slots in an inlined function body reset to zero on every
    /// call; later evaluations (or repeated calls of a body) in the scalar
    /// evaluator read what an earlier one left.
    /// [`ExpressionEvaluator::from_instructions`] rejects such programs, and
    /// Symbolica never builds them.
    pub fn with_options(
        evaluator: &ExpressionEvaluator<T>,
        options: &BytecodeOptions,
    ) -> Result<Self, String> {
        let program = lower::lower(
            evaluator,
            &lower::LowerOptions {
                real_params: if T::COMPLEX {
                    &options.real_params
                } else {
                    &[]
                },
                max_instructions: options.max_instructions,
            },
        )?;
        let externals = evaluator
            .external_fns
            .iter()
            .map(|f| {
                if f.body.is_none() {
                    f.imp.clone()
                } else {
                    None
                }
            })
            .collect();
        Ok(Self {
            program: Arc::new(program),
            id: next_program_id(&NEXT_PROGRAM_ID)?,
            externals,
            kernel: BytecodeKernel::Auto,
            scratch: BytecodeScratch::default(),
        })
    }

    /// Select the interpreter. This fails if the CPU does not support it.
    pub fn set_kernel(&mut self, kernel: BytecodeKernel) -> Result<(), String> {
        if !kernel.is_available() {
            return Err(format!("The CPU does not support the {kernel:?} kernel"));
        }
        self.kernel = kernel;
        Ok(())
    }

    /// The selected interpreter, with [`BytecodeKernel::Auto`] resolved.
    pub fn kernel(&self) -> BytecodeKernel {
        self.kernel.resolve()
    }

    /// The number of parameters of one point.
    pub fn get_input_len(&self) -> usize {
        self.program.params.len()
    }

    /// The number of outputs of one point.
    pub fn get_output_len(&self) -> usize {
        self.program.outputs.len()
    }

    /// The size of the lowered program.
    pub fn statistics(&self) -> BytecodeStatistics {
        let p = &*self.program;
        let width = block_width(self.kernel.resolve());
        BytecodeStatistics {
            source_instructions: p.source_instructions,
            instructions: p.ops.len(),
            operands: p.operands.len(),
            calls: p.calls.len(),
            slots: p.slot_count as usize,
            constants: p.constants.len(),
            parameter_slots: p.params.iter().flatten().filter(|&&s| s != NO_SLOT).count(),
            scratch_bytes: p.slot_count as usize * 2 * width * size_of::<f64>(),
        }
    }

    /// Create working memory for [`BytecodeEvaluator::evaluate_batch_with`].
    pub fn new_scratch(&self) -> BytecodeScratch<T> {
        let mut scratch = BytecodeScratch::default();
        scratch.prepare(&self.program, self.id);
        scratch
    }

    /// Evaluate `batch_size` points with the working memory of the evaluator.
    /// See [`BytecodeEvaluator::evaluate_batch_with`], including the contract
    /// for external functions.
    pub fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[T],
        out: &mut [T],
    ) -> Result<(), EvaluationError> {
        let mut scratch = std::mem::take(&mut self.scratch);
        let r = self.evaluate_batch_with(&mut scratch, batch_size, params, out);
        self.scratch = scratch;
        r
    }

    /// Evaluate `batch_size` points. The parameters of point `b` are
    /// `params[b * n_params..(b + 1) * n_params]` and its outputs are written
    /// to `out[b * n_out..(b + 1) * n_out]`, where `n_params` and `n_out` are
    /// [`BytecodeEvaluator::get_input_len`] and
    /// [`BytecodeEvaluator::get_output_len`].
    ///
    /// The scratch may be empty or belong to another evaluator, in which case
    /// it is initialized first. The imaginary parts of the parameters that
    /// were declared real in [`BytecodeOptions::real_params`] are ignored.
    ///
    /// This fails if the lengths of `params` or `out` do not match. If the
    /// expected length overflows `usize`, the `expected` length of the error
    /// is `usize::MAX`.
    ///
    /// External functions are called point by point at every instruction that
    /// calls them, so the calls for the points of the batch interleave in an
    /// order that depends on the kernel; they must not depend on state that
    /// other calls modify.
    pub fn evaluate_batch_with(
        &self,
        scratch: &mut BytecodeScratch<T>,
        batch_size: usize,
        params: &[T],
        out: &mut [T],
    ) -> Result<(), EvaluationError> {
        let prog = &*self.program;
        let n_params = prog.params.len();
        let n_out = prog.outputs.len();
        let expected_params = batch_size.checked_mul(n_params);
        if expected_params != Some(params.len()) {
            return Err(EvaluationError::InvalidParameterCount {
                expected: expected_params.unwrap_or(usize::MAX),
                actual: params.len(),
            });
        }
        let expected_out = batch_size.checked_mul(n_out);
        if expected_out != Some(out.len()) {
            return Err(EvaluationError::InvalidOutputCount {
                expected: expected_out.unwrap_or(usize::MAX),
                actual: out.len(),
            });
        }
        if batch_size == 0 {
            return Ok(());
        }

        scratch.prepare(prog, self.id);
        let kernel = self.kernel.resolve();
        let BytecodeScratch {
            files,
            pending,
            pending_labels,
            args,
            buffer,
            ..
        } = scratch;
        pending.iter_mut().for_each(|p| *p = 0);
        pending_labels.clear();
        let mut ctx = Ctx {
            prog,
            label_pc: &prog.label_pc,
            externals: &self.externals,
            pending,
            pending_labels,
            args,
            buffer,
        };

        let mut start = 0;
        while start < batch_size {
            let remaining = batch_size - start;
            let (width, run) = select_block(kernel, remaining);
            let n = remaining.min(width);
            let file = files.get(width, prog);
            // The kernels do not check the bounds of the slots.
            assert!(
                file.len() >= prog.slot_count as usize * 2 * width,
                "The register file is too small for the program"
            );

            // Load the parameters. Padding lanes repeat the last point.
            for (p, slots) in prog.params.iter().enumerate() {
                if slots == &[NO_SLOT; 2] {
                    continue;
                }
                for lane in 0..width {
                    let point = start + lane.min(n - 1);
                    let parts = params[point * n_params + p].to_parts();
                    for (&slot, part) in slots.iter().zip(parts) {
                        if slot != NO_SLOT {
                            write(file, width, slot, lane, part);
                        }
                    }
                }
            }

            let regs = file.as_mut_ptr();
            // SAFETY: the register file holds `prog.slot_count` slots of
            // `width` lanes, as asserted above, with the constants and
            // parameters in place, and `select_block` only returns kernels
            // that the CPU supports.
            unsafe { run(&mut ctx, regs, (1u32 << n) - 1) };

            for (o, refs) in prog.outputs.iter().enumerate() {
                for lane in 0..n {
                    let re = read(file, width, refs[0], lane);
                    let im = read(file, width, refs[1], lane);
                    out[(start + lane) * n_out + o] = T::from_parts(re, im);
                }
            }
            start += n;
        }
        Ok(())
    }
}

#[cfg(any(feature = "native_code_generation", symbolica_jit))]
impl<T: BytecodeDomain> super::BatchEvaluator<T> for BytecodeEvaluator<T> {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[T],
        out: &mut [T],
    ) -> Result<(), String> {
        BytecodeEvaluator::evaluate_batch(self, batch_size, params, out).map_err(|e| e.to_string())
    }
}

type BlockFn<T> = unsafe fn(&mut Ctx<'_, T>, *mut f64, u32);

fn block_width(kernel: BytecodeKernel) -> usize {
    match kernel {
        BytecodeKernel::Avx2x2 => 8,
        _ => 4,
    }
}

/// The block width and kernel for the next block of a batch with `remaining`
/// points.
fn select_block<T: Domain>(kernel: BytecodeKernel, remaining: usize) -> (usize, BlockFn<T>) {
    match kernel {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        BytecodeKernel::Avx2x2 if remaining > 4 => (8, kernel::run_avx2x2::<T> as BlockFn<T>),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        BytecodeKernel::Avx2 | BytecodeKernel::Avx2x2 => (4, kernel::run_avx2::<T> as BlockFn<T>),
        _ => (4, kernel::run_portable::<T> as BlockFn<T>),
    }
}

#[inline(always)]
fn write(file: &mut [f64], width: usize, slot: u32, lane: usize, v: [f64; 2]) {
    let i = slot as usize * 2 * width + lane;
    file[i] = v[0];
    file[i + width] = v[1];
}

#[inline(always)]
fn read(file: &[f64], width: usize, r: program::Ref, lane: usize) -> [f64; 2] {
    let i = r.slot() as usize * 2 * width + lane;
    let v = [file[i], file[i + width]];
    if r.is_negative() { [-v[0], -v[1]] } else { v }
}

/// A cache line of the register file.
#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
struct Line([f64; 8]);

/// The register file of one block width.
#[derive(Default)]
struct RegisterFile {
    lines: Vec<Line>,
    len: usize,
}

impl RegisterFile {
    fn init(&mut self, prog: &Program, width: usize) {
        self.len = prog.slot_count as usize * 2 * width;
        self.lines.clear();
        self.lines.resize(self.len.div_ceil(8), Line::default());
        let file = self.as_mut_slice();
        for &(slot, value) in &prog.constants {
            for lane in 0..width {
                write(file, width, slot, lane, value);
            }
        }
    }

    fn as_mut_slice(&mut self) -> &mut [f64] {
        // SAFETY: `Line` is a `repr(C)` array of `f64` without padding.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
}

/// The register files of the block widths, initialized on first use.
#[derive(Default)]
struct RegisterFiles {
    four: Option<RegisterFile>,
    eight: Option<RegisterFile>,
}

impl RegisterFiles {
    fn get(&mut self, width: usize, prog: &Program) -> &mut [f64] {
        let file = match width {
            4 => &mut self.four,
            8 => &mut self.eight,
            _ => unreachable!(),
        };
        file.get_or_insert_with(|| {
            let mut f = RegisterFile::default();
            f.init(prog, width);
            f
        })
        .as_mut_slice()
    }
}

/// Working memory of a [`BytecodeEvaluator`], see
/// [`BytecodeEvaluator::evaluate_batch_with`]. A scratch can be reused for
/// any number of evaluations; it is reinitialized when it is used with
/// another evaluator. A scratch of an evaluator also serves its clones.
pub struct BytecodeScratch<T> {
    program_id: Option<u64>,
    files: RegisterFiles,
    pending: Vec<u32>,
    pending_labels: Vec<u32>,
    args: Vec<[[f64; 2]; 2]>,
    buffer: Vec<T>,
}

impl<T> Default for BytecodeScratch<T> {
    fn default() -> Self {
        Self {
            program_id: None,
            files: RegisterFiles::default(),
            pending: Vec::new(),
            pending_labels: Vec::new(),
            args: Vec::new(),
            buffer: Vec::new(),
        }
    }
}

impl<T> std::fmt::Debug for BytecodeScratch<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BytecodeScratch")
            .field("program_id", &self.program_id)
            .finish_non_exhaustive()
    }
}

impl<T> BytecodeScratch<T> {
    fn prepare(&mut self, prog: &Program, id: u64) {
        if self.program_id == Some(id) {
            return;
        }
        self.files = RegisterFiles::default();
        self.pending = vec![0; prog.label_count as usize];
        self.pending_labels = Vec::with_capacity(prog.label_count as usize);
        self.program_id = Some(id);
    }
}
