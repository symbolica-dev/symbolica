use crate::coefficient::{Coefficient, ConvertToRing};
use crate::domains::Ring;

use super::*;

/// An evaluator for symbolic expressions. Use [AtomCore::evaluator] to create an evaluator for a given expression.
#[derive(Clone)]
pub struct ExpressionEvaluator<T> {
    pub(super) stack: Vec<T>,
    pub(super) param_count: usize,
    pub(super) reserved_indices: usize,
    pub(super) instructions: Vec<(Instr, ComplexPhase)>,
    pub(super) result_indices: Vec<usize>,
    pub(super) external_fns: Vec<ExternalFunctionContainer<T>>,
    pub(super) settings: OptimizationSettings,
    pub(super) function_stacks: FunctionStacks<T>,
}

/// The working stacks of the functions an evaluator calls, one per entry of its
/// `external_fns`: the reusable stack of a function body, or the argument buffer
/// of a callback. They are allocated on first use and grown when they are too
/// small, so that a stale or foreign set of stacks is still safe to use. They are
/// never shared or serialized, and clones start empty.
pub(super) struct FunctionStacks<T>(Vec<Vec<T>>);

impl<T> FunctionStacks<T> {
    pub(super) const fn new() -> Self {
        Self(Vec::new())
    }

    /// Return one stack per function, adding empty stacks if there are too few.
    #[inline]
    fn for_functions(&mut self, function_count: usize) -> &mut [Vec<T>] {
        if self.0.len() < function_count {
            self.0.resize_with(function_count, Vec::new);
        }
        &mut self.0
    }
}

impl<T> Default for FunctionStacks<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Clone for FunctionStacks<T> {
    fn clone(&self) -> Self {
        Self::new()
    }
}

/// The functions that a program can call, with their working stacks. It is passed by a
/// single reference, to keep the registers of the interpreter loop free.
struct Calls<'a, T> {
    functions: &'a [ExternalFunctionContainer<T>],
    stacks: &'a mut [Vec<T>],
}

/// Working memory for evaluating an [ExpressionEvaluator] through a shared reference
/// with [ExpressionEvaluator::evaluate_with]. Threads that each own a scratch can
/// evaluate the same evaluator at the same time, while the instructions and function
/// implementations stay shared.
///
/// A scratch holds the evaluation stack, which starts with the parameters and the
/// constants of the evaluator, and the stacks of the functions that it calls. Create
/// it with [ExpressionEvaluator::new_scratch], or start with an empty scratch, which
/// is initialized on first use. Use a scratch only with the evaluator that created it
/// (or with clones of that evaluator): a scratch of a different evaluator is
/// re-initialized if its stack size differs, but otherwise keeps the other
/// evaluator's constants.
pub struct EvaluatorScratch<T> {
    stack: Vec<T>,
    function_stacks: FunctionStacks<T>,
}

impl<T> EvaluatorScratch<T> {
    /// Create an empty scratch, which is initialized on its first evaluation.
    pub const fn new() -> Self {
        Self {
            stack: Vec::new(),
            function_stacks: FunctionStacks::new(),
        }
    }
}

impl<T> Default for EvaluatorScratch<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone> Clone for EvaluatorScratch<T> {
    fn clone(&self) -> Self {
        Self {
            stack: self.stack.clone(),
            function_stacks: FunctionStacks::new(),
        }
    }
}

impl<T> std::fmt::Debug for EvaluatorScratch<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvaluatorScratch")
            .field("stack_len", &self.stack.len())
            .field("function_stacks", &self.function_stacks.0.len())
            .finish()
    }
}

/// Immutable, coefficient-independent instructions for a single non-inlined function.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug, PartialEq)]
pub(super) struct FunctionBody {
    pub(super) instructions: Vec<(Instr, ComplexPhase)>,
    pub(super) param_count: usize,
    pub(super) result_index: usize,
    pub(super) stack_size: usize,
}

// Borrowed instruction data shared by the root and function-body exporters.
pub(super) struct ProgramView<'a, T> {
    pub(super) instructions: &'a [(Instr, ComplexPhase)],
    pub(super) param_count: usize,
    pub(super) reserved_indices: usize,
    pub(super) result_indices: &'a [usize],
    pub(super) stack_size: usize,
    pub(super) constants: &'a [T],
}

impl<T> ExpressionEvaluator<T> {
    #[inline]
    fn check_evaluation_lengths(
        &self,
        param_len: usize,
        out_len: usize,
    ) -> Result<(), EvaluationError> {
        if param_len != self.param_count {
            return Err(EvaluationError::InvalidParameterCount {
                expected: self.param_count,
                actual: param_len,
            });
        }
        if out_len != self.result_indices.len() {
            return Err(EvaluationError::InvalidOutputCount {
                expected: self.result_indices.len(),
                actual: out_len,
            });
        }
        Ok(())
    }

    /// Return whether the evaluator refers to symbolic data that depends on the
    /// Symbolica state: functions that are not fixed built-ins, function tags, or such
    /// calls in the instructions or hot-start expressions. If so, export the
    /// [`State`](crate::state::State) together with a binary encoding of the evaluator.
    /// Built-in functions and constants are the same in every state.
    pub fn uses_symbolic_state(&self) -> bool {
        self.instructions
            .iter()
            .any(|(instruction, _)| instruction.uses_symbolic_state())
            || self
                .external_fns
                .iter()
                .any(ExternalFunctionContainer::uses_symbolic_state)
            || self
                .settings
                .hot_start
                .iter()
                .flatten()
                .any(Expression::uses_symbolic_state)
    }

    pub(super) fn program(&self) -> ProgramView<'_, T> {
        ProgramView {
            instructions: &self.instructions,
            param_count: self.param_count,
            reserved_indices: self.reserved_indices,
            result_indices: &self.result_indices,
            stack_size: self.stack.len(),
            constants: &self.stack[self.param_count..self.reserved_indices],
        }
    }
}

impl FunctionBody {
    pub(super) fn program<T>(&self) -> ProgramView<'_, T> {
        ProgramView {
            instructions: &self.instructions,
            param_count: self.param_count,
            reserved_indices: self.param_count,
            result_indices: std::slice::from_ref(&self.result_index),
            stack_size: self.stack_size,
            constants: &[],
        }
    }
}

#[cfg(feature = "bincode")]
impl bincode::Encode for FunctionBody {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> Result<(), bincode::error::EncodeError> {
        // 255 cannot start an old stack vector's length with varint encoding.
        bincode::Encode::encode(
            &(
                255u8,
                &self.instructions,
                self.param_count,
                self.result_index,
                self.stack_size,
            ),
            encoder,
        )
    }
}

#[cfg(feature = "bincode")]
impl<Context> bincode::Decode<Context> for FunctionBody {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        if u8::decode(decoder)? != 255 {
            return Err(bincode::error::DecodeError::Other(
                "Old function-body format. Rebuild the evaluator.",
            ));
        }
        let (instructions, param_count, result_index, stack_size) =
            bincode::Decode::decode(decoder)?;
        Ok(Self {
            instructions,
            param_count,
            result_index,
            stack_size,
        })
    }
}

#[cfg(feature = "bincode")]
bincode::impl_borrow_decode!(FunctionBody);

#[cfg(feature = "serde")]
impl<T: serde::Serialize> serde::Serialize for ExpressionEvaluator<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (
            &self.stack,
            &self.param_count,
            &self.reserved_indices,
            &self.instructions,
            &self.result_indices,
            &self.external_fns,
            &self.settings,
        )
            .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, T: serde::Deserialize<'de> + EvaluationDomain> serde::Deserialize<'de>
    for ExpressionEvaluator<T>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (
            stack,
            param_count,
            reserved_indices,
            instructions,
            result_indices,
            external_fns,
            settings,
        ): (
            Vec<T>,
            usize,
            usize,
            Vec<(Instr, ComplexPhase)>,
            Vec<usize>,
            Vec<ExternalFunctionContainer<T>>,
            OptimizationSettings,
        ) = serde::Deserialize::deserialize(deserializer)?;

        Ok(Self {
            stack,
            param_count,
            reserved_indices,
            instructions,
            result_indices,
            external_fns,
            settings,
            function_stacks: FunctionStacks::new(),
        })
    }
}

#[cfg(feature = "bincode")]
impl<T: bincode::Encode> bincode::Encode for ExpressionEvaluator<T> {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> core::result::Result<(), bincode::error::EncodeError> {
        bincode::Encode::encode(&self.stack, encoder)?;
        bincode::Encode::encode(&self.param_count, encoder)?;
        bincode::Encode::encode(&self.reserved_indices, encoder)?;
        bincode::Encode::encode(&self.instructions, encoder)?;
        bincode::Encode::encode(&self.result_indices, encoder)?;
        bincode::Encode::encode(&self.external_fns, encoder)?;
        bincode::Encode::encode(&self.settings, encoder)
    }
}

#[cfg(feature = "bincode")]
impl<Context: crate::state::HasStateMap, T: bincode::Decode<Context> + EvaluationDomain>
    bincode::Decode<Context> for ExpressionEvaluator<T>
{
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        Ok(Self {
            stack: bincode::Decode::decode(decoder)?,
            param_count: bincode::Decode::decode(decoder)?,
            reserved_indices: bincode::Decode::decode(decoder)?,
            instructions: bincode::Decode::decode(decoder)?,
            result_indices: bincode::Decode::decode(decoder)?,
            external_fns: bincode::Decode::decode(decoder)?,
            settings: bincode::Decode::decode(decoder)?,
            function_stacks: FunctionStacks::new(),
        })
    }
}

#[cfg(feature = "bincode")]
impl<
    'de,
    Context: crate::state::HasStateMap,
    T: bincode::BorrowDecode<'de, Context> + EvaluationDomain,
> bincode::BorrowDecode<'de, Context> for ExpressionEvaluator<T>
{
    fn borrow_decode<D: bincode::de::BorrowDecoder<'de, Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        Ok(Self {
            stack: bincode::BorrowDecode::borrow_decode(decoder)?,
            param_count: bincode::BorrowDecode::borrow_decode(decoder)?,
            reserved_indices: bincode::BorrowDecode::borrow_decode(decoder)?,
            instructions: bincode::BorrowDecode::borrow_decode(decoder)?,
            result_indices: bincode::BorrowDecode::borrow_decode(decoder)?,
            external_fns: bincode::BorrowDecode::borrow_decode(decoder)?,
            settings: bincode::BorrowDecode::borrow_decode(decoder)?,
            function_stacks: FunctionStacks::new(),
        })
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for ExpressionEvaluator<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpressionEvaluator")
            .field("stack", &self.stack)
            .field("param_count", &self.param_count)
            .field("reserved_indices", &self.reserved_indices)
            .field("instructions", &self.instructions)
            .field("result_indices", &self.result_indices)
            .field("external_fns", &self.external_fns)
            .finish()
    }
}

impl<T: Scalar> ExpressionEvaluator<Complex<T>> {
    /// Check if the expression evaluator is real, i.e., all coefficients are real.
    pub fn is_real(&self) -> bool {
        self.stack.iter().all(|x| x.is_real())
    }
}

impl<T: ElementaryFunctions> ExpressionEvaluator<T> {
    /// Evaluate the expression evaluator which yields a single result.
    pub fn evaluate_single(&mut self, params: &[T]) -> T {
        if self.result_indices.len() != 1 {
            panic!(
                "Evaluator does not return a single result but {} results",
                self.result_indices.len()
            );
        }

        let mut res = T::new_zero();
        self.evaluate(params, std::slice::from_mut(&mut res));
        res
    }

    /// Evaluate the expression evaluator and write the results in `out`.
    #[inline]
    pub fn try_evaluate(&mut self, params: &[T], out: &mut [T]) -> Result<(), EvaluationError> {
        self.check_evaluation_lengths(params.len(), out.len())?;
        let function_stacks = self.function_stacks.for_functions(self.external_fns.len());
        Self::evaluate_into(
            &self.instructions,
            &self.result_indices,
            &mut self.stack,
            &self.external_fns,
            function_stacks,
            params,
            out,
        );
        Ok(())
    }

    /// Create a scratch for [Self::evaluate_with], which holds the evaluation stack
    /// with the constants of this evaluator.
    pub fn new_scratch(&self) -> EvaluatorScratch<T> {
        EvaluatorScratch {
            stack: self.stack.clone(),
            function_stacks: FunctionStacks::new(),
        }
    }

    /// Evaluate the expression evaluator through a shared reference, using the working
    /// memory in `scratch`, and write the results in `out`. Several threads can evaluate
    /// the same evaluator at the same time, each with its own scratch.
    ///
    /// The scratch must have been created by this evaluator or a clone of it, see
    /// [EvaluatorScratch].
    #[inline]
    pub fn try_evaluate_with(
        &self,
        scratch: &mut EvaluatorScratch<T>,
        params: &[T],
        out: &mut [T],
    ) -> Result<(), EvaluationError> {
        self.check_evaluation_lengths(params.len(), out.len())?;
        if scratch.stack.len() != self.stack.len() {
            scratch.stack.clone_from(&self.stack);
        }
        let function_stacks = scratch
            .function_stacks
            .for_functions(self.external_fns.len());
        Self::evaluate_into(
            &self.instructions,
            &self.result_indices,
            &mut scratch.stack,
            &self.external_fns,
            function_stacks,
            params,
            out,
        );
        Ok(())
    }

    /// Evaluate the expression evaluator through a shared reference, using the working
    /// memory in `scratch`, and write the results in `out`. See [Self::try_evaluate_with].
    ///
    /// # Example
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// let evaluator = parse!("x^2 + 1").evaluator(&[parse!("x")]).build()
    ///     .unwrap().map_coeff(&|c| c.re.to_f64());
    ///
    /// std::thread::scope(|s| {
    ///     for x in 0..4 {
    ///         let evaluator = &evaluator;
    ///         s.spawn(move || {
    ///             let mut scratch = evaluator.new_scratch();
    ///             let mut out = [0.];
    ///             evaluator.evaluate_with(&mut scratch, &[x as f64], &mut out);
    ///             assert_eq!(out, [(x * x + 1) as f64]);
    ///         });
    ///     }
    /// });
    /// ```
    #[inline]
    pub fn evaluate_with(&self, scratch: &mut EvaluatorScratch<T>, params: &[T], out: &mut [T]) {
        self.try_evaluate_with(scratch, params, out).unwrap();
    }

    /// Run the root program on `stack`, which must have the evaluator's size and
    /// constants, with one function stack per external function.
    #[inline(always)]
    fn evaluate_into(
        instructions: &[(Instr, ComplexPhase)],
        result_indices: &[usize],
        stack: &mut [T],
        external_fns: &[ExternalFunctionContainer<T>],
        function_stacks: &mut [Vec<T>],
        params: &[T],
        out: &mut [T],
    ) {
        for (t, p) in stack.iter_mut().zip(params) {
            t.set_from(p);
        }
        let mut calls = Calls {
            functions: external_fns,
            stacks: function_stacks,
        };
        Self::evaluate_program(instructions, stack, &mut calls);
        for (o, i) in out.iter_mut().zip(result_indices) {
            o.set_from(&stack[*i]);
        }
    }

    // Keep the interpreter loop in the caller, as it was before sharing it with bodies.
    #[inline(always)]
    fn evaluate_program(
        instructions: &[(Instr, ComplexPhase)],
        stack: &mut [T],
        calls: &mut Calls<'_, T>,
    ) {
        let mut tmp = T::new_zero();
        let mut i = 0;
        while i < instructions.len() {
            let (instr, _) = unsafe { &instructions.get_unchecked(i) };
            match instr {
                Instr::Add(r, v) => unsafe {
                    match v.len() {
                        2 => {
                            tmp.set_from(stack.get_unchecked(*v.get_unchecked(0)));
                            tmp += stack.get_unchecked(*v.get_unchecked(1));
                        }
                        3 => {
                            tmp.set_from(stack.get_unchecked(*v.get_unchecked(0)));
                            tmp += stack.get_unchecked(*v.get_unchecked(1));
                            tmp += stack.get_unchecked(*v.get_unchecked(2));
                        }
                        _ => {
                            tmp.set_from(stack.get_unchecked(*v.get_unchecked(0)));
                            for x in v.get_unchecked(1..) {
                                tmp += stack.get_unchecked(*x);
                            }
                        }
                    }

                    std::mem::swap(stack.get_unchecked_mut(*r), &mut tmp);
                },
                Instr::Mul(r, v) => unsafe {
                    match v.len() {
                        2 => {
                            tmp.set_from(stack.get_unchecked(*v.get_unchecked(0)));
                            tmp *= stack.get_unchecked(*v.get_unchecked(1));
                        }
                        3 => {
                            tmp.set_from(stack.get_unchecked(*v.get_unchecked(0)));
                            tmp *= stack.get_unchecked(*v.get_unchecked(1));
                            tmp *= stack.get_unchecked(*v.get_unchecked(2));
                        }
                        _ => {
                            tmp.set_from(stack.get_unchecked(*v.get_unchecked(0)));
                            for x in v.get_unchecked(1..) {
                                tmp *= stack.get_unchecked(*x);
                            }
                        }
                    }

                    std::mem::swap(stack.get_unchecked_mut(*r), &mut tmp);
                },
                Instr::Pow(r, b, e) => {
                    if *e == -1 {
                        stack[*r] = stack[*b].inv();
                    } else if *e >= 0 {
                        stack[*r] = stack[*b].pow(*e as u64);
                    } else {
                        stack[*r] = stack[*b].pow(e.unsigned_abs()).inv();
                    }
                }
                _ => {
                    if let Some(idx) = Self::evaluate_impl_no_ops(stack, instr, calls) {
                        i = idx;
                        continue;
                    }
                }
            }

            i += 1;
        }
    }

    /// Evaluate the expression evaluator and write the results in `out`.
    ///
    /// # Example
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// let mut evaluator = parse!("x^2").evaluator(&[parse!("x")]).build()
    ///     .unwrap().map_coeff(&|c| c.re.to_f64());
    /// let mut out = [0.];
    /// evaluator.evaluate(&[2.], &mut out);
    /// assert_eq!(out, [4.]);
    /// ```
    #[inline]
    pub fn evaluate(&mut self, params: &[T], out: &mut [T]) {
        self.try_evaluate(params, out).unwrap();
    }

    #[cold]
    #[inline(never)]
    fn evaluate_impl_no_ops(
        stack: &mut [T],
        instr: &Instr,
        calls: &mut Calls<'_, T>,
    ) -> Option<usize> {
        match instr {
            Instr::Powf(r, b, e) => {
                stack[*r] = stack[*b].powf(&stack[*e]);
            }
            Instr::BuiltinFun(r, s, arg) => match s.get_id() {
                Symbol::EXP_ID => stack[*r] = stack[*arg].exp(),
                Symbol::LOG_ID => stack[*r] = stack[*arg].log(),
                Symbol::SIN_ID => stack[*r] = stack[*arg].sin(),
                Symbol::COS_ID => stack[*r] = stack[*arg].cos(),
                Symbol::SQRT_ID => stack[*r] = stack[*arg].sqrt(),
                Symbol::ABS_ID => stack[*r] = stack[*arg].norm(),
                #[allow(deprecated, reason = "keep the ElementaryFunctions bound")]
                Symbol::CONJ_ID => stack[*r] = stack[*arg].conj(),
                _ => unreachable!(),
            },
            Instr::ExternalFun(r, s, args) => {
                // Callees precede callers. No recursion means this function's stack is
                // disjoint from the stacks of every function it can call.
                let external = &calls.functions[*s];
                let (callee_stacks, current) = calls.stacks.split_at_mut(*s);
                let function_stack = &mut current[0];
                let mut callees = Calls {
                    functions: &calls.functions[..*s],
                    stacks: callee_stacks,
                };
                if let Some(body) = &external.body {
                    // The body instructions index the stack without bounds checks.
                    if function_stack.len() < body.stack_size {
                        function_stack.resize_with(body.stack_size, T::new_zero);
                    }
                    // Construction fixes the call signature, including hidden global slots.
                    debug_assert_eq!(args.len(), body.param_count);
                    for (dst, src) in function_stack.iter_mut().zip(args) {
                        dst.set_from(&stack[*src]);
                    }
                    Self::evaluate_program(&body.instructions, function_stack, &mut callees);
                    stack[*r].set_from(&function_stack[body.result_index]);
                } else if let Some(f) = external.imp.as_ref() {
                    if function_stack.len() < args.len() {
                        function_stack.resize_with(args.len(), T::new_zero);
                    }
                    for (dst, src) in function_stack.iter_mut().zip(args) {
                        dst.set_from(&stack[*src]);
                    }
                    let result = (f)(&function_stack[..args.len()]);
                    stack[*r] = result;
                } else {
                    panic!(
                        "External function '{external}' does not have an implementation for {}",
                        std::any::type_name::<T>()
                    );
                }
            }
            Instr::IfElse(n, label) => {
                // jump to else block
                if stack[*n].is_fully_zero() {
                    return Some(label.0);
                }
            }
            Instr::Goto(label) => {
                return Some(label.0);
            }
            Instr::Label(_) => {}
            Instr::Join(r, c, a, b) => {
                if !stack[*c].is_fully_zero() {
                    stack[*r] = stack[*a].clone();
                } else {
                    stack[*r] = stack[*b].clone();
                }
            }
            Instr::Add(..) | Instr::Mul(..) | Instr::Pow(..) => {
                unreachable!()
            }
        }

        None
    }
}

/// An evaluator bound to the ring used to convert its constants and resolve its callbacks.
///
/// Create one with [ExpressionEvaluator::into_ring_evaluator]. Use [Self::ring] to
/// construct input elements. To evaluate over another ring, map the original exact
/// evaluator again. For persistence, serialize the exact evaluator before mapping.
#[derive(Clone, Debug)]
pub struct RingEvaluator<R: Ring> {
    ring: R,
    inner: ExpressionEvaluator<R::Element>,
}

impl<R: Ring> RingEvaluator<R> {
    /// Borrow the ring used by this evaluator.
    pub fn ring(&self) -> &R {
        &self.ring
    }

    /// Evaluate a single output. Panics if the evaluator does not have exactly one
    /// output or if evaluation fails.
    pub fn evaluate_single(&mut self, params: &[R::Element]) -> R::Element {
        self.inner.evaluate_single_in_ring_impl(params, &self.ring)
    }

    /// Evaluate at `params` and write the results in `out`.
    ///
    /// To supply the value of a function call such as `conj(x)`, include the call itself
    /// in the evaluator's parameter list and pass its value in `params` at each point.
    ///
    /// Returns an error if the number of parameters or outputs is wrong, if the evaluator
    /// contains an unsupported power, built-in or unresolved function, or if an inversion fails.
    /// For lane rings such as
    /// [Zp64x4](crate::domains::finite_field::Zp64x4), an inversion fails if any lane is not
    /// invertible.
    #[inline]
    pub fn try_evaluate(
        &mut self,
        params: &[R::Element],
        out: &mut [R::Element],
    ) -> Result<(), EvaluationError> {
        self.inner
            .try_evaluate_in_ring_impl(params, out, &self.ring)
    }

    /// Evaluate at `params` and write the results in `out`.
    ///
    /// # Panics
    ///
    /// Panics if [Self::try_evaluate] returns an error, for example if an inversion
    /// fails. Use [Self::try_evaluate] to handle such errors.
    ///
    /// # Lane rings
    ///
    /// Lane rings such as [Zp64x4](crate::domains::finite_field::Zp64x4) and
    /// [Zp64x8](crate::domains::finite_field::Zp64x8) evaluate several sample points at once,
    /// one per lane (with SIMD if AVX2 is enabled at compile time). Two limitations apply:
    /// - Conditionals (`if`) branch on [Ring::is_zero], which is true only if every lane is
    ///   zero, so they give **silently wrong results** for lanes whose condition differs from
    ///   the others.
    /// - An inversion fails for all lanes if any lane is not invertible (zero, for a prime
    ///   modulus), so this function panics even if the other lanes are fine.
    ///   [Self::try_evaluate] returns an error instead.
    ///
    /// See [Zp64Lanes](crate::domains::finite_field::Zp64Lanes).
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// let ring = Zp::new(5);
    /// let mut evaluator = parse!("x^2").evaluator(&[parse!("x")]).build()
    ///     .unwrap().into_ring_evaluator(&ring).unwrap();
    /// let mut out = vec![ring.zero()];
    /// evaluator.evaluate(&[ring.nth(2.into())], &mut out);
    /// assert_eq!(out, vec![ring.nth(4.into())]);
    /// ```
    ///
    /// Evaluate at four sample points at once in a lane ring:
    /// ```
    /// use symbolica::domains::finite_field::{FiniteFieldCore, Zp64, Zp64x4};
    /// use symbolica::prelude::*;
    ///
    /// let field = Zp64::new(18446744073709551557);
    /// let lanes = Zp64x4::from_field(field.clone());
    /// let evaluator = parse!("x^2 + 1/(2*x)")
    ///     .evaluator(&[parse!("x")])
    ///     .build()
    ///     .unwrap();
    ///
    /// // evaluate at x = 1, 2, 3, 4 at once
    /// let mut lane_evaluator = evaluator.clone().into_ring_evaluator(&lanes).unwrap();
    /// let r = lane_evaluator.evaluate_single(&[lanes.to_element([1, 2, 3, 4])]);
    ///
    /// let mut scalar_evaluator = evaluator.into_ring_evaluator(&field).unwrap();
    /// for (i, x) in [1, 2, 3, 4].into_iter().enumerate() {
    ///     let expected = scalar_evaluator.evaluate_single(&[field.to_element(x)]);
    ///     assert_eq!(r.lane(i), expected);
    /// }
    /// ```
    #[inline]
    pub fn evaluate(&mut self, params: &[R::Element], out: &mut [R::Element]) {
        self.try_evaluate(params, out).unwrap();
    }

    /// Return the number of input elements required for one evaluation.
    pub fn get_input_len(&self) -> usize {
        self.inner.get_input_len()
    }

    /// Return the number of results produced by one evaluation.
    pub fn get_output_len(&self) -> usize {
        self.inner.get_output_len()
    }

    /// Borrow the constants converted to this ring.
    pub fn get_constants(&self) -> &[R::Element] {
        self.inner.get_constants()
    }

    /// Return the total number of operations.
    pub fn count_operations(&self) -> OperationCount {
        self.inner.count_operations()
    }

    /// Return whether evaluation may invoke a registered callback.
    pub fn calls_external_implementations(&self) -> bool {
        self.inner.calls_external_implementations()
    }
}

impl<T: Clone> ExpressionEvaluator<T> {
    /// Evaluate a single output using the ring supplied to [Self::map_to_ring].
    #[deprecated(note = "Use `into_ring_evaluator(&ring)` and then `evaluate_single(params)`")]
    pub fn evaluate_single_in_ring<R: Ring<Element = T>>(&mut self, params: &[T], ring: &R) -> T {
        self.evaluate_single_in_ring_impl(params, ring)
    }

    /// Evaluate using the ring supplied to [Self::map_to_ring].
    #[deprecated(note = "Use `into_ring_evaluator(&ring)` and then `try_evaluate(params, out)`")]
    #[inline]
    pub fn try_evaluate_in_ring<R: Ring<Element = T>>(
        &mut self,
        params: &[T],
        out: &mut [T],
        ring: &R,
    ) -> Result<(), EvaluationError> {
        self.try_evaluate_in_ring_impl(params, out, ring)
    }

    /// Evaluate using the ring supplied to [Self::map_to_ring]. Panics on failure.
    #[deprecated(note = "Use `into_ring_evaluator(&ring)` and then `evaluate(params, out)`")]
    #[inline]
    pub fn evaluate_in_ring<R: Ring<Element = T>>(
        &mut self,
        params: &[T],
        out: &mut [T],
        ring: &R,
    ) {
        self.try_evaluate_in_ring_impl(params, out, ring).unwrap();
    }

    fn evaluate_single_in_ring_impl<R: Ring<Element = T>>(&mut self, params: &[T], ring: &R) -> T {
        if self.result_indices.len() != 1 {
            panic!(
                "Evaluator does not return a single result but {} results",
                self.result_indices.len()
            );
        }
        let mut result = ring.zero();
        self.try_evaluate_in_ring_impl(params, std::slice::from_mut(&mut result), ring)
            .unwrap();
        result
    }

    #[inline]
    fn try_evaluate_in_ring_impl<R: Ring<Element = T>>(
        &mut self,
        params: &[T],
        out: &mut [T],
        ring: &R,
    ) -> Result<(), EvaluationError> {
        self.check_evaluation_lengths(params.len(), out.len())?;

        for (t, p) in self.stack.iter_mut().zip(params) {
            *t = p.clone();
        }

        let mut i = 0;
        let stack = &mut self.stack;
        while i < self.instructions.len() {
            let (instr, _) = unsafe { &self.instructions.get_unchecked(i) };
            match instr {
                Instr::Add(r, v) => unsafe {
                    let mut tmp = stack.get_unchecked(*v.get_unchecked(0)).clone();
                    for x in v.get_unchecked(1..) {
                        ring.add_assign(&mut tmp, stack.get_unchecked(*x));
                    }

                    *stack.get_unchecked_mut(*r) = tmp;
                },
                Instr::Mul(r, v) => unsafe {
                    let mut tmp = stack.get_unchecked(*v.get_unchecked(0)).clone();
                    for x in v.get_unchecked(1..) {
                        ring.mul_assign(&mut tmp, stack.get_unchecked(*x));
                    }

                    *stack.get_unchecked_mut(*r) = tmp;
                },
                Instr::Pow(r, b, e) => {
                    if *e == -1 {
                        stack[*r] = ring.try_inv(&stack[*b]).ok_or_else(|| {
                            EvaluationError::EvaluationFailed {
                                expression: Atom::num(0),
                                reason: format!("Could not invert {}", ring.printer(&stack[*b])),
                            }
                        })?;
                    } else if *e >= 0 {
                        stack[*r] = ring.pow(&stack[*b], *e as u64);
                    } else {
                        let p = ring.pow(&stack[*b], e.unsigned_abs());
                        stack[*r] =
                            ring.try_inv(&p)
                                .ok_or_else(|| EvaluationError::EvaluationFailed {
                                    expression: Atom::num(0),
                                    reason: format!("Could not invert {}", ring.printer(&p)),
                                })?;
                    }
                }
                Instr::ExternalFun(out, index, args) => {
                    let external = &self.external_fns[*index];
                    let f = external.imp.as_ref().ok_or_else(|| {
                        EvaluationError::UndefinedFunction {
                            expression: external.symbol.to_atom(),
                        }
                    })?;
                    let scratch =
                        &mut self.function_stacks.for_functions(self.external_fns.len())[*index];
                    scratch.clear();
                    scratch.extend(args.iter().map(|&i| stack[i].clone()));
                    stack[*out] = f(scratch);
                }
                _ => {
                    if let Some(idx) = Self::evaluate_impl_no_ops_in_ring(stack, instr, ring)? {
                        i = idx;
                        continue;
                    }
                }
            }

            i += 1;
        }

        for (o, i) in out.iter_mut().zip(&self.result_indices) {
            *o = stack[*i].clone();
        }

        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn evaluate_impl_no_ops_in_ring<R: Ring<Element = T>>(
        stack: &mut [T],
        instr: &Instr,
        ring: &R,
    ) -> Result<Option<usize>, EvaluationError> {
        match instr {
            Instr::Powf(_, _, _) => {
                return Err(EvaluationError::EvaluationFailed {
                    expression: Atom::num(0),
                    reason: "Non-integer powers are not supported in ring evaluation".to_string(),
                });
            }
            Instr::BuiltinFun(_, s, _) => {
                return Err(EvaluationError::UndefinedFunction {
                    expression: s.to_atom(),
                });
            }
            Instr::IfElse(n, label) => {
                // jump to else block
                if ring.is_zero(&stack[*n]) {
                    return Ok(Some(label.0));
                }
            }
            Instr::Goto(label) => {
                return Ok(Some(label.0));
            }
            Instr::Label(_) => {}
            Instr::Join(r, c, a, b) => {
                if !ring.is_zero(&stack[*c]) {
                    stack[*r] = stack[*a].clone();
                } else {
                    stack[*r] = stack[*b].clone();
                }
            }
            Instr::Add(..) | Instr::Mul(..) | Instr::Pow(..) | Instr::ExternalFun(..) => {
                unreachable!()
            }
        }

        Ok(None)
    }
}

impl ExpressionEvaluator<Complex<Rational>> {
    /// Map the coefficients to a ring without retaining it. This legacy API does not
    /// support external functions. Pass the same ring to every evaluation.
    #[deprecated(note = "Use `into_ring_evaluator(&ring)` and omit the ring when evaluating")]
    pub fn map_to_ring<R: ConvertToRing>(
        self,
        ring: &R,
    ) -> Result<ExpressionEvaluator<R::Element>, EvaluationError> {
        self.map_ring_coefficients(ring, |f| {
            Err(EvaluationError::UndefinedFunction {
                expression: f.symbol.to_atom(),
            })
        })
    }

    /// Convert the coefficients and retain a clone of the ring for evaluation.
    ///
    /// Powers of numeric constants with rational exponents are converted once using
    /// [ConvertToRing::try_element_from_pow]. Unsupported powers only fail if executed.
    ///
    /// [EvaluationInfo::register_ring] factories run once per symbol and tag list.
    /// Constant calls are evaluated here. Other calls use the returned callback at each point.
    pub fn into_ring_evaluator<R: ConvertToRing + 'static>(
        self,
        ring: &R,
    ) -> Result<RingEvaluator<R>, EvaluationError> {
        let ring = ring.clone();
        let inner = self.map_ring_coefficients(&ring, |f| f.resolve_ring_callback(&ring))?;
        Ok(RingEvaluator { ring, inner })
    }

    fn map_ring_coefficients<R: ConvertToRing>(
        mut self,
        ring: &R,
        resolve: impl Fn(
            &ExternalFunctionContainer<Complex<Rational>>,
        ) -> Result<crate::atom::EvalFn<R::Element>, EvaluationError>,
    ) -> Result<ExpressionEvaluator<R::Element>, EvaluationError> {
        let constants = self.param_count..self.reserved_indices;
        // A registered constant's slot is a placeholder until its callback has run.
        let literal = |slot: usize| {
            constants.contains(&slot)
                && self
                    .external_fns
                    .iter()
                    .all(|f| f.constant_index != Some(slot - self.param_count))
        };
        let mut powers = Vec::new();
        for (index, (instr, _)) in self.instructions.iter().enumerate() {
            let (base, exponent) = match *instr {
                Instr::Powf(_, b, e) if literal(b) && literal(e) && self.stack[e].is_real() => {
                    (b, self.stack[e].re.clone())
                }
                // Direct translation emits a dedicated square root instruction.
                Instr::BuiltinFun(_, f, b) if f == Symbol::SQRT && literal(b) => (b, (1, 2).into()),
                _ => continue,
            };
            let base = Atom::num(self.stack[base].clone());
            if let Some(value) = ring.try_element_from_pow(base.as_view(), exponent) {
                powers.push((index, value));
            }
        }

        let stack_len = self.stack.len() + powers.len();
        self.shift_temporaries(powers.len());
        let convert = |x| {
            ring.try_element_from_coefficient(Coefficient::from(x))
                .map_err(|coefficient| EvaluationError::UnsupportedCoefficient { coefficient })
        };
        let mut stack = self
            .stack
            .into_iter()
            .take(self.reserved_indices)
            .map(convert)
            .collect::<Result<Vec<_>, _>>()?;

        let mut callbacks = HashMap::default();
        let mut external_fns = Vec::with_capacity(self.external_fns.len());
        for f in &self.external_fns {
            // A retained function body cannot use a callback cached for the same symbol.
            if f.body.is_some() {
                return Err(EvaluationError::UndefinedFunction {
                    expression: f.symbol.to_atom(),
                });
            }
            let callback = match callbacks.entry((f.symbol, f.tags.as_slice())) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(resolve(f)?),
            };
            if let Some(index) = f.constant_index {
                let args = f
                    .fixed_args
                    .iter()
                    .cloned()
                    .map(convert)
                    .collect::<Result<Vec<_>, _>>()?;
                stack[self.param_count + index] = callback(&args);
                external_fns.push(f.with_implementation(None));
            } else {
                external_fns.push(f.with_implementation(Some(callback.clone())));
            }
        }

        // A one-operand product copies the constant without changing branch targets.
        for (index, value) in powers {
            let instr = &mut self.instructions[index].0;
            *instr = Instr::Mul(instr.output().unwrap(), vec![stack.len()]);
            stack.push(value);
        }
        let reserved_indices = stack.len();
        stack.resize(stack_len, ring.zero());

        Ok(ExpressionEvaluator {
            stack,
            param_count: self.param_count,
            reserved_indices,
            instructions: self.instructions,
            result_indices: self.result_indices,
            external_fns,
            settings: self.settings,
            function_stacks: FunctionStacks::new(),
        })
    }
}

impl<T: Default> ExpressionEvaluator<T> {
    /// Map the coefficients to a different type.
    pub fn map_coeff_with_prec<T2: EvaluationDomain, F: Fn(&T) -> T2>(
        self,
        f: &F,
        binary_prec: u32,
    ) -> ExpressionEvaluator<T2> {
        let mut stack: Vec<_> = self.stack.iter().map(f).collect();

        let external_fns = self
            .external_fns
            .iter()
            .map(|x| x.map())
            .collect::<Vec<_>>();
        for external in &external_fns {
            if let Some(i) = external.constant_index {
                stack[self.param_count + i] =
                    external.evaluate_constant::<T2>(binary_prec).unwrap();
            }
        }

        ExpressionEvaluator {
            stack,
            param_count: self.param_count,
            reserved_indices: self.reserved_indices,
            instructions: self.instructions,
            result_indices: self.result_indices,
            external_fns,
            settings: self.settings,
            function_stacks: FunctionStacks::new(),
        }
    }

    /// Map the coefficients to a different type with a known precision.
    /// Use [Self::map_coeff_with_prec] to specify a custom precision.
    pub fn map_coeff<T2: EvaluationDomain, F: Fn(&T) -> T2>(
        self,
        f: &F,
    ) -> ExpressionEvaluator<T2> {
        if self.external_fns.iter().any(|x| x.constant_index.is_some())
            && T2::FIXED_PRECISION.is_none()
        {
            panic!(
                "Cannot evaluate constants since the target precision is not specified. Use map_coeff_with_prec."
            );
        }

        self.map_coeff_with_prec(f, T2::FIXED_PRECISION.unwrap_or(53))
    }

    #[allow(dead_code)]
    pub(crate) fn set_coeff<T2: Default + Clone + EvaluationDomain>(
        &self,
        coeffs: &[T2],
    ) -> ExpressionEvaluator<T2> {
        if coeffs.len() != self.reserved_indices - self.param_count {
            panic!(
                "Wrong number of coefficients: {} vs {}",
                coeffs.len(),
                self.reserved_indices - self.param_count
            )
        }

        let mut stack = vec![T2::default(); self.stack.len()];
        for (s, coeff) in stack.iter_mut().skip(self.param_count).zip(coeffs) {
            *s = coeff.clone();
        }

        ExpressionEvaluator {
            stack,
            param_count: self.param_count,
            reserved_indices: self.reserved_indices,
            instructions: self.instructions.clone(),
            result_indices: self.result_indices.clone(),
            external_fns: self.external_fns.iter().map(|x| x.map()).collect(),
            settings: self.settings.clone(),
            function_stacks: FunctionStacks::new(),
        }
    }
}

impl<T> ExpressionEvaluator<T> {
    /// Return the number of parameter values required for one evaluation.
    pub fn get_input_len(&self) -> usize {
        self.param_count
    }

    /// Return the number of results produced by one evaluation.
    pub fn get_output_len(&self) -> usize {
        self.result_indices.len()
    }

    /// Return whether an evaluation may call a registered implementation of an
    /// external function, such as a callback.
    pub fn calls_external_implementations(&self) -> bool {
        self.external_fns.iter().any(|f| f.imp.is_some())
    }

    // A retry after a Float256 arithmetic error must never repeat a user
    // callback. Inspect the symbols, since a decimal-only implementation
    // need not have an implementation in the original complex f64 evaluator.
    #[cfg(any(feature = "python_export", feature = "python_api"))]
    pub(crate) fn can_retry_with_float(&self) -> bool {
        cfg!(panic = "unwind")
            && self
                .external_fns
                .iter()
                .all(|f| f.body.is_some() || f.symbol.is_fixed_builtin())
    }

    // Complex arithmetic can produce a negative imaginary zero even from
    // positive-zero inputs, e.g. inv(-1 + 0i). FixedFloat would discard the
    // sign before a subsequent square root, logarithm or general power.
    #[cfg(any(feature = "python_export", feature = "python_api"))]
    pub(crate) fn has_complex_branch_cut_on_intermediate(&self) -> bool {
        fn sensitive(program: &[(Instr, ComplexPhase)], first_temporary: usize) -> bool {
            program.iter().any(|(instr, _)| match instr {
                Instr::Powf(_, base, _) => *base >= first_temporary,
                Instr::BuiltinFun(_, symbol, arg) => {
                    *arg >= first_temporary
                        && matches!(symbol.get_id(), Symbol::SQRT_ID | Symbol::LOG_ID)
                }
                _ => false,
            })
        }

        // Root inputs are checked separately and rational constants have
        // no signed zero. A retained function can receive computed arguments.
        sensitive(&self.instructions, self.reserved_indices)
            || self.external_fns.iter().any(|f| {
                f.body
                    .as_ref()
                    .is_some_and(|body| sensitive(&body.instructions, 0))
            })
    }

    /// Borrow the numerical constants stored by the evaluator.
    pub fn get_constants(&self) -> &[T] {
        &self.stack[self.param_count..self.reserved_indices]
    }

    /// Return the total number of operations.
    pub fn count_operations(&self) -> OperationCount {
        let mut count = OperationCount::default();

        for (instr, _) in &self.instructions {
            match instr {
                Instr::Add(_, s) => count.additions += s.len() - 1,
                Instr::Mul(_, s) => count.multiplications += s.len() - 1,
                Instr::Pow(_, _, e) => count.add_integer_power(*e),
                Instr::Powf(..) | Instr::BuiltinFun(..) | Instr::ExternalFun(..) => {
                    count.add_function_call()
                }
                _ => {}
            }
        }

        count
    }
}

impl<T: Default> ExpressionEvaluator<T> {
    /// Optimize a fresh SSA program before allocating its temporary stack.
    /// Retained bodies use this same pipeline once, before becoming shared.
    pub(super) fn optimize_instructions(&mut self) {
        loop {
            let r = self.remove_common_instructions();
            if r == 0 || self.settings.abort_level > 0 {
                self.settings.abort_level = 0;
                break;
            }
            if self.settings.verbose {
                info!(
                    "Removed {} common instructions: {}",
                    r,
                    self.count_operations()
                );
            }
        }
        for _ in 0..self.settings.cpe_iterations.unwrap_or(usize::MAX) {
            let r = self.remove_common_pairs();
            if r == 0 || self.settings.abort_level > 0 {
                self.settings.abort_level = 0;
                break;
            }
            // Pair extraction can make previously different instruction DAGs
            // identical, including functions and powers that CPE cannot merge.
            self.remove_common_instructions();

            if self.settings.verbose {
                info!("Removed {} common pairs: {}", r, self.count_operations());
            }
        }
    }

    /// Remove common instructions and return the number of removed instructions.
    pub(super) fn remove_common_instructions(&mut self) -> usize {
        #[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
        enum CSE<'a> {
            Add(&'a [usize]),
            Mul(&'a [usize]),
            Pow(usize, i64),
            Powf(usize, usize),
            BuiltinFun(u32, usize),
            ExternalFun(u32, &'a [usize]),
        }

        let mut common_instr = HashMap::with_capacity(self.instructions.len());
        let mut new_instr = Vec::with_capacity(self.instructions.len());

        let mut rename_map: Vec<_> = (0..self.reserved_indices).collect();
        let mut removed = 0;

        let mut dag_nodes = vec![0]; // store index to parent node
        let mut current_node = 0;
        let mut branch_exits = HashMap::default();

        for (instr, phase) in &mut self.instructions {
            let new_pos = new_instr.len() + self.reserved_indices;

            // Use already-renamed operands as the key, so dependent duplicate
            // instructions collapse in the same forward pass. The original
            // instruction storage keeps borrowed keys stable until the pass ends.
            match instr {
                Instr::Add(p, a) | Instr::Mul(p, a) => {
                    let mut last = 0;
                    let mut sort = false;
                    for x in &mut *a {
                        *x = rename_map[*x];
                        if *x < last {
                            sort = true;
                        } else {
                            last = *x;
                        }
                    }

                    if sort {
                        a.sort_unstable();
                    }
                    *p = new_pos;
                }
                Instr::Pow(p, b, _) | Instr::BuiltinFun(p, _, b) => {
                    *b = rename_map[*b];
                    *p = new_pos;
                }
                Instr::Powf(p, a, b) => {
                    *a = rename_map[*a];
                    *b = rename_map[*b];
                    *p = new_pos;
                }
                Instr::ExternalFun(p, _, a) => {
                    *p = new_pos;
                    for x in a {
                        *x = rename_map[*x];
                    }
                }
                Instr::Join(p, a, b, c) => {
                    *a = rename_map[*a];
                    *b = rename_map[*b];
                    *c = rename_map[*c];
                    *p = new_pos;
                }
                Instr::IfElse(c, _) => {
                    dag_nodes.push(current_node); // enter if block
                    current_node = dag_nodes.len() - 1;
                    *c = rename_map[*c];
                }
                Instr::Goto(label) => {
                    let parent = dag_nodes[current_node];
                    branch_exits.insert(*label, parent);
                    dag_nodes.push(parent); // enter else block (included goto and labels)
                    current_node = dag_nodes.len() - 1;
                }
                Instr::Label(label) => {
                    if let Some(parent) = branch_exits.get(label) {
                        current_node = *parent;
                    }
                }
            }

            let key = match &*instr {
                Instr::Add(_, a) => Some(CSE::Add(a)),
                Instr::Mul(_, a) => Some(CSE::Mul(a)),
                Instr::Pow(_, b, e) => Some(CSE::Pow(*b, *e)),
                Instr::Powf(_, b, e) => Some(CSE::Powf(*b, *e)),
                Instr::BuiltinFun(_, s, a) => Some(CSE::BuiltinFun(s.get_id(), *a)),
                Instr::ExternalFun(_, s, a) => Some(CSE::ExternalFun(*s as u32, a)),
                _ => None,
            };

            if let Some(key) = key {
                match common_instr.entry(key) {
                    Entry::Occupied(mut o) => {
                        let (old_pos, branch) = o.get_mut();

                        let mut cur = current_node;
                        while cur > *branch {
                            cur = dag_nodes[cur];
                        }

                        if cur == *branch {
                            removed += 1;
                            rename_map.push(*old_pos);
                            continue;
                        } else {
                            // the previous occurrence was in a non-parent branch
                            // that cannot be reused, so treat this occurrence
                            // as the first
                            *old_pos = new_pos;
                            *branch = current_node;
                        }
                    }
                    Entry::Vacant(v) => {
                        v.insert((new_pos, current_node));
                    }
                }
            }

            new_instr.push((instr.clone(), *phase));
            rename_map.push(new_pos);
        }

        for x in &mut self.result_indices {
            *x = rename_map[*x];
        }

        self.instructions = new_instr;

        self.fix_labels();

        removed
    }

    /// Set the labels to the their instruction position.
    pub(super) fn fix_labels(&mut self) {
        let mut label_map: HashMap<usize, usize> = HashMap::default();
        for (i, (x, _)) in self.instructions.iter_mut().enumerate().rev() {
            match x {
                Instr::Label(l) => {
                    label_map.insert(l.0, i);
                    l.0 = i;
                }
                Instr::Goto(l) => {
                    l.0 = label_map[&l.0];
                }
                Instr::IfElse(_, l) => {
                    l.0 = label_map[&l.0];
                }
                _ => {}
            }
        }
    }

    /// Remove common pairs of instructions. Assumes that the arguments
    /// of the instructions are sorted.
    pub(super) fn remove_common_pairs(&mut self) -> usize {
        // store the global branch a line belongs to
        let mut branch_id = vec![0; self.instructions.len()];
        let mut dag_nodes = vec![0]; // store index to parent node
        let mut current_node = 0;
        let mut branch_exits = HashMap::default();

        const PROMOTED_PAIR: u32 = 1 << 31;

        // A value below PROMOTED_PAIR is the line containing the pair's first
        // occurrence. On the second occurrence it is promoted to an index in
        // common_pair_lines, marked by PROMOTED_PAIR.
        let mut common_ops: HashMap<u64, u32> = HashMap::default();
        let mut common_pair_lines: Vec<(u64, Vec<u32>)> = vec![];

        if self.instructions.len() > u32::MAX as usize / 2 {
            // the extension is easy, but it will cost more memory.
            // will only be added when a user runs into it.
            error!(
                "Too many instructions to find common pairs. Reach out to Symbolica devs to extend the limit."
            );
            return 0;
        }

        for (p, (i, _)) in self.instructions.iter().enumerate() {
            if p % 10000 == 0
                && let Some(abort_check) = &self.settings.abort_check
                && abort_check()
            {
                self.settings.abort_level = 1;
                break;
            }

            match i {
                Instr::Add(_, a) | Instr::Mul(_, a) => {
                    let is_add = matches!(i, Instr::Add(_, _));
                    let line = p as u32;
                    for (li, l) in a.iter().enumerate() {
                        for r in &a[li + 1..] {
                            let mut key = (*l as u64) << 32 | (*r as u64) << 1;
                            if !is_add {
                                key |= 1;
                            }

                            let allow_new_pair =
                                common_ops.len() <= self.settings.max_common_pair_cache_entries;
                            match common_ops.entry(key) {
                                Entry::Occupied(mut entry) => {
                                    let location = *entry.get();
                                    if location & PROMOTED_PAIR == 0 {
                                        debug_assert!(
                                            common_pair_lines.len() < PROMOTED_PAIR as usize
                                        );
                                        let index = common_pair_lines.len() as u32;
                                        let mut lines = vec![location];
                                        if location != line {
                                            lines.push(line);
                                        }
                                        common_pair_lines.push((key, lines));
                                        *entry.get_mut() = PROMOTED_PAIR | index;
                                    } else {
                                        let index = (location & !PROMOTED_PAIR) as usize;
                                        let lines = &mut common_pair_lines[index].1;
                                        if lines.last() != Some(&line) {
                                            lines.push(line);
                                        }
                                    }
                                }
                                Entry::Vacant(entry) => {
                                    if allow_new_pair {
                                        entry.insert(line);
                                    }
                                }
                            }
                        }
                    }
                }
                Instr::IfElse(_, _) => {
                    branch_id[p] = current_node;
                    dag_nodes.push(current_node); // enter if block
                    current_node = dag_nodes.len() - 1;
                    continue;
                }
                Instr::Goto(label) => {
                    let parent = dag_nodes[current_node];
                    branch_exits.insert(*label, parent);
                    dag_nodes.push(parent); // enter else block (included goto and labels)
                    current_node = dag_nodes.len() - 1;
                }
                Instr::Label(label) => {
                    // New pairs are inserted before their assigned line, so
                    // only lines after the label belong to the parent scope.
                    branch_id[p] = current_node;
                    if let Some(parent) = branch_exits.get(label) {
                        current_node = *parent;
                    }
                    continue;
                }
                _ => {}
            }
            branch_id[p] = current_node;
        }

        drop(common_ops);

        if common_pair_lines.is_empty() {
            return 0;
        }

        let mut to_remove = common_pair_lines;

        // sort in other direction since we pop
        to_remove.sort_by(|a, b| a.1.len().cmp(&b.1.len()).then_with(|| a.cmp(b)));

        let old_len = self.instructions.len();
        let operand_count_key = |line: u32, operand: usize| {
            debug_assert!(u32::try_from(operand).is_ok());
            ((line as u64) << 32) + operand as u64
        };

        let mut new_symb_branch = vec![];
        let mut active_lines = vec![];
        let mut operand_counts_initialized = vec![false; old_len];
        let mut operand_counts: HashMap<u64, u32> = HashMap::default();
        let mut line_replacements: HashMap<u32, Vec<(usize, u32)>> = HashMap::default();
        let mut removed = 0;

        while let Some((key, lines)) = to_remove.pop() {
            let l = (key >> 32) as usize;
            let r = ((key >> 1) & 0x7FFFFFFF) as usize;
            let is_add = key & 1 == 0;

            // Reassess whether the pair still exists in each line, as it may
            // have been consumed by an earlier extraction.
            active_lines.clear();
            let mut usage_count = 0u64;
            for line in lines {
                let line_index = line as usize;
                let args = match &self.instructions[line_index].0 {
                    Instr::Add(_, args) if is_add => args,
                    Instr::Mul(_, args) if !is_add => args,
                    _ => continue,
                };

                if !operand_counts_initialized[line_index] {
                    for &arg in args {
                        operand_counts
                            .entry(operand_count_key(line, arg))
                            .and_modify(|count| *count += 1)
                            .or_insert(1);
                    }
                    operand_counts_initialized[line_index] = true;
                }

                let l_key = operand_count_key(line, l);
                let r_key = operand_count_key(line, r);
                let l_count = *operand_counts.get(&l_key).unwrap_or(&0);
                let r_count = if l == r {
                    l_count
                } else {
                    *operand_counts.get(&r_key).unwrap_or(&0)
                };

                let pair_count = if l == r {
                    l_count / 2
                } else {
                    l_count.min(r_count)
                };

                if pair_count > 0 {
                    usage_count += pair_count as u64;
                    active_lines.push((line, l_count, r_count, pair_count));
                }
            }

            if usage_count < 2 {
                continue;
            }

            let new_idx = self.stack.len();
            let new_op = if is_add {
                Instr::Add(new_idx, vec![l, r])
            } else {
                Instr::Mul(new_idx, vec![l, r])
            };

            self.stack.push(T::default());
            self.instructions.push((new_op, ComplexPhase::Any));

            let first_usage = active_lines[0].0 as usize;
            let mut branch = branch_id[first_usage];
            for &(line, l_count, r_count, pair_count) in &active_lines {
                let mut new_branch = branch_id[line as usize];
                // find common root
                while branch != new_branch {
                    if branch > new_branch {
                        branch = dag_nodes[branch];
                    } else {
                        new_branch = dag_nodes[new_branch];
                    }
                }

                let l_key = operand_count_key(line, l);
                let r_key = operand_count_key(line, r);
                if l == r {
                    let remaining = l_count - pair_count * 2;
                    if remaining == 0 {
                        operand_counts.remove(&l_key);
                    } else {
                        operand_counts.insert(l_key, remaining);
                    }
                } else {
                    let l_remaining = l_count - pair_count;
                    if l_remaining == 0 {
                        operand_counts.remove(&l_key);
                    } else {
                        operand_counts.insert(l_key, l_remaining);
                    }

                    let r_remaining = r_count - pair_count;
                    if r_remaining == 0 {
                        operand_counts.remove(&r_key);
                    } else {
                        operand_counts.insert(r_key, r_remaining);
                    }
                }

                line_replacements
                    .entry(line)
                    .or_default()
                    .push((new_idx, pair_count));
            }

            new_symb_branch.push((first_usage, branch));
            removed += 1;
        }

        drop(operand_counts_initialized);

        // Apply all accepted replacements to each affected instruction at
        // once. This avoids repeatedly scanning and sorting a long operand
        // list when several disjoint pairs are extracted from it.
        for (line, replacements) in line_replacements {
            let args = match &mut self.instructions[line as usize].0 {
                Instr::Add(_, args) | Instr::Mul(_, args) => args,
                _ => unreachable!(),
            };

            // Compact the original operands in place according to the counts
            // left after all accepted extractions.
            let original_len = args.len();
            let mut read = 0;
            let mut write = 0;
            while read < original_len {
                let arg = args[read];
                read += 1;
                while read < original_len && args[read] == arg {
                    read += 1;
                }

                let count = *operand_counts
                    .get(&operand_count_key(line, arg))
                    .unwrap_or(&0);
                for _ in 0..count {
                    args[write] = arg;
                    write += 1;
                }
            }
            args.truncate(write);

            for (arg, count) in replacements {
                args.extend(std::iter::repeat_n(arg, count as usize));
            }
            args.sort_unstable();
        }
        drop(operand_counts);

        // detect the earliest point and latest point for an instruction placement
        // earliest point: after last dependency
        // latest point: before first usage in the correct usage zone
        let mut placement_bounds = vec![];
        for ((i, _), (first_usage, branch)) in
            self.instructions.drain(old_len..).zip(new_symb_branch)
        {
            let deps = match &i {
                Instr::BuiltinFun(_, _, a) => std::slice::from_ref(a),
                Instr::Add(_, a) | Instr::Mul(_, a) | Instr::ExternalFun(_, _, a) => a.as_slice(),
                _ => unreachable!(),
            };

            let mut last_dep = deps[0];
            for v in deps {
                last_dep = last_dep.max(*v);
            }

            let ins = if last_dep < self.reserved_indices {
                0
            } else {
                last_dep + 1 - self.reserved_indices
            };

            let mut latest_pos = ins;
            for j in (ins..first_usage + 1).rev() {
                if branch_id[j] == branch {
                    latest_pos = j;
                    break;
                }
            }

            placement_bounds.push((ins, latest_pos, i));
        }

        placement_bounds.sort_by_key(|x| x.1);

        let mut new_instr = vec![];
        let mut i = 0;
        let mut j = 0;

        let mut sub_rename = HashMap::default();
        let mut rename_map: Vec<_> = (0..self.reserved_indices).collect();

        macro_rules! rename {
            ($i:expr) => {
                if $i >= self.reserved_indices + self.instructions.len() {
                    sub_rename[&$i]
                } else {
                    rename_map[$i]
                }
            };
        }

        while i < self.instructions.len() {
            let new_pos = new_instr.len() + self.reserved_indices;

            if j < placement_bounds.len() && i == placement_bounds[j].1 {
                let (o, a) = match &placement_bounds[j].2 {
                    Instr::Add(o, a) => (*o, a.as_slice()),
                    Instr::Mul(o, a) => (*o, a.as_slice()),
                    _ => unreachable!(),
                };

                let mut new_a = a.iter().map(|x| rename!(*x)).collect::<Vec<_>>();
                new_a.sort();

                match placement_bounds[j].2 {
                    Instr::Add(_, _) => {
                        new_instr.push((Instr::Add(new_pos, new_a), ComplexPhase::Any));
                    }
                    Instr::Mul(_, _) => {
                        new_instr.push((Instr::Mul(new_pos, new_a), ComplexPhase::Any));
                    }
                    _ => unreachable!(),
                }

                sub_rename.insert(o, new_pos);

                j += 1;
            } else {
                let (mut s, sc) = std::mem::replace(
                    &mut self.instructions[i],
                    (Instr::Label(Label(0)), ComplexPhase::Any),
                );

                match &mut s {
                    Instr::Add(p, a) | Instr::Mul(p, a) => {
                        for x in &mut *a {
                            *x = rename!(*x);
                        }
                        a.sort_unstable();

                        // remove assignments
                        if a.len() == 1 {
                            rename_map.push(a[0]);
                            i += 1;
                            continue;
                        }

                        *p = new_pos;
                    }
                    Instr::Pow(p, b, _) | Instr::BuiltinFun(p, _, b) => {
                        *b = rename!(*b);
                        *p = new_pos;
                    }
                    Instr::Powf(p, a, b) => {
                        *a = rename!(*a);
                        *b = rename!(*b);
                        *p = new_pos;
                    }
                    Instr::ExternalFun(p, _, a) => {
                        *p = new_pos;
                        for x in a {
                            *x = rename!(*x);
                        }
                    }
                    Instr::Join(p, a, b, c) => {
                        *a = rename!(*a);
                        *b = rename!(*b);
                        *c = rename!(*c);
                        *p = new_pos;
                    }
                    Instr::IfElse(c, _) => {
                        *c = rename!(*c);
                    }
                    Instr::Goto(_) | Instr::Label(_) => {}
                }

                new_instr.push((s, sc));
                rename_map.push(new_pos);
                i += 1;
            }
        }

        for x in &mut self.result_indices {
            *x = rename!(*x);
        }

        assert!(j == placement_bounds.len());

        self.instructions = new_instr;
        self.fix_labels();

        removed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficient_conversion_shares_function_bodies() {
        let exact = crate::parse!("shared_body::outer(x)")
            .evaluator(&[crate::parse!("x"), crate::parse!("q")])
            .add_function_with_options(
                crate::symbol!("shared_body::inner"),
                vec![crate::symbol!("z")],
                crate::parse!("z^2+2"),
                FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
            )
            .unwrap()
            .add_function_with_options(
                crate::symbol!("shared_body::outer"),
                vec![crate::symbol!("y")],
                crate::parse!("shared_body::inner(y)+q"),
                FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
            )
            .unwrap()
            .build()
            .unwrap();
        let mut real = exact.clone().map_coeff(&|c| c.re.to_f64());
        let coefficients = real
            .get_constants()
            .iter()
            .map(|c| Complex::new(2. * c, 0.))
            .collect::<Vec<_>>();
        let mut complex = real.set_coeff(&coefficients);
        assert_eq!(exact.external_fns.len(), 2);
        for ((exact, real), complex) in exact
            .external_fns
            .iter()
            .zip(&real.external_fns)
            .zip(&complex.external_fns)
        {
            let body = exact.body.as_ref().unwrap();
            assert!(Arc::ptr_eq(body, real.body.as_ref().unwrap()));
            assert!(Arc::ptr_eq(body, complex.body.as_ref().unwrap()));
        }
        assert!(real.function_stacks.0.is_empty());
        assert!(complex.function_stacks.0.is_empty());
        assert_eq!(real.evaluate_single(&[3., 10.]), 21.);
        assert_eq!(
            complex.evaluate_single(&[Complex::new(3., 1.), Complex::new(10., 0.)]),
            Complex::new(22., 6.)
        );
        assert_eq!(real.evaluate_single(&[4., 10.]), 28.);
        #[cfg(feature = "bincode")]
        {
            let bytes = bincode::encode_to_vec(&complex, bincode::config::standard()).unwrap();
            let (mut restored, consumed) =
                bincode::decode_from_slice_with_context::<_, ExpressionEvaluator<Complex<f64>>, _>(
                    &bytes,
                    bincode::config::standard(),
                    crate::state::StateMap::default(),
                )
                .unwrap();
            assert_eq!(consumed, bytes.len());
            assert!(restored.function_stacks.0.is_empty());
            assert_eq!(
                restored.evaluate_single(&[Complex::new(3., 1.), Complex::new(10., 0.)]),
                Complex::new(22., 6.)
            );
        }
    }

    #[test]
    fn merged_functions_share_one_global_table_and_reuse_their_stacks() {
        use crate::domains::float::DoubleFloat;
        crate::symbol!(
            "flat_merge::sum",
            eval = EvaluationInfo::new().register(|args: &[DoubleFloat]| args
                .iter()
                .fold(DoubleFloat::default(), |sum, arg| sum + arg))
        );
        let mut functions = FunctionMap::new();
        for (name, body) in [
            (
                crate::symbol!("flat_merge::common"),
                crate::parse!("flat_merge::sum(y, y+1)"),
            ),
            (
                crate::symbol!("flat_merge::f"),
                crate::parse!("flat_merge::common(y)+2"),
            ),
            (
                crate::symbol!("flat_merge::g"),
                crate::parse!("flat_merge::common(2*y)+3"),
            ),
            (
                crate::symbol!("flat_merge::h"),
                crate::parse!("flat_merge::f(y)+flat_merge::g(y)"),
            ),
        ] {
            functions
                .add_function_with_options(
                    name,
                    vec![crate::symbol!("y")],
                    body,
                    FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
                )
                .unwrap();
        }
        let build = |expression: Atom| {
            expression
                .evaluator(&[crate::parse!("x")])
                .function_map(functions.clone())
                .build()
                .unwrap()
                .map_coeff(&|c| DoubleFloat::from(c.re.to_f64()))
        };
        let mut left = build(crate::parse!("flat_merge::g(x)"));
        let right = build(crate::parse!("flat_merge::h(x)"));
        let mut retained = right.clone();
        assert_eq!(left.evaluate_single(&[DoubleFloat::from(3.)]).to_f64(), 16.);
        left.merge(right, Some(2)).unwrap();
        assert_eq!(
            retained.evaluate_single(&[DoubleFloat::from(3.)]).to_f64(),
            25.
        );
        assert_eq!(left.external_fns.len(), 5);
        for (index, external) in left.external_fns.iter().enumerate() {
            if let Some(body) = &external.body {
                for (instruction, _) in &body.instructions {
                    if let Instr::ExternalFun(_, callee, _) = instruction {
                        assert!(*callee < index);
                    }
                }
            }
        }
        let mut output = [DoubleFloat::default(), DoubleFloat::default()];
        left.evaluate(&[DoubleFloat::from(3.)], &mut output);
        assert_eq!(output.each_ref().map(|x| x.to_f64()), [16., 25.]);
        let allocations = left
            .function_stacks
            .0
            .iter()
            .map(|s| s.as_ptr())
            .collect::<Vec<_>>();
        let mut cloned = left.clone();
        assert!(cloned.function_stacks.0.is_empty());
        for (original, cloned) in left.external_fns.iter().zip(&cloned.external_fns) {
            if let Some(body) = &original.body {
                assert!(Arc::ptr_eq(body, cloned.body.as_ref().unwrap()));
            }
        }
        cloned.evaluate(&[DoubleFloat::from(5.)], &mut output);
        assert_eq!(output.each_ref().map(|x| x.to_f64()), [24., 37.]);
        left.evaluate(&[DoubleFloat::from(3.)], &mut output);
        assert_eq!(output.each_ref().map(|x| x.to_f64()), [16., 25.]);
        assert_eq!(
            left.function_stacks
                .0
                .iter()
                .map(|s| s.as_ptr())
                .collect::<Vec<_>>(),
            allocations
        );
    }

    #[cfg(feature = "bincode")]
    #[test]
    fn loading_legacy_function_bodies_requires_rebuilding() {
        // Previous bodies serialized a complete evaluator, including its numerical stack.
        let old_body = (
            vec![0., 1., 0.],
            1usize,
            2usize,
            vec![(Instr::Add(2, vec![0, 1]), ComplexPhase::Any)],
            vec![2usize],
            Vec::<ExternalFunctionContainer<f64>>::new(),
            OptimizationSettings::default(),
        );
        let old_external = (
            "legacy_body".to_owned(),
            crate::symbol!("legacy_body::f"),
            Vec::<String>::new(),
            Vec::<Complex<Rational>>::new(),
            None::<usize>,
            Some(old_body),
        );
        let old_evaluator = (
            vec![0., 0.],
            1usize,
            1usize,
            vec![(Instr::ExternalFun(1, 0, vec![0]), ComplexPhase::Any)],
            vec![1usize],
            vec![old_external],
            OptimizationSettings::default(),
        );
        let bytes = bincode::encode_to_vec(&old_evaluator, bincode::config::standard()).unwrap();
        let error = bincode::decode_from_slice_with_context::<_, ExpressionEvaluator<f64>, _>(
            &bytes,
            bincode::config::standard(),
            crate::state::StateMap::default(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("Rebuild the evaluator"));
    }

    #[test]
    fn callback_stack_survives_stack_rewrites_and_unwinding() {
        let mut external =
            ExternalFunctionContainer::new(crate::symbol!("stack_scratch::sum"), vec![], vec![]);
        external.imp = Some(Box::new(|args: &[f64]| {
            assert!(args[0] >= 0., "test callback failure");
            args.iter().sum()
        }));
        let mut evaluator = ExpressionEvaluator {
            stack: vec![0.; 8],
            param_count: 3,
            reserved_indices: 3,
            instructions: vec![
                (Instr::ExternalFun(3, 0, vec![0, 1, 0]), ComplexPhase::Any),
                (Instr::ExternalFun(4, 0, vec![0, 1, 0]), ComplexPhase::Any),
                (
                    Instr::Add(5, vec![3, 4, 0, 0, 0, 0, 1, 2]),
                    ComplexPhase::Any,
                ),
                (Instr::Add(6, vec![0, 0, 1, 2]), ComplexPhase::Any),
                (
                    Instr::ExternalFun(7, 0, vec![5, 6, 0, 2, 1]),
                    ComplexPhase::Any,
                ),
            ],
            result_indices: vec![5, 6, 7],
            external_fns: vec![external],
            settings: OptimizationSettings::default(),
            function_stacks: FunctionStacks::new(),
        };
        let mut callback_allocation = None;
        for optimized in [false, true] {
            if optimized {
                assert!(evaluator.remove_common_instructions() > 0);
                assert!(evaluator.remove_common_pairs() > 0);
                evaluator.optimize_stack();
            }
            let temporary_count = evaluator.export_instructions().temporary_count;
            let stack_len = evaluator.stack.len();
            let allocation = evaluator.stack.as_ptr();
            let mut output = [0.; 3];
            for (inputs, expected) in [
                ([1., 2., 3.], [17., 7., 30.]),
                ([2., 3., 4.], [29., 11., 49.]),
            ] {
                evaluator.evaluate(&inputs, &mut output);
                assert_eq!(output, expected);
                let callback_stack = &evaluator.function_stacks.0[0];
                assert_eq!(callback_stack.len(), 5);
                assert_eq!(
                    *callback_allocation.get_or_insert(callback_stack.as_ptr()),
                    callback_stack.as_ptr()
                );
                assert_eq!(evaluator.stack.len(), stack_len);
                assert_eq!(evaluator.stack.as_ptr(), allocation);
                assert_eq!(
                    evaluator.export_instructions().temporary_count,
                    temporary_count
                );
            }
            let capacity = evaluator.stack.capacity();
            evaluator.evaluate(&[1., 2., 3.], &mut output);
            assert_eq!(evaluator.stack.capacity(), capacity);
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    evaluator.evaluate(&[-1., 2., 3.], &mut output);
                }))
                .is_err()
            );
            assert_eq!(evaluator.stack.len(), stack_len);
            evaluator.evaluate(&[1., 2., 3.], &mut output);
            assert_eq!(output, [17., 7., 30.]);
            assert_eq!(
                Some(evaluator.function_stacks.0[0].as_ptr()),
                callback_allocation
            );
        }
    }

    #[test]
    fn evaluated_stacks_can_be_merged_with_nested_callbacks() {
        use crate::domains::float::DoubleFloat;
        crate::symbol!(
            "stack_merge::sum",
            eval = EvaluationInfo::new().register(|args: &[DoubleFloat]| args
                .iter()
                .fold(DoubleFloat::default(), |sum, arg| sum + arg))
        );
        let build = |expression: Atom| {
            expression
                .evaluator(&[crate::parse!("x")])
                .add_function_with_options(
                    crate::symbol!("stack_merge::f"),
                    vec![crate::symbol!("y")],
                    crate::parse!("stack_merge::sum(y, y+1)"),
                    FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
                )
                .unwrap()
                .build()
                .unwrap()
                .map_coeff(&|c| DoubleFloat::from(c.re.to_f64()))
        };
        let mut left = build(crate::parse!("stack_merge::f(x) + stack_merge::sum(x, x)"));
        let mut right = build(crate::parse!(
            "stack_merge::f(x) + stack_merge::sum(x, x, x, x) + 2"
        ));
        let input = [DoubleFloat::from(3.)];
        assert_eq!(left.evaluate_single(&input).to_f64(), 13.);
        assert_eq!(right.evaluate_single(&input).to_f64(), 21.);
        assert_eq!(
            left.function_stacks
                .0
                .iter()
                .filter(|s| !s.is_empty())
                .count(),
            2
        );
        left.merge(right, Some(2)).unwrap();
        let stack_len = left.stack.len();
        let mut output = [DoubleFloat::default(), DoubleFloat::default()];
        left.evaluate(&input, &mut output);
        assert_eq!(output.each_ref().map(|x| x.to_f64()), [13., 21.]);
        assert_eq!(left.stack.len(), stack_len);
        let callback = left
            .external_fns
            .iter()
            .position(|f| f.body.is_none())
            .unwrap();
        assert_eq!(left.function_stacks.0[callback].len(), 4);
        // merge already ran CSE, CPE, and stack allocation.
        let mut cloned = left.clone();
        assert!(cloned.function_stacks.0.is_empty());
        cloned.evaluate(&[DoubleFloat::from(5.)], &mut output);
        assert_eq!(output.each_ref().map(|x| x.to_f64()), [21., 33.]);
        #[cfg(feature = "bincode")]
        {
            let bytes = bincode::encode_to_vec(&left, bincode::config::standard()).unwrap();
            let (mut decoded, _) =
                bincode::decode_from_slice_with_context::<_, ExpressionEvaluator<DoubleFloat>, _>(
                    &bytes,
                    bincode::config::standard(),
                    crate::state::StateMap::default(),
                )
                .unwrap();
            assert!(decoded.function_stacks.0.is_empty());
            assert_eq!(decoded.stack.len(), left.stack.len());
            decoded.evaluate(&input, &mut output);
            assert_eq!(output.each_ref().map(|x| x.to_f64()), [13., 21.]);
            assert_eq!(decoded.stack.len(), stack_len);
        }
    }

    /// An evaluator with an inlined function, a function with a body that calls another
    /// function with a body, and a numerical callback.
    fn shared_function_evaluator() -> ExpressionEvaluator<f64> {
        shared_function_evaluator_with(
            "scratch_eval::outer(x) + scratch_eval::inl(y) + scratch_eval::sum(x, y, 2) + 1/3",
            &["x", "y"],
        )
        .map_coeff(&|c| c.re.to_f64())
    }

    fn shared_function_evaluator_with(
        expression: &str,
        params: &[&str],
    ) -> ExpressionEvaluator<Complex<Rational>> {
        // A symbol can only be defined once with an evaluation function.
        static SUM: std::sync::LazyLock<Symbol> = std::sync::LazyLock::new(|| {
            crate::symbol!(
                "scratch_eval::sum",
                eval = EvaluationInfo::new().register(|args: &[f64]| args.iter().sum::<f64>())
            )
        });
        std::sync::LazyLock::force(&SUM);
        let never = FunctionRegistrationOptions::new().inlining(InliningPolicy::Never);
        crate::parse!(expression)
            .evaluator(&params.iter().map(|p| crate::parse!(p)).collect::<Vec<_>>())
            .add_function_with_options(
                crate::symbol!("scratch_eval::inner"),
                vec![crate::symbol!("z")],
                crate::parse!("z^2 + scratch_eval::sum(z, 1)"),
                never.clone(),
            )
            .unwrap()
            .add_function_with_options(
                crate::symbol!("scratch_eval::outer"),
                vec![crate::symbol!("z")],
                crate::parse!("scratch_eval::inner(z) * scratch_eval::inner(z + 1)"),
                never,
            )
            .unwrap()
            .add_function_with_options(
                crate::symbol!("scratch_eval::inl"),
                vec![crate::symbol!("z")],
                crate::parse!("3*z + 5"),
                FunctionRegistrationOptions::new().inlining(InliningPolicy::Always),
            )
            .unwrap()
            .build()
            .unwrap()
    }

    fn shared_function_reference(x: f64, y: f64) -> f64 {
        let inner = |z: f64| z * z + z + 1.;
        inner(x) * inner(x + 1.) + 3. * y + 5. + x + y + 2. + 1. / 3.
    }

    #[test]
    fn evaluate_with_scratch_matches_evaluate() {
        let mut evaluator = shared_function_evaluator();
        assert!(evaluator.external_fns.iter().any(|f| f.body.is_some()));
        assert!(evaluator.external_fns.iter().any(|f| f.imp.is_some()));

        let mut scratch = evaluator.new_scratch();
        let mut empty_scratch = EvaluatorScratch::new();
        for (x, y) in [(1., 2.), (-0.5, 3.), (2.25, -1.)] {
            let expected = shared_function_reference(x, y);
            let mut out = [0.];
            evaluator.evaluate_with(&mut scratch, &[x, y], &mut out);
            assert!(
                (out[0] - expected).abs() < 1e-12,
                "{} vs {expected}",
                out[0]
            );
            let mut empty_out = [0.];
            evaluator.evaluate_with(&mut empty_scratch, &[x, y], &mut empty_out);
            assert_eq!(empty_out, out);
            assert_eq!(evaluator.evaluate_single(&[x, y]), out[0]);
        }
        // Evaluating through a scratch does not touch the evaluator's own stacks.
        let evaluator = shared_function_evaluator();
        let mut out = [0.];
        evaluator.evaluate_with(&mut scratch, &[1., 2.], &mut out);
        assert!(evaluator.function_stacks.0.is_empty());

        // The function stacks are reused.
        let allocations = scratch
            .function_stacks
            .0
            .iter()
            .map(|s| s.as_ptr())
            .collect::<Vec<_>>();
        assert!(scratch.function_stacks.0.iter().any(|s| !s.is_empty()));
        evaluator.evaluate_with(&mut scratch, &[3., 4.], &mut out);
        assert_eq!(
            scratch
                .function_stacks
                .0
                .iter()
                .map(|s| s.as_ptr())
                .collect::<Vec<_>>(),
            allocations
        );

        assert!(matches!(
            evaluator.try_evaluate_with(&mut scratch, &[1.], &mut out),
            Err(EvaluationError::InvalidParameterCount { .. })
        ));
        assert!(matches!(
            evaluator.try_evaluate_with(&mut scratch, &[1., 2.], &mut []),
            Err(EvaluationError::InvalidOutputCount { .. })
        ));
    }

    #[test]
    fn evaluate_with_scratch_from_threads() {
        let evaluator = shared_function_evaluator();
        std::thread::scope(|s| {
            for thread in 0..8 {
                let evaluator = &evaluator;
                s.spawn(move || {
                    let mut scratch = evaluator.new_scratch();
                    let mut out = [0.];
                    for i in 0..200 {
                        let (x, y) = (thread as f64 * 0.25 - 1., i as f64 * 0.01);
                        evaluator.evaluate_with(&mut scratch, &[x, y], &mut out);
                        let expected = shared_function_reference(x, y);
                        assert!((out[0] - expected).abs() < 1e-9 * expected.abs().max(1.));
                    }
                });
            }
        });
    }

    #[test]
    fn evaluate_with_reinitializes_a_scratch_of_another_size() {
        let exact = crate::parse!("x + 1/7")
            .evaluator(&[crate::parse!("x")])
            .build()
            .unwrap();
        let small = exact.clone().map_coeff(&|c| c.re.to_f64());
        let mut scratch = small.new_scratch();
        let mut out = [0.];
        small.evaluate_with(&mut scratch, &[1.], &mut out);
        assert_eq!(out, [1. + 1. / 7.]);

        // A merged evaluator has a larger stack and more functions than the old scratch.
        let mut merged = exact;
        merged
            .merge(shared_function_evaluator_in_x(), None)
            .unwrap();
        let merged = merged.map_coeff(&|c| c.re.to_f64());
        assert!(merged.stack.len() > small.stack.len());
        let mut merged_out = [0., 0.];
        merged.evaluate_with(&mut scratch, &[2.], &mut merged_out);
        assert_eq!(merged_out[0], 2. + 1. / 7.);
        let expected = shared_function_reference(2., 2.);
        assert!((merged_out[1] - expected).abs() < 1e-12);
    }

    /// [shared_function_evaluator] with `y = x`, as merging requires the same parameters.
    fn shared_function_evaluator_in_x() -> ExpressionEvaluator<Complex<Rational>> {
        shared_function_evaluator_with(
            "scratch_eval::outer(x) + scratch_eval::inl(x) + scratch_eval::sum(x, x, 2) + 1/3",
            &["x"],
        )
    }

    #[test]
    fn common_pair_elimination_revalidates_multiplicity() {
        let mut evaluator = ExpressionEvaluator {
            stack: vec![0.0; 8],
            param_count: 7,
            reserved_indices: 7,
            instructions: vec![(Instr::Add(7, vec![0, 0, 0, 0, 1, 2, 3]), ComplexPhase::Any)],
            result_indices: vec![7],
            external_fns: vec![],
            settings: OptimizationSettings::default(),
            function_stacks: FunctionStacks::new(),
        };

        // Four copies of parameter 0 contain two usable (0, 0) pairs. Other
        // candidates occur combinatorially but have only one usable instance.
        assert_eq!(evaluator.remove_common_pairs(), 1);
        assert_eq!(evaluator.count_operations().additions, 5);
        assert_eq!(evaluator.instructions.len(), 2);
        assert_eq!(
            evaluator.evaluate_single(&[1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0]),
            13.0
        );
    }
}

#[cfg(test)]
mod merge_operand_remapping_tests {
    use super::*;

    #[test]
    fn merge_normalizes_remapped_operands_before_cpe() {
        let exact = |x| Complex::new(Rational::from(x), Rational::from(0));
        let mut evaluator = ExpressionEvaluator {
            stack: [1i64, 2, 0].map(exact).to_vec(),
            param_count: 0,
            reserved_indices: 2,
            instructions: vec![(Instr::Pow(2, 1, 2), ComplexPhase::Any)],
            result_indices: vec![2],
            external_fns: vec![],
            // An existing abort skips the first CSE pass while leaving CPE enabled.
            settings: OptimizationSettings::new().abort_level(1),
            function_stacks: FunctionStacks::new(),
        };
        let other = ExpressionEvaluator {
            stack: [2i64, 1, 2, 0].map(exact).to_vec(),
            param_count: 0,
            reserved_indices: 3,
            instructions: vec![(Instr::Add(3, vec![0, 0, 1, 2, 2, 2]), ComplexPhase::Any)],
            result_indices: vec![3],
            external_fns: vec![],
            settings: OptimizationSettings::new(),
            function_stacks: FunctionStacks::new(),
        };
        // Remapping the incoming constants produces [1, 1, 0, 1, 1, 1].
        // CPE must see sorted operands to compact repeated arguments correctly.
        evaluator.merge(other, None).unwrap();
        let mut evaluator = evaluator.map_coeff(&|x| x.re.to_f64());
        let mut output = [0.; 2];
        evaluator.evaluate(&[], &mut output);
        assert_eq!(output, [4., 11.]);
    }
}

#[cfg(test)]
mod cse_tests {
    use super::*;

    fn evaluator(
        params: usize,
        instructions: Vec<Instr>,
        results: Vec<usize>,
    ) -> ExpressionEvaluator<f64> {
        ExpressionEvaluator {
            stack: vec![0.; params + instructions.len()],
            param_count: params,
            reserved_indices: params,
            instructions: instructions
                .into_iter()
                .map(|instruction| (instruction, ComplexPhase::Any))
                .collect(),
            result_indices: results,
            external_fns: vec![],
            settings: OptimizationSettings::default(),
            function_stacks: FunctionStacks::new(),
        }
    }

    #[test]
    fn nested_multi_result_branches_keep_common_operations_in_scope() {
        let mut original = evaluator(
            3,
            vec![
                Instr::IfElse(0, Label(0)),
                Instr::IfElse(1, Label(1)),
                Instr::Add(5, vec![2, 2]),
                Instr::Goto(Label(2)),
                Instr::Label(Label(1)),
                Instr::Mul(8, vec![2, 2]),
                Instr::Label(Label(2)),
                Instr::Join(10, 1, 5, 8),
                Instr::Join(11, 1, 5, 8),
                Instr::Mul(12, vec![2, 2]),
                Instr::Add(13, vec![10, 11, 12]),
                Instr::Goto(Label(3)),
                Instr::Label(Label(0)),
                Instr::Mul(16, vec![2, 2]),
                Instr::Label(Label(3)),
                Instr::Join(18, 0, 13, 16),
            ],
            vec![18],
        );
        original.fix_labels();
        for pairs in [false, true] {
            let mut optimized = original.clone();
            if pairs {
                assert!(optimized.remove_common_pairs() > 0);
            } else {
                optimized.remove_common_instructions();
            }
            optimized.optimize_stack();
            optimized.fix_labels();
            for (c, d) in [(0., 0.), (0., 1.), (1., 0.), (1., 1.), (0., 0.)] {
                let input = [c, d, 3.];
                let expected = if c == 0. {
                    9.
                } else if d == 0. {
                    27.
                } else {
                    21.
                };
                assert_eq!(original.evaluate_single(&input), expected);
                assert_eq!(
                    optimized.evaluate_single(&input),
                    expected,
                    "common pairs={pairs}, c={c}, d={d}"
                );
            }
        }
    }

    #[test]
    fn dependent_duplicates_collapse_in_one_pass() {
        let depth = 128;
        let copies = 4;
        let mut instructions = vec![];
        let mut results = vec![];
        for _ in 0..copies {
            let mut input = 0;
            for _ in 0..depth {
                let output = instructions.len() + 1;
                instructions.push(Instr::BuiltinFun(output, Symbol::SIN, input));
                input = output;
            }
            results.push(input);
        }
        let mut original = evaluator(1, instructions, results);
        let mut optimized = original.clone();
        assert_eq!(optimized.remove_common_instructions(), (copies - 1) * depth);
        assert_eq!(optimized.instructions.len(), depth);
        assert_eq!(optimized.remove_common_instructions(), 0);
        assert_eq!(optimized.result_indices, vec![depth; copies]);
        for point in [-0.7_f64, 0., 0.3, 1.] {
            let expected = (0..depth).fold(point, |value, _| value.sin());
            let mut before = vec![0.; copies];
            let mut after = vec![0.; copies];
            original.evaluate(&[point], &mut before);
            optimized.evaluate(&[point], &mut after);
            assert_eq!(after, before);
            assert!(after.iter().all(|value| (value - expected).abs() < 1e-14));
        }
    }
}
