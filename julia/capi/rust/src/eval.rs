//! Optimized interpreted and JIT-compiled evaluators.
//!
//! Inputs are matrices with one contiguous block of `n_params` values per sample, outputs have
//! one contiguous block of `n_outputs` values per sample. That is row-major `(n_samples, n)` in
//! C and column-major `(n, n_samples)` in Julia or Fortran.

use std::sync::{Arc, Mutex, OnceLock};

use symbolica::{
    evaluate::{EvaluationDomain, EvaluatorScratch, JITCompiledEvaluator, JITCompiledNumber},
    prelude::*,
};

use crate::{
    atom::{SymAtom, atoms},
    ffi::{
        Result, borrow, clear, failed, free, guard, invalid, slice, slice_mut, write, write_handle,
    },
};

type ExactEvaluator = ExpressionEvaluator<Complex<Rational>>;

const COMPLEX_COEFFICIENTS: &str =
    "the evaluator contains complex coefficients; use complex evaluation instead";

/// An interpreted evaluator that concurrent calls share, each with its own working memory.
struct Pooled<T> {
    evaluator: ExpressionEvaluator<T>,
    scratches: Mutex<Vec<EvaluatorScratch<T>>>,
}

impl<T: ElementaryFunctions + EvaluationDomain> Pooled<T> {
    fn new(exact: &ExactEvaluator, f: impl Fn(&Complex<Rational>) -> T) -> Self {
        Self {
            evaluator: exact.clone().map_coeff(&f),
            scratches: Mutex::default(),
        }
    }

    fn evaluate(&self, inputs: &[T], outputs: &mut [T], shape: &Shape) -> Result<()> {
        let pool = || self.scratches.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = pool().pop();
        let mut scratch = scratch.unwrap_or_else(|| self.evaluator.new_scratch());
        let mut status = Ok(());
        for sample in 0..shape.n_samples {
            let (i, o) = (sample * shape.n_params, sample * shape.n_outputs);
            if let Err(e) = self.evaluator.try_evaluate_with(
                &mut scratch,
                &inputs[i..i + shape.n_params],
                &mut outputs[o..o + shape.n_outputs],
            ) {
                status = Err(failed(e));
                break;
            }
        }
        pool().push(scratch);
        status
    }
}

#[derive(Clone, Copy)]
struct Shape {
    n_params: usize,
    n_outputs: usize,
    n_samples: usize,
}

impl Shape {
    /// Validate the buffer lengths, which are in units of the element type.
    unsafe fn buffers<'a, T>(
        &self,
        inputs: *const T,
        outputs: *mut T,
    ) -> Result<(&'a [T], &'a mut [T])> {
        let len = |n: usize| {
            n.checked_mul(self.n_samples)
                .ok_or_else(|| invalid("too many samples"))
        };
        unsafe {
            Ok((
                slice(inputs, len(self.n_params)?)?,
                slice_mut(outputs, len(self.n_outputs)?)?,
            ))
        }
    }
}

/// An optimized interpreted evaluator.
pub struct SymEvaluator {
    exact: Arc<ExactEvaluator>,
    /// Missing if there are complex coefficients.
    real: Option<Pooled<f64>>,
    complex: Pooled<Complex<f64>>,
}

/// A JIT-compiled evaluator. Complex code is compiled on first use.
pub struct SymCompiledEvaluator {
    exact: Arc<ExactEvaluator>,
    settings: JITCompilationSettings,
    /// Missing if there are complex coefficients.
    real: Option<JITCompiledEvaluator<f64>>,
    complex: OnceLock<std::result::Result<JITCompiledEvaluator<Complex<f64>>, String>>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SymEvaluator>();
    assert_send_sync::<SymCompiledEvaluator>();
    assert!(size_of::<Complex<f64>>() == 2 * size_of::<f64>());
    assert!(align_of::<Complex<f64>>() == align_of::<f64>());
};

fn shape(exact: &ExactEvaluator, n_samples: usize) -> Shape {
    Shape {
        n_params: exact.get_input_len(),
        n_outputs: exact.get_output_len(),
        n_samples,
    }
}

/// Build a joint evaluator of `exprs`. `horner_iterations` schemes are tried on `n_cores`
/// threads. A negative `cpe_iterations` runs common-pair elimination until it is exhausted.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_evaluator_new(
    exprs: *const *const SymAtom,
    n_exprs: usize,
    params: *const *const SymAtom,
    n_params: usize,
    horner_iterations: usize,
    cpe_iterations: i64,
    n_cores: usize,
    out: *mut *mut SymEvaluator,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let exprs = unsafe { atoms(exprs, n_exprs) }?;
        let params = unsafe { atoms(params, n_params) }?;
        if exprs.is_empty() {
            return Err(invalid("at least one expression is required"));
        }
        let exact = Atom::evaluator_multiple(&exprs, &params)
            .horner_iterations(horner_iterations)
            .cpe_iterations(cpe_iterations.try_into().ok())
            .cores(n_cores.max(1))
            .build()
            .map_err(failed)?;
        let real = exact
            .is_real()
            .then(|| Pooled::new(&exact, |c| c.re.to_f64()));
        let complex = Pooled::new(&exact, |c| Complex::new(c.re.to_f64(), c.im.to_f64()));
        let exact = Arc::new(exact);
        unsafe {
            write_handle(
                out,
                SymEvaluator {
                    exact,
                    real,
                    complex,
                },
            )
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_evaluator_free(e: *mut SymEvaluator) {
    unsafe { free(e) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_evaluator_shape(
    e: *const SymEvaluator,
    n_params: *mut usize,
    n_outputs: *mut usize,
) -> i32 {
    guard(|| {
        let shape = shape(&unsafe { borrow(e) }?.exact, 0);
        unsafe { write(n_params, shape.n_params) }?;
        unsafe { write(n_outputs, shape.n_outputs) }
    })
}

/// Evaluate `n_samples` samples. The buffers must not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_evaluator_evaluate(
    e: *const SymEvaluator,
    inputs: *const f64,
    outputs: *mut f64,
    n_samples: usize,
) -> i32 {
    guard(|| {
        let e = unsafe { borrow(e) }?;
        let shape = shape(&e.exact, n_samples);
        let (inputs, outputs) = unsafe { shape.buffers(inputs, outputs) }?;
        let real = e
            .real
            .as_ref()
            .ok_or_else(|| failed(COMPLEX_COEFFICIENTS))?;
        real.evaluate(inputs, outputs, &shape)
    })
}

/// Evaluate `n_samples` samples of `[re, im]` pairs. The buffers must not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_evaluator_evaluate_complex(
    e: *const SymEvaluator,
    inputs: *const f64,
    outputs: *mut f64,
    n_samples: usize,
) -> i32 {
    guard(|| {
        let e = unsafe { borrow(e) }?;
        let shape = shape(&e.exact, n_samples);
        let (inputs, outputs) = unsafe { shape.buffers(inputs.cast(), outputs.cast()) }?;
        e.complex.evaluate(inputs, outputs, &shape)
    })
}

/// Compile to machine code in memory with SymJIT. The evaluator remains usable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_evaluator_compile(
    e: *const SymEvaluator,
    optimization_level: u8,
    out: *mut *mut SymCompiledEvaluator,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let e = unsafe { borrow(e) }?;
        let settings = JITCompilationSettings::new().optimization_level(optimization_level);
        let real = e
            .real
            .as_ref()
            .map(|_| e.exact.jit_compile(settings.clone()).map_err(failed))
            .transpose()?;
        let compiled = SymCompiledEvaluator {
            exact: e.exact.clone(),
            settings,
            real,
            complex: OnceLock::new(),
        };
        unsafe { write_handle(out, compiled) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_compiled_free(e: *mut SymCompiledEvaluator) {
    unsafe { free(e) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_compiled_shape(
    e: *const SymCompiledEvaluator,
    n_params: *mut usize,
    n_outputs: *mut usize,
) -> i32 {
    guard(|| {
        let shape = shape(&unsafe { borrow(e) }?.exact, 0);
        unsafe { write(n_params, shape.n_params) }?;
        unsafe { write(n_outputs, shape.n_outputs) }
    })
}

fn run<T: JITCompiledNumber>(
    code: &JITCompiledEvaluator<T>,
    inputs: &[T],
    outputs: &mut [T],
    n_samples: usize,
) {
    match n_samples {
        0 => {}
        1 => code.evaluate(inputs, outputs),
        _ => code.batch_evaluate(inputs, outputs, n_samples),
    }
}

/// Evaluate `n_samples` samples. The buffers must not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_compiled_evaluate(
    e: *const SymCompiledEvaluator,
    inputs: *const f64,
    outputs: *mut f64,
    n_samples: usize,
) -> i32 {
    guard(|| {
        let e = unsafe { borrow(e) }?;
        let (inputs, outputs) = unsafe { shape(&e.exact, n_samples).buffers(inputs, outputs) }?;
        let code = e
            .real
            .as_ref()
            .ok_or_else(|| failed(COMPLEX_COEFFICIENTS))?;
        run(code, inputs, outputs, n_samples);
        Ok(())
    })
}

/// Evaluate `n_samples` samples of `[re, im]` pairs. The buffers must not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_compiled_evaluate_complex(
    e: *const SymCompiledEvaluator,
    inputs: *const f64,
    outputs: *mut f64,
    n_samples: usize,
) -> i32 {
    guard(|| {
        let e = unsafe { borrow(e) }?;
        let (inputs, outputs) =
            unsafe { shape(&e.exact, n_samples).buffers(inputs.cast(), outputs.cast()) }?;
        let code = e
            .complex
            .get_or_init(|| e.exact.jit_compile(e.settings.clone()))
            .as_ref()
            .map_err(failed)?;
        run(code, inputs, outputs, n_samples);
        Ok(())
    })
}
