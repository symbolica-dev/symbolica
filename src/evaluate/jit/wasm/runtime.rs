//! The JIT-compiled evaluator of WebAssembly builds: the module of a [WasmJITModule],
//! instantiated and evaluated by the JavaScript host of the build.
use std::rc::Rc;

use super::*;
use host::{ActiveHost, Host, HostProgram, NO_HOST, check_status};

// The host instances are shared between clones without synchronization.
#[cfg(target_feature = "atomics")]
compile_error!(
    "The WebAssembly JIT (feature `wasm_jit`) does not support WebAssembly threads \
     (target feature `atomics`)."
);

/// A JIT-compiled evaluator for expressions, using symjit-wasm. The evaluator is compiled to
/// a WebAssembly module that the JavaScript host of the build instantiates synchronously:
/// - on `wasm32-unknown-emscripten` (feature `wasm_jit`), for example in Pyodide, the
///   emscripten host installs its JavaScript glue at the first compilation with
///   `emscripten_run_script`, so JavaScript must be allowed to evaluate code from strings
///   (`eval`; a Content Security Policy needs `unsafe-eval`). Where it is not, or in an
///   application linked with `-sDYNAMIC_EXECUTION=0`, emscripten aborts the program when the
///   host is installed: set the environment variable `SYMBOLICA_DISABLE_WASM_JIT_HOST` (for
///   example in emscripten's `ENV`) there, so that
///   [jit_compile](ExpressionEvaluator::jit_compile) returns an error instead. Symbolica's
///   Python module checks this itself in Pyodide and then uses the interpreter;
/// - on `wasm32-unknown-unknown` with the feature `wasm_jit_bindgen`, the glue is a module
///   snippet of wasm-bindgen, so the application must be processed by the wasm-bindgen CLI;
/// - in a build without host, such as WASI or a Typst plugin,
///   [jit_compile](ExpressionEvaluator::jit_compile) returns an error.
///
/// Both hosts compile modules with `new WebAssembly.Module`, which a Content Security Policy
/// must allow (`wasm-unsafe-eval`).
///
/// Non-inlined functions with one output become functions of the module of the evaluator.
/// Registered implementations of external functions, with any number of arguments, are called
/// from the module through the function table of the Symbolica instance; the module then runs
/// in the Symbolica memory and reads the inputs in place. [jit_compile](ExpressionEvaluator::jit_compile)
/// returns an error for non-inlined functions with several outputs, for a function that
/// exceeds [WASM_JIT_MAX_FUNCTION_SIZE], and when the host cannot compile or instantiate the
/// module. Browsers may refuse to compile large modules synchronously on the main thread:
/// evaluate large evaluators in a Web Worker. The supported number types are [f64] and
/// [`Complex<f64>`]; WebAssembly threads (target feature `atomics`) are not supported.
///
/// For finite values, the results agree with the interpreter up to rounding. Where an
/// intermediate value is infinite or NaN, such as at a pole, they may differ: in complex
/// evaluators, symjit-wasm treats a constant with a zero imaginary part as a real number,
/// which it multiplies or divides with the real and imaginary parts separately.
///
/// An evaluation enters the host once, also for a batch, which is evaluated on one thread.
/// [evaluate](Self::evaluate) and [batch_evaluate](Self::batch_evaluate) do not panic: if the
/// host refuses an evaluation (for example a re-entrant evaluation from one of the
/// evaluator's own callbacks, or a JavaScript exception in a math function), the outputs are
/// NaN. Use [try_evaluate](Self::try_evaluate) and [try_batch_evaluate](Self::try_batch_evaluate)
/// to get the error instead. After such a failure the evaluator stays usable. Clones share the
/// instance in the host, which is released when the last clone is dropped.
///
/// A panic in a registered implementation of an external function is an error of the
/// evaluation on `wasm32-unknown-emscripten`, where panics unwind. On `wasm32-unknown-unknown`,
/// which aborts on panics, the panic aborts as anywhere else in the program: the trap is passed
/// on to the JavaScript caller of the evaluation. The same holds for any JavaScript exception
/// that escapes an implementation, as it has unwound through its Rust frames, and for any other
/// exception in a module that calls registered implementations.
///
/// A JIT-compiled evaluator cannot be serialized or deserialized in a WebAssembly build: the
/// code of symjit-wasm cannot be loaded by other builds, and a serialized JIT payload may come
/// from another build. Serialize the evaluator itself and JIT-compile it after loading.
pub struct JITCompiledEvaluator<T> {
    host: Rc<HostProgram>,
    external_functions: Vec<ExternalFunctionContainer<T>>,
    /// The number of input values.
    input_len: usize,
    /// The number of output values.
    output_len: usize,
}

impl<T: Clone> Clone for JITCompiledEvaluator<T> {
    fn clone(&self) -> Self {
        JITCompiledEvaluator {
            host: self.host.clone(),
            external_functions: self.external_functions.clone(),
            input_len: self.input_len,
            output_len: self.output_len,
        }
    }
}

// SAFETY: WebAssembly builds without the target feature `atomics` (see the `compile_error!`
// above) have a single thread, so the reference count of the shared host instances is never
// accessed concurrently.
unsafe impl<T: Send> Send for JITCompiledEvaluator<T> {}
// SAFETY: see `Send`.
unsafe impl<T: Sync> Sync for JITCompiledEvaluator<T> {}

impl<T> JITCompiledEvaluator<T> {
    /// Return the serialized symjit-wasm application of the root module of the evaluator.
    ///
    /// Unlike the bytes of the native JIT, this is not an application that SymJIT or a native
    /// build of Symbolica can load: it calls the external functions and non-inlined function
    /// bodies under mangled names (`ext{index}_{name}`).
    pub fn as_bytes(&self) -> &[u8] {
        self.host.module().ir()
    }

    /// Return whether this evaluator depends on external function definitions.
    pub fn has_external_functions(&self) -> bool {
        !self.external_functions.is_empty()
    }

    /// Return whether an evaluation may call a registered implementation of an
    /// external function, such as a callback.
    pub fn calls_external_implementations(&self) -> bool {
        self.external_functions.iter().any(|f| f.imp.is_some())
    }

    /// Return whether `batch_evaluate` evaluates the rows on several threads: never in
    /// WebAssembly builds.
    pub fn batch_uses_threads(&self) -> bool {
        false
    }

    /// Return whether the external functions refer to symbolic data that depends on the
    /// Symbolica state. See [`ExternalFunctionContainer::uses_symbolic_state`].
    pub fn uses_symbolic_state(&self) -> bool {
        self.external_functions
            .iter()
            .any(ExternalFunctionContainer::uses_symbolic_state)
    }

    /// The number of input values of an evaluation.
    pub fn input_len(&self) -> usize {
        self.input_len
    }

    /// The number of output values of an evaluation.
    pub fn output_len(&self) -> usize {
        self.output_len
    }
}

impl<T: WasmJITNumber> JITCompiledEvaluator<T> {
    /// The number of `f64` values of a value of type `T`.
    const WIDTH: usize = if T::COMPLEX { 2 } else { 1 };

    /// Compile the instructions to a WebAssembly module and instantiate it in the host.
    fn compile(
        instructions: Vec<Instruction>,
        constants: Vec<Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<T>],
        settings: JITCompilationSettings,
    ) -> Result<Self, String> {
        if !ActiveHost::AVAILABLE {
            return Err(NO_HOST.to_string());
        }
        let input = JITInput {
            instructions,
            constants: constants.iter().map(|c| (c.re, c.im)).collect(),
            param_count,
            external_functions: external_functions.to_vec(),
        };
        let module = compile_program(&input, &settings)?;
        let shape = module.shape();
        let host = HostProgram::instantiate(module)?;
        Ok(JITCompiledEvaluator {
            host: Rc::new(host),
            external_functions: input.external_functions,
            input_len: shape.params / Self::WIDTH,
            output_len: shape.outputs / Self::WIDTH,
        })
    }

    /// Evaluate the JIT-compiled code on one set of `args`, writing the results to `out`.
    /// Return an error if `args` or `out` are too short, or if the evaluation fails in the
    /// host (for example when a math function throws a JavaScript exception, or, on
    /// `wasm32-unknown-emscripten`, when a registered implementation panics).
    pub fn try_evaluate(&self, args: &[T], out: &mut [T]) -> Result<(), String> {
        self.try_batch_evaluate(args, out, 1)
    }

    /// Evaluate the JIT-compiled code on `rows` sets of inputs in the row-major matrix `args`,
    /// writing the rows of results to `out`. Return an error if `args` or `out` are too short,
    /// or if the evaluation fails in the host. The host is entered once per batch.
    pub fn try_batch_evaluate(&self, args: &[T], out: &mut [T], rows: usize) -> Result<(), String> {
        let enough =
            |len: usize, per_row: usize| per_row.checked_mul(rows).is_some_and(|n| len >= n);
        if !enough(args.len(), self.input_len) {
            return Err(format!(
                "Expected {} rows of {} inputs, got {} values",
                rows,
                self.input_len,
                args.len()
            ));
        }
        if !enough(out.len(), self.output_len) {
            return Err(format!(
                "Expected room for {} rows of {} outputs, got {} values",
                rows,
                self.output_len,
                out.len()
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        let (handle, args, out) = (
            self.host.handle(),
            args.as_ptr() as *const f64,
            out.as_mut_ptr() as *mut f64,
        );
        // A panic that a callback of an enclosing evaluation of the same instances recorded:
        // this call is nested in that evaluation (a callback evaluates a clone of this
        // evaluator, which the host refuses), so the panic is restored for that evaluation.
        let enclosing_panic = self.host.module().take_panic();
        // SAFETY: `T` is `f64` or `Complex<f64>` (`repr(C)`), i.e. `WIDTH` consecutive `f64`
        // values, and the lengths were checked above. The host reads the inputs and writes
        // the outputs of each row while the borrows are held; callbacks cannot reach `out`.
        // The host does not rely on the alignment of the pointers.
        let status = unsafe {
            if rows == 1 {
                ActiveHost::evaluate(handle, args, out)
            } else {
                ActiveHost::evaluate_batch(handle, args, out, rows)
            }
        };
        let panicked = self.host.module().take_panic();
        if enclosing_panic {
            self.host.module().record_panic();
        }
        check_status(status)?;
        if panicked {
            return Err(CALLBACK_PANIC.to_string());
        }
        Ok(())
    }

    /// Evaluate, writing NaN to `out` on failure.
    fn evaluate_or_nan(&self, args: &[T], out: &mut [T], rows: usize) {
        if self.try_batch_evaluate(args, out, rows).is_err() {
            let nan = T::from_parts(f64::NAN, f64::NAN);
            out.iter_mut().for_each(|o| *o = nan.clone());
        }
    }
}

impl<T: JITCompiledNumber> JITCompiledEvaluator<T> {
    /// Evaluate the JIT-compiled code. If the evaluation fails (see [Self::try_evaluate]), the
    /// outputs are NaN.
    #[inline(always)]
    pub fn evaluate(&self, args: &[T], out: &mut [T]) {
        T::evaluate(self, args, out);
    }

    /// Evaluate `rows` evaluations in a batch: the inputs and outputs are row-major matrices.
    /// If the evaluation fails (see [Self::try_batch_evaluate]), the outputs are NaN.
    #[inline(always)]
    pub fn batch_evaluate(&self, args: &[T], out: &mut [T], rows: usize) {
        T::batch_evaluate(self, args, out, rows);
    }
}

impl JITCompiledNumber for f64 {
    fn to_complex_f64(&self) -> Result<Complex<f64>, String> {
        Ok(Complex::new(*self, 0.))
    }

    fn jit_compile(
        instructions: Vec<Instruction>,
        constants: Vec<Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Self>, String> {
        JITCompiledEvaluator::compile(
            instructions,
            constants,
            param_count,
            external_functions,
            settings,
        )
    }

    fn evaluate(eval: &JITCompiledEvaluator<Self>, args: &[Self], out: &mut [Self]) {
        eval.evaluate_or_nan(args, out, 1);
    }

    fn batch_evaluate(
        eval: &JITCompiledEvaluator<Self>,
        args: &[Self],
        out: &mut [Self],
        rows: usize,
    ) {
        eval.evaluate_or_nan(args, out, rows);
    }
}

impl JITCompiledNumber for Complex<f64> {
    fn to_complex_f64(&self) -> Result<Complex<f64>, String> {
        Ok(*self)
    }

    fn jit_compile(
        instructions: Vec<Instruction>,
        constants: Vec<Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Self>, String> {
        JITCompiledEvaluator::compile(
            instructions,
            constants,
            param_count,
            external_functions,
            settings,
        )
    }

    fn evaluate(eval: &JITCompiledEvaluator<Self>, args: &[Self], out: &mut [Self]) {
        eval.evaluate_or_nan(args, out, 1);
    }

    fn batch_evaluate(
        eval: &JITCompiledEvaluator<Self>,
        args: &[Self],
        out: &mut [Self],
        rows: usize,
    ) {
        eval.evaluate_or_nan(args, out, rows);
    }
}

impl<T: JITCompiledNumber> BatchEvaluator<T> for JITCompiledEvaluator<T> {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[T],
        out: &mut [T],
    ) -> Result<(), String> {
        if !params.len().is_multiple_of(batch_size) {
            return Err(format!(
                "Parameter length {} not divisible by batch size {}",
                params.len(),
                batch_size
            ));
        }
        if !out.len().is_multiple_of(batch_size) {
            return Err(format!(
                "Output length {} not divisible by batch size {}",
                out.len(),
                batch_size
            ));
        }
        if batch_size > 0
            && (params.len() / batch_size != self.input_len
                || out.len() / batch_size != self.output_len)
        {
            return Err(format!(
                "Expected {} inputs and {} outputs per evaluation, got {} and {}",
                self.input_len,
                self.output_len,
                params.len() / batch_size,
                out.len() / batch_size
            ));
        }
        self.try_batch_evaluate(params, out, batch_size)
    }
}

/// The error of an evaluation in which a registered implementation of an external function
/// panicked.
const CALLBACK_PANIC: &str = "a registered implementation of an external function panicked \
     during the evaluation of the JIT-compiled evaluator";

/// The error of loading a serialized JIT-compiled evaluator in a WebAssembly build.
#[allow(dead_code)] // Used when serialization support is enabled.
const LOAD_ERROR: &str = "A serialized JIT-compiled evaluator cannot be loaded in a WebAssembly \
     build, since its JIT payload may come from another build. Serialize the evaluator itself \
     and JIT-compile it after loading.";

/// The error of serializing a JIT-compiled evaluator in a WebAssembly build. Its symjit-wasm
/// code calls external functions and function bodies under mangled names, so another build
/// could not use it (and SymJIT 2.29.4 and earlier, used by older native builds, misread or
/// panic on it): no JIT payload is written at all.
#[allow(dead_code)] // Used when serialization support is enabled.
const SAVE_ERROR: &str = "A JIT-compiled evaluator cannot be serialized in a WebAssembly build, \
     since other builds cannot load its WebAssembly code. Serialize the evaluator itself and \
     JIT-compile it after loading.";

#[cfg(feature = "serde")]
impl<T> serde::Serialize for JITCompiledEvaluator<T> {
    fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
        Err(serde::ser::Error::custom(SAVE_ERROR))
    }
}

#[cfg(feature = "serde")]
impl<'de, T: JITCompiledNumber + serde::Deserialize<'de>> serde::Deserialize<'de>
    for JITCompiledEvaluator<T>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let _: (
            Vec<ExternalFunctionContainer<T>>,
            Vec<u8>,
            JITCompilationSettings,
        ) = serde::Deserialize::deserialize(deserializer)?;
        Err(serde::de::Error::custom(LOAD_ERROR))
    }
}

#[cfg(feature = "bincode")]
impl<T> bincode::Encode for JITCompiledEvaluator<T> {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        _: &mut E,
    ) -> core::result::Result<(), bincode::error::EncodeError> {
        Err(bincode::error::EncodeError::Other(SAVE_ERROR))
    }
}

#[cfg(feature = "bincode")]
impl<Context, T: JITCompiledNumber + bincode::Decode<Context>> bincode::Decode<Context>
    for JITCompiledEvaluator<T>
{
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let _: Vec<ExternalFunctionContainer<T>> = bincode::Decode::decode(decoder)?;
        let _: Vec<u8> = bincode::Decode::decode(decoder)?;
        let _: JITCompilationSettings = bincode::Decode::decode(decoder)?;
        Err(bincode::error::DecodeError::Other(LOAD_ERROR))
    }
}

#[cfg(feature = "bincode")]
impl<'de, Context, T: JITCompiledNumber + bincode::Decode<Context>>
    bincode::BorrowDecode<'de, Context> for JITCompiledEvaluator<T>
{
    fn borrow_decode<D: bincode::de::BorrowDecoder<'de, Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        <Self as bincode::Decode<Context>>::decode(decoder)
    }
}
