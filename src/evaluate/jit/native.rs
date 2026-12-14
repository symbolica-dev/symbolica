//! The SymJIT backend that compiles evaluators to machine code.
use super::*;
use sj::{Applet, Composer, Config, Defuns, Storage};
use translate::{apply_settings, translate_to_symjit};

#[allow(clippy::duplicate_mod)] // shared with the WebAssembly backend
#[path = "translate.rs"]
mod translate;

fn register_function_body<T: JITCompiledNumber + Clone>(
    defuns: &mut Defuns,
    external: &ExternalFunctionContainer<T>,
    external_functions: &[ExternalFunctionContainer<T>],
    settings: &JITCompilationSettings,
    complex: bool,
    simd: bool,
) -> Result<bool, String> {
    let Some(body) = external.body.as_ref() else {
        return Ok(false);
    };
    // The registry is topological: every callee has already been compiled into defuns.
    let exported = body.program().export_instructions(external_functions, &[]);
    let mut config = Config::builtin();
    config.set_complex(complex);
    // Match the main evaluator: scalar compilation keeps the backend's SIMD default.
    if simd {
        config.set_simd(true);
    }
    apply_settings(settings, &mut config)?;
    // Move callback ownership into the compiled body's configuration. Defuns::clone
    // also clones owning raw pointers, so it cannot safely snapshot callbacks.
    config.set_defuns(std::mem::take(defuns));
    let mut translator = translate_to_symjit(
        &exported.instructions,
        vec![],
        body.param_count,
        config,
        ascii_export_name,
    )?;
    let mut compiled = translator
        .compile()
        .map_err(|e| format!("Could not JIT-compile sub-evaluator '{external}': {e}"))?
        .seal()
        .map_err(|e| e.to_string())?;
    // Drop the translator before taking unique ownership of the shared `Defuns`
    // back out of the sealed sub-applet. Leaving `df` on each sub-applet and
    // cloning `df.funcs` would deep-clone every earlier `Applet`'s
    // `MachineCode::_mem` buffer quadratically (`O(N^2)` RAM for `N` bodies).
    // The root evaluator's `Applet` owns this single flat `Defuns` (all
    // sub-applets and `RawBox` callbacks) for its entire lifetime.
    drop(translator);
    *defuns = std::sync::Arc::into_inner(
        compiled
            .config
            .df
            .take()
            .expect("sub-evaluator retains defuns until detached"),
    )
    .expect("sub-evaluator defuns has unique owner after seal");
    defuns.add_applet(external.export_name(), compiled);
    Ok(true)
}

impl JITCompiledNumber for f64 {
    fn to_complex_f64(&self) -> Result<sj::Complex<f64>, String> {
        Ok(sj::Complex::new(*self, 0.))
    }

    fn convert_external_functions(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
    ) -> Result<sj::Defuns, String> {
        let mut defuns = Defuns::new();

        for f in external_functions {
            if f.constant_index.is_some() {
                continue;
            }

            if register_function_body(&mut defuns, f, external_functions, settings, false, false)? {
                continue;
            }

            let Some(imp) = f.callable() else {
                return Err(format!(
                    "External function '{}' does not have an implementation",
                    f
                ));
            };

            let r: Box<Box<dyn Fn(&[Self]) -> Self + Send + Sync>> = Box::new(imp);

            defuns
                .add_sliced_func(f.export_name(), r)
                .map_err(|e| e.to_string())?;
        }

        Ok(defuns)
    }

    fn jit_compile(
        instructions: Vec<Instruction>,
        constants: Vec<sj::Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<f64>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Self>, String> {
        if constants.iter().any(|x| x.im != 0.) {
            return Err("complex constants are not supported for f64 JIT export".to_string());
        }

        let external_functions = external_functions.to_vec();

        let mut config = Config::builtin();
        config.set_complex(false);
        apply_settings(&settings, &mut config)?;
        config.set_defuns(Self::convert_external_functions(
            &external_functions,
            &settings,
        )?);

        let mut translator = translate_to_symjit(
            &instructions,
            constants,
            param_count,
            config,
            ascii_export_name,
        )?;

        let app = translator.compile().map_err(|e| e.to_string())?;
        let mut compressed_ir = Vec::new();
        app.save(&mut compressed_ir).map_err(|e| e.to_string())?;

        Ok(JITCompiledEvaluator {
            code: app.seal().map_err(|e| e.to_string())?,
            external_functions,
            compressed_ir,
            settings,
            batch_input_buffer: Vec::new(),
            batch_output_buffer: Vec::new(),
        })
    }

    #[inline(always)]
    fn evaluate(eval: &JITCompiledEvaluator<Self>, args: &[Self], out: &mut [Self]) {
        eval.code.evaluate(args, out);
    }

    fn into_external_function(eval: JITCompiledEvaluator<Self>) -> Box<dyn ExternalFunction<Self>> {
        Box::new(move |args: &[Self]| eval.code.evaluate_single(args))
    }

    #[inline(always)]
    fn batch_evaluate(
        eval: &JITCompiledEvaluator<Self>,
        args: &[Self],
        out: &mut [Self],
        rows: usize,
    ) {
        eval.code.evaluate_matrix(args, out, rows);
    }
}

/// A JIT-compiled evaluator for expressions, using the SymJIT compiler.
///
/// Serialization retains the compilation settings for rebuilding
/// non-inlined evaluators. Serialized JIT payloads are revision-dependent;
/// payloads written before settings were included must be regenerated.
#[derive(Clone)]
pub struct JITCompiledEvaluator<T> {
    code: Applet,
    #[allow(dead_code)]
    external_functions: Vec<ExternalFunctionContainer<T>>,
    #[allow(dead_code)]
    compressed_ir: Vec<u8>,
    #[allow(dead_code)] // Used when serialization support is enabled.
    settings: JITCompilationSettings,
    batch_input_buffer: Vec<T>,
    batch_output_buffer: Vec<T>,
}

impl<T> JITCompiledEvaluator<T> {
    /// Return the serialized SymJIT application used by this evaluator.
    pub fn as_bytes(&self) -> &[u8] {
        &self.compressed_ir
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

    /// Return whether `batch_evaluate` evaluates the rows on several threads.
    pub fn batch_uses_threads(&self) -> bool {
        self.code.use_threads
    }

    /// Return whether the external functions refer to symbolic data that depends on the
    /// Symbolica state. See [`ExternalFunctionContainer::uses_symbolic_state`].
    pub fn uses_symbolic_state(&self) -> bool {
        self.external_functions
            .iter()
            .any(ExternalFunctionContainer::uses_symbolic_state)
    }
}

#[cfg(feature = "serde")]
impl<T: serde::Serialize> serde::Serialize for JITCompiledEvaluator<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (
            &self.external_functions,
            &self.compressed_ir,
            &self.settings,
        )
            .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, T: JITCompiledNumber + EvaluationDomain + Clone + serde::Deserialize<'de>>
    serde::Deserialize<'de> for JITCompiledEvaluator<T>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (fs, compressed_ir, settings): (
            Vec<ExternalFunctionContainer<T>>,
            Vec<u8>,
            JITCompilationSettings,
        ) = serde::Deserialize::deserialize(deserializer)?;
        Self::load(compressed_ir, fs, settings).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "bincode")]
impl<T: bincode::Encode> bincode::Encode for JITCompiledEvaluator<T> {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> core::result::Result<(), bincode::error::EncodeError> {
        bincode::Encode::encode(&self.external_functions, encoder)?;
        bincode::Encode::encode(&self.compressed_ir, encoder)?;
        bincode::Encode::encode(&self.settings, encoder)?;
        Ok(())
    }
}

#[cfg(feature = "bincode")]
impl<Context, T: JITCompiledNumber + EvaluationDomain + Clone + bincode::Decode<Context>>
    bincode::Decode<Context> for JITCompiledEvaluator<T>
{
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let fs: Vec<ExternalFunctionContainer<T>> = bincode::Decode::decode(decoder)?;
        let compressed_ir: Vec<u8> = bincode::Decode::decode(decoder)?;
        let settings: JITCompilationSettings = bincode::Decode::decode(decoder)?;
        Self::load(compressed_ir, fs, settings).map_err(bincode::error::DecodeError::OtherString)
    }
}

#[cfg(feature = "bincode")]
impl<'de, Context, T: JITCompiledNumber + EvaluationDomain + Clone + bincode::Decode<Context>>
    bincode::BorrowDecode<'de, Context> for JITCompiledEvaluator<T>
{
    fn borrow_decode<D: bincode::de::BorrowDecoder<'de, Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        <Self as bincode::Decode<Context>>::decode(decoder)
    }
}

impl<T: JITCompiledNumber> JITCompiledEvaluator<T> {
    /// Evaluate the JIT-compiled code.
    #[inline(always)]
    pub fn evaluate(&self, args: &[T], out: &mut [T]) {
        T::evaluate(self, args, out);
    }

    #[inline(always)]
    /// Evaluate `rows` scalar evaluations in a batch. Scalar inputs and outputs
    /// are row-major matrices; SIMD types require prepacked buffers.
    /// Use [`BatchEvaluator::evaluate_batch`] to pack scalar buffers automatically.
    pub fn batch_evaluate(&self, args: &[T], out: &mut [T], rows: usize) {
        T::batch_evaluate(self, args, out, rows);
    }
}

impl<T: JITCompiledNumber + Clone> JITCompiledEvaluator<T> {
    #[allow(dead_code)]
    fn load(
        compressed_ir: Vec<u8>,
        external_functions: Vec<ExternalFunctionContainer<T>>,
        settings: JITCompilationSettings,
    ) -> Result<Self, String> {
        let mut config = Config::builtin();
        apply_settings(&settings, &mut config)?;
        config.set_defuns(T::convert_external_functions(
            &external_functions,
            &settings,
        )?);

        let app = sj::Application::load(&mut compressed_ir.as_slice(), &config)
            .map_err(|e| e.to_string())?
            .seal()
            .map_err(|e| e.to_string())?;
        Ok(JITCompiledEvaluator {
            code: app,
            external_functions,
            compressed_ir,
            settings,
            batch_input_buffer: Vec::new(),
            batch_output_buffer: Vec::new(),
        })
    }
}

impl BatchEvaluator<f64> for JITCompiledEvaluator<f64> {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[f64],
        out: &mut [f64],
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

        self.batch_evaluate(params, out, batch_size);
        Ok(())
    }
}

impl JITCompiledNumber for wide::f64x4 {
    fn to_complex_f64(&self) -> Result<sj::Complex<f64>, String> {
        let a = self.as_array();
        if !a.iter().all(|x| *x == a[0]) {
            return Err(format!("SIMD value {:?} is not a scalar", self));
        }

        Ok(sj::Complex::new(a[0], 0.))
    }

    fn convert_external_functions(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
    ) -> Result<sj::Defuns, String> {
        let mut defuns = Defuns::new();
        for f in external_functions {
            if f.constant_index.is_some()
                || f.body.is_none()
                    && f.symbol.is_builtin()
                    && f.symbol.get_evaluation_info().is_none()
            {
                continue;
            }

            if register_function_body(&mut defuns, f, external_functions, settings, false, true)? {
                continue;
            }

            let Some(imp) = f.callable() else {
                return Err(format!(
                    "External function '{}' does not have an implementation",
                    f
                ));
            };

            let r: Box<Box<dyn Fn(&[Self]) -> Self + Send + Sync>> = Box::new(imp);

            defuns
                .add_sliced_func(f.export_name(), r)
                .map_err(|e| e.to_string())?;
        }
        Ok(defuns)
    }

    fn jit_compile(
        instructions: Vec<Instruction>,
        constants: Vec<sj::Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Self>, String> {
        let external_functions = external_functions.to_vec();

        let mut config = Config::builtin();
        config.set_complex(false);
        config.set_simd(true);
        apply_settings(&settings, &mut config)?;
        config.set_defuns(Self::convert_external_functions(
            &external_functions,
            &settings,
        )?);

        let mut translator = translate_to_symjit(
            &instructions,
            constants,
            param_count,
            config,
            ascii_export_name,
        )?;

        let app = translator.compile().map_err(|e| e.to_string())?;
        let mut compressed_ir = Vec::new();
        app.save(&mut compressed_ir).map_err(|e| e.to_string())?;

        Ok(JITCompiledEvaluator {
            code: app.seal().map_err(|e| e.to_string())?,
            external_functions,
            compressed_ir,
            settings,
            batch_input_buffer: Vec::new(),
            batch_output_buffer: Vec::new(),
        })
    }

    #[inline(always)]
    fn evaluate(
        eval: &JITCompiledEvaluator<wide::f64x4>,
        args: &[wide::f64x4],
        out: &mut [wide::f64x4],
    ) {
        eval.code.evaluate(args, out);
    }

    fn into_external_function(eval: JITCompiledEvaluator<Self>) -> Box<dyn ExternalFunction<Self>> {
        Box::new(move |args: &[Self]| eval.code.evaluate_single(args))
    }

    #[inline(always)]
    fn batch_evaluate(
        eval: &JITCompiledEvaluator<Self>,
        args: &[Self],
        out: &mut [Self],
        rows: usize,
    ) {
        eval.code.evaluate_matrix(args, out, rows);
    }
}

impl BatchEvaluator<f64> for JITCompiledEvaluator<wide::f64x4> {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[f64],
        out: &mut [f64],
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

        let n_params = params.len() / batch_size;
        let n_out = out.len() / batch_size;

        self.batch_input_buffer
            .resize(batch_size.div_ceil(4) * n_params, wide::f64x4::ZERO);

        for (dest, i) in self
            .batch_input_buffer
            .chunks_mut(n_params)
            .zip(params.chunks(4 * n_params))
        {
            if i.len() / n_params == 4 {
                for (j, d) in dest.iter_mut().enumerate() {
                    *d = wide::f64x4::from([
                        i[j],
                        i[j + n_params],
                        i[j + 2 * n_params],
                        i[j + 3 * n_params],
                    ]);
                }
            } else {
                for (j, d) in dest.iter_mut().enumerate() {
                    *d = wide::f64x4::from([
                        i[j],
                        if j + n_params < i.len() {
                            i[j + n_params]
                        } else {
                            0.0
                        },
                        if j + 2 * n_params < i.len() {
                            i[j + 2 * n_params]
                        } else {
                            0.0
                        },
                        if j + 3 * n_params < i.len() {
                            i[j + 3 * n_params]
                        } else {
                            0.0
                        },
                    ]);
                }
            }
        }

        self.batch_output_buffer
            .resize(batch_size.div_ceil(4) * n_out, wide::f64x4::ZERO);

        let param_buffer = std::mem::take(&mut self.batch_input_buffer);
        let mut output_buffer = std::mem::take(&mut self.batch_output_buffer);

        for (o, i) in output_buffer
            .chunks_mut(n_out)
            .zip(param_buffer.chunks(n_params))
        {
            self.evaluate(i, o);
        }

        for (o, i) in out.chunks_mut(4 * n_out).zip(&output_buffer) {
            o.copy_from_slice(&i.as_array()[..o.len()]);
        }

        self.batch_input_buffer = param_buffer;
        self.batch_output_buffer = output_buffer;

        Ok(())
    }
}

// SymJIT re-exports num_complex::Complex. Both complex types are repr(C)
// structs with fields re: T and im: T, in that order.
#[inline]
fn as_symjit_complex<T>(values: &[Complex<T>]) -> &[sj::Complex<T>] {
    // SAFETY: identical element layout and validity, with the original length and borrow.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
}

#[inline]
fn as_symjit_complex_mut<T>(values: &mut [Complex<T>]) -> &mut [sj::Complex<T>] {
    // SAFETY: the same layout holds in both directions and the borrow stays exclusive.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), values.len()) }
}

#[inline]
fn as_numerica_complex<T>(values: &[sj::Complex<T>]) -> &[Complex<T>] {
    // SAFETY: identical element layout and validity, with the original length and borrow.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
}

impl JITCompiledNumber for Complex<f64> {
    fn to_complex_f64(&self) -> Result<sj::Complex<f64>, String> {
        Ok(sj::Complex::new(self.re, self.im))
    }

    fn convert_external_functions(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
    ) -> Result<sj::Defuns, String> {
        let mut defuns = Defuns::new();

        for f in external_functions {
            if f.constant_index.is_some()
                || f.body.is_none()
                    && f.symbol.is_builtin()
                    && f.symbol.get_evaluation_info().is_none()
            {
                continue;
            }

            if register_function_body(&mut defuns, f, external_functions, settings, true, false)? {
                continue;
            }

            let Some(imp) = f.callable() else {
                return Err(format!(
                    "External function '{}' does not have an implementation",
                    f
                ));
            };

            let k = Box::new(move |x: &[sj::Complex<f64>]| {
                let res = imp(as_numerica_complex(x));
                sj::Complex::new(res.re, res.im)
            });

            defuns
                .add_sliced_func(f.export_name(), k)
                .map_err(|e| e.to_string())?;
        }

        Ok(defuns)
    }

    fn jit_compile(
        instructions: Vec<Instruction>,
        constants: Vec<sj::Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Complex<f64>>, String> {
        let external_functions = external_functions.to_vec();

        let mut config = Config::builtin();
        config.set_complex(true);
        apply_settings(&settings, &mut config)?;
        config.set_defuns(Self::convert_external_functions(
            &external_functions,
            &settings,
        )?);

        let mut translator = translate_to_symjit(
            &instructions,
            constants,
            param_count,
            config,
            ascii_export_name,
        )?;

        let app = translator.compile().map_err(|e| e.to_string())?;
        let mut compressed_ir = Vec::new();
        app.save(&mut compressed_ir).map_err(|e| e.to_string())?;

        Ok(JITCompiledEvaluator {
            code: app.seal().map_err(|e| e.to_string())?,
            external_functions,
            compressed_ir,
            settings,
            batch_input_buffer: Vec::new(),
            batch_output_buffer: Vec::new(),
        })
    }

    /// Evaluate the compiled code with double-precision floating point numbers.
    #[inline(always)]
    fn evaluate(
        eval: &JITCompiledEvaluator<Complex<f64>>,
        args: &[Complex<f64>],
        out: &mut [Complex<f64>],
    ) {
        let args = as_symjit_complex(args);
        let out = as_symjit_complex_mut(out);
        eval.code.evaluate(args, out);
    }

    fn into_external_function(eval: JITCompiledEvaluator<Self>) -> Box<dyn ExternalFunction<Self>> {
        Box::new(move |args: &[Self]| {
            let args = as_symjit_complex(args);
            let result = eval.code.evaluate_single(args);
            Complex::new(result.re, result.im)
        })
    }

    #[inline(always)]
    fn batch_evaluate(
        eval: &JITCompiledEvaluator<Self>,
        args: &[Self],
        out: &mut [Self],
        rows: usize,
    ) {
        let args = as_symjit_complex(args);
        let out = as_symjit_complex_mut(out);
        eval.code.evaluate_matrix(args, out, rows);
    }
}

impl BatchEvaluator<Complex<f64>> for JITCompiledEvaluator<Complex<f64>> {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[Complex<f64>],
        out: &mut [Complex<f64>],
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

        self.batch_evaluate(params, out, batch_size);
        Ok(())
    }
}

impl JITCompiledNumber for Complex<wide::f64x4> {
    fn to_complex_f64(&self) -> Result<sj::Complex<f64>, String> {
        let re = self.re.as_array();
        if !re.iter().all(|x| *x == re[0]) {
            return Err(format!("SIMD value {:?} is not a scalar", self));
        }

        let im = self.im.as_array();
        if !im.iter().all(|x| *x == im[0]) {
            return Err(format!("SIMD value {:?} is not a scalar", self));
        }

        Ok(sj::Complex::new(re[0], im[0]))
    }

    fn convert_external_functions(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
    ) -> Result<sj::Defuns, String> {
        let mut defuns = Defuns::new();

        for f in external_functions {
            if f.constant_index.is_some()
                || f.body.is_none()
                    && f.symbol.is_builtin()
                    && f.symbol.get_evaluation_info().is_none()
            {
                continue;
            }

            if register_function_body(&mut defuns, f, external_functions, settings, true, true)? {
                continue;
            }

            let Some(imp) = f.callable() else {
                return Err(format!(
                    "External function '{}' does not have an implementation",
                    f
                ));
            };

            let k = Box::new(move |x: &[sj::Complex<wide::f64x4>]| {
                let res = imp(as_numerica_complex(x));
                sj::Complex::new(res.re, res.im)
            });

            defuns
                .add_sliced_func(f.export_name(), k)
                .map_err(|e| e.to_string())?;
        }

        Ok(defuns)
    }

    /// JIT-compiles the evaluator using SymJIT.
    fn jit_compile(
        instructions: Vec<Instruction>,
        constants: Vec<sj::Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Self>, String> {
        let external_functions = external_functions.to_vec();

        let mut config = Config::builtin();
        config.set_complex(true);
        config.set_simd(true);
        apply_settings(&settings, &mut config)?;
        config.set_defuns(Self::convert_external_functions(
            &external_functions,
            &settings,
        )?);

        let mut translator = translate_to_symjit(
            &instructions,
            constants,
            param_count,
            config,
            ascii_export_name,
        )?;

        let app = translator.compile().map_err(|e| e.to_string())?;
        let mut compressed_ir = Vec::new();
        app.save(&mut compressed_ir).map_err(|e| e.to_string())?;

        Ok(JITCompiledEvaluator {
            code: app.seal().map_err(|e| e.to_string())?,
            external_functions,
            compressed_ir,
            settings,
            batch_input_buffer: Vec::new(),
            batch_output_buffer: Vec::new(),
        })
    }

    #[inline(always)]
    fn evaluate(
        eval: &JITCompiledEvaluator<Self>,
        args: &[Complex<wide::f64x4>],
        out: &mut [Complex<wide::f64x4>],
    ) {
        let args = as_symjit_complex(args);
        let out = as_symjit_complex_mut(out);
        eval.code.evaluate(args, out);
    }

    fn into_external_function(eval: JITCompiledEvaluator<Self>) -> Box<dyn ExternalFunction<Self>> {
        Box::new(move |args: &[Self]| {
            let args = as_symjit_complex(args);
            let result = eval.code.evaluate_single(args);
            Complex::new(result.re, result.im)
        })
    }

    #[inline(always)]
    fn batch_evaluate(
        eval: &JITCompiledEvaluator<Self>,
        args: &[Self],
        out: &mut [Self],
        rows: usize,
    ) {
        let args = as_symjit_complex(args);
        let out = as_symjit_complex_mut(out);
        eval.code.evaluate_matrix(args, out, rows);
    }
}

impl BatchEvaluator<Complex<f64>> for JITCompiledEvaluator<Complex<wide::f64x4>> {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[Complex<f64>],
        out: &mut [Complex<f64>],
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

        let n_params = params.len() / batch_size;
        let n_out = out.len() / batch_size;

        self.batch_input_buffer.resize(
            batch_size.div_ceil(4) * n_params,
            Complex::new(wide::f64x4::ZERO, wide::f64x4::ZERO),
        );

        for (dest, i) in self
            .batch_input_buffer
            .chunks_mut(n_params)
            .zip(params.chunks(4 * n_params))
        {
            if i.len() / n_params == 4 {
                for (j, d) in dest.iter_mut().enumerate() {
                    d.re = wide::f64x4::from([
                        i[j].re,
                        i[j + n_params].re,
                        i[j + 2 * n_params].re,
                        i[j + 3 * n_params].re,
                    ]);
                    d.im = wide::f64x4::from([
                        i[j].im,
                        i[j + n_params].im,
                        i[j + 2 * n_params].im,
                        i[j + 3 * n_params].im,
                    ]);
                }
            } else {
                for (j, d) in dest.iter_mut().enumerate() {
                    d.re = wide::f64x4::from([
                        i[j].re,
                        if j + n_params < i.len() {
                            i[j + n_params].re
                        } else {
                            0.0
                        },
                        if j + 2 * n_params < i.len() {
                            i[j + 2 * n_params].re
                        } else {
                            0.0
                        },
                        if j + 3 * n_params < i.len() {
                            i[j + 3 * n_params].re
                        } else {
                            0.0
                        },
                    ]);
                    d.im = wide::f64x4::from([
                        i[j].im,
                        if j + n_params < i.len() {
                            i[j + n_params].im
                        } else {
                            0.0
                        },
                        if j + 2 * n_params < i.len() {
                            i[j + 2 * n_params].im
                        } else {
                            0.0
                        },
                        if j + 3 * n_params < i.len() {
                            i[j + 3 * n_params].im
                        } else {
                            0.0
                        },
                    ]);
                }
            }
        }

        self.batch_output_buffer.resize(
            batch_size.div_ceil(4) * n_out,
            Complex::new(wide::f64x4::ZERO, wide::f64x4::ZERO),
        );

        let param_buffer = std::mem::take(&mut self.batch_input_buffer);
        let mut output_buffer = std::mem::take(&mut self.batch_output_buffer);

        for (o, i) in output_buffer
            .chunks_mut(n_out)
            .zip(param_buffer.chunks(n_params))
        {
            self.evaluate(i, o);
        }

        for (o, i) in out.chunks_mut(4 * n_out).zip(&output_buffer) {
            for (j, d) in o.iter_mut().enumerate() {
                d.re = i.re.as_array()[j];
                d.im = i.im.as_array()[j];
            }
        }

        self.batch_input_buffer = param_buffer;
        self.batch_output_buffer = output_buffer;

        Ok(())
    }
}

#[cfg(test)]
mod tests;
