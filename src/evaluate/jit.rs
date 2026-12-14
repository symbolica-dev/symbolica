//! JIT compilation of evaluators with SymJIT.
//!
//! Two flavors of SymJIT share the translation of Symbolica instructions in `jit/translate.rs`:
//! - `symjit` emits machine code (`native.rs`, `cfg(symbolica_jit_native)`);
//! - `symjit-wasm` emits WebAssembly modules (`wasm.rs`, `feature = "wasm_jit"`), which a
//!   JavaScript host instantiates (`wasm/runtime.rs` and `wasm/host.rs`,
//!   `cfg(symbolica_jit_wasm)`).
use super::*;

#[cfg(symbolica_jit_native)]
mod native;
#[cfg(feature = "wasm_jit")]
mod wasm;

#[cfg(symbolica_jit_native)]
pub use native::*;
#[cfg(feature = "wasm_jit")]
pub use wasm::*;

/// The SymJIT flavor that backs [JITCompiledEvaluator].
#[cfg(symbolica_jit_native)]
use ::symjit as sj;

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "bincode", derive(bincode::Encode, bincode::Decode))]
#[derive(Debug, Clone)]
/// The settings for JIT compilation.
pub struct JITCompilationSettings {
    /// Directly translate the Symbolica instructions to SymJIT IR, without performing any tree-based analysis.
    direct_translation: bool,
    /// The optimization level to use for JIT compilation.
    optimization_level: u8,
    /// Additional options to pass to the SymJIT compiler.
    options: HashMap<String, String>,
}

impl Default for JITCompilationSettings {
    fn default() -> Self {
        Self {
            direct_translation: false,
            optimization_level: 3,
            options: HashMap::default(),
        }
    }
}

impl JITCompilationSettings {
    /// Create JIT compilation settings with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Directly translate the Symbolica instructions to SymJIT IR, without performing any tree-based analysis.
    pub fn direct_translation(mut self, direct_translation: bool) -> Self {
        self.direct_translation = direct_translation;
        self
    }

    /// The optimization level to use for JIT compilation.
    pub fn optimization_level(mut self, optimization_level: u8) -> Self {
        self.optimization_level = optimization_level;
        self
    }

    /// Add an additional option to pass to the SymJIT compiler.
    pub fn with_option(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.options.insert(key.into(), value.into());
        self
    }
}

/// The name of a function call in SymJIT code: the ASCII name of the symbol, followed by the
/// canonical form of each tag.
fn function_export_name(symbol: crate::atom::Symbol, tags: &[Atom]) -> Option<String> {
    let mut name = symbol.get_ascii_name()?;
    for tag in tags {
        name.push('_');
        name.push_str(&tag.to_canonical_string());
    }
    Some(name)
}

/// [function_export_name], or an error if the symbol has no ASCII name.
fn ascii_export_name(symbol: crate::atom::Symbol, tags: &[Atom]) -> Result<String, String> {
    function_export_name(symbol, tags).ok_or_else(|| {
        format!("No ASCII name for symbol {symbol} available, which is needed for exporting")
    })
}

/// The instructions, constants and external functions of an evaluator, ready for translation.
struct JITInput<T> {
    instructions: Vec<Instruction>,
    /// The constants as (real, imaginary) parts.
    constants: Vec<(f64, f64)>,
    param_count: usize,
    /// The external functions, with the same indices as in the evaluator.
    external_functions: Vec<ExternalFunctionContainer<T>>,
}

/// Return an error if an external function can be neither resolved to a constant nor
/// evaluated through a body or a registered implementation.
fn check_implementation<T>(f: &ExternalFunctionContainer<T>) -> Result<(), String> {
    if f.constant_index.is_none() && f.imp.is_none() && f.body.is_none() {
        Err(format!(
            "External function '{}' does not have an implementation",
            f
        ))
    } else {
        Ok(())
    }
}

impl ExpressionEvaluator<Complex<Rational>> {
    /// Collect the input for a JIT compiler for the number type `T`, whose values `parts`
    /// converts to (real, imaginary) parts. Registered constants are evaluated at the
    /// precision of `T`.
    fn jit_input<T: EvaluationDomain>(
        &self,
        parts: impl Fn(&T) -> Result<(f64, f64), String>,
    ) -> Result<JITInput<T>, String> {
        let exported = self.export_instructions_impl(&self.external_fns, &[]);
        let mut constants = exported
            .constants
            .into_iter()
            .map(|c| (c.re.to_f64(), c.im.to_f64()))
            .collect::<Vec<_>>();

        // Exact evaluators contain placeholders for registered constants and constant function
        // calls. Resolve them just as coefficient mapping does before exporting numeric code.
        let binary_prec = T::FIXED_PRECISION.unwrap_or(53);
        for external in &self.external_fns {
            let Some(index) = external.constant_index else {
                continue;
            };
            let value = external.evaluate_constant::<T>(binary_prec)?;
            constants[index] = parts(&value)?;
        }

        let external_functions = self
            .external_fns
            .iter()
            .map(|f| {
                let mapped = f.map::<T>();
                check_implementation(&mapped)?;
                Ok(mapped)
            })
            .collect::<Result<Vec<_>, String>>()?;

        Ok(JITInput {
            instructions: exported.instructions,
            constants,
            param_count: self.param_count,
            external_functions,
        })
    }
}

impl<T: Clone> ExpressionEvaluator<T> {
    /// Collect the input for a JIT compiler from a numerical evaluator, whose values `parts`
    /// converts to (real, imaginary) parts.
    fn jit_input_numeric(
        &self,
        parts: impl Fn(&T) -> Result<(f64, f64), String>,
    ) -> Result<JITInput<T>, String> {
        let exported = self.export_instructions_impl(&self.external_fns, &[]);
        let constants = exported
            .constants
            .iter()
            .map(parts)
            .collect::<Result<Vec<_>, _>>()?;

        let external_functions = self
            .external_fns
            .iter()
            .map(|f| {
                check_implementation(f)?;
                Ok(f.clone())
            })
            .collect::<Result<Vec<_>, String>>()?;

        Ok(JITInput {
            instructions: exported.instructions,
            constants,
            param_count: self.param_count,
            external_functions,
        })
    }
}

#[cfg(symbolica_jit)]
impl ExpressionEvaluator<Complex<Rational>> {
    /// JIT-compiles the evaluator using SymJIT.
    ///
    /// You can supply the types [f64], [wide::f64x4] for SIMD, [Complex] over [f64] and [wide::f64x4] for Complex SIMD.
    ///
    /// In WebAssembly builds (feature `wasm_jit`), the evaluator is compiled to WebAssembly
    /// modules for [f64] and [Complex] over [f64] only. This returns an error if the build has no
    /// JavaScript host or if the evaluator cannot be compiled to WebAssembly; see
    /// [JITCompiledEvaluator] for the limits.
    ///
    /// # Examples
    ///
    /// Compile and evaluate the function `x + y` for `f64` inputs:
    /// ```rust
    /// # use symbolica::prelude::*;
    /// let params = vec![parse!("x"), parse!("y")];
    /// let mut evaluator = parse!("x + y")
    ///     .evaluator(&params)
    ///     .build()
    ///     .unwrap()
    ///     .jit_compile::<f64>(JITCompilationSettings::default())
    ///     .unwrap();
    ///
    /// let mut res = [0.];
    /// evaluator.evaluate(&[1., 2.], &mut res);
    /// assert_eq!(res, [3.]);
    pub fn jit_compile<T: JITCompiledNumber + EvaluationDomain>(
        &self,
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<T>, String> {
        let input = self.jit_input::<T>(|value| {
            let c = value.to_complex_f64()?;
            Ok((c.re, c.im))
        })?;
        T::jit_compile(
            input.instructions,
            complex_constants(input.constants),
            input.param_count,
            &input.external_functions,
            settings,
        )
    }
}

#[cfg(symbolica_jit)]
impl<T: JITCompiledNumber + Clone> ExpressionEvaluator<T> {
    /// JIT-compiles the evaluator using SymJIT.
    ///
    /// In WebAssembly builds (feature `wasm_jit`), the evaluator is compiled to WebAssembly
    /// modules. This returns an error if the build has no JavaScript host or if the evaluator
    /// cannot be compiled to WebAssembly; see [JITCompiledEvaluator] for the limits.
    ///
    /// # Examples
    ///
    /// Compile and evaluate the function `x + y` for `f64` inputs:
    /// ```rust
    /// # use symbolica::prelude::*;
    /// let params = vec![parse!("x"), parse!("y")];
    /// let mut evaluator = parse!("x + y")
    ///     .evaluator(&params)
    ///     .build()
    ///     .unwrap()
    ///     .map_coeff(&|x| x.re.to_f64())
    ///     .jit_compile(JITCompilationSettings::default())
    ///     .unwrap();
    ///
    /// let mut res = [0.];
    /// evaluator.evaluate(&[1., 2.], &mut res);
    /// assert_eq!(res, [3.]);
    pub fn jit_compile(
        &self,
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<T>, String> {
        let input = self.jit_input_numeric(|value| {
            let c = value.to_complex_f64()?;
            Ok((c.re, c.im))
        })?;
        T::jit_compile(
            input.instructions,
            complex_constants(input.constants),
            input.param_count,
            &input.external_functions,
            settings,
        )
    }
}

/// Convert (real, imaginary) parts to SymJIT constants.
#[cfg(symbolica_jit_native)]
fn complex_constants(constants: Vec<(f64, f64)>) -> Vec<sj::Complex<f64>> {
    constants
        .into_iter()
        .map(|(re, im)| sj::Complex::new(re, im))
        .collect()
}

/// Convert (real, imaginary) parts to complex constants.
#[cfg(symbolica_jit_wasm)]
fn complex_constants(constants: Vec<(f64, f64)>) -> Vec<Complex<f64>> {
    constants
        .into_iter()
        .map(|(re, im)| Complex::new(re, im))
        .collect()
}

/// Numerical types supported by the JIT evaluator in WebAssembly builds: [f64] and
/// [`Complex<f64>`]. The evaluator runs as WebAssembly modules in a JavaScript host.
#[cfg(symbolica_jit_wasm)]
pub trait JITCompiledNumber: WasmJITNumber {
    /// Convert a constant to a double-precision complex number, returning an error if the
    /// conversion is unsupported.
    fn to_complex_f64(&self) -> Result<Complex<f64>, String>;

    /// Create a JIT-compiled evaluator for this number type.
    fn jit_compile(
        instructions: Vec<Instruction>,
        constants: Vec<Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Self>, String>;

    /// Evaluate one set of input values. The input and output slices must match the
    /// evaluator's dimensions; see [`JITCompiledEvaluator::evaluate`].
    fn evaluate(eval: &JITCompiledEvaluator<Self>, args: &[Self], out: &mut [Self]);

    /// Evaluate `rows` evaluations in a batch, with row-major input and output matrices;
    /// see [`JITCompiledEvaluator::batch_evaluate`].
    fn batch_evaluate(
        eval: &JITCompiledEvaluator<Self>,
        args: &[Self],
        out: &mut [Self],
        rows: usize,
    );
}

/// Numerical types supported by the JIT evaluator, including conversion of
/// constants, registration of external functions, and evaluation dispatch.
#[cfg(symbolica_jit_native)]
pub trait JITCompiledNumber: Sized {
    /// Convert a constant to the JIT compiler's double-precision complex type,
    /// returning an error if the conversion is unsupported.
    fn to_complex_f64(&self) -> Result<sj::Complex<f64>, String>;

    /// Register external numerical functions with the JIT compiler according
    /// to `settings`, returning an error for an unsupported implementation.
    fn convert_external_functions(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
    ) -> Result<sj::Defuns, String>;

    /// Create a JIT-compiled evaluator for this number type.
    fn jit_compile(
        instructions: Vec<Instruction>,
        constants: Vec<sj::Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Self>, String>;

    /// Evaluate one set of input values. The input and output slices must
    /// match the evaluator's dimensions and numerical representation.
    fn evaluate(eval: &JITCompiledEvaluator<Self>, args: &[Self], out: &mut [Self]);

    #[doc(hidden)]
    fn into_external_function(eval: JITCompiledEvaluator<Self>) -> Box<dyn ExternalFunction<Self>>;

    /// Evaluate `rows` scalar evaluations in a batch. Scalar values use row-major
    /// input and output matrices; SIMD values must already use the backend's
    /// packed layout. The buffers must match the evaluator's dimensions.
    fn batch_evaluate(
        eval: &JITCompiledEvaluator<Self>,
        args: &[Self],
        out: &mut [Self],
        rows: usize,
    );
}
