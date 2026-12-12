use super::*;

#[path = "jit_callback.rs"]
mod jit_callback;

#[doc(hidden)]
pub use jit_callback::JITCallbackContext;

/// Represents the exported code for a compiled function.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "bincode", derive(bincode::Encode, bincode::Decode))]
#[derive(Debug, Clone)]
pub struct ExportedCode<T: CompiledNumber> {
    pub(super) path: PathBuf,
    pub(super) function_name: String,
    pub(super) _phantom: std::marker::PhantomData<T>,
}

/// Represents a library that can be loaded with [Self::load].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "bincode", derive(bincode::Encode, bincode::Decode))]
#[derive(Debug, Clone)]
pub struct CompiledCode<T: CompiledNumber> {
    path: PathBuf,
    function_name: String,
    _phantom: std::marker::PhantomData<T>,
}

/// Maximum length stored in the error message buffer
pub(crate) const CUDA_ERRMSG_LEN: usize = 256;
/// Struct representing the data created for the CUDA evaluation.
#[repr(C)]
pub struct CudaEvaluationData {
    /// Device-side input buffer allocated by the generated CUDA entry point.
    pub params: *mut c_void,
    /// Device-side output buffer allocated by the generated CUDA entry point.
    pub out: *mut c_void,
    /// The number of independent evaluations in the batch.
    pub n: usize, // Number of evaluations
    /// The number of CUDA threads per block.
    pub block_size: usize, // Number of threads per block
    /// The number of scalar input parameters per evaluation.
    pub in_dimension: usize, // Number of input parameters
    /// The number of scalar outputs per evaluation.
    pub out_dimension: usize, // Number of output parameters
    /// The last CUDA error code; zero indicates success.
    pub last_error: i32,
    /// A null-terminated error message supplied by the generated CUDA code.
    pub errmsg: [std::os::raw::c_char; CUDA_ERRMSG_LEN],
}

impl CudaEvaluationData {
    /// Return the stored CUDA error message when `last_error` is nonzero.
    /// The error buffer must contain a null terminator when an error is set.
    pub fn check_for_error(&self) -> Result<(), String> {
        unsafe {
            if self.last_error != 0 {
                let err_msg = std::ffi::CStr::from_ptr(self.errmsg.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                return Err(format!("CUDA error: {}", err_msg));
            }
        }
        Ok(())
    }
}

/// Settings for CUDA.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "bincode", derive(bincode::Encode, bincode::Decode))]
#[derive(Debug, Clone)]
pub struct CudaLoadSettings {
    pub(crate) number_of_evaluations: usize,
    /// The number of threads per block for CUDA evaluation.
    pub(crate) block_size: usize,
}

impl Default for CudaLoadSettings {
    fn default() -> Self {
        CudaLoadSettings {
            number_of_evaluations: 1,
            block_size: 256, // default CUDA block size
        }
    }
}

impl CudaLoadSettings {
    /// Create CUDA load settings with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of evaluations.
    pub fn number_of_evaluations(mut self, number_of_evaluations: usize) -> Self {
        self.number_of_evaluations = number_of_evaluations;
        self
    }

    /// Set the number of threads per CUDA block.
    pub fn block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self
    }
}

impl<T: CompiledNumber> CompiledCode<T> {
    /// Load the evaluator from the compiled shared library.
    pub fn load(&self) -> Result<T::Evaluator, String> {
        T::Evaluator::load(&self.path, &self.function_name)
    }

    /// Load the evaluator from the compiled shared library.
    pub fn load_with_settings(&self, settings: T::Settings) -> Result<T::Evaluator, String> {
        T::Evaluator::load_with_settings(&self.path, &self.function_name, settings)
    }
}

type EvalTypeWithBuffer<'a, T> =
    libloading::Symbol<'a, unsafe extern "C" fn(params: *const T, buffer: *mut T, out: *mut T)>;
type CudaEvalType<'a, T> = libloading::Symbol<
    'a,
    unsafe extern "C" fn(params: *const T, out: *mut T, data: *const CudaEvaluationData),
>;
type CudaInitDataType<'a> = libloading::Symbol<
    'a,
    unsafe extern "C" fn(n: usize, block_size: usize) -> *const CudaEvaluationData,
>;
type CudaDestroyDataType<'a> =
    libloading::Symbol<'a, unsafe extern "C" fn(data: *const CudaEvaluationData) -> i32>;
type GetBufferLenType<'a> = libloading::Symbol<'a, unsafe extern "C" fn() -> c_ulong>;

/// Dimensions of one evaluation, read once from the compiled entry point.
struct CompiledDimensions {
    input_len: usize,
    output_len: usize,
}

impl CompiledDimensions {
    fn load(lib: &libloading::Library, function_name: &str) -> Result<Self, String> {
        let get_len = |suffix: &str| -> Result<usize, String> {
            let name = format!("{function_name}_get_{suffix}_len");
            unsafe {
                let get: libloading::Symbol<'_, unsafe extern "C" fn() -> usize> =
                    lib.get(name.as_bytes()).map_err(|e| {
                        format!("Cannot load evaluator dimensions ({name}): {e}. Re-export and recompile the evaluator with this version of Symbolica.")
                    })?;
                Ok(get())
            }
        };
        Ok(Self {
            input_len: get_len("input")?,
            output_len: get_len("output")?,
        })
    }

    #[inline]
    fn check_batch(
        &self,
        batch_size: usize,
        input_len: usize,
        output_len: usize,
    ) -> Result<(), String> {
        if self.input_len.checked_mul(batch_size) != Some(input_len) {
            return Err(format!(
                "Expected {} inputs per evaluation for {batch_size} evaluations, got {input_len} inputs",
                self.input_len
            ));
        }
        if self.output_len.checked_mul(batch_size) != Some(output_len) {
            return Err(format!(
                "Expected {} outputs per evaluation for {batch_size} evaluations, got {output_len} outputs",
                self.output_len
            ));
        }
        Ok(())
    }
}

struct EvaluatorFunctionsRealf64<'lib> {
    dimensions: CompiledDimensions,
    eval: EvalTypeWithBuffer<'lib, f64>,
    get_buffer_len: GetBufferLenType<'lib>,
}

impl<'lib> EvaluatorFunctionsRealf64<'lib> {
    fn new(lib: &'lib libloading::Library, function_name: &str) -> Result<Self, String> {
        let function_name = f64::construct_function_name(function_name);
        unsafe {
            let eval: EvalTypeWithBuffer<'lib, f64> = lib
                .get(function_name.to_string().as_bytes())
                .map_err(|e| e.to_string())?;
            let get_buffer_len: GetBufferLenType<'lib> = lib
                .get(format!("{}_get_buffer_len", function_name).as_bytes())
                .map_err(|e| e.to_string())?;
            Ok(EvaluatorFunctionsRealf64 {
                dimensions: CompiledDimensions::load(lib, &function_name)?,
                eval,
                get_buffer_len,
            })
        }
    }
}

type L = std::sync::Arc<libloading::Library>;

/// Dynamic loaders may reuse an old handle even after the file has changed.
fn warn_if_library_changed(path: &Path) {
    use std::sync::{LazyLock, Mutex};
    use std::time::SystemTime;

    static LOADED: LazyLock<Mutex<std::collections::HashMap<PathBuf, (SystemTime, u64)>>> =
        LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

    let Ok(path) = std::fs::canonicalize(path) else {
        return;
    };
    let Ok(metadata) = std::fs::metadata(&path) else {
        return;
    };
    let Ok(modified) = metadata.modified() else {
        return;
    };
    let fingerprint = (modified, metadata.len());
    let previous = LOADED.lock().unwrap().insert(path.clone(), fingerprint);
    if previous.is_some_and(|previous| previous != fingerprint) {
        crate::warn!(
            "Library '{}' was previously loaded and may have changed. Reloading may reuse the old code; use a different library filename or restart the process.",
            path.display()
        );
    }
}

self_cell!(
    struct LibraryRealf64 {
        owner: L,

        #[covariant]
        dependent: EvaluatorFunctionsRealf64,
    }
);

struct EvaluatorFunctionsSimdRealf64<'lib> {
    dimensions: CompiledDimensions,
    eval: EvalTypeWithBuffer<'lib, wide::f64x4>,
    get_buffer_len: GetBufferLenType<'lib>,
}

impl<'lib> EvaluatorFunctionsSimdRealf64<'lib> {
    fn new(lib: &'lib libloading::Library, function_name: &str) -> Result<Self, String> {
        let function_name = wide::f64x4::construct_function_name(function_name);
        unsafe {
            let eval: EvalTypeWithBuffer<'lib, wide::f64x4> = lib
                .get(function_name.to_string().as_bytes())
                .map_err(|e| e.to_string())?;
            let get_buffer_len: GetBufferLenType<'lib> = lib
                .get(format!("{}_get_buffer_len", function_name).as_bytes())
                .map_err(|e| e.to_string())?;
            Ok(EvaluatorFunctionsSimdRealf64 {
                dimensions: CompiledDimensions::load(lib, &function_name)?,
                eval,
                get_buffer_len,
            })
        }
    }
}

self_cell!(
    struct LibrarySimdComplexf64 {
        owner: L,

        #[covariant]
        dependent: EvaluatorFunctionsSimdComplexf64,
    }
);

struct EvaluatorFunctionsSimdComplexf64<'lib> {
    dimensions: CompiledDimensions,
    eval: EvalTypeWithBuffer<'lib, Complex<wide::f64x4>>,
    get_buffer_len: GetBufferLenType<'lib>,
}

impl<'lib> EvaluatorFunctionsSimdComplexf64<'lib> {
    fn new(lib: &'lib libloading::Library, function_name: &str) -> Result<Self, String> {
        let function_name = Complex::<wide::f64x4>::construct_function_name(function_name);
        unsafe {
            let eval: EvalTypeWithBuffer<'lib, Complex<wide::f64x4>> = lib
                .get(function_name.to_string().as_bytes())
                .map_err(|e| e.to_string())?;
            let get_buffer_len: GetBufferLenType<'lib> = lib
                .get(format!("{}_get_buffer_len", function_name).as_bytes())
                .map_err(|e| e.to_string())?;
            Ok(EvaluatorFunctionsSimdComplexf64 {
                dimensions: CompiledDimensions::load(lib, &function_name)?,
                eval,
                get_buffer_len,
            })
        }
    }
}

self_cell!(
    struct LibrarySimdRealf64 {
        owner: L,

        #[covariant]
        dependent: EvaluatorFunctionsSimdRealf64,
    }
);

struct EvaluatorFunctionsComplexf64<'lib> {
    dimensions: CompiledDimensions,
    eval: EvalTypeWithBuffer<'lib, Complex<f64>>,
    get_buffer_len: GetBufferLenType<'lib>,
}

impl<'lib> EvaluatorFunctionsComplexf64<'lib> {
    fn new(lib: &'lib libloading::Library, function_name: &str) -> Result<Self, String> {
        let function_name = Complex::<f64>::construct_function_name(function_name);
        unsafe {
            let eval: EvalTypeWithBuffer<'lib, Complex<f64>> = lib
                .get(function_name.to_string().as_bytes())
                .map_err(|e| e.to_string())?;
            let get_buffer_len: GetBufferLenType<'lib> = lib
                .get(format!("{}_get_buffer_len", function_name).as_bytes())
                .map_err(|e| e.to_string())?;
            Ok(EvaluatorFunctionsComplexf64 {
                dimensions: CompiledDimensions::load(lib, &function_name)?,
                eval,
                get_buffer_len,
            })
        }
    }
}

self_cell!(
    struct LibraryComplexf64 {
        owner: L,

        #[covariant]
        dependent: EvaluatorFunctionsComplexf64,
    }
);

struct EvaluatorFunctionsCudaRealf64<'lib> {
    dimensions: CompiledDimensions,
    eval: CudaEvalType<'lib, f64>,
    init_data: CudaInitDataType<'lib>,
    destroy_data: CudaDestroyDataType<'lib>,
}

impl<'lib> EvaluatorFunctionsCudaRealf64<'lib> {
    fn new(lib: &'lib libloading::Library, function_name: &str) -> Result<Self, String> {
        let function_name = CudaRealf64::construct_function_name(function_name);
        unsafe {
            let eval: CudaEvalType<'lib, f64> = lib
                .get(format!("{}_vec", function_name).as_bytes())
                .map_err(|e| e.to_string())?;
            let init_data: CudaInitDataType<'lib> = lib
                .get(format!("{}_init_data", function_name).as_bytes())
                .map_err(|e| e.to_string())?;
            let destroy_data: CudaDestroyDataType<'lib> = lib
                .get(format!("{}_destroy_data", function_name).as_bytes())
                .map_err(|e| e.to_string())?;
            Ok(EvaluatorFunctionsCudaRealf64 {
                dimensions: CompiledDimensions::load(lib, &function_name)?,
                eval,
                init_data,
                destroy_data,
            })
        }
    }
}

self_cell!(
    struct LibraryCudaRealf64 {
        owner: L,

        #[covariant]
        dependent: EvaluatorFunctionsCudaRealf64,
    }
);

struct EvaluatorFunctionsCudaComplexf64<'lib> {
    dimensions: CompiledDimensions,
    eval: CudaEvalType<'lib, Complex<f64>>,
    init_data: CudaInitDataType<'lib>,
    destroy_data: CudaDestroyDataType<'lib>,
}

impl<'lib> EvaluatorFunctionsCudaComplexf64<'lib> {
    fn new(lib: &'lib libloading::Library, function_name: &str) -> Result<Self, String> {
        let function_name = CudaComplexf64::construct_function_name(function_name);
        unsafe {
            let eval: CudaEvalType<'lib, Complex<f64>> = lib
                .get(format!("{}_vec", function_name).as_bytes())
                .map_err(|e| e.to_string())?;
            let init_data: CudaInitDataType<'lib> = lib
                .get(format!("{}_init_data", function_name).as_bytes())
                .map_err(|e| e.to_string())?;
            let destroy_data: CudaDestroyDataType<'lib> = lib
                .get(format!("{}_destroy_data", function_name).as_bytes())
                .map_err(|e| e.to_string())?;
            Ok(EvaluatorFunctionsCudaComplexf64 {
                dimensions: CompiledDimensions::load(lib, &function_name)?,
                eval,
                init_data,
                destroy_data,
            })
        }
    }
}

self_cell!(
    struct LibraryCudaComplexf64 {
        owner: L,

        #[covariant]
        dependent: EvaluatorFunctionsCudaComplexf64,
    }
);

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

    fn apply_to_config(&self, config: &mut Config) -> Result<(), String> {
        config.set_dicect(self.direct_translation);
        config.set_opt_level(self.optimization_level);
        for (key, value) in &self.options {
            config.set_option(key, value).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

impl ExpressionEvaluator<Complex<Rational>> {
    /// JIT-compiles the evaluator using SymJIT.
    ///
    /// You can supply the types [f64], [wide::f64x4] for SIMD, [Complex] over [f64] and [wide::f64x4] for Complex SIMD.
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
        let exported = self.export_instructions_impl(&self.external_fns, &[]);
        let mut constants = exported
            .constants
            .into_iter()
            .map(|c| symjit::Complex::new(c.re.to_f64(), c.im.to_f64()))
            .collect::<Vec<_>>();

        // Exact evaluators contain placeholders for registered constants and constant function
        // calls. Resolve them just as coefficient mapping does before exporting numeric code.
        let binary_prec = T::FIXED_PRECISION.unwrap_or(53);
        for external in &self.external_fns {
            let Some(index) = external.constant_index else {
                continue;
            };
            let value = external.evaluate_constant::<T>(binary_prec)?;
            constants[index] = value.to_complex_f64()?;
        }

        let external_fns = self
            .external_fns
            .iter()
            .map(|f| {
                let mapped = f.map::<T>();
                if mapped.constant_index.is_none() && mapped.imp.is_none() && mapped.body.is_none()
                {
                    return Err(format!(
                        "External function '{}' does not have an implementation",
                        f
                    ));
                }

                Ok(mapped)
            })
            .collect::<Result<Vec<_>, _>>()?;
        T::jit_compile(
            exported.instructions,
            constants,
            self.param_count,
            &external_fns,
            settings,
        )
    }
}

impl<T: JITCompiledNumber + Clone> ExpressionEvaluator<T> {
    /// JIT-compiles the evaluator using SymJIT.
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
        let exported = self.export_instructions_impl(&self.external_fns, &[]);
        let constants = exported
            .constants
            .into_iter()
            .map(|c| c.to_complex_f64())
            .collect::<Result<Vec<_>, _>>()?;

        let external_fns = self
            .external_fns
            .iter()
            .map(|f| {
                if f.constant_index.is_none() && f.imp.is_none() && f.body.is_none() {
                    return Err(format!(
                        "External function '{}' does not have an implementation",
                        f
                    ));
                }

                Ok(f.clone())
            })
            .collect::<Result<Vec<_>, _>>()?;
        T::jit_compile(
            exported.instructions,
            constants,
            self.param_count,
            &external_fns,
            settings,
        )
    }
}

fn translate_to_symjit(
    instructions: Vec<Instruction>,
    constants: Vec<symjit::Complex<f64>>,
    param_count: usize,
    mut config: Config,
) -> Result<Translator, String> {
    // Retained bodies are compiled through this same boundary. Reserve the
    // actual call arity of each program, including hoisted constant arguments;
    // the number of inputs of the caller does not determine its call storage.
    let call_arity = instructions
        .iter()
        .filter_map(|instruction| match instruction {
            Instruction::Fun(_, function, _) => Some(function.2.len()),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    if call_arity > config.num_args() as usize {
        config
            .set_option("num_args", &call_arity.to_string())
            .map_err(|error| error.to_string())?;
        // SymJIT clamps reservations to its supported capacity.
        if call_arity > config.num_args() as usize {
            return Err(format!(
                "Evaluator requires {call_arity} call arguments including hoisted constants, \
                 but SymJIT supports only {}",
                config.num_args()
            ));
        }
    }
    let mut translator = Translator::new(config);
    translator.set_num_params(param_count);

    for z in constants {
        translator.append_constant(z).unwrap();
    }

    fn slot(s: Slot) -> symjit::Slot {
        match s {
            Slot::Param(id) => symjit::Slot::Param(id),
            Slot::Out(id) => symjit::Slot::Out(id),
            Slot::Const(id) => symjit::Slot::Const(id),
            Slot::Temp(id) => symjit::Slot::Temp(id),
        }
    }

    fn slot_list(v: &[Slot]) -> Vec<symjit::Slot> {
        v.iter().map(|s| slot(*s)).collect::<Vec<symjit::Slot>>()
    }

    for q in instructions {
        match q {
            Instruction::Add(lhs, args, num_reals) => translator
                .append_add(&slot(lhs), &slot_list(&args), num_reals)
                .unwrap(),
            Instruction::Mul(lhs, args, num_reals) => translator
                .append_mul(&slot(lhs), &slot_list(&args), num_reals)
                .unwrap(),
            Instruction::Pow(lhs, arg, p, is_real) => translator
                .append_pow(&slot(lhs), &slot(arg), p, is_real)
                .unwrap(),
            Instruction::Powf(lhs, arg, p, is_real) => translator
                .append_powf(&slot(lhs), &slot(arg), &slot(p), is_real)
                .unwrap(),
            Instruction::Assign(lhs, rhs) => {
                translator.append_assign(&slot(lhs), &slot(rhs)).unwrap()
            }
            Instruction::Fun(lhs, fun, is_real) => {
                let (name, tags, args) = *fun;

                let name = function_export_name(name, &tags).ok_or_else(|| {
                    format!(
                        "No ASCII name for symbol {name} available, which is needed for exporting"
                    )
                })?;

                translator
                    .append_fun(&slot(lhs), &name, &slot_list(&args), is_real)
                    .map_err(|e| e.to_string())?;
            }
            Instruction::Join(lhs, cond, true_val, false_val) => translator
                .append_join(&slot(lhs), &slot(cond), &slot(true_val), &slot(false_val))
                .unwrap(),
            Instruction::Label(id) => translator.append_label(id).unwrap(),
            Instruction::IfElse(cond, id) => translator.append_if_else(&slot(cond), id).unwrap(),
            Instruction::Goto(id) => translator.append_goto(id).unwrap(),
        }
    }

    Ok(translator)
}

fn function_export_name(symbol: crate::atom::Symbol, tags: &[Atom]) -> Option<String> {
    let mut name = symbol.get_ascii_name()?;
    for tag in tags {
        name.push('_');
        name.push_str(&tag.to_canonical_string());
    }
    Some(name)
}

/// Numerical types supported by the JIT evaluator, including conversion of
/// constants, registration of external functions, and evaluation dispatch.
pub trait JITCompiledNumber: Sized {
    /// Convert a constant to the JIT compiler's double-precision complex type,
    /// returning an error if the conversion is unsupported.
    fn to_complex_f64(&self) -> Result<symjit::Complex<f64>, String>;

    /// Register external numerical functions with the JIT compiler according
    /// to `settings`, returning an error for an unsupported implementation.
    fn convert_external_functions(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
    ) -> Result<symjit::Defuns, String>;

    /// Internal conversion hook for evaluator-owned callback environments.
    /// Custom numerical domains may keep their existing standalone conversion.
    #[doc(hidden)]
    fn convert_external_functions_with_context(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
        _context: Option<&JITCallbackContext>,
    ) -> Result<symjit::Defuns, String> {
        Self::convert_external_functions(external_functions, settings)
    }

    /// Create a JIT-compiled evaluator for this number type.
    fn jit_compile(
        instructions: Vec<Instruction>,
        constants: Vec<symjit::Complex<f64>>,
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
    let mut config = Config::default();
    config.set_complex(complex);
    // Match the main evaluator: scalar compilation keeps the backend's SIMD default.
    if simd {
        config.set_simd(true);
    }
    settings.apply_to_config(&mut config)?;
    // Move callback ownership into the compiled body's configuration. Defuns::clone
    // also clones owning raw pointers, so it cannot safely snapshot callbacks.
    config.set_defuns(std::mem::take(defuns));
    let mut translator =
        translate_to_symjit(exported.instructions, vec![], body.param_count, config)?;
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
    fn to_complex_f64(&self) -> Result<symjit::Complex<f64>, String> {
        Ok(symjit::Complex::new(*self, 0.))
    }

    fn convert_external_functions(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
    ) -> Result<symjit::Defuns, String> {
        Self::convert_external_functions_with_context(external_functions, settings, None)
    }

    fn convert_external_functions_with_context(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
        context: Option<&JITCallbackContext>,
    ) -> Result<symjit::Defuns, String> {
        let mut defuns = Defuns::new();

        for (index, f) in external_functions.iter().enumerate() {
            if f.constant_index.is_some() {
                continue;
            }

            if register_function_body(&mut defuns, f, external_functions, settings, false, false)? {
                continue;
            }

            if f.imp.is_none() {
                return Err(format!(
                    "External function '{}' does not have an implementation",
                    f
                ));
            }
            let imp: Box<dyn ExternalFunction<Self>> = if let Some(context) = context {
                let context = context.clone();
                Box::new(move |args: &[Self]| jit_callback::real::call(&context, index, args))
            } else {
                f.callable().unwrap()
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
        constants: Vec<symjit::Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<f64>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Self>, String> {
        if constants.iter().any(|x| x.im != 0.) {
            return Err("complex constants are not supported for f64 JIT export".to_string());
        }

        let external_functions = external_functions.to_vec();
        let callback_context = jit_callback::context_for(&external_functions);

        let mut config = Config::default();
        config.set_complex(false);
        settings.apply_to_config(&mut config)?;
        config.set_defuns(Self::convert_external_functions_with_context(
            &external_functions,
            &settings,
            callback_context.as_ref(),
        )?);

        let mut translator = translate_to_symjit(instructions, constants, param_count, config)?;

        let app = translator.compile().map_err(|e| e.to_string())?;
        let mut compressed_ir = Vec::new();
        app.save(&mut compressed_ir).map_err(|e| e.to_string())?;

        Ok(JITCompiledEvaluator {
            code: app.seal().map_err(|e| e.to_string())?,
            callback_context,
            external_functions,
            compressed_ir,
            settings,
            batch_input_buffer: Vec::new(),
            batch_output_buffer: Vec::new(),
        })
    }

    #[inline(always)]
    fn evaluate(eval: &JITCompiledEvaluator<Self>, args: &[Self], out: &mut [Self]) {
        jit_callback::real::with(
            eval.callback_context.as_ref(),
            &eval.external_functions,
            || {
                eval.code.evaluate(args, out);
            },
        );
    }

    fn into_external_function(eval: JITCompiledEvaluator<Self>) -> Box<dyn ExternalFunction<Self>> {
        Box::new(move |args: &[Self]| {
            jit_callback::real::with(
                eval.callback_context.as_ref(),
                &eval.external_functions,
                || eval.code.evaluate_single(args),
            )
        })
    }

    #[inline(always)]
    fn batch_evaluate(
        eval: &JITCompiledEvaluator<Self>,
        args: &[Self],
        out: &mut [Self],
        rows: usize,
    ) {
        jit_callback::real::batch(
            &eval.code,
            eval.callback_context.as_ref(),
            &eval.external_functions,
            args,
            out,
            rows,
        );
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
    callback_context: Option<JITCallbackContext>,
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
        let callback_context = jit_callback::context_for(&external_functions);
        let mut config = Config::default();
        settings.apply_to_config(&mut config)?;
        config.set_defuns(T::convert_external_functions_with_context(
            &external_functions,
            &settings,
            callback_context.as_ref(),
        )?);

        let app = symjit::Application::load(&mut compressed_ir.as_slice(), &config)
            .map_err(|e| e.to_string())?
            .seal()
            .map_err(|e| e.to_string())?;
        Ok(JITCompiledEvaluator {
            code: app,
            callback_context,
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
    fn to_complex_f64(&self) -> Result<symjit::Complex<f64>, String> {
        let a = self.as_array();
        if !a.iter().all(|x| *x == a[0]) {
            return Err(format!("SIMD value {:?} is not a scalar", self));
        }

        Ok(symjit::Complex::new(a[0], 0.))
    }

    fn convert_external_functions(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
    ) -> Result<symjit::Defuns, String> {
        Self::convert_external_functions_with_context(external_functions, settings, None)
    }

    fn convert_external_functions_with_context(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
        context: Option<&JITCallbackContext>,
    ) -> Result<symjit::Defuns, String> {
        let mut defuns = Defuns::new();
        for (index, f) in external_functions.iter().enumerate() {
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

            if f.imp.is_none() {
                return Err(format!(
                    "External function '{}' does not have an implementation",
                    f
                ));
            }
            let imp: Box<dyn ExternalFunction<Self>> = if let Some(context) = context {
                let context = context.clone();
                Box::new(move |args: &[Self]| jit_callback::real_simd::call(&context, index, args))
            } else {
                f.callable().unwrap()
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
        constants: Vec<symjit::Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Self>, String> {
        let external_functions = external_functions.to_vec();
        let callback_context = jit_callback::context_for(&external_functions);

        let mut config = Config::default();
        config.set_complex(false);
        config.set_simd(true);
        settings.apply_to_config(&mut config)?;
        config.set_defuns(Self::convert_external_functions_with_context(
            &external_functions,
            &settings,
            callback_context.as_ref(),
        )?);

        let mut translator = translate_to_symjit(instructions, constants, param_count, config)?;

        let app = translator.compile().map_err(|e| e.to_string())?;
        let mut compressed_ir = Vec::new();
        app.save(&mut compressed_ir).map_err(|e| e.to_string())?;

        Ok(JITCompiledEvaluator {
            code: app.seal().map_err(|e| e.to_string())?,
            callback_context,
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
        jit_callback::real_simd::with(
            eval.callback_context.as_ref(),
            &eval.external_functions,
            || {
                eval.code.evaluate(args, out);
            },
        );
    }

    fn into_external_function(eval: JITCompiledEvaluator<Self>) -> Box<dyn ExternalFunction<Self>> {
        Box::new(move |args: &[Self]| {
            jit_callback::real_simd::with(
                eval.callback_context.as_ref(),
                &eval.external_functions,
                || eval.code.evaluate_single(args),
            )
        })
    }

    #[inline(always)]
    fn batch_evaluate(
        eval: &JITCompiledEvaluator<Self>,
        args: &[Self],
        out: &mut [Self],
        rows: usize,
    ) {
        jit_callback::real_simd::batch(
            &eval.code,
            eval.callback_context.as_ref(),
            &eval.external_functions,
            args,
            out,
            rows,
        );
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

impl JITCompiledNumber for Complex<f64> {
    fn to_complex_f64(&self) -> Result<symjit::Complex<f64>, String> {
        Ok(symjit::Complex::new(self.re, self.im))
    }

    fn convert_external_functions(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
    ) -> Result<symjit::Defuns, String> {
        Self::convert_external_functions_with_context(external_functions, settings, None)
    }

    fn convert_external_functions_with_context(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
        context: Option<&JITCallbackContext>,
    ) -> Result<symjit::Defuns, String> {
        let mut defuns = Defuns::new();

        for (index, f) in external_functions.iter().enumerate() {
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

            if f.imp.is_none() {
                return Err(format!(
                    "External function '{}' does not have an implementation",
                    f
                ));
            }
            let imp: Box<dyn ExternalFunction<Self>> = if let Some(context) = context {
                let context = context.clone();
                Box::new(move |args: &[Self]| jit_callback::complex::call(&context, index, args))
            } else {
                f.callable().unwrap()
            };

            // TODO: implement symjit::Element on numeric::Complex
            let k = Box::new(move |x: &[symjit::Complex<f64>]| {
                let ars = unsafe { std::mem::transmute(x) };
                let res = imp(ars);
                symjit::Complex::new(res.re, res.im)
            });

            defuns
                .add_sliced_func(f.export_name(), k)
                .map_err(|e| e.to_string())?;
        }

        Ok(defuns)
    }

    fn jit_compile(
        instructions: Vec<Instruction>,
        constants: Vec<symjit::Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Complex<f64>>, String> {
        let external_functions = external_functions.to_vec();
        let callback_context = jit_callback::context_for(&external_functions);

        let mut config = Config::default();
        config.set_complex(true);
        settings.apply_to_config(&mut config)?;
        config.set_defuns(Self::convert_external_functions_with_context(
            &external_functions,
            &settings,
            callback_context.as_ref(),
        )?);

        let mut translator = translate_to_symjit(instructions, constants, param_count, config)?;

        let app = translator.compile().map_err(|e| e.to_string())?;
        let mut compressed_ir = Vec::new();
        app.save(&mut compressed_ir).map_err(|e| e.to_string())?;

        Ok(JITCompiledEvaluator {
            code: app.seal().map_err(|e| e.to_string())?,
            callback_context,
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
        let args: &[symjit::Complex<f64>] = unsafe { std::mem::transmute(args) };
        let out: &mut [symjit::Complex<f64>] = unsafe { std::mem::transmute(out) };
        jit_callback::complex::with(
            eval.callback_context.as_ref(),
            &eval.external_functions,
            || {
                eval.code.evaluate(args, out);
            },
        );
    }

    fn into_external_function(eval: JITCompiledEvaluator<Self>) -> Box<dyn ExternalFunction<Self>> {
        Box::new(move |args: &[Self]| {
            let args: &[symjit::Complex<f64>] = unsafe { std::mem::transmute(args) };
            let result = jit_callback::complex::with(
                eval.callback_context.as_ref(),
                &eval.external_functions,
                || eval.code.evaluate_single(args),
            );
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
        let args: &[symjit::Complex<f64>] = unsafe { std::mem::transmute(args) };
        let out: &mut [symjit::Complex<f64>] = unsafe { std::mem::transmute(out) };
        jit_callback::complex::batch(
            &eval.code,
            eval.callback_context.as_ref(),
            &eval.external_functions,
            args,
            out,
            rows,
        );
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
    fn to_complex_f64(&self) -> Result<symjit::Complex<f64>, String> {
        let re = self.re.as_array();
        if !re.iter().all(|x| *x == re[0]) {
            return Err(format!("SIMD value {:?} is not a scalar", self));
        }

        let im = self.im.as_array();
        if !im.iter().all(|x| *x == im[0]) {
            return Err(format!("SIMD value {:?} is not a scalar", self));
        }

        Ok(symjit::Complex::new(re[0], im[0]))
    }

    fn convert_external_functions(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
    ) -> Result<symjit::Defuns, String> {
        Self::convert_external_functions_with_context(external_functions, settings, None)
    }

    fn convert_external_functions_with_context(
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: &JITCompilationSettings,
        context: Option<&JITCallbackContext>,
    ) -> Result<symjit::Defuns, String> {
        let mut defuns = Defuns::new();

        for (index, f) in external_functions.iter().enumerate() {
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

            if f.imp.is_none() {
                return Err(format!(
                    "External function '{}' does not have an implementation",
                    f
                ));
            }
            let imp: Box<dyn ExternalFunction<Self>> = if let Some(context) = context {
                let context = context.clone();
                Box::new(move |args: &[Self]| {
                    jit_callback::complex_simd::call(&context, index, args)
                })
            } else {
                f.callable().unwrap()
            };

            // TODO: implement symjit::Element on numeric::Complex
            let k = Box::new(move |x: &[symjit::Complex<wide::f64x4>]| {
                let ars = unsafe { std::mem::transmute(x) };
                let res = imp(ars);
                symjit::Complex::new(res.re, res.im)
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
        constants: Vec<symjit::Complex<f64>>,
        param_count: usize,
        external_functions: &[ExternalFunctionContainer<Self>],
        settings: JITCompilationSettings,
    ) -> Result<JITCompiledEvaluator<Self>, String> {
        let external_functions = external_functions.to_vec();
        let callback_context = jit_callback::context_for(&external_functions);

        let mut config = Config::default();
        config.set_complex(true);
        config.set_simd(true);
        settings.apply_to_config(&mut config)?;
        config.set_defuns(Self::convert_external_functions_with_context(
            &external_functions,
            &settings,
            callback_context.as_ref(),
        )?);

        let mut translator = translate_to_symjit(instructions, constants, param_count, config)?;

        let app = translator.compile().map_err(|e| e.to_string())?;
        let mut compressed_ir = Vec::new();
        app.save(&mut compressed_ir).map_err(|e| e.to_string())?;

        Ok(JITCompiledEvaluator {
            code: app.seal().map_err(|e| e.to_string())?,
            callback_context,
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
        let args: &[symjit::Complex<wide::f64x4>] = unsafe { std::mem::transmute(args) };
        let out: &mut [symjit::Complex<wide::f64x4>] = unsafe { std::mem::transmute(out) };
        jit_callback::complex_simd::with(
            eval.callback_context.as_ref(),
            &eval.external_functions,
            || {
                eval.code.evaluate(args, out);
            },
        );
    }

    fn into_external_function(eval: JITCompiledEvaluator<Self>) -> Box<dyn ExternalFunction<Self>> {
        Box::new(move |args: &[Self]| {
            let args: &[symjit::Complex<wide::f64x4>] = unsafe { std::mem::transmute(args) };
            let result = jit_callback::complex_simd::with(
                eval.callback_context.as_ref(),
                &eval.external_functions,
                || eval.code.evaluate_single(args),
            );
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
        let args: &[symjit::Complex<wide::f64x4>] = unsafe { std::mem::transmute(args) };
        let out: &mut [symjit::Complex<wide::f64x4>] = unsafe { std::mem::transmute(out) };
        jit_callback::complex_simd::batch(
            &eval.code,
            eval.callback_context.as_ref(),
            &eval.external_functions,
            args,
            out,
            rows,
        );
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

/// A number type that can be used to call a compiled evaluator.
pub trait CompiledNumber: Sized {
    /// The loader and runtime evaluator for this numerical type.
    type Evaluator: EvaluatorLoader<Self>;
    /// Settings used when loading compiled code for this numerical type.
    type Settings: Default;
    /// A unique suffix for the evaluation function for this particular number type.
    // NOTE: a rename of any suffix will prevent loading older libraries.
    const SUFFIX: &'static str;

    /// Export an evaluator to C++ code for this number type.
    fn export_cpp<T: ExportNumber + Scalar>(
        eval: &ExpressionEvaluator<T>,
        function_name: &str,
        settings: ExportSettings,
    ) -> Result<String, String>;

    /// Append the numerical type's ABI suffix to an exported function's base name.
    fn construct_function_name(function_name: &str) -> String {
        format!("{}_{}", function_name, Self::SUFFIX)
    }

    /// Get the default compilation options for C++ code generated
    /// for this number type.
    fn get_default_compile_options() -> CompileOptions;
}

/// Load a compiled evaluator from a shared library, optionally with settings.
pub trait EvaluatorLoader<T: CompiledNumber>: Sized {
    /// Load a compiled evaluator from a shared library.
    fn load(file: impl AsRef<Path>, function_name: &str) -> Result<Self, String> {
        Self::load_with_settings(file, function_name, T::Settings::default())
    }
    /// Load the base `function_name` from a compatible generated shared library
    /// using type-specific settings. Returns an error if loading or entry-point
    /// initialization fails. Only load trusted libraries with the expected ABI.
    fn load_with_settings(
        file: impl AsRef<Path>,
        function_name: &str,
        settings: T::Settings,
    ) -> Result<Self, String>;
}

/// Batch-evaluate the compiled code with basic types such as [f64] or [`Complex<f64>`],
/// automatically reorganizing the batches if necessary.
pub trait BatchEvaluator<T: CompiledNumber> {
    /// Evaluate the compiled code with batched input with the given input parameters, writing the results to `out`.
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[T],
        out: &mut [T],
    ) -> Result<(), String>;
}

impl CompiledNumber for f64 {
    type Evaluator = CompiledRealEvaluator;
    type Settings = ();
    const SUFFIX: &'static str = "realf64";

    fn export_cpp<T: ExportNumber + Scalar>(
        eval: &ExpressionEvaluator<T>,
        function_name: &str,
        settings: ExportSettings,
    ) -> Result<String, String> {
        if !eval.stack.iter().all(|x| x.is_real()) {
            return Err(
                "Cannot create real evaluator with complex coefficients. Use Complex<f64>".into(),
            );
        }

        Ok(match settings.inline_asm {
            InlineASM::X64 => eval.export_asm_real_str(function_name, &settings),
            InlineASM::AArch64 => eval.export_asm_real_str(function_name, &settings),
            InlineASM::AVX2 => {
                Err("AVX2 not supported for complexf64: use Complex<f64x6> instead".to_owned())?
            }
            InlineASM::None => {
                let r = eval.export_generic_cpp_str(function_name, &settings, NumberClass::RealF64);
                r + format!("\nextern \"C\" {{\n\tvoid {function_name}(double *params, double *buffer, double *out) {{\n\t\t{function_name}_gen(params, buffer, out);\n\t\treturn;\n\t}}\n}}\n").as_str()
            }
        })
    }

    fn get_default_compile_options() -> CompileOptions {
        CompileOptions::default()
    }
}

impl BatchEvaluator<f64> for CompiledRealEvaluator {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[f64],
        out: &mut [f64],
    ) -> Result<(), String> {
        self.library.borrow_dependent().dimensions.check_batch(
            batch_size,
            params.len(),
            out.len(),
        )?;
        let n_params = self.get_input_len();
        let n_out = self.get_output_len();
        for row in 0..batch_size {
            self.evaluate(
                &params[row * n_params..(row + 1) * n_params],
                &mut out[row * n_out..(row + 1) * n_out],
            );
        }

        Ok(())
    }
}

impl CompiledNumber for Complex<f64> {
    type Evaluator = CompiledComplexEvaluator;
    type Settings = ();
    const SUFFIX: &'static str = "complexf64";

    fn export_cpp<T: ExportNumber + Scalar>(
        eval: &ExpressionEvaluator<T>,
        function_name: &str,
        settings: ExportSettings,
    ) -> Result<String, String> {
        Ok(match settings.inline_asm {
            InlineASM::X64 => eval.export_asm_complex_str(function_name, &settings),
            InlineASM::AArch64 => eval.export_asm_complex_str(function_name, &settings),
            InlineASM::AVX2 => {
                Err("AVX2 not supported for complexf64: use Complex<f64x6> instead".to_owned())?
            }
            InlineASM::None => {
                let r =
                    eval.export_generic_cpp_str(function_name, &settings, NumberClass::ComplexF64);
                r + format!("\nextern \"C\" {{\n\tvoid {function_name}(std::complex<double> *params, std::complex<double> *buffer, std::complex<double> *out) {{\n\t\t{function_name}_gen(params, buffer, out);\n\t\treturn;\n\t}}\n}}\n").as_str()
            }
        })
    }

    fn get_default_compile_options() -> CompileOptions {
        CompileOptions::default()
    }
}

impl BatchEvaluator<Complex<f64>> for CompiledComplexEvaluator {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[Complex<f64>],
        out: &mut [Complex<f64>],
    ) -> Result<(), String> {
        self.library.borrow_dependent().dimensions.check_batch(
            batch_size,
            params.len(),
            out.len(),
        )?;
        let n_params = self.get_input_len();
        let n_out = self.get_output_len();
        for row in 0..batch_size {
            self.evaluate(
                &params[row * n_params..(row + 1) * n_params],
                &mut out[row * n_out..(row + 1) * n_out],
            );
        }

        Ok(())
    }
}

/// Working memory for evaluating a compiled evaluator through a shared reference, with
/// for example [CompiledRealEvaluator::evaluate_with]. Threads that each own a scratch
/// can evaluate the same compiled evaluator, and so the same loaded library, at the
/// same time.
///
/// An empty scratch is sized on first use, so a scratch can be used with any compiled
/// evaluator of the same number type.
pub struct CompiledEvaluatorScratch<T> {
    buffer: Vec<T>,
    batch_input: Vec<T>,
    batch_output: Vec<T>,
}

impl<T> CompiledEvaluatorScratch<T> {
    /// Create an empty scratch, which is sized on its first evaluation.
    pub const fn new() -> Self {
        Self {
            buffer: Vec::new(),
            batch_input: Vec::new(),
            batch_output: Vec::new(),
        }
    }
}

impl<T: Default + Clone> CompiledEvaluatorScratch<T> {
    fn with_buffer_len(len: usize) -> Self {
        Self {
            buffer: vec![T::default(); len],
            batch_input: Vec::new(),
            batch_output: Vec::new(),
        }
    }

    /// Return the work buffer, grown to at least `len` entries, as the generated code
    /// writes to it without bounds checks.
    #[inline(always)]
    fn buffer(&mut self, len: usize) -> *mut T {
        if self.buffer.len() < len {
            self.buffer.resize(len, T::default());
        }
        self.buffer.as_mut_ptr()
    }
}

impl<T> Default for CompiledEvaluatorScratch<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone> Clone for CompiledEvaluatorScratch<T> {
    fn clone(&self) -> Self {
        Self {
            buffer: self.buffer.clone(),
            batch_input: Vec::new(),
            batch_output: Vec::new(),
        }
    }
}

impl<T> std::fmt::Debug for CompiledEvaluatorScratch<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledEvaluatorScratch")
            .field("buffer_len", &self.buffer.len())
            .finish()
    }
}

impl CompiledDimensions {
    #[inline(always)]
    fn check_single(&self, input_len: usize, output_len: usize) {
        assert_eq!(
            input_len, self.input_len,
            "Incorrect compiled evaluator input length"
        );
        assert_eq!(
            output_len, self.output_len,
            "Incorrect compiled evaluator output length"
        );
    }
}

/// Efficient evaluator for compiled real-valued functions.
///
/// [Self::evaluate_with] evaluates through a shared reference, so that several threads
/// can share one evaluator, each with its own [CompiledEvaluatorScratch].
pub struct CompiledRealEvaluator {
    library: LibraryRealf64,
    path: PathBuf,
    fn_name: String,
    buffer_len: usize,
    scratch: CompiledEvaluatorScratch<f64>,
}

impl EvaluatorLoader<f64> for CompiledRealEvaluator {
    fn load_with_settings(
        path: impl AsRef<Path>,
        function_name: &str,
        _settings: (),
    ) -> Result<Self, String> {
        CompiledRealEvaluator::load(path, function_name)
    }
}

impl CompiledRealEvaluator {
    /// Number of scalar inputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_input_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.input_len
    }

    /// Number of scalar outputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_output_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.output_len
    }

    /// Load another base function name from the same shared library, allocating
    /// independent evaluation storage. Returns an error if its entry points
    /// are missing or incompatible.
    pub fn load_new_function(&self, function_name: &str) -> Result<CompiledRealEvaluator, String> {
        let library = LibraryRealf64::try_new(self.library.borrow_owner().clone(), |lib| {
            EvaluatorFunctionsRealf64::new(lib, function_name)
        })?;

        let len = unsafe { (library.borrow_dependent().get_buffer_len)() } as usize;

        Ok(CompiledRealEvaluator {
            path: self.path.clone(),
            fn_name: function_name.to_string(),
            buffer_len: len,
            scratch: CompiledEvaluatorScratch::with_buffer_len(len),
            library,
        })
    }
    /// Load a real double-precision evaluator from a generated shared library.
    /// `function_name` is the base name before the numerical-type suffix.
    /// The library must be trusted and have the generated Symbolica ABI.
    /// Returns an error if it cannot be loaded or required entry points are missing.
    pub fn load(
        path: impl AsRef<Path>,
        function_name: &str,
    ) -> Result<CompiledRealEvaluator, String> {
        unsafe {
            let lib = match libloading::Library::new(path.as_ref()) {
                Ok(lib) => lib,
                Err(_) => libloading::Library::new(PathBuf::new().join("./").join(&path))
                    .map_err(|e| e.to_string())?,
            };
            warn_if_library_changed(path.as_ref());
            let library = LibraryRealf64::try_new(std::sync::Arc::new(lib), |lib| {
                EvaluatorFunctionsRealf64::new(lib, function_name)
            })?;

            let len = (library.borrow_dependent().get_buffer_len)() as usize;

            Ok(CompiledRealEvaluator {
                fn_name: function_name.to_string(),
                path: path.as_ref().to_path_buf(),
                buffer_len: len,
                scratch: CompiledEvaluatorScratch::with_buffer_len(len),
                library,
            })
        }
    }
    /// Evaluate the compiled code with double-precision floating point numbers.
    ///
    /// # Panics
    /// Panics if either slice length differs from the compiled input/output dimension.
    #[inline(always)]
    pub fn evaluate(&mut self, args: &[f64], out: &mut [f64]) {
        Self::evaluate_parts(&self.library, self.buffer_len, &mut self.scratch, args, out);
    }

    /// Create working memory for [Self::evaluate_with].
    pub fn new_scratch(&self) -> CompiledEvaluatorScratch<f64> {
        CompiledEvaluatorScratch::with_buffer_len(self.buffer_len)
    }

    /// Evaluate the compiled code through a shared reference, using the working memory
    /// in `scratch`. Several threads can evaluate the same evaluator at the same time,
    /// each with its own scratch.
    ///
    /// # Panics
    /// Panics if either slice length differs from the compiled input/output dimension.
    #[inline(always)]
    pub fn evaluate_with(
        &self,
        scratch: &mut CompiledEvaluatorScratch<f64>,
        args: &[f64],
        out: &mut [f64],
    ) {
        Self::evaluate_parts(&self.library, self.buffer_len, scratch, args, out);
    }

    #[inline(always)]
    fn evaluate_parts(
        library: &LibraryRealf64,
        buffer_len: usize,
        scratch: &mut CompiledEvaluatorScratch<f64>,
        args: &[f64],
        out: &mut [f64],
    ) {
        let functions = library.borrow_dependent();
        functions.dimensions.check_single(args.len(), out.len());
        let buffer = scratch.buffer(buffer_len);
        unsafe { (functions.eval)(args.as_ptr(), buffer, out.as_mut_ptr()) }
    }
}

unsafe impl Send for CompiledRealEvaluator {}

impl std::fmt::Debug for CompiledRealEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CompiledRealEvaluator({})", self.fn_name)
    }
}

impl Clone for CompiledRealEvaluator {
    fn clone(&self) -> Self {
        self.load_new_function(&self.fn_name).unwrap()
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for CompiledRealEvaluator {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (&self.path, &self.fn_name).serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CompiledRealEvaluator {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (file, fn_name) = <(PathBuf, String)>::deserialize(deserializer)?;
        CompiledRealEvaluator::load(&file, &fn_name).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "bincode")]
impl bincode::Encode for CompiledRealEvaluator {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> core::result::Result<(), bincode::error::EncodeError> {
        bincode::Encode::encode(&self.path, encoder)?;
        bincode::Encode::encode(&self.fn_name, encoder)
    }
}

#[cfg(feature = "bincode")]
bincode::impl_borrow_decode!(CompiledRealEvaluator);
#[cfg(feature = "bincode")]
impl<Context> bincode::Decode<Context> for CompiledRealEvaluator {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let file: PathBuf = bincode::Decode::decode(decoder)?;
        let fn_name: String = bincode::Decode::decode(decoder)?;
        CompiledRealEvaluator::load(&file, &fn_name)
            .map_err(|e| bincode::error::DecodeError::OtherString(e))
    }
}

/// Efficient evaluator for compiled complex-valued functions.
///
/// [Self::evaluate_with] evaluates through a shared reference, so that several threads
/// can share one evaluator, each with its own [CompiledEvaluatorScratch].
pub struct CompiledComplexEvaluator {
    path: PathBuf,
    fn_name: String,
    library: LibraryComplexf64,
    buffer_len: usize,
    scratch: CompiledEvaluatorScratch<Complex<f64>>,
}

impl EvaluatorLoader<Complex<f64>> for CompiledComplexEvaluator {
    fn load_with_settings(
        path: impl AsRef<Path>,
        function_name: &str,
        _settings: (),
    ) -> Result<Self, String> {
        CompiledComplexEvaluator::load(path, function_name)
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for CompiledComplexEvaluator {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (&self.path, &self.fn_name).serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CompiledComplexEvaluator {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (file, fn_name) = <(PathBuf, String)>::deserialize(deserializer)?;
        CompiledComplexEvaluator::load(&file, &fn_name).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "bincode")]
impl bincode::Encode for CompiledComplexEvaluator {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> core::result::Result<(), bincode::error::EncodeError> {
        bincode::Encode::encode(&self.path, encoder)?;
        bincode::Encode::encode(&self.fn_name, encoder)
    }
}

#[cfg(feature = "bincode")]
bincode::impl_borrow_decode!(CompiledComplexEvaluator);
#[cfg(feature = "bincode")]
impl<Context> bincode::Decode<Context> for CompiledComplexEvaluator {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let file: PathBuf = bincode::Decode::decode(decoder)?;
        let fn_name: String = bincode::Decode::decode(decoder)?;
        CompiledComplexEvaluator::load(&file, &fn_name)
            .map_err(|e| bincode::error::DecodeError::OtherString(e))
    }
}

impl CompiledComplexEvaluator {
    /// Number of scalar inputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_input_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.input_len
    }

    /// Number of scalar outputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_output_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.output_len
    }

    /// Load a new function from the same library.
    pub fn load_new_function(
        &self,
        function_name: &str,
    ) -> Result<CompiledComplexEvaluator, String> {
        let library = LibraryComplexf64::try_new(self.library.borrow_owner().clone(), |lib| {
            EvaluatorFunctionsComplexf64::new(lib, function_name)
        })?;

        let len = unsafe { (library.borrow_dependent().get_buffer_len)() } as usize;

        Ok(CompiledComplexEvaluator {
            path: self.path.clone(),
            fn_name: function_name.to_string(),
            buffer_len: len,
            scratch: CompiledEvaluatorScratch::with_buffer_len(len),
            library,
        })
    }

    /// Load a compiled evaluator from a shared library.
    pub fn load(
        path: impl AsRef<Path>,
        function_name: &str,
    ) -> Result<CompiledComplexEvaluator, String> {
        unsafe {
            let lib = match libloading::Library::new(path.as_ref()) {
                Ok(lib) => lib,
                Err(_) => libloading::Library::new(PathBuf::new().join("./").join(&path))
                    .map_err(|e| e.to_string())?,
            };

            warn_if_library_changed(path.as_ref());
            let library = LibraryComplexf64::try_new(std::sync::Arc::new(lib), |lib| {
                EvaluatorFunctionsComplexf64::new(lib, function_name)
            })?;

            let len = (library.borrow_dependent().get_buffer_len)() as usize;

            Ok(CompiledComplexEvaluator {
                path: path.as_ref().to_path_buf(),
                fn_name: function_name.to_string(),
                buffer_len: len,
                scratch: CompiledEvaluatorScratch::with_buffer_len(len),
                library,
            })
        }
    }
    /// Evaluate the compiled code.
    ///
    /// # Panics
    /// Panics if either slice length differs from the compiled input/output dimension.
    #[inline(always)]
    pub fn evaluate(&mut self, args: &[Complex<f64>], out: &mut [Complex<f64>]) {
        Self::evaluate_parts(&self.library, self.buffer_len, &mut self.scratch, args, out);
    }

    /// Create working memory for [Self::evaluate_with].
    pub fn new_scratch(&self) -> CompiledEvaluatorScratch<Complex<f64>> {
        CompiledEvaluatorScratch::with_buffer_len(self.buffer_len)
    }

    /// Evaluate the compiled code through a shared reference, using the working memory
    /// in `scratch`. Several threads can evaluate the same evaluator at the same time,
    /// each with its own scratch.
    ///
    /// # Panics
    /// Panics if either slice length differs from the compiled input/output dimension.
    #[inline(always)]
    pub fn evaluate_with(
        &self,
        scratch: &mut CompiledEvaluatorScratch<Complex<f64>>,
        args: &[Complex<f64>],
        out: &mut [Complex<f64>],
    ) {
        Self::evaluate_parts(&self.library, self.buffer_len, scratch, args, out);
    }

    #[inline(always)]
    fn evaluate_parts(
        library: &LibraryComplexf64,
        buffer_len: usize,
        scratch: &mut CompiledEvaluatorScratch<Complex<f64>>,
        args: &[Complex<f64>],
        out: &mut [Complex<f64>],
    ) {
        let functions = library.borrow_dependent();
        functions.dimensions.check_single(args.len(), out.len());
        let buffer = scratch.buffer(buffer_len);
        unsafe { (functions.eval)(args.as_ptr(), buffer, out.as_mut_ptr()) }
    }
}

unsafe impl Send for CompiledComplexEvaluator {}

impl std::fmt::Debug for CompiledComplexEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CompiledComplexEvaluator({})", self.fn_name)
    }
}

impl Clone for CompiledComplexEvaluator {
    fn clone(&self) -> Self {
        self.load_new_function(&self.fn_name).unwrap()
    }
}

/// Evaluate 4 double-precision floating point numbers in parallel using SIMD instructions.
/// Make sure you add arguments such as `-march=native` to enable full SIMD support for your platform.
///
/// Failure to add this, may result in only two double-precision numbers being evaluated in parallel.
///
/// The compilation requires the `xsimd` C++ library to be installed.
impl CompiledNumber for wide::f64x4 {
    type Evaluator = CompiledSimdRealEvaluator;
    type Settings = ();
    const SUFFIX: &'static str = "simd_realf64";

    fn export_cpp<T: ExportNumber + Scalar>(
        eval: &ExpressionEvaluator<T>,
        function_name: &str,
        settings: ExportSettings,
    ) -> Result<String, String> {
        if !eval.stack.iter().all(|x| x.is_real()) {
            return Err(
                "Cannot create real evaluator with complex coefficients. Use Complex<f64>".into(),
            );
        }

        Ok(match settings.inline_asm {
            // assume AVX2 for X64
            InlineASM::X64 => eval.export_simd_str(function_name, settings, false, InlineASM::AVX2),
            InlineASM::AArch64 => {
                Err("Inline assembly not supported yet for SIMD f64x4".to_owned())?
            }
            asm @ InlineASM::AVX2 | asm @ InlineASM::None => {
                eval.export_simd_str(function_name, settings, false, asm)
            }
        })
    }

    fn get_default_compile_options() -> CompileOptions {
        CompileOptions::default()
    }
}

impl BatchEvaluator<f64> for CompiledSimdRealEvaluator {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[f64],
        out: &mut [f64],
    ) -> Result<(), String> {
        Self::evaluate_batch_parts(
            &self.library,
            self.buffer_len,
            &mut self.scratch,
            batch_size,
            params,
            out,
        )
    }
}

impl CompiledSimdRealEvaluator {
    /// Evaluate a batch of `batch_size` rows through a shared reference, using the
    /// working memory in `scratch`, see [BatchEvaluator::evaluate_batch]. Several
    /// threads can evaluate the same evaluator at the same time, each with its own
    /// scratch.
    pub fn evaluate_batch_with(
        &self,
        scratch: &mut CompiledEvaluatorScratch<wide::f64x4>,
        batch_size: usize,
        params: &[f64],
        out: &mut [f64],
    ) -> Result<(), String> {
        Self::evaluate_batch_parts(
            &self.library,
            self.buffer_len,
            scratch,
            batch_size,
            params,
            out,
        )
    }

    fn evaluate_batch_parts(
        library: &LibrarySimdRealf64,
        buffer_len: usize,
        scratch: &mut CompiledEvaluatorScratch<wide::f64x4>,
        batch_size: usize,
        params: &[f64],
        out: &mut [f64],
    ) -> Result<(), String> {
        library
            .borrow_dependent()
            .dimensions
            .check_batch(batch_size, params.len(), out.len())?;
        let n_params = library.borrow_dependent().dimensions.input_len;
        let n_out = library.borrow_dependent().dimensions.output_len;

        scratch
            .batch_input
            .resize(batch_size.div_ceil(4) * n_params, wide::f64x4::ZERO);

        for batch in 0..batch_size.div_ceil(4) {
            let dest = &mut scratch.batch_input[batch * n_params..(batch + 1) * n_params];
            let i = &params[batch * 4 * n_params..((batch + 1) * 4).min(batch_size) * n_params];
            if n_params == 0 {
                continue;
            }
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

        scratch
            .batch_output
            .resize(batch_size.div_ceil(4) * n_out, wide::f64x4::ZERO);

        let param_buffer = std::mem::take(&mut scratch.batch_input);
        let mut output_buffer = std::mem::take(&mut scratch.batch_output);

        for batch in 0..batch_size.div_ceil(4) {
            Self::evaluate_parts(
                library,
                buffer_len,
                scratch,
                &param_buffer[batch * n_params..(batch + 1) * n_params],
                &mut output_buffer[batch * n_out..(batch + 1) * n_out],
            );
        }

        for row in 0..batch_size {
            for column in 0..n_out {
                out[row * n_out + column] =
                    output_buffer[(row / 4) * n_out + column].as_array()[row % 4];
            }
        }

        scratch.batch_input = param_buffer;
        scratch.batch_output = output_buffer;

        Ok(())
    }
}

/// Efficient evaluator using simd for compiled real-valued functions.
pub struct CompiledSimdRealEvaluator {
    path: PathBuf,
    fn_name: String,
    library: LibrarySimdRealf64,
    buffer_len: usize,
    scratch: CompiledEvaluatorScratch<wide::f64x4>,
}

impl EvaluatorLoader<wide::f64x4> for CompiledSimdRealEvaluator {
    fn load(path: impl AsRef<Path>, function_name: &str) -> Result<Self, String> {
        CompiledSimdRealEvaluator::load_with_settings(path, function_name, ())
    }

    fn load_with_settings(
        path: impl AsRef<Path>,
        function_name: &str,
        _settings: (),
    ) -> Result<Self, String> {
        CompiledSimdRealEvaluator::load(path, function_name)
    }
}

impl CompiledSimdRealEvaluator {
    /// Number of scalar inputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_input_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.input_len
    }

    /// Number of scalar outputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_output_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.output_len
    }

    /// Load another real SIMD function from the same shared library with
    /// independent working buffers. Supply the base name without its ABI suffix.
    pub fn load_new_function(
        &self,
        function_name: &str,
    ) -> Result<CompiledSimdRealEvaluator, String> {
        let library = LibrarySimdRealf64::try_new(self.library.borrow_owner().clone(), |lib| {
            EvaluatorFunctionsSimdRealf64::new(lib, function_name)
        })?;

        Ok(CompiledSimdRealEvaluator {
            path: self.path.clone(),
            fn_name: function_name.to_string(),
            buffer_len: unsafe { (library.borrow_dependent().get_buffer_len)() } as usize,
            scratch: CompiledEvaluatorScratch::new(),
            library,
        })
    }

    /// Load a real SIMD evaluator from a compatible generated shared library.
    /// Supply the base function name without its ABI suffix. The library must
    /// be trusted and support the target CPU; missing entry points or loading
    /// failures return an error.
    pub fn load(
        path: impl AsRef<Path>,
        function_name: &str,
    ) -> Result<CompiledSimdRealEvaluator, String> {
        unsafe {
            let lib = match libloading::Library::new(path.as_ref()) {
                Ok(lib) => lib,
                Err(_) => libloading::Library::new(PathBuf::new().join("./").join(&path))
                    .map_err(|e| e.to_string())?,
            };
            warn_if_library_changed(path.as_ref());
            let library = LibrarySimdRealf64::try_new(std::sync::Arc::new(lib), |lib| {
                EvaluatorFunctionsSimdRealf64::new(lib, function_name)
            })?;

            Ok(CompiledSimdRealEvaluator {
                path: path.as_ref().to_path_buf(),
                fn_name: function_name.to_string(),
                buffer_len: (library.borrow_dependent().get_buffer_len)() as usize,
                scratch: CompiledEvaluatorScratch::new(),
                library,
            })
        }
    }

    /// Evaluate the compiled code with 4 double-precision floating point numbers.
    /// Each input/output slot contains four independent values. The slice lengths must
    /// equal `get_input_len()` and `get_output_len()`, respectively.
    ///
    /// # Panics
    /// Panics if either slice length differs from the compiled input/output dimension.
    #[inline(always)]
    pub fn evaluate(&mut self, args: &[wide::f64x4], out: &mut [wide::f64x4]) {
        Self::evaluate_parts(&self.library, self.buffer_len, &mut self.scratch, args, out);
    }

    /// Create working memory for [Self::evaluate_with] and [Self::evaluate_batch_with].
    pub fn new_scratch(&self) -> CompiledEvaluatorScratch<wide::f64x4> {
        CompiledEvaluatorScratch::with_buffer_len(self.buffer_len)
    }

    /// Evaluate the compiled code through a shared reference, using the working memory
    /// in `scratch`. Several threads can evaluate the same evaluator at the same time,
    /// each with its own scratch.
    ///
    /// # Panics
    /// Panics if either slice length differs from the compiled input/output dimension.
    #[inline(always)]
    pub fn evaluate_with(
        &self,
        scratch: &mut CompiledEvaluatorScratch<wide::f64x4>,
        args: &[wide::f64x4],
        out: &mut [wide::f64x4],
    ) {
        Self::evaluate_parts(&self.library, self.buffer_len, scratch, args, out);
    }

    #[inline(always)]
    fn evaluate_parts(
        library: &LibrarySimdRealf64,
        buffer_len: usize,
        scratch: &mut CompiledEvaluatorScratch<wide::f64x4>,
        args: &[wide::f64x4],
        out: &mut [wide::f64x4],
    ) {
        let functions = library.borrow_dependent();
        functions.dimensions.check_single(args.len(), out.len());
        let buffer = scratch.buffer(buffer_len);
        unsafe { (functions.eval)(args.as_ptr(), buffer, out.as_mut_ptr()) }
    }
}

unsafe impl Send for CompiledSimdRealEvaluator {}

impl std::fmt::Debug for CompiledSimdRealEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CompiledSimdRealEvaluator({})", self.fn_name)
    }
}

impl Clone for CompiledSimdRealEvaluator {
    fn clone(&self) -> Self {
        self.load_new_function(&self.fn_name).unwrap()
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for CompiledSimdRealEvaluator {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (&self.path, &self.fn_name).serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CompiledSimdRealEvaluator {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (file, fn_name) = <(PathBuf, String)>::deserialize(deserializer)?;
        CompiledSimdRealEvaluator::load(&file, &fn_name).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "bincode")]
impl bincode::Encode for CompiledSimdRealEvaluator {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> core::result::Result<(), bincode::error::EncodeError> {
        bincode::Encode::encode(&self.path, encoder)?;
        bincode::Encode::encode(&self.fn_name, encoder)
    }
}

#[cfg(feature = "bincode")]
bincode::impl_borrow_decode!(CompiledSimdRealEvaluator);
#[cfg(feature = "bincode")]
impl<Context> bincode::Decode<Context> for CompiledSimdRealEvaluator {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let file: PathBuf = bincode::Decode::decode(decoder)?;
        let fn_name: String = bincode::Decode::decode(decoder)?;
        CompiledSimdRealEvaluator::load(&file, &fn_name)
            .map_err(|e| bincode::error::DecodeError::OtherString(e))
    }
}

/// Evaluate 4 double-precision floating point numbers in parallel using SIMD instructions.
/// Make sure you add arguments such as `-march=native` to enable full SIMD support for your platform.
///
/// Failure to add this, may result in only two double-precision numbers being evaluated in parallel.
///
/// The compilation requires the `xsimd` C++ library to be installed.
impl CompiledNumber for Complex<wide::f64x4> {
    type Evaluator = CompiledSimdComplexEvaluator;
    type Settings = ();
    const SUFFIX: &'static str = "simd_complexf64";

    fn export_cpp<T: ExportNumber + Scalar>(
        eval: &ExpressionEvaluator<T>,
        function_name: &str,
        settings: ExportSettings,
    ) -> Result<String, String> {
        Ok(match settings.inline_asm {
            // assume AVX2 for X64
            InlineASM::X64 => eval.export_simd_str(function_name, settings, true, InlineASM::AVX2),
            InlineASM::AArch64 => {
                Err("X64 inline assembly not supported for SIMD f64x4: use AVX2".to_owned())?
            }
            asm @ InlineASM::AVX2 | asm @ InlineASM::None => {
                eval.export_simd_str(function_name, settings, true, asm)
            }
        })
    }

    fn get_default_compile_options() -> CompileOptions {
        CompileOptions::default()
    }
}

impl BatchEvaluator<Complex<f64>> for CompiledSimdComplexEvaluator {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[Complex<f64>],
        out: &mut [Complex<f64>],
    ) -> Result<(), String> {
        Self::evaluate_batch_parts(
            &self.library,
            self.buffer_len,
            &mut self.scratch,
            batch_size,
            params,
            out,
        )
    }
}

impl CompiledSimdComplexEvaluator {
    /// Evaluate a batch of `batch_size` rows through a shared reference, using the
    /// working memory in `scratch`, see [BatchEvaluator::evaluate_batch]. Several
    /// threads can evaluate the same evaluator at the same time, each with its own
    /// scratch.
    pub fn evaluate_batch_with(
        &self,
        scratch: &mut CompiledEvaluatorScratch<Complex<wide::f64x4>>,
        batch_size: usize,
        params: &[Complex<f64>],
        out: &mut [Complex<f64>],
    ) -> Result<(), String> {
        Self::evaluate_batch_parts(
            &self.library,
            self.buffer_len,
            scratch,
            batch_size,
            params,
            out,
        )
    }

    fn evaluate_batch_parts(
        library: &LibrarySimdComplexf64,
        buffer_len: usize,
        scratch: &mut CompiledEvaluatorScratch<Complex<wide::f64x4>>,
        batch_size: usize,
        params: &[Complex<f64>],
        out: &mut [Complex<f64>],
    ) -> Result<(), String> {
        library
            .borrow_dependent()
            .dimensions
            .check_batch(batch_size, params.len(), out.len())?;
        let n_params = library.borrow_dependent().dimensions.input_len;
        let n_out = library.borrow_dependent().dimensions.output_len;

        scratch.batch_input.resize(
            batch_size.div_ceil(4) * n_params,
            Complex::new(wide::f64x4::ZERO, wide::f64x4::ZERO),
        );

        for batch in 0..batch_size.div_ceil(4) {
            let dest = &mut scratch.batch_input[batch * n_params..(batch + 1) * n_params];
            let i = &params[batch * 4 * n_params..((batch + 1) * 4).min(batch_size) * n_params];
            if n_params == 0 {
                continue;
            }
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

        scratch.batch_output.resize(
            batch_size.div_ceil(4) * n_out,
            Complex::new(wide::f64x4::ZERO, wide::f64x4::ZERO),
        );

        let param_buffer = std::mem::take(&mut scratch.batch_input);
        let mut output_buffer = std::mem::take(&mut scratch.batch_output);

        for batch in 0..batch_size.div_ceil(4) {
            Self::evaluate_parts(
                library,
                buffer_len,
                scratch,
                &param_buffer[batch * n_params..(batch + 1) * n_params],
                &mut output_buffer[batch * n_out..(batch + 1) * n_out],
            );
        }

        for row in 0..batch_size {
            for column in 0..n_out {
                let value = &output_buffer[(row / 4) * n_out + column];
                out[row * n_out + column] =
                    Complex::new(value.re.as_array()[row % 4], value.im.as_array()[row % 4]);
            }
        }

        scratch.batch_input = param_buffer;
        scratch.batch_output = output_buffer;

        Ok(())
    }
}

/// Efficient evaluator using simd for compiled complex-valued functions.
pub struct CompiledSimdComplexEvaluator {
    path: PathBuf,
    fn_name: String,
    library: LibrarySimdComplexf64,
    buffer_len: usize,
    scratch: CompiledEvaluatorScratch<Complex<wide::f64x4>>,
}

impl EvaluatorLoader<Complex<wide::f64x4>> for CompiledSimdComplexEvaluator {
    fn load(path: impl AsRef<Path>, function_name: &str) -> Result<Self, String> {
        CompiledSimdComplexEvaluator::load_with_settings(path, function_name, ())
    }

    fn load_with_settings(
        path: impl AsRef<Path>,
        function_name: &str,
        _settings: (),
    ) -> Result<Self, String> {
        CompiledSimdComplexEvaluator::load(path, function_name)
    }
}

impl CompiledSimdComplexEvaluator {
    /// Number of scalar inputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_input_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.input_len
    }

    /// Number of scalar outputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_output_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.output_len
    }

    /// Load another complex SIMD function from the same shared library with
    /// independent working buffers. Supply the base name without its ABI suffix.
    pub fn load_new_function(
        &self,
        function_name: &str,
    ) -> Result<CompiledSimdComplexEvaluator, String> {
        let library = LibrarySimdComplexf64::try_new(self.library.borrow_owner().clone(), |lib| {
            EvaluatorFunctionsSimdComplexf64::new(lib, function_name)
        })?;

        Ok(CompiledSimdComplexEvaluator {
            path: self.path.clone(),
            fn_name: function_name.to_string(),
            buffer_len: unsafe { (library.borrow_dependent().get_buffer_len)() } as usize,
            scratch: CompiledEvaluatorScratch::new(),
            library,
        })
    }

    /// Load a complex SIMD evaluator from a compatible generated shared library.
    /// Supply the base function name without its ABI suffix. The library must
    /// be trusted and support the target CPU; missing entry points or loading
    /// failures return an error.
    pub fn load(
        path: impl AsRef<Path>,
        function_name: &str,
    ) -> Result<CompiledSimdComplexEvaluator, String> {
        unsafe {
            let lib = match libloading::Library::new(path.as_ref()) {
                Ok(lib) => lib,
                Err(_) => libloading::Library::new(PathBuf::new().join("./").join(&path))
                    .map_err(|e| e.to_string())?,
            };
            warn_if_library_changed(path.as_ref());
            let library = LibrarySimdComplexf64::try_new(std::sync::Arc::new(lib), |lib| {
                EvaluatorFunctionsSimdComplexf64::new(lib, function_name)
            })?;

            Ok(CompiledSimdComplexEvaluator {
                path: path.as_ref().to_path_buf(),
                fn_name: function_name.to_string(),
                buffer_len: (library.borrow_dependent().get_buffer_len)() as usize,
                scratch: CompiledEvaluatorScratch::new(),
                library,
            })
        }
    }

    /// Evaluate the compiled code with 4 double-precision floating point numbers.
    /// Each input/output slot contains four independent values. The slice lengths must
    /// equal `get_input_len()` and `get_output_len()`, respectively.
    ///
    /// # Panics
    /// Panics if either slice length differs from the compiled input/output dimension.
    #[inline(always)]
    pub fn evaluate(&mut self, args: &[Complex<wide::f64x4>], out: &mut [Complex<wide::f64x4>]) {
        Self::evaluate_parts(&self.library, self.buffer_len, &mut self.scratch, args, out);
    }

    /// Create working memory for [Self::evaluate_with] and [Self::evaluate_batch_with].
    pub fn new_scratch(&self) -> CompiledEvaluatorScratch<Complex<wide::f64x4>> {
        CompiledEvaluatorScratch::with_buffer_len(self.buffer_len)
    }

    /// Evaluate the compiled code through a shared reference, using the working memory
    /// in `scratch`. Several threads can evaluate the same evaluator at the same time,
    /// each with its own scratch.
    ///
    /// # Panics
    /// Panics if either slice length differs from the compiled input/output dimension.
    #[inline(always)]
    pub fn evaluate_with(
        &self,
        scratch: &mut CompiledEvaluatorScratch<Complex<wide::f64x4>>,
        args: &[Complex<wide::f64x4>],
        out: &mut [Complex<wide::f64x4>],
    ) {
        Self::evaluate_parts(&self.library, self.buffer_len, scratch, args, out);
    }

    #[inline(always)]
    fn evaluate_parts(
        library: &LibrarySimdComplexf64,
        buffer_len: usize,
        scratch: &mut CompiledEvaluatorScratch<Complex<wide::f64x4>>,
        args: &[Complex<wide::f64x4>],
        out: &mut [Complex<wide::f64x4>],
    ) {
        let functions = library.borrow_dependent();
        functions.dimensions.check_single(args.len(), out.len());
        let buffer = scratch.buffer(buffer_len);
        unsafe { (functions.eval)(args.as_ptr(), buffer, out.as_mut_ptr()) }
    }
}

unsafe impl Send for CompiledSimdComplexEvaluator {}

impl std::fmt::Debug for CompiledSimdComplexEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CompiledSimdComplexEvaluator({})", self.fn_name)
    }
}

impl Clone for CompiledSimdComplexEvaluator {
    fn clone(&self) -> Self {
        self.load_new_function(&self.fn_name).unwrap()
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for CompiledSimdComplexEvaluator {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (&self.path, &self.fn_name).serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CompiledSimdComplexEvaluator {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (file, fn_name) = <(PathBuf, String)>::deserialize(deserializer)?;
        CompiledSimdComplexEvaluator::load(&file, &fn_name).map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "bincode")]
impl bincode::Encode for CompiledSimdComplexEvaluator {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> core::result::Result<(), bincode::error::EncodeError> {
        bincode::Encode::encode(&self.path, encoder)?;
        bincode::Encode::encode(&self.fn_name, encoder)
    }
}

#[cfg(feature = "bincode")]
bincode::impl_borrow_decode!(CompiledSimdComplexEvaluator);
#[cfg(feature = "bincode")]
impl<Context> bincode::Decode<Context> for CompiledSimdComplexEvaluator {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let file: PathBuf = bincode::Decode::decode(decoder)?;
        let fn_name: String = bincode::Decode::decode(decoder)?;
        CompiledSimdComplexEvaluator::load(&file, &fn_name)
            .map_err(|e| bincode::error::DecodeError::OtherString(e))
    }
}

/// CUDA real number type.
pub struct CudaRealf64 {}

impl CompiledNumber for CudaRealf64 {
    type Evaluator = CompiledCudaRealEvaluator;
    type Settings = CudaLoadSettings;
    const SUFFIX: &'static str = "cuda_realf64";

    fn export_cpp<T: ExportNumber + Scalar>(
        eval: &ExpressionEvaluator<T>,
        function_name: &str,
        settings: ExportSettings,
    ) -> Result<String, String> {
        if !eval.stack.iter().all(|x| x.is_real()) {
            return Err(
                "Cannot create real evaluator with complex coefficients. Use Complex<f64>".into(),
            );
        }

        Ok(eval.export_cuda_str(function_name, settings, NumberClass::RealF64))
    }

    fn get_default_compile_options() -> CompileOptions {
        CompileOptions::cuda()
    }
}

/// CUDA complex number type.
pub struct CudaComplexf64 {}

impl CompiledNumber for CudaComplexf64 {
    type Evaluator = CompiledCudaComplexEvaluator;
    type Settings = CudaLoadSettings;
    const SUFFIX: &'static str = "cuda_complexf64";

    fn export_cpp<T: ExportNumber + Scalar>(
        eval: &ExpressionEvaluator<T>,
        function_name: &str,
        settings: ExportSettings,
    ) -> Result<String, String> {
        Ok(eval.export_cuda_str(function_name, settings, NumberClass::ComplexF64))
    }

    fn get_default_compile_options() -> CompileOptions {
        CompileOptions::cuda()
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for CompiledCudaRealEvaluator {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (&self.path, &self.fn_name, &self.settings).serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CompiledCudaRealEvaluator {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (file, fn_name, settings) =
            <(PathBuf, String, CudaLoadSettings)>::deserialize(deserializer)?;
        CompiledCudaRealEvaluator::load_with_settings(&file, &fn_name, settings)
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "bincode")]
impl bincode::Encode for CompiledCudaRealEvaluator {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> core::result::Result<(), bincode::error::EncodeError> {
        bincode::Encode::encode(&self.path, encoder)?;
        bincode::Encode::encode(&self.fn_name, encoder)?;
        bincode::Encode::encode(&self.settings, encoder)
    }
}

#[cfg(feature = "bincode")]
bincode::impl_borrow_decode!(CompiledCudaRealEvaluator);
#[cfg(feature = "bincode")]
impl<Context> bincode::Decode<Context> for CompiledCudaRealEvaluator {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let file: PathBuf = bincode::Decode::decode(decoder)?;
        let fn_name: String = bincode::Decode::decode(decoder)?;
        let settings: CudaLoadSettings = bincode::Decode::decode(decoder)?;
        CompiledCudaRealEvaluator::load(&file, &fn_name, settings)
            .map_err(|e| bincode::error::DecodeError::OtherString(e))
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for CompiledCudaComplexEvaluator {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (&self.path, &self.fn_name).serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CompiledCudaComplexEvaluator {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (file, fn_name, settings) =
            <(PathBuf, String, CudaLoadSettings)>::deserialize(deserializer)?;
        CompiledCudaComplexEvaluator::load(&file, &fn_name, settings)
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(feature = "bincode")]
impl bincode::Encode for CompiledCudaComplexEvaluator {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> core::result::Result<(), bincode::error::EncodeError> {
        bincode::Encode::encode(&self.path, encoder)?;
        bincode::Encode::encode(&self.fn_name, encoder)?;
        bincode::Encode::encode(&self.settings, encoder)
    }
}

#[cfg(feature = "bincode")]
bincode::impl_borrow_decode!(CompiledCudaComplexEvaluator);
#[cfg(feature = "bincode")]
impl<Context> bincode::Decode<Context> for CompiledCudaComplexEvaluator {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let file: PathBuf = bincode::Decode::decode(decoder)?;
        let fn_name: String = bincode::Decode::decode(decoder)?;
        let settings: CudaLoadSettings = bincode::Decode::decode(decoder)?;
        CompiledCudaComplexEvaluator::load(&file, &fn_name, settings)
            .map_err(|e| bincode::error::DecodeError::OtherString(e))
    }
}

/// Efficient evaluator using CUDA for compiled real-valued functions.
pub struct CompiledCudaRealEvaluator {
    path: PathBuf,
    fn_name: String,
    library: LibraryCudaRealf64,
    settings: CudaLoadSettings,
    data: *const CudaEvaluationData,
}

impl EvaluatorLoader<CudaRealf64> for CompiledCudaRealEvaluator {
    fn load(path: impl AsRef<Path>, function_name: &str) -> Result<Self, String> {
        CompiledCudaRealEvaluator::load_with_settings(
            path,
            function_name,
            CudaLoadSettings::default(),
        )
    }

    fn load_with_settings(
        path: impl AsRef<Path>,
        function_name: &str,
        settings: CudaLoadSettings,
    ) -> Result<Self, String> {
        CompiledCudaRealEvaluator::load(path, function_name, settings)
    }
}

impl BatchEvaluator<f64> for CompiledCudaRealEvaluator {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[f64],
        out: &mut [f64],
    ) -> Result<(), String> {
        if self.settings.number_of_evaluations != batch_size {
            return Err(format!(
                "Number of CUDA evaluations {} does not equal batch size {}",
                self.settings.number_of_evaluations, batch_size
            ));
        }

        self.evaluate(params, out)
    }
}

impl CompiledCudaRealEvaluator {
    /// Number of scalar inputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_input_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.input_len
    }

    /// Number of scalar outputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_output_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.output_len
    }

    /// Load another real CUDA function from the same library, using the current
    /// batch and block settings and allocating its own device buffers.
    /// Supply the base name without its ABI suffix.
    pub fn load_new_function(
        &self,
        function_name: &str,
    ) -> Result<CompiledCudaRealEvaluator, String> {
        let library = LibraryCudaRealf64::try_new(self.library.borrow_owner().clone(), |lib| {
            EvaluatorFunctionsCudaRealf64::new(lib, function_name)
        })?;
        let data = unsafe {
            let data = (library.borrow_dependent().init_data)(
                self.settings.number_of_evaluations,
                self.settings.block_size,
            );
            (*data).check_for_error()?;
            data
        };

        Ok(CompiledCudaRealEvaluator {
            path: self.path.clone(),
            fn_name: function_name.to_string(),
            library,
            settings: self.settings.clone(),
            data,
        })
    }

    /// Load a real CUDA evaluator and allocate device buffers according to
    /// `settings`. Supply a trusted generated library and the base function name
    /// without its ABI suffix. Loading, missing entry points, and CUDA allocation
    /// failures return an error.
    pub fn load(
        path: impl AsRef<Path>,
        function_name: &str,
        settings: CudaLoadSettings,
    ) -> Result<CompiledCudaRealEvaluator, String> {
        unsafe {
            let lib = match libloading::Library::new(path.as_ref()) {
                Ok(lib) => lib,
                Err(_) => libloading::Library::new(PathBuf::new().join("./").join(&path))
                    .map_err(|e| e.to_string())?,
            };
            warn_if_library_changed(path.as_ref());
            let library = LibraryCudaRealf64::try_new(std::sync::Arc::new(lib), |lib| {
                EvaluatorFunctionsCudaRealf64::new(lib, function_name)
            })?;

            let data = (library.borrow_dependent().init_data)(
                settings.number_of_evaluations,
                settings.block_size,
            );
            (*data).check_for_error()?;

            Ok(CompiledCudaRealEvaluator {
                path: path.as_ref().to_path_buf(),
                fn_name: function_name.to_string(),
                library,
                settings,
                data,
            })
        }
    }

    /// Evaluate the compiled code with double-precision floating point numbers.
    /// The `args` must be of length `number_of_evaluations * input`, where `input` is the number of inputs to the function.
    /// The `out` must be of length `number_of_evaluations * output`,
    /// where `output` is the number of outputs of the function.
    #[inline(always)]
    pub fn evaluate(&mut self, args: &[f64], out: &mut [f64]) -> Result<(), String> {
        unsafe {
            if args.len() != (*self.data).in_dimension * (*self.data).n {
                return Err(format!(
                    "CUDA args length (={}) does not match the expected input dimension (={}*{}).",
                    args.len(),
                    (*self.data).in_dimension,
                    (*self.data).n
                ));
            }
            if out.len() != (*self.data).out_dimension * (*self.data).n {
                return Err(format!(
                    "CUDA out length (={}) does not match the expected output dimension (={}*{}).",
                    out.len(),
                    (*self.data).out_dimension,
                    (*self.data).n
                ));
            }
            (self.library.borrow_dependent().eval)(args.as_ptr(), out.as_mut_ptr(), self.data);
            (*self.data).check_for_error()?;
        }
        Ok(())
    }
}

/// Efficient evaluator using CUDA for compiled complex-valued functions.
pub struct CompiledCudaComplexEvaluator {
    path: PathBuf,
    fn_name: String,
    library: LibraryCudaComplexf64,
    settings: CudaLoadSettings,
    data: *const CudaEvaluationData,
}

impl EvaluatorLoader<CudaComplexf64> for CompiledCudaComplexEvaluator {
    fn load(path: impl AsRef<Path>, function_name: &str) -> Result<Self, String> {
        CompiledCudaComplexEvaluator::load_with_settings(
            path,
            function_name,
            CudaLoadSettings::default(),
        )
    }

    fn load_with_settings(
        path: impl AsRef<Path>,
        function_name: &str,
        settings: CudaLoadSettings,
    ) -> Result<Self, String> {
        CompiledCudaComplexEvaluator::load(path, function_name, settings)
    }
}

impl BatchEvaluator<Complex<f64>> for CompiledCudaComplexEvaluator {
    fn evaluate_batch(
        &mut self,
        batch_size: usize,
        params: &[Complex<f64>],
        out: &mut [Complex<f64>],
    ) -> Result<(), String> {
        if self.settings.number_of_evaluations != batch_size {
            return Err(format!(
                "Number of CUDA evaluations {} does not equal batch size {}",
                self.settings.number_of_evaluations, batch_size
            ));
        }

        self.evaluate(params, out)
    }
}

impl CompiledCudaComplexEvaluator {
    /// Number of scalar inputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_input_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.input_len
    }

    /// Number of scalar outputs per evaluation (independent of SIMD width or CUDA batch size).
    pub fn get_output_len(&self) -> usize {
        self.library.borrow_dependent().dimensions.output_len
    }

    /// Load another complex CUDA function from the same library, using the current
    /// batch and block settings and allocating its own device buffers.
    /// Supply the base name without its ABI suffix.
    pub fn load_new_function(
        &self,
        function_name: &str,
    ) -> Result<CompiledCudaComplexEvaluator, String> {
        let library = LibraryCudaComplexf64::try_new(self.library.borrow_owner().clone(), |lib| {
            EvaluatorFunctionsCudaComplexf64::new(lib, function_name)
        })?;

        let data = unsafe {
            let data = (library.borrow_dependent().init_data)(
                self.settings.number_of_evaluations,
                self.settings.block_size,
            );
            (*data).check_for_error()?;
            data
        };
        Ok(CompiledCudaComplexEvaluator {
            path: self.path.clone(),
            fn_name: function_name.to_string(),
            library,
            settings: self.settings.clone(),
            data,
        })
    }

    /// Load a complex CUDA evaluator and allocate device buffers according to
    /// `settings`. Supply a trusted generated library and the base function name
    /// without its ABI suffix. Loading, missing entry points, and CUDA allocation
    /// failures return an error.
    pub fn load(
        path: impl AsRef<Path>,
        function_name: &str,
        settings: CudaLoadSettings,
    ) -> Result<CompiledCudaComplexEvaluator, String> {
        unsafe {
            let lib = match libloading::Library::new(path.as_ref()) {
                Ok(lib) => lib,
                Err(_) => libloading::Library::new(PathBuf::new().join("./").join(&path))
                    .map_err(|e| e.to_string())?,
            };
            warn_if_library_changed(path.as_ref());
            let library = LibraryCudaComplexf64::try_new(std::sync::Arc::new(lib), |lib| {
                EvaluatorFunctionsCudaComplexf64::new(lib, function_name)
            })?;

            let data = (library.borrow_dependent().init_data)(
                settings.number_of_evaluations,
                settings.block_size,
            );
            (*data).check_for_error()?;

            Ok(CompiledCudaComplexEvaluator {
                path: path.as_ref().to_path_buf(),
                fn_name: function_name.to_string(),
                library,
                settings,
                data,
            })
        }
    }

    /// Evaluate the compiled code with complex numbers.
    /// The `args` must be of length `number_of_evaluations * input`, where `input` is the number of inputs to the function.
    /// The `out` must be of length `number_of_evaluations * output`,
    /// where `output` is the number of outputs of the function.
    #[inline(always)]
    pub fn evaluate(
        &mut self,
        args: &[Complex<f64>],
        out: &mut [Complex<f64>],
    ) -> Result<(), String> {
        unsafe {
            if args.len() != (*self.data).in_dimension * (*self.data).n {
                return Err(format!(
                    "CUDA args length (={}) does not match the expected input dimension (={}*{}).",
                    args.len(),
                    (*self.data).in_dimension,
                    (*self.data).n
                ));
            }
            if out.len() != (*self.data).out_dimension * (*self.data).n {
                return Err(format!(
                    "CUDA out length (={}) does not match the expected output dimension (={}*{}).",
                    out.len(),
                    (*self.data).out_dimension,
                    (*self.data).n
                ));
            }
            (self.library.borrow_dependent().eval)(args.as_ptr(), out.as_mut_ptr(), self.data);
            (*self.data).check_for_error()?;
        }
        Ok(())
    }
}

unsafe impl Send for CompiledCudaRealEvaluator {}
unsafe impl Send for CompiledCudaComplexEvaluator {}
unsafe impl Sync for CompiledCudaRealEvaluator {}
unsafe impl Sync for CompiledCudaComplexEvaluator {}

impl std::fmt::Debug for CompiledCudaRealEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CompiledCudaRealEvaluator({})", self.fn_name)
    }
}

impl Drop for CompiledCudaRealEvaluator {
    fn drop(&mut self) {
        unsafe {
            let result = (self.library.borrow_dependent().destroy_data)(self.data);
            if result != 0 {
                error!("Warning: failed to free CUDA memory: {}", result);
            }
        }
    }
}

impl Clone for CompiledCudaRealEvaluator {
    fn clone(&self) -> Self {
        self.load_new_function(&self.fn_name).unwrap()
    }
}

impl std::fmt::Debug for CompiledCudaComplexEvaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CompiledCudaComplexEvaluator({})", self.fn_name)
    }
}

impl Drop for CompiledCudaComplexEvaluator {
    fn drop(&mut self) {
        unsafe {
            let result = (self.library.borrow_dependent().destroy_data)(self.data);
            if result != 0 {
                error!("Warning: failed to free CUDA memory: {}", result);
            }
        }
    }
}

impl Clone for CompiledCudaComplexEvaluator {
    fn clone(&self) -> Self {
        self.load_new_function(&self.fn_name).unwrap()
    }
}

/// Options for compiling exported code.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "bincode", derive(bincode::Encode, bincode::Decode))]
#[derive(Clone)]
pub struct CompileOptions {
    pub(crate) optimization_level: usize,
    pub(crate) fast_math: bool,
    pub(crate) unsafe_math: bool,
    /// Compile for the native architecture.
    pub(crate) native: bool,
    pub(crate) compiler: String,
    /// Arguments for the compiler call. Arguments with spaces
    /// must be split into a separate strings.
    ///
    /// For CUDA, the argument `-x cu` is required.
    pub(crate) args: Vec<String>,
}

impl Default for CompileOptions {
    /// Default compile options.
    fn default() -> Self {
        CompileOptions {
            optimization_level: 3,
            fast_math: true,
            unsafe_math: true,
            native: true,
            compiler: "g++".to_string(),
            args: vec![],
        }
    }
}

impl CompileOptions {
    /// Create compile options with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the compiler to `nvcc`.
    pub fn cuda() -> Self {
        CompileOptions {
            optimization_level: 3,
            fast_math: false,
            unsafe_math: false,
            native: false,
            compiler: "nvcc".to_string(),
            args: vec![],
        }
    }

    /// Set the compiler optimization level.
    pub fn optimization_level(mut self, optimization_level: usize) -> Self {
        self.optimization_level = optimization_level;
        self
    }

    /// Enable or disable fast-math compiler flags.
    pub fn fast_math(mut self, fast_math: bool) -> Self {
        self.fast_math = fast_math;
        self
    }

    /// Enable or disable unsafe-math compiler flags.
    pub fn unsafe_math(mut self, unsafe_math: bool) -> Self {
        self.unsafe_math = unsafe_math;
        self
    }

    /// Enable or disable native architecture compiler flags.
    pub fn native(mut self, native: bool) -> Self {
        self.native = native;
        self
    }

    /// Set the compiler executable.
    pub fn compiler(mut self, compiler: impl Into<String>) -> Self {
        self.compiler = compiler.into();
        self
    }

    /// Replace the extra compiler arguments.
    pub fn args(mut self, args: Vec<String>) -> Self {
        self.args = args;
        self
    }

    /// Append an extra compiler argument.
    pub fn arg(mut self, arg: impl Into<String>) -> Self {
        self.args.push(arg.into());
        self
    }
}

impl ToString for CompileOptions {
    /// Convert the compilation options to the string that would be used
    /// in the compiler call.
    fn to_string(&self) -> String {
        let mut s = self.compiler.clone();

        s += &format!(" -shared -O{}", self.optimization_level);

        let nvcc = self.compiler.contains("nvcc");

        if !nvcc {
            s += " -fPIC";
        } else {
            // order is important here for nvcc
            s += " -Xcompiler -fPIC -x cu";
        }

        if self.fast_math && !nvcc {
            s += " -ffast-math";
        }
        if self.unsafe_math && !nvcc {
            s += " -funsafe-math-optimizations";
        }
        if self.native && !nvcc {
            s += " -march=native";
        }
        for arg in &self.args {
            s += " ";
            s += arg;
        }
        s
    }
}

impl<T: CompiledNumber> ExportedCode<T> {
    /// Create a new exported code object from a source file and function name.
    pub fn new(source_path: impl AsRef<Path>, function_name: String) -> Self {
        ExportedCode {
            path: source_path.as_ref().to_path_buf(),
            function_name,
            _phantom: std::marker::PhantomData,
        }
    }

    /// Compile the code to a shared library.
    ///
    /// For CUDA, you may have to specify `-code=sm_XY` for your architecture `XY` in the compiler flags to prevent a potentially long
    /// JIT compilation upon the first evaluation.
    pub fn compile(
        &self,
        out: impl AsRef<Path>,
        options: CompileOptions,
    ) -> Result<CompiledCode<T>, std::io::Error> {
        let mut builder = std::process::Command::new(&options.compiler);
        builder
            .arg("-shared")
            .arg(format!("-O{}", options.optimization_level));

        if !options.compiler.contains("nvcc") {
            builder.arg("-fPIC");
        } else {
            // order is important here for nvcc
            builder.arg("-Xcompiler");
            builder.arg("-fPIC");
            builder.arg("-x");
            builder.arg("cu");
        }
        if options.fast_math && !options.compiler.contains("nvcc") {
            builder.arg("-ffast-math");
        }
        if options.unsafe_math && !options.compiler.contains("nvcc") {
            builder.arg("-funsafe-math-optimizations");
        }

        if options.native && !options.compiler.contains("nvcc") {
            builder.arg("-march=native");
        }

        for c in &options.args {
            builder.arg(c);
        }

        let r = builder
            .arg("-o")
            .arg(out.as_ref())
            .arg(&self.path)
            .output()?;

        if !r.status.success() {
            return Err(std::io::Error::other(format!(
                "Could not compile code: {} {}\n{}",
                builder.get_program().to_string_lossy(),
                builder
                    .get_args()
                    .map(|arg| arg.to_string_lossy().to_string())
                    .collect::<Vec<_>>()
                    .join(" "),
                String::from_utf8_lossy(&r.stderr)
            )));
        }

        Ok(CompiledCode {
            path: out.as_ref().to_path_buf(),
            function_name: self.function_name.clone(),
            _phantom: std::marker::PhantomData,
        })
    }
}

/// The inline assembly mode used to generate fast
/// assembly instructions for mathematical operations.
/// Set to `None` to disable inline assembly.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum InlineASM {
    /// Use instructions suitable for x86_64 machines.
    X64,
    /// Use instructions suitable for x86_64 machines with AVX2 support.
    AVX2,
    /// Use instructions suitable for ARM64 machines.
    AArch64,
    /// Do not generate inline assembly.
    None,
}

impl Default for InlineASM {
    /// Set the assembly mode suitable for the current
    /// architecture.
    fn default() -> Self {
        if cfg!(target_arch = "x86_64") {
            InlineASM::X64
        } else if cfg!(target_arch = "aarch64") {
            InlineASM::AArch64
        } else {
            InlineASM::None
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "native_code_generation"))]
mod callback_context_tests {
    use crate::{
        atom::{Atom, AtomCore, EvaluationInfo},
        domains::float::Complex,
        evaluate::{EvaluationDomain, JITCompilationSettings, JITCompiledNumber},
        function, symbol,
    };
    use std::{
        collections::BTreeSet,
        sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        },
    };

    static NEXT: AtomicUsize = AtomicUsize::new(1);
    type Calls = Arc<Mutex<BTreeSet<usize>>>;
    struct Workspace {
        id: usize,
        calls: Calls,
    }
    impl Workspace {
        fn new(calls: Calls) -> Self {
            Self {
                id: NEXT.fetch_add(1, Ordering::Relaxed),
                calls,
            }
        }
        fn call<T: Clone>(&self, args: &[T]) -> T {
            self.calls.lock().unwrap().insert(self.id);
            args[0].clone()
        }
    }
    impl Clone for Workspace {
        fn clone(&self) -> Self {
            Self::new(self.calls.clone())
        }
    }
    fn callback<T: Clone>(calls: Calls) -> impl Fn(&[T]) -> T + Clone + Send + Sync {
        let workspace = Workspace::new(calls);
        move |args| workspace.call(args)
    }
    fn settings(threads: bool) -> JITCompilationSettings {
        JITCompilationSettings::default()
            .optimization_level(2)
            .direct_translation(true)
            .with_option("use_threads", if threads { "true" } else { "false" })
    }

    fn cloned_domain<T>(value: T)
    where
        T: JITCompiledNumber
            + EvaluationDomain
            + Clone
            + Default
            + PartialEq
            + std::fmt::Debug
            + Send
            + Sync
            + 'static,
    {
        let calls = Calls::default();
        let f = symbol!(
            &format!("jit_clone_domain_{}", NEXT.fetch_add(1, Ordering::Relaxed)),
            eval = EvaluationInfo::new().register(callback::<T>(calls.clone()))
        );
        let x = Atom::var(symbol!("jit_clone_domain_x"));
        let exact = function!(f, &x).evaluator(&[x]).build().unwrap();
        for threads in [false, true] {
            let original = exact.jit_compile::<T>(settings(threads)).unwrap();
            let mut a = original.clone();
            let mut b = original.clone();
            drop(original);
            calls.lock().unwrap().clear();
            let mut output = [T::default()];
            a.evaluate(std::slice::from_ref(&value), &mut output);
            assert_eq!(output[0], value);
            b.evaluate(std::slice::from_ref(&value), &mut output);
            assert_eq!(output[0], value);
            assert_eq!(calls.lock().unwrap().len(), 2);
            // More than one SIMD-aligned chunk and a non-aligned tail, including
            // the public native packed-domain path for SIMD number types.
            calls.lock().unwrap().clear();
            let input = vec![value.clone(); 1031];
            let mut output = vec![T::default(); input.len()];
            a.batch_evaluate(&input, &mut output, input.len());
            assert!(output.iter().all(|v| *v == value));
            b.batch_evaluate(&input, &mut output, input.len());
            assert!(output.iter().all(|v| *v == value));
            assert_eq!(calls.lock().unwrap().len(), 2);
        }
    }

    #[test]
    fn cloned_callbacks_use_independent_environments() {
        cloned_domain(3.25f64);
        cloned_domain(Complex::new(3.25, -0.125));
        cloned_domain(wide::f64x4::from([1., 2., 3., 4.]));
    }

    #[test]
    fn nested_compiled_callback_restores_outer_registry() {
        let calls = Calls::default();
        let leaf = symbol!(
            "jit_nested_leaf",
            eval = EvaluationInfo::new().register(callback::<f64>(calls.clone()))
        );
        let x = Atom::var(symbol!("jit_nested_x"));
        let inner = function!(leaf, &x)
            .evaluator(std::slice::from_ref(&x))
            .build()
            .unwrap()
            .jit_compile::<f64>(settings(false))
            .unwrap();
        let nested = symbol!(
            "jit_nested_compiled",
            eval = EvaluationInfo::new().register(f64::into_external_function(inner))
        );
        let expression = function!(nested, &x) + function!(leaf, &x) + function!(leaf, &x + 1);
        let original = expression
            .evaluator(&[x])
            .build()
            .unwrap()
            .jit_compile::<f64>(settings(false))
            .unwrap();
        let mut a = original.clone();
        let mut b = original.clone();
        drop(original);
        calls.lock().unwrap().clear();
        let mut output = [0.];
        a.evaluate(&[3.], &mut output);
        assert_eq!(output, [10.]);
        b.evaluate(&[3.], &mut output);
        assert_eq!(output, [10.]);
        assert_eq!(calls.lock().unwrap().len(), 4);
    }
}
