//! Translation of evaluators to WebAssembly modules with symjit-wasm.
//!
//! An evaluator becomes a single [WasmJITModule]. The non-inlined function bodies that it
//! calls (directly or through other bodies) are compiled first and become applets of
//! symjit-wasm: functions of the module of their caller. The registered implementations of
//! external functions become sliced functions: Rust closures that the module calls through
//! the function table of the Symbolica instance that compiled it, with their arguments in its
//! memory. Such a module is *shared*: it runs beside that instance (see [WasmJITModule]). The
//! module interface is described in the documentation of symjit-wasm (`docs/WASM.md`).
use super::*;
use ::symjit_wasm as sj;
use sj::{Composer, Storage};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use translate::{apply_settings, translate_to_symjit};

#[allow(clippy::duplicate_mod)] // shared with the native backend
#[path = "translate.rs"]
mod translate;

#[cfg(symbolica_jit_wasm)]
mod host;
#[cfg(symbolica_jit_wasm)]
mod runtime;
#[cfg(test)]
mod tests;

#[cfg(symbolica_jit_wasm)]
pub use runtime::*;

/// Never install the emscripten host of the WebAssembly JIT (see `host/emscripten.rs`), for
/// example because JavaScript may not evaluate code from strings.
#[cfg(symbolica_jit_wasm_emscripten)]
#[cfg_attr(not(feature = "python_api"), allow(unused_imports))] // Used by the Python API.
pub(crate) use host::disable_host as disable_wasm_jit_host;

/// The largest function body, in bytes, that the WebAssembly JavaScript API accepts.
/// Evaluators that need a larger function cannot be compiled to WebAssembly.
pub const WASM_JIT_MAX_FUNCTION_SIZE: usize = 7_654_321;

mod private {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for crate::domains::float::Complex<f64> {}
}

/// A number type that WebAssembly JIT modules compute with: [f64] or [`Complex<f64>`].
pub trait WasmJITNumber: EvaluationDomain + Clone + private::Sealed {
    /// Whether the values are complex. A complex value occupies two consecutive `f64`
    /// values (real and imaginary part) in the memory of a module.
    const COMPLEX: bool;

    /// The real and imaginary part of the value.
    #[doc(hidden)]
    fn to_parts(&self) -> (f64, f64);

    /// The value with real part `re` and, if it is complex, imaginary part `im`.
    #[doc(hidden)]
    fn from_parts(re: f64, im: f64) -> Self;

    /// Add the registered implementation `imp` to `defuns` as the sliced function `name`. A
    /// panic of the implementation is caught: the result is NaN and `panicked` is set.
    #[doc(hidden)]
    fn add_callback(
        defuns: &mut sj::Defuns,
        name: &str,
        imp: Box<dyn ExternalFunction<Self>>,
        panicked: Arc<AtomicBool>,
    ) -> Result<(), String>;
}

/// Call `imp` on `args`; if it panics, set `panicked` and return `nan`. A panic must not
/// unwind through the frames of a WebAssembly module.
fn call_catching<T>(imp: &dyn ExternalFunction<T>, args: &[T], panicked: &AtomicBool, nan: T) -> T {
    catch_unwind(AssertUnwindSafe(|| imp(args))).unwrap_or_else(|_| {
        panicked.store(true, Ordering::Relaxed);
        nan
    })
}

impl WasmJITNumber for f64 {
    const COMPLEX: bool = false;

    fn to_parts(&self) -> (f64, f64) {
        (*self, 0.)
    }

    fn from_parts(re: f64, _im: f64) -> Self {
        re
    }

    fn add_callback(
        defuns: &mut sj::Defuns,
        name: &str,
        imp: Box<dyn ExternalFunction<Self>>,
        panicked: Arc<AtomicBool>,
    ) -> Result<(), String> {
        defuns
            .add_sliced_func::<f64>(
                name,
                Box::new(move |args: &[f64]| call_catching(&*imp, args, &panicked, f64::NAN)),
            )
            .map_err(|e| e.to_string())
    }
}

impl WasmJITNumber for Complex<f64> {
    const COMPLEX: bool = true;

    fn to_parts(&self) -> (f64, f64) {
        (self.re, self.im)
    }

    fn from_parts(re: f64, im: f64) -> Self {
        Complex::new(re, im)
    }

    fn add_callback(
        defuns: &mut sj::Defuns,
        name: &str,
        imp: Box<dyn ExternalFunction<Self>>,
        panicked: Arc<AtomicBool>,
    ) -> Result<(), String> {
        let closure = move |args: &[sj::Complex<f64>]| {
            // SAFETY: both complex types are `repr(C)` structs of a real and an imaginary `f64`.
            let args = unsafe {
                std::slice::from_raw_parts(args.as_ptr().cast::<Complex<f64>>(), args.len())
            };
            let nan = Complex::new(f64::NAN, f64::NAN);
            let z = call_catching(&*imp, args, &panicked, nan);
            sj::Complex::new(z.re, z.im)
        };
        defuns
            .add_sliced_func::<sj::Complex<f64>>(name, Box::new(closure))
            .map_err(|e| e.to_string())
    }
}

/// The calling shape of the `run` export of a WebAssembly JIT module, which is called as
/// `run(mem, 0, 0, params)`: it reads the inputs at the byte offset `params` and writes the
/// outputs at the start of the model memory at the byte offset `mem`. All counts are in
/// `f64` values: a complex value counts twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WasmJITShape {
    /// The number of `f64` input values.
    pub params: usize,
    /// The number of `f64` output values, at the start of the model memory.
    pub outputs: usize,
    /// The size of the model memory in `f64` values.
    pub memory: usize,
    /// Whether the module computes with complex values.
    pub complex: bool,
}

/// The WebAssembly module of an evaluator, with the non-inlined function bodies that it calls
/// as functions of the module.
///
/// A module that calls registered implementations of external functions is *shared* (see
/// [is_shared](Self::is_shared)): it calls them through the function table of the Symbolica
/// instance that compiled it, with addresses in its memory, so it can only be made by a
/// WebAssembly build of Symbolica and only runs beside that instance. It imports `memory`
/// and `__indirect_function_table` from the import module `"symjit"`, has no memory of its
/// own, and exports the globals `__stack_pointer`, `__stack_limit` and `__stack_size`: the
/// host allocates a stack of [stack_size](Self::stack_size) bytes in the instance's memory,
/// sets the first two, and restores the stack pointer after every call. The implementations
/// are owned by this value, which must outlive the instances of the module.
#[derive(Clone)]
pub struct WasmJITModule {
    /// The sealed application: its module, and the functions that the module calls.
    applet: sj::Applet,
    ir: Vec<u8>,
    shape: WasmJITShape,
    stack_size: Option<usize>,
    /// Set when a registered implementation panicked.
    panicked: Arc<AtomicBool>,
}

impl std::fmt::Debug for WasmJITModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmJITModule")
            .field("wasm_len", &self.applet.wasm.len())
            .field("shape", &self.shape)
            .field("stack_size", &self.stack_size)
            .finish_non_exhaustive()
    }
}

impl WasmJITModule {
    /// The bytes of the WebAssembly module.
    pub fn wasm(&self) -> &[u8] {
        &self.applet.wasm
    }

    /// The serialized SymJIT application from which the module was generated.
    pub fn ir(&self) -> &[u8] {
        &self.ir
    }

    /// The calling shape of the `run` export.
    pub fn shape(&self) -> WasmJITShape {
        self.shape
    }

    /// Whether the module calls registered implementations of external functions, and so
    /// runs in the memory of the Symbolica instance that compiled it.
    pub fn is_shared(&self) -> bool {
        self.stack_size.is_some()
    }

    /// The size in bytes of the stack of a shared module, or `None` if the module is not
    /// shared and has a memory of its own.
    pub fn stack_size(&self) -> Option<usize> {
        self.stack_size
    }

    /// Load the serialized SymJIT application of this module, with the functions that it
    /// calls.
    #[allow(dead_code)] // Used by tests.
    pub(crate) fn load_application(&self) -> Result<sj::Application, String> {
        sj::Application::load(&mut self.ir.as_slice(), &self.applet.config)
            .map_err(|e| format!("Could not load the SymJIT application: {e}"))
    }

    /// Return whether a registered implementation panicked since the last call, and reset
    /// the flag.
    #[allow(dead_code)] // Used by the WebAssembly host.
    pub(crate) fn take_panic(&self) -> bool {
        self.panicked.swap(false, Ordering::Relaxed)
    }

    /// Record a panic of a registered implementation.
    #[allow(dead_code)] // Used by the WebAssembly host.
    pub(crate) fn record_panic(&self) {
        self.panicked.store(true, Ordering::Relaxed);
    }
}

impl ExpressionEvaluator<Complex<Rational>> {
    /// Translate the evaluator to a WebAssembly module with symjit-wasm, for evaluation with
    /// values of type `T` ([f64] or [`Complex<f64>`]).
    ///
    /// Registered constants are evaluated in double precision. A non-inlined function body
    /// must have one output. An evaluator that calls registered implementations of external
    /// functions can only be translated in a WebAssembly build, and its module only runs
    /// beside the Symbolica instance (see [WasmJITModule]). Otherwise, or if the code of the
    /// module exceeds [WASM_JIT_MAX_FUNCTION_SIZE] bytes, an error is returned.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use symbolica::prelude::*;
    /// let module = parse!("x^2 + y")
    ///     .evaluator(&[parse!("x"), parse!("y")])
    ///     .build()
    ///     .unwrap()
    ///     .export_wasm_module::<f64>(JITCompilationSettings::default())
    ///     .unwrap();
    /// assert_eq!(&module.wasm()[..4], b"\0asm");
    /// assert_eq!(module.shape().params, 2);
    /// assert_eq!(module.shape().outputs, 1);
    /// ```
    pub fn export_wasm_module<T: WasmJITNumber>(
        &self,
        settings: JITCompilationSettings,
    ) -> Result<WasmJITModule, String> {
        let input = self.jit_input::<T>(|value| Ok(value.to_parts()))?;
        compile_program(&input, &settings)
    }
}

impl<T: WasmJITNumber> ExpressionEvaluator<T> {
    /// Translate the evaluator to a WebAssembly module with symjit-wasm.
    ///
    /// A non-inlined function body must have one output. An evaluator that calls registered
    /// implementations of external functions can only be translated in a WebAssembly build,
    /// and its module only runs beside the Symbolica instance (see [WasmJITModule]).
    /// Otherwise, or if the code of the module exceeds [WASM_JIT_MAX_FUNCTION_SIZE] bytes, an
    /// error is returned.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use symbolica::prelude::*;
    /// let module = parse!("x^2 + y")
    ///     .evaluator(&[parse!("x"), parse!("y")])
    ///     .build()
    ///     .unwrap()
    ///     .map_coeff(&|x| Complex::new(x.re.to_f64(), x.im.to_f64()))
    ///     .export_wasm_module(JITCompilationSettings::default())
    ///     .unwrap();
    /// let shape = module.shape();
    /// assert!(shape.complex);
    /// assert_eq!((shape.params, shape.outputs), (4, 2));
    /// ```
    pub fn export_wasm_module(
        &self,
        settings: JITCompilationSettings,
    ) -> Result<WasmJITModule, String> {
        let input = self.jit_input_numeric(|value| Ok(value.to_parts()))?;
        compile_program(&input, &settings)
    }
}

/// How a translated call of an external function is implemented.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExternalKind {
    /// Replaced by a constant.
    Constant,
    /// A built-in function that symjit-wasm implements.
    Builtin,
    /// A registered implementation, called as a sliced function.
    Callback,
    /// A non-inlined function body, compiled to an applet.
    Body,
}

impl ExternalKind {
    fn of<T>(f: &ExternalFunctionContainer<T>) -> Self {
        if f.constant_index.is_some() {
            ExternalKind::Constant
        } else if f.body.is_some() {
            ExternalKind::Body
        } else if f.symbol.is_builtin() && f.symbol.get_evaluation_info().is_none() {
            ExternalKind::Builtin
        } else {
            ExternalKind::Callback
        }
    }

    fn is_user_function(self) -> bool {
        matches!(self, ExternalKind::Callback | ExternalKind::Body)
    }
}

/// Whether `symbol` is a built-in function of the instruction set, which symjit-wasm
/// translates itself.
fn is_builtin_function(symbol: crate::atom::Symbol) -> bool {
    use crate::atom::Symbol;
    [
        Symbol::EXP,
        Symbol::LOG,
        Symbol::SIN,
        Symbol::COS,
        Symbol::SQRT,
        Symbol::ABS,
        Symbol::CONJ,
    ]
    .contains(&symbol)
}

/// The SymJIT name of the external function with index `index`: its export name with every
/// character other than an ASCII letter or digit replaced by `_`, prefixed with the index. The
/// prefix keeps the names unique after the replacement, and distinct from the operators of
/// symjit-wasm (`abs`, `floor`, `min`, ...), which cannot be user functions.
fn user_function_name(index: usize, export_name: &str) -> String {
    let mut name = format!("ext{index}_");
    name.extend(
        export_name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .take(48),
    );
    name
}

/// Resolves the function calls of instruction streams to built-in functions and user
/// functions (sliced functions and applets).
struct CallResolver<'a, T> {
    functions: &'a [ExternalFunctionContainer<T>],
    kinds: Vec<ExternalKind>,
    names: Vec<String>,
}

impl<'a, T> CallResolver<'a, T> {
    fn new(functions: &'a [ExternalFunctionContainer<T>]) -> Self {
        CallResolver {
            functions,
            kinds: functions.iter().map(ExternalKind::of).collect(),
            names: functions
                .iter()
                .enumerate()
                .map(|(index, f)| user_function_name(index, f.export_name()))
                .collect(),
        }
    }

    /// The index of the user function that `symbol(tags, ...)` calls.
    fn index(&self, symbol: crate::atom::Symbol, tags: &[Atom]) -> Option<usize> {
        self.functions
            .iter()
            .zip(&self.kinds)
            .position(|(f, kind)| kind.is_user_function() && f.symbol == symbol && f.tags == tags)
    }

    /// Record the user functions that `instructions` call in `called`, in the order of their
    /// first call, and the number of arguments of the calls of function bodies in `arities`.
    /// Return an error for a call that is neither a user function nor built in, or for a
    /// function body that is called with different numbers of arguments.
    fn scan(
        &self,
        instructions: &[Instruction],
        arities: &mut [Option<usize>],
        called: &mut Vec<usize>,
    ) -> Result<(), String> {
        for instruction in instructions {
            let Instruction::Fun(_, call, _) = instruction else {
                continue;
            };
            let (symbol, tags, args) = &**call;
            let Some(index) = self.index(*symbol, tags) else {
                if is_builtin_function(*symbol) && tags.is_empty() && args.len() == 1 {
                    continue;
                }
                return Err(format!(
                    "Function '{}' cannot be compiled to WebAssembly: it is neither a built-in \
                     function nor an external function of the evaluator",
                    function_export_name(*symbol, tags).unwrap_or_else(|| symbol.to_string())
                ));
            };
            if self.kinds[index] == ExternalKind::Body {
                match arities[index] {
                    Some(arity) if arity != args.len() => {
                        return Err(format!(
                            "Non-inlined function '{}' is called with {} and with {} arguments",
                            self.functions[index],
                            arity,
                            args.len()
                        ));
                    }
                    Some(_) => {}
                    None => arities[index] = Some(args.len()),
                }
            }
            if !called.contains(&index) {
                called.push(index);
            }
        }
        Ok(())
    }

    /// The name of the function that `symbol(tags, ...)` calls in SymJIT code.
    fn call_name(&self, symbol: crate::atom::Symbol, tags: &[Atom]) -> Result<String, String> {
        match self.index(symbol, tags) {
            Some(index) => Ok(self.names[index].clone()),
            None => ascii_export_name(symbol, tags),
        }
    }
}

/// Compile the instruction stream of the evaluator or of a function body (`what`) to a SymJIT
/// application that calls the user functions `defuns`.
///
/// The configuration starts from [sj::Config::builtin], which, unlike `Config::default`, reads
/// no `symjit.toml` file.
#[allow(clippy::too_many_arguments)]
fn compile_application<T>(
    resolver: &CallResolver<'_, T>,
    instructions: &[Instruction],
    constants: Vec<sj::Complex<f64>>,
    param_count: usize,
    complex: bool,
    defuns: sj::Defuns,
    settings: &JITCompilationSettings,
    what: &str,
) -> Result<sj::Application, String> {
    let mut config = sj::Config::builtin();
    config.set_complex(complex);
    apply_settings(settings, &mut config)?;
    config.set_defuns(defuns);
    let mut translator = translate_to_symjit(
        instructions,
        constants,
        param_count,
        config,
        |symbol, tags| resolver.call_name(symbol, tags),
    )?;
    translator
        .compile()
        .map_err(|e| format!("Could not compile {what} to WebAssembly: {e}"))
}

/// The instructions of a non-inlined function body.
struct BodyCode {
    instructions: Vec<Instruction>,
    input_count: usize,
    output_count: usize,
}

/// Order the reachable `bodies` such that every body comes after the bodies it calls. Return
/// an error for recursive calls.
fn callees_first(
    bodies: &[Option<BodyCode>],
    body_calls: &[Vec<usize>],
) -> Result<Vec<usize>, String> {
    const UNVISITED: u8 = 0;
    const VISITING: u8 = 1;
    const DONE: u8 = 2;
    let is_body = |index: usize| bodies.get(index).is_some_and(Option::is_some);
    let children = body_calls
        .iter()
        .map(|calls| {
            let mut calls = calls.clone();
            calls.sort_unstable();
            calls
        })
        .collect::<Vec<_>>();

    // An iterative depth-first search, so that deep call chains cannot exhaust the stack.
    let mut state = vec![UNVISITED; bodies.len()];
    let mut order = vec![];
    for start in (0..bodies.len()).filter(|index| is_body(*index)) {
        if state[start] != UNVISITED {
            continue;
        }
        state[start] = VISITING;
        let mut stack = vec![(start, 0)];
        while let Some((node, next)) = stack.last_mut() {
            let node = *node;
            if let Some(&child) = children[node].get(*next) {
                *next += 1;
                if !is_body(child) {
                    continue;
                }
                match state[child] {
                    UNVISITED => {
                        state[child] = VISITING;
                        stack.push((child, 0));
                    }
                    VISITING => {
                        return Err(
                            "Recursive non-inlined functions cannot be compiled to WebAssembly"
                                .to_string(),
                        );
                    }
                    _ => {}
                }
            } else {
                state[node] = DONE;
                order.push(node);
                stack.pop();
            }
        }
    }
    Ok(order)
}

/// Compile the evaluator described by `input`, with the function bodies that it calls as
/// applets and its registered implementations as sliced functions, to one module.
pub(super) fn compile_program<T: WasmJITNumber>(
    input: &JITInput<T>,
    settings: &JITCompilationSettings,
) -> Result<WasmJITModule, String> {
    if !T::COMPLEX && input.constants.iter().any(|(_, im)| *im != 0.) {
        return Err("complex constants are not supported for f64 JIT export".to_string());
    }

    let functions = &input.external_functions;
    let resolver = CallResolver::new(functions);
    let mut arities = vec![None; functions.len()];
    let mut root_calls = vec![];
    resolver.scan(&input.instructions, &mut arities, &mut root_calls)?;

    // Export the bodies that are called, directly or through other bodies.
    let mut bodies = (0..functions.len()).map(|_| None).collect::<Vec<_>>();
    let mut body_calls = vec![vec![]; functions.len()];
    let mut pending = root_calls.clone();
    while let Some(index) = pending.pop() {
        if bodies[index].is_some() {
            continue;
        }
        let Some(body) = &functions[index].body else {
            continue;
        };
        let exported = body.program::<T>().export_instructions(functions, &[]);
        resolver.scan(&exported.instructions, &mut arities, &mut body_calls[index])?;
        pending.extend(body_calls[index].iter().copied());
        bodies[index] = Some(BodyCode {
            instructions: exported.instructions,
            input_count: exported.input_count,
            output_count: exported.output_count,
        });
    }
    let order = callees_first(&bodies, &body_calls)?;

    // The user functions that a program calls: its callees among the compiled bodies, and
    // the registered implementations, which all report their panics to `panicked`. Every
    // program gets its own `Defuns` with only its callees, so that an applet does not keep
    // copies of unrelated applets.
    let panicked = Arc::new(AtomicBool::new(false));
    let defuns_of = |calls: &[usize], applets: &[Option<sj::Applet>]| {
        let mut defuns = sj::Defuns::new();
        for &index in calls {
            let f = &functions[index];
            let name = &resolver.names[index];
            if resolver.kinds[index] == ExternalKind::Body {
                let applet = applets[index].clone().ok_or_else(|| {
                    format!("Non-inlined function '{f}' is not compiled before its caller")
                })?;
                defuns.add_applet(name, applet);
            } else {
                let imp = f.imp.clone().ok_or_else(|| {
                    format!("External function '{f}' does not have an implementation")
                })?;
                T::add_callback(&mut defuns, name, imp, panicked.clone())
                    .map_err(|e| format!("Could not declare external function '{f}': {e}"))?;
            }
        }
        Ok::<_, String>(defuns)
    };

    let mut applets = vec![None; functions.len()];
    for index in order {
        let (Some(body), f) = (&bodies[index], &functions[index]) else {
            continue;
        };
        if body.output_count != 1 {
            return Err(format!(
                "Non-inlined function '{f}' has {} outputs, but the WebAssembly JIT supports \
                 only non-inlined functions with one output. Inline the function or use the \
                 interpreter.",
                body.output_count
            ));
        }
        if let Some(arity) = arities[index]
            && arity != body.input_count
        {
            return Err(format!(
                "Non-inlined function '{f}' has {} inputs, but is called with {arity} arguments",
                body.input_count
            ));
        }
        let app = compile_application(
            &resolver,
            &body.instructions,
            vec![],
            body.input_count,
            T::COMPLEX,
            defuns_of(&body_calls[index], &applets)?,
            settings,
            &format!("non-inlined function '{f}'"),
        )?;
        applets[index] = Some(app.seal().map_err(|e| e.to_string())?);
    }

    let app = compile_application(
        &resolver,
        &input.instructions,
        input
            .constants
            .iter()
            .map(|(re, im)| sj::Complex::new(*re, *im))
            .collect(),
        input.param_count,
        T::COMPLEX,
        defuns_of(&root_calls, &applets)?,
        settings,
        "the evaluator",
    )?;
    let mut ir = Vec::new();
    app.save(&mut ir).map_err(|e| e.to_string())?;
    let applet = app.seal().map_err(|e| e.to_string())?;
    check_function_sizes(&applet.wasm).map_err(|e| format!("Cannot compile the evaluator: {e}"))?;
    let stack_size = shared_stack_size(&applet.wasm)?;

    Ok(WasmJITModule {
        shape: WasmJITShape {
            params: applet.count_params,
            outputs: applet.count_obs,
            memory: applet.mem_size,
            complex: T::COMPLEX,
        },
        applet,
        ir,
        stack_size,
        panicked,
    })
}

/// A reader of the sections of a WebAssembly module.
struct ModuleReader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> ModuleReader<'a> {
    fn byte(&mut self) -> Result<u8, String> {
        let byte = *self
            .bytes
            .get(self.position)
            .ok_or("Truncated WebAssembly module")?;
        self.position += 1;
        Ok(byte)
    }

    fn leb128(&mut self) -> Result<usize, String> {
        let mut value = 0usize;
        for shift in (0..35).step_by(7) {
            let byte = self.byte()?;
            value |= ((byte & 0x7f) as usize) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err("Invalid LEB128 integer in WebAssembly module".to_string())
    }

    fn bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .position
            .checked_add(len)
            .filter(|end| *end <= self.bytes.len())
            .ok_or("Truncated WebAssembly module")?;
        let bytes = &self.bytes[self.position..end];
        self.position = end;
        Ok(bytes)
    }

    /// The sections of a module as (id, contents).
    fn sections(module: &'a [u8]) -> Result<Vec<(u8, &'a [u8])>, String> {
        let mut reader = ModuleReader {
            bytes: module,
            position: 0,
        };
        if reader.bytes(8)? != b"\0asm\x01\0\0\0" {
            return Err("Not a WebAssembly module".to_string());
        }
        let mut sections = vec![];
        while reader.position < module.len() {
            let id = reader.byte()?;
            let len = reader.leb128()?;
            sections.push((id, reader.bytes(len)?));
        }
        Ok(sections)
    }
}

/// Return an error if a function body of the WebAssembly `module` is larger than
/// [WASM_JIT_MAX_FUNCTION_SIZE] bytes.
fn check_function_sizes(module: &[u8]) -> Result<(), String> {
    const CODE_SECTION: u8 = 10;
    for (_, code) in ModuleReader::sections(module)?
        .into_iter()
        .filter(|(id, _)| *id == CODE_SECTION)
    {
        let mut reader = ModuleReader {
            bytes: code,
            position: 0,
        };
        for _ in 0..reader.leb128()? {
            let size = reader.leb128()?;
            if size > WASM_JIT_MAX_FUNCTION_SIZE {
                return Err(format!(
                    "its WebAssembly code has a function of {size} bytes, but WebAssembly hosts \
                     accept at most {WASM_JIT_MAX_FUNCTION_SIZE} bytes per function"
                ));
            }
            reader.bytes(size)?;
        }
    }
    Ok(())
}

impl<'a> ModuleReader<'a> {
    fn name(&mut self) -> Result<&'a str, String> {
        let len = self.leb128()?;
        std::str::from_utf8(self.bytes(len)?)
            .map_err(|_| "Invalid name in WebAssembly module".to_string())
    }

    /// Skip the limits of a table or memory type.
    fn skip_limits(&mut self) -> Result<(), String> {
        let flags = self.byte()?;
        self.leb128()?;
        if flags & 1 != 0 {
            self.leb128()?;
        }
        Ok(())
    }

    /// A signed LEB128 integer of at most 32 bits.
    fn sleb128(&mut self) -> Result<i32, String> {
        let mut value = 0i64;
        for shift in (0..35).step_by(7) {
            let byte = self.byte()?;
            value |= ((byte & 0x7f) as i64) << shift;
            if byte & 0x80 == 0 {
                if byte & 0x40 != 0 {
                    value |= -1i64 << (shift + 7);
                }
                return i32::try_from(value)
                    .map_err(|_| "Invalid LEB128 integer in WebAssembly module".to_string());
            }
        }
        Err("Invalid LEB128 integer in WebAssembly module".to_string())
    }
}

/// The value of the global `__stack_size` that a shared module (one that imports its memory)
/// exports: the size in bytes of the stack that the host must allocate for it. `None` for a
/// module with its own memory.
fn shared_stack_size(module: &[u8]) -> Result<Option<usize>, String> {
    const IMPORT_SECTION: u8 = 2;
    const GLOBAL_SECTION: u8 = 6;
    const EXPORT_SECTION: u8 = 7;
    const GLOBAL_KIND: u8 = 3;
    const MEMORY_KIND: u8 = 2;
    let malformed = || "Malformed shared WebAssembly JIT module".to_string();
    let reader = |bytes| ModuleReader { bytes, position: 0 };

    let sections = ModuleReader::sections(module)?;
    let section = |id: u8| sections.iter().find(|(i, _)| *i == id).map(|(_, s)| *s);

    // The imports: whether the memory is imported, and the number of imported globals, which
    // come first in the index space of the globals.
    let (mut shared, mut imported_globals) = (false, 0);
    if let Some(imports) = section(IMPORT_SECTION) {
        let mut r = reader(imports);
        for _ in 0..r.leb128()? {
            r.name()?;
            r.name()?;
            match r.byte()? {
                0 => {
                    r.leb128()?;
                }
                1 => {
                    r.byte()?;
                    r.skip_limits()?;
                }
                MEMORY_KIND => {
                    shared = true;
                    r.skip_limits()?;
                }
                GLOBAL_KIND => {
                    imported_globals += 1;
                    r.bytes(2)?;
                }
                _ => return Err(malformed()),
            }
        }
    }
    if !shared {
        return Ok(None);
    }

    let mut r = reader(section(EXPORT_SECTION).ok_or_else(malformed)?);
    let mut global = None;
    for _ in 0..r.leb128()? {
        let name = r.name()?;
        let kind = r.byte()?;
        let index = r.leb128()?;
        if name == "__stack_size" && kind == GLOBAL_KIND {
            global = Some(index);
        }
    }
    let index = global
        .and_then(|g| g.checked_sub(imported_globals))
        .ok_or_else(malformed)?;

    // The global's initializer: a constant expression `i32.const n` (or any other single
    // constant instruction for the globals before it), followed by `end`.
    let mut r = reader(section(GLOBAL_SECTION).ok_or_else(malformed)?);
    let count = r.leb128()?;
    for i in 0..count {
        r.bytes(2)?;
        let value = match r.byte()? {
            0x41 => Some(r.sleb128()?),
            0x42 | 0x23 => {
                r.leb128()?;
                None
            }
            0x43 => {
                r.bytes(4)?;
                None
            }
            0x44 => {
                r.bytes(8)?;
                None
            }
            _ => return Err(malformed()),
        };
        if r.byte()? != 0x0b {
            return Err(malformed());
        }
        if i == index {
            return value
                .and_then(|v| usize::try_from(v).ok())
                .map(Some)
                .ok_or_else(malformed);
        }
    }
    Err(malformed())
}
