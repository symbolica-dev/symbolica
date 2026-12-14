//! The JavaScript host that runs the WebAssembly JIT modules of an evaluator.
//!
//! A WebAssembly instance cannot create and call other WebAssembly instances itself: the
//! modules that symjit-wasm generates are instantiated and run by JavaScript glue
//! (`host.mjs`, shared by all hosts). A [Host] connects the Symbolica instance to this glue:
//!
//! - `instantiate` compiles and instantiates a module and returns a handle. A shared module,
//!   which calls registered implementations, gets the memory and the function table of the
//!   Symbolica instance and a block of that memory for its stack;
//! - `evaluate_batch` evaluates a module on rows of inputs in the Symbolica memory, with one
//!   call into JavaScript per batch (the glue loops over the rows);
//! - `release` forgets a handle; `last_error` describes the last failure.
//!
//! The hosts are the wasm-bindgen host (`wasm32-unknown-unknown` with the feature
//! `wasm_jit_bindgen`) and the emscripten host (`wasm32-unknown-emscripten`, for example
//! Pyodide). Builds without a host (WASI, a Typst plugin, `wasm32-unknown-unknown` without the
//! feature `wasm_jit_bindgen`) use [NoHost]: JIT compilation returns an error and the build
//! has no additional imports.
use super::*;

#[cfg(symbolica_jit_wasm_bindgen)]
mod bindgen;
#[cfg(symbolica_jit_wasm_emscripten)]
mod emscripten;

#[cfg(symbolica_jit_wasm_emscripten)]
pub(crate) use emscripten::disable_host;

/// The JavaScript glue shared by all hosts.
#[cfg_attr(not(symbolica_jit_wasm_emscripten), allow(dead_code))] // Used by the emscripten host.
pub(super) const JS_SOURCE: &str = include_str!("host.mjs");

/// The line of [JS_SOURCE] that starts its ES module interface. The text before it is the
/// declaration of the function `createSymbolicaJIT(env)`, which hosts that do not import the
/// glue as an ES module evaluate.
#[cfg_attr(not(symbolica_jit_wasm_emscripten), allow(dead_code))] // Used by the emscripten host.
pub(super) const JS_MODULE_INTERFACE_MARKER: &str = "// ==== ES module interface";

/// The declaration of `createSymbolicaJIT(env)` in [JS_SOURCE], without the ES module
/// interface.
#[cfg_attr(not(symbolica_jit_wasm_emscripten), allow(dead_code))] // Used by the emscripten host.
pub(super) fn js_core() -> &'static str {
    JS_SOURCE
        .split(JS_MODULE_INTERFACE_MARKER)
        .next()
        .unwrap_or(JS_SOURCE)
}

/// The error of JIT compilation in a WebAssembly build without a JavaScript host.
pub(super) const NO_HOST: &str = "no WebAssembly JIT host in this build: enable the feature \
     `wasm_jit_bindgen` for wasm-bindgen builds (emscripten builds, such as Pyodide, have a host \
     with the feature `wasm_jit`), or use the evaluator without JIT compilation";

/// A JavaScript host that instantiates and evaluates WebAssembly JIT modules. Status codes
/// are 0 on success; any other status is described by [Host::last_error].
pub(super) trait Host {
    /// Whether the build has a host. If not, every operation fails.
    const AVAILABLE: bool;

    /// Instantiate the module `module`. `inputs` and `outputs` are the expected numbers of
    /// `f64` inputs and outputs of the module. A shared module runs with its stack and model
    /// memory in the `block_len` bytes at `block` (see [HostProgram::instantiate]), which must
    /// stay valid while the instance exists; other modules get an empty block. Return a
    /// handle, or 0 on failure.
    fn instantiate(
        module: &[u8],
        inputs: usize,
        outputs: usize,
        block: usize,
        block_len: usize,
    ) -> u32;

    /// Evaluate the module `handle` on `rows` rows of inputs at `args` (row-major `f64`),
    /// writing the rows of outputs at `out`. Return a status.
    ///
    /// # Safety
    ///
    /// `args` and `out` must be valid for `rows` rows of the inputs and outputs of the
    /// module, and `out` must not alias anything that is accessed during the call.
    unsafe fn evaluate_batch(handle: u32, args: *const f64, out: *mut f64, rows: usize) -> i32;

    /// Evaluate the module `handle` once. Return a status.
    ///
    /// # Safety
    ///
    /// See [Host::evaluate_batch].
    unsafe fn evaluate(handle: u32, args: *const f64, out: *mut f64) -> i32 {
        unsafe { Self::evaluate_batch(handle, args, out, 1) }
    }

    /// Release the module `handle`.
    fn release(handle: u32);

    /// The description of the last failure.
    fn last_error() -> String;
}

/// The host of builds without JavaScript host: every operation fails.
#[allow(dead_code)] // Unused in builds with a host.
pub(super) struct NoHost;

impl Host for NoHost {
    const AVAILABLE: bool = false;

    fn instantiate(_: &[u8], _: usize, _: usize, _: usize, _: usize) -> u32 {
        0
    }

    unsafe fn evaluate_batch(_: u32, _: *const f64, _: *mut f64, _: usize) -> i32 {
        -2
    }

    fn release(_: u32) {}

    fn last_error() -> String {
        NO_HOST.to_string()
    }
}

/// The host of this build.
#[cfg(symbolica_jit_wasm_bindgen)]
pub(super) type ActiveHost = bindgen::BindgenHost;
/// The host of this build.
#[cfg(symbolica_jit_wasm_emscripten)]
pub(super) type ActiveHost = emscripten::EmscriptenHost;
/// The host of this build.
#[cfg(not(any(symbolica_jit_wasm_bindgen, symbolica_jit_wasm_emscripten)))]
pub(super) type ActiveHost = NoHost;

/// Convert a status of the [ActiveHost] to a result.
pub(super) fn check_status(status: i32) -> Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(ActiveHost::last_error())
    }
}

/// The instance of the module of a JIT-compiled evaluator in the [ActiveHost]. Dropping it
/// releases the instance before the registered implementations that it calls (owned by the
/// module) and its stack are dropped.
pub(super) struct HostProgram {
    handle: u32,
    /// Owns the registered implementations that the instance calls: must outlive it.
    module: WasmJITModule,
    /// The stack and model memory of a shared module, which runs in the Symbolica memory:
    /// must outlive the instance.
    _block: Vec<u64>,
}

impl Drop for HostProgram {
    fn drop(&mut self) {
        // The module and the block are dropped after this function returns.
        ActiveHost::release(self.handle);
    }
}

impl HostProgram {
    /// Instantiate `module` in the host. A shared module (see [WasmJITModule]) gets a block of
    /// the Symbolica memory for its stack and its model memory: 16 bytes for the alignment of
    /// the stack, the stack, and the model memory (at least one value).
    pub(super) fn instantiate(module: WasmJITModule) -> Result<Self, String> {
        if !ActiveHost::AVAILABLE {
            return Err(NO_HOST.to_string());
        }
        let shape = module.shape();
        let block = match module.stack_size() {
            Some(stack) => {
                let bytes = 16 + stack.div_ceil(16) * 16 + 8 * shape.memory.max(1);
                vec![0u64; bytes.div_ceil(8)]
            }
            None => vec![],
        };
        let handle = ActiveHost::instantiate(
            module.wasm(),
            shape.params,
            shape.outputs,
            block.as_ptr() as usize,
            8 * block.len(),
        );
        if handle == 0 {
            return Err(ActiveHost::last_error());
        }
        Ok(HostProgram {
            handle,
            module,
            _block: block,
        })
    }

    /// The handle of the instance.
    pub(super) fn handle(&self) -> u32 {
        self.handle
    }

    /// The module of the instance.
    pub(super) fn module(&self) -> &WasmJITModule {
        &self.module
    }
}
