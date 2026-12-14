//! The emscripten host (`wasm32-unknown-emscripten` with the feature `wasm_jit`), for example
//! in Pyodide.
//!
//! The host needs no link arguments and no exported symbols. At the first JIT compilation it
//! runs a small fixed loader with `emscripten_run_script` (exported by every emscripten main
//! module, including Pyodide's), which evaluates the shared glue (`host.mjs`, without its ES
//! module interface) and the installer `emscripten.js`. The installer registers the entry
//! points of the glue in the shared function table with `addFunction` and writes their table
//! indices to a [HostFunctions] whose address is part of the script; since a WebAssembly
//! function pointer is a table index, Rust calls them as `extern "C"` functions. Modules that
//! call registered implementations get the same table and the memory of the module.
//!
//! `emscripten_run_script` uses `eval`. Where JavaScript may not evaluate code from strings (a
//! Content Security Policy without `unsafe-eval`, a runtime such as Cloudflare Workers, or
//! Node.js with `--disallow-code-generation-from-strings`), that `eval` throws an exception
//! before the loader runs, so the exception unwinds into the Rust frames that called
//! `emscripten_run_script`, which aborts the program (Pyodide reports a fatal error). In a
//! program linked with `-sDYNAMIC_EXECUTION=0`, `emscripten_run_script` aborts the program
//! instead of evaluating the script. Rust cannot detect either case or recover from it. Such
//! programs set the environment variable [DISABLE_VARIABLE] or call [disable_host] before the
//! first JIT compilation, and the host is then never installed. Symbolica's Python module
//! checks with Pyodide's `js` module whether `eval` works, and disables the host if not.
use std::{ffi::c_char, sync::OnceLock};

use super::{Host, js_core};

unsafe extern "C" {
    /// Evaluate the NUL-terminated JavaScript `script` with a direct `eval` in the scope of
    /// the emscripten module.
    fn emscripten_run_script(script: *const c_char);
}

/// The environment variable that disables the host when it is set to a nonempty value: JIT
/// compilation then returns an error without running any JavaScript. It is read once, at the
/// first JIT compilation.
const DISABLE_VARIABLE: &str = "SYMBOLICA_DISABLE_WASM_JIT_HOST";

/// The installer of the host, a JavaScript function expression.
const INSTALLER: &str = include_str!("emscripten.js");

/// The number of entry points of the glue in [HostFunctions].
const ENTRY_POINTS: i32 = 4;

/// The maximal length in bytes of the description of a failed installation.
const INSTALL_ERROR_CAPACITY: usize = 4096;

/// The interface between Rust and the installed glue. The layout is fixed: the installer
/// (`emscripten.js`) reads and writes the fields as 32-bit integers. A function pointer is the
/// index of the function in the table, and `None` is 0.
#[repr(C)]
#[derive(Clone, Copy)]
struct HostFunctions {
    /// Written by the installer when it is done: 1 on success, -1 on failure.
    status: i32,
    /// The number of entry points, [ENTRY_POINTS], checked by the installer.
    entry_points: i32,
    /// `instantiate(bytes, bytes_len, inputs, outputs, block, block_len)`: a handle, or 0 on
    /// failure.
    instantiate: Option<unsafe extern "C" fn(u32, u32, u32, u32, u32, u32) -> u32>,
    /// `evaluate(handle, args, out, rows)`: a status.
    evaluate: Option<unsafe extern "C" fn(u32, u32, u32, u32) -> i32>,
    /// `release(handle)`.
    release: Option<unsafe extern "C" fn(u32)>,
    /// `last_error(buffer, capacity)`: the length of the UTF-8 description of the last failure,
    /// which is written to `buffer` if it fits.
    last_error: Option<unsafe extern "C" fn(u32, u32) -> u32>,
}

/// The installed glue, or the reason why it could not be installed.
static HOST: OnceLock<Result<HostFunctions, String>> = OnceLock::new();

/// The installed glue, or the reason why it could not be installed. Installed at first use.
fn host_functions() -> Result<&'static HostFunctions, &'static str> {
    HOST.get_or_init(install).as_ref().map_err(String::as_str)
}

/// Never install the host: JIT compilation returns an error that contains `reason`, without
/// running any JavaScript. Return `false` if the host was already installed (or its
/// installation failed), which this cannot undo.
#[cfg_attr(not(feature = "python_api"), allow(dead_code))] // Used by the Python API.
pub(crate) fn disable_host(reason: &str) -> bool {
    HOST.set(Err(format!(
        "The WebAssembly JIT host is disabled: {reason}"
    )))
    .is_ok()
}

/// Install the glue in the emscripten module.
fn install() -> Result<HostFunctions, String> {
    if std::env::var_os(DISABLE_VARIABLE).is_some_and(|value| !value.is_empty()) {
        return Err(format!(
            "The WebAssembly JIT host is disabled by the environment variable {DISABLE_VARIABLE}"
        ));
    }
    let functions = Box::into_raw(Box::new(HostFunctions {
        status: 0,
        entry_points: ENTRY_POINTS,
        instantiate: None,
        evaluate: None,
        release: None,
        last_error: None,
    }));
    let error = Box::into_raw(Box::new([0u8; INSTALL_ERROR_CAPACITY]));
    let (core, address, error_address) = (js_core(), functions as usize, error as usize);

    // The glue and the installer are read from the memory inside the `try` block, so that
    // even a syntax error in them is caught. The glue is evaluated with an indirect `eval` (in
    // the global scope: it only uses its arguments), the installer with a direct one, as it
    // may need names of the scope of the module. A failure is described in `error`.
    let script = format!(
        "try{{const T=Module.UTF8ToString||UTF8ToString;\
         const C=(0,eval)('('+T({core_ptr},{core_len})+')');\
         (eval(T({installer_ptr},{installer_len})))(Module,{address},C)}}\
         catch(e){{try{{\
         const m=Module.memory||Module.wasmMemory||wasmMemory;\
         const b=new TextEncoder().encode(String((e&&e.stack)||e)).subarray(0,{capacity});\
         new Uint8Array(m.buffer,{error_address},{capacity}).set(b);\
         new Int32Array(m.buffer)[{address}>>>2]=-1}}catch(_){{}}}}\0",
        core_ptr = core.as_ptr() as usize,
        core_len = core.len(),
        installer_ptr = INSTALLER.as_ptr() as usize,
        installer_len = INSTALLER.len(),
        capacity = INSTALL_ERROR_CAPACITY - 1,
    );
    // SAFETY: the script is NUL-terminated. The JavaScript code writes only to the fields of
    // `functions` and to `error`, which are live and not otherwise accessed during the call.
    unsafe { emscripten_run_script(script.as_ptr().cast()) };

    // SAFETY: both pointers come from `Box::into_raw` above. The reads are volatile since
    // JavaScript wrote the values through the addresses in the script.
    let (result, error) = unsafe {
        let result = std::ptr::read_volatile(functions);
        drop(Box::from_raw(functions));
        let bytes = std::ptr::read_volatile(error);
        drop(Box::from_raw(error));
        (result, bytes)
    };
    let error = || {
        let len = error.iter().position(|&b| b == 0).unwrap_or(error.len());
        String::from_utf8_lossy(&error[..len]).into_owned()
    };
    match result.status {
        1 if result.instantiate.is_some()
            && result.evaluate.is_some()
            && result.release.is_some()
            && result.last_error.is_some() =>
        {
            Ok(result)
        }
        -1 => Err(format!(
            "Could not install the WebAssembly JIT host: {}",
            error()
        )),
        status => Err(format!(
            "Could not install the WebAssembly JIT host (status {status}): this build needs an \
             emscripten main module that exports emscripten_run_script and addFunction, such \
             as Pyodide. {}",
            error()
        )),
    }
}

/// The emscripten host.
pub(in super::super) struct EmscriptenHost;

impl Host for EmscriptenHost {
    const AVAILABLE: bool = true;

    fn instantiate(
        module: &[u8],
        inputs: usize,
        outputs: usize,
        block: usize,
        block_len: usize,
    ) -> u32 {
        let Some(instantiate) = host_functions().ok().and_then(|f| f.instantiate) else {
            return 0;
        };
        // SAFETY: the glue copies the module during the call and keeps the address of the
        // block, which the caller keeps alive while the instance exists. Pointers and sizes
        // fit in 32 bits on wasm32.
        unsafe {
            instantiate(
                module.as_ptr() as u32,
                module.len() as u32,
                inputs as u32,
                outputs as u32,
                block as u32,
                block_len as u32,
            )
        }
    }

    unsafe fn evaluate_batch(handle: u32, args: *const f64, out: *mut f64, rows: usize) -> i32 {
        match host_functions().ok().and_then(|f| f.evaluate) {
            // SAFETY: guaranteed by the caller.
            Some(evaluate) => unsafe { evaluate(handle, args as u32, out as u32, rows as u32) },
            None => -2,
        }
    }

    fn release(handle: u32) {
        if let Some(release) = host_functions().ok().and_then(|f| f.release) {
            // SAFETY: releasing an unknown handle does nothing.
            unsafe { release(handle) };
        }
    }

    fn last_error() -> String {
        let functions = match host_functions() {
            Ok(functions) => functions,
            Err(e) => return e.to_string(),
        };
        let Some(last_error) = functions.last_error else {
            return String::new();
        };
        // SAFETY: with capacity 0 nothing is written.
        let len = unsafe { last_error(0, 0) } as usize;
        let mut buffer = vec![0u8; len];
        // SAFETY: the glue writes at most `len` bytes to the buffer.
        let written = unsafe { last_error(buffer.as_mut_ptr() as u32, len as u32) } as usize;
        if written != len {
            return String::from("the description of the error changed while it was read");
        }
        String::from_utf8_lossy(&buffer).into_owned()
    }
}
