//! The wasm-bindgen host (`wasm32-unknown-unknown` with the feature `wasm_jit_bindgen`).
//!
//! The glue `host.mjs` is imported as an ES module; wasm-bindgen ships it with the generated
//! JavaScript. The binary must be processed by the wasm-bindgen CLI of the same version as
//! the `wasm-bindgen` crate in the lock file of the application (or by `wasm-pack`).
//!
//! The glue keeps no state of its own: several Symbolica instances in one JavaScript realm
//! share the module of the glue, so every instance creates its own host object with
//! `symbolicaJITInit` and passes it to the other functions.
use std::cell::OnceCell;

use wasm_bindgen::prelude::*;

use super::Host;

#[wasm_bindgen(module = "/src/evaluate/jit/wasm/host.mjs")]
extern "C" {
    /// Create the host of this instance, or return `null` on failure.
    #[wasm_bindgen(js_name = symbolicaJITInit)]
    fn js_init(memory: JsValue, table: JsValue) -> JsValue;

    #[wasm_bindgen(js_name = symbolicaJITInstantiate)]
    fn js_instantiate(
        jit: &JsValue,
        bytes: u32,
        bytes_len: u32,
        inputs: u32,
        outputs: u32,
        block: u32,
        block_len: u32,
    ) -> u32;

    /// Without `catch`: the glue only throws an exception of a module that calls registered
    /// implementations, which may have unwound through their Rust frames (such as the trap of
    /// a panic, as this target aborts on panics), so it unwinds through the Rust caller like
    /// any other abort.
    #[wasm_bindgen(js_name = symbolicaJITEvaluate)]
    fn js_evaluate(jit: &JsValue, handle: u32, args: u32, out: u32, rows: u32) -> i32;

    #[wasm_bindgen(js_name = symbolicaJITRelease)]
    fn js_release(jit: &JsValue, handle: u32);

    #[wasm_bindgen(js_name = symbolicaJITLastError)]
    fn js_last_error(jit: &JsValue) -> String;
}

thread_local! {
    /// The host of this instance once it was created, or `None` if that failed.
    static GLUE: OnceCell<Option<JsValue>> = const { OnceCell::new() };
}

/// The error when the glue could not be set up.
const NOT_INITIALIZED: &str = "the WebAssembly JIT host could not be initialized";

/// Call `f` with the host of this instance, which is created with the memory and the function
/// table of this instance at the first call. `f` gets `None` if the host could not be created.
fn with_glue<R>(f: impl FnOnce(Option<&JsValue>) -> R) -> R {
    GLUE.with(|glue| {
        let glue = glue.get_or_init(|| {
            let jit = js_init(wasm_bindgen::memory(), wasm_bindgen::function_table());
            (!jit.is_null() && !jit.is_undefined()).then_some(jit)
        });
        f(glue.as_ref())
    })
}

/// The wasm-bindgen host.
pub(in super::super) struct BindgenHost;

impl Host for BindgenHost {
    const AVAILABLE: bool = true;

    fn instantiate(
        module: &[u8],
        inputs: usize,
        outputs: usize,
        block: usize,
        block_len: usize,
    ) -> u32 {
        with_glue(|jit| {
            let Some(jit) = jit else {
                return 0;
            };
            // Pointers and sizes fit in 32 bits on wasm32.
            js_instantiate(
                jit,
                module.as_ptr() as u32,
                module.len() as u32,
                inputs as u32,
                outputs as u32,
                block as u32,
                block_len as u32,
            )
        })
    }

    unsafe fn evaluate_batch(handle: u32, args: *const f64, out: *mut f64, rows: usize) -> i32 {
        with_glue(|jit| match jit {
            Some(jit) => js_evaluate(jit, handle, args as u32, out as u32, rows as u32),
            None => -2,
        })
    }

    fn release(handle: u32) {
        // Nothing to release while the thread-local storage is destroyed.
        let _ = GLUE.try_with(|glue| {
            if let Some(Some(jit)) = glue.get() {
                js_release(jit, handle);
            }
        });
    }

    fn last_error() -> String {
        with_glue(|jit| match jit {
            Some(jit) => js_last_error(jit),
            None => NOT_INITIALIZED.to_string(),
        })
    }
}
