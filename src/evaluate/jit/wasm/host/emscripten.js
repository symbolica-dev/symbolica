// The installer of the emscripten host of Symbolica's WebAssembly JIT (see emscripten.rs).
//
// emscripten.rs evaluates this function expression once per Symbolica instance, with a direct
// `eval` inside the emscripten module (through `emscripten_run_script`), and calls it with the
// emscripten `Module`, the address of the Rust struct `HostFunctions` and the function
// `createSymbolicaJIT` of the shared glue (host.mjs). It creates the glue over the memory of the
// module, registers the entry points in the shared function table with `addFunction`, and
// writes their table indices to `HostFunctions`; Rust then calls them as `extern "C"` function
// pointers. Modules that call registered implementations (Rust closures) get the memory and the
// table of the module.
//
// Layout of `HostFunctions` (32-bit fields): status (written last: 1 when installed), number of
// entry points (written by Rust, checked here), then the entry points in the order of ENTRY
// (written here).
//
// No entry point lets an exception escape (an exception that unwinds into the Rust frames that
// called it aborts the emscripten program; Pyodide reports a fatal error), except `evaluate`
// for an exception of a module that calls registered implementations: it may have unwound
// through their Rust frames, so it is passed on, as if the glue were not there (see host.mjs).
// Panics do not escape the implementations: Symbolica catches them. Exceptions in this function
// are caught by the loader in emscripten.rs.
(function (Module, functions, createSymbolicaJIT) {
    "use strict";

    // Exported by the module (Pyodide 314: `Module.memory`, `Module.wasmTable`,
    // `Module.addFunction`); older emscripten versions only have the names in the scope of the
    // module, which this function sees through the direct `eval`.
    const scoped = (get) => {
        try {
            return get();
        } catch (e) {
            return undefined;
        }
    };
    const memory = Module.memory || Module.wasmMemory || scoped(() => wasmMemory);
    const table = Module.wasmTable || scoped(() => wasmTable);
    const addFn = Module.addFunction || scoped(() => addFunction);
    if (!(memory instanceof WebAssembly.Memory)) {
        throw new Error("the memory of the emscripten module is not accessible");
    }
    if (!(table instanceof WebAssembly.Table) || typeof addFn !== "function") {
        throw new Error(
            "the function table of the emscripten module is not accessible: link with " +
            "-sALLOW_TABLE_GROWTH and export addFunction");
    }

    // name and emscripten signature of the entry points (pointers and sizes are i32)
    const ENTRY = [
        ["instantiate", "iiiiiii"],
        ["evaluate", "iiiii"],
        ["release", "vi"],
        ["lastError", "iii"],
    ];
    const base = functions >>> 2;
    let fields = new Int32Array(memory.buffer);
    if (fields[base + 1] !== ENTRY.length) {
        throw new Error(`HostFunctions has ${fields[base + 1]} entry points, the glue ${ENTRY.length}`);
    }
    // views over the memory, refreshed after growth (a detached view has length 0)
    let f64 = new Float64Array(memory.buffer);
    let u8 = new Uint8Array(memory.buffer);
    const core = createSymbolicaJIT({
        f64: () => (f64.length === 0 ? (f64 = new Float64Array(memory.buffer)) : f64),
        u8: () => (u8.length === 0 ? (u8 = new Uint8Array(memory.buffer)) : u8),
        memory,
        table,
    });

    // Pyodide's JSPI flag: while it is set, Python code may suspend the WebAssembly stack
    // (`pyodide.ffi.run_sync`). A suspension in a callback would unwind through the JavaScript
    // frames of the evaluation and abort Pyodide, so it is cleared during an evaluation, as
    // Pyodide does around its own calls from JavaScript into Python.
    const suspender =
        Module.validSuspender && typeof Module.validSuspender === "object" &&
        "value" in Module.validSuspender ? Module.validSuspender : null;
    const encoder = new TextEncoder();

    const entries = {
        // (bytesPtr, bytesLen, inputs, outputs, blockPtr, blockLen) -> handle or 0
        instantiate: (...args) => {
            try {
                return core.instantiate(...args);
            } catch (e) {
                return 0;
            }
        },
        // (handle, inPtr, outPtr, rows) -> status; the glue only throws an exception of a
        // module that calls registered implementations, which is passed on (see above)
        evaluate: (handle, inPtr, outPtr, rows) => {
            const previous = suspender !== null ? suspender.value : false;
            try {
                if (previous) suspender.value = false;
                return core.evaluate(handle, inPtr, outPtr, rows >>> 0);
            } finally {
                if (previous) suspender.value = previous;
            }
        },
        // (handle)
        release: (handle) => {
            try {
                core.release(handle);
            } catch (e) {
                // nothing to release
            }
        },
        // (ptr, capacity) -> the length in bytes of the UTF-8 description of the last failure,
        // which is written at ptr if it fits in capacity bytes
        lastError: (ptr, capacity) => {
            try {
                const bytes = encoder.encode(core.lastError());
                if (bytes.length <= capacity >>> 0) {
                    if (u8.length === 0) u8 = new Uint8Array(memory.buffer);
                    u8.set(bytes, ptr >>> 0);
                }
                return bytes.length;
            } catch (e) {
                return 0;
            }
        },
    };

    const slots = ENTRY.map(([name, signature]) => addFn(entries[name], signature));
    fields = new Int32Array(memory.buffer); // addFunction may have grown the memory
    slots.forEach((slot, k) => {
        fields[base + 2 + k] = slot;
    });
    fields[base] = 1;
})
