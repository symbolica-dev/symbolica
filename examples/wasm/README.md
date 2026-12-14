# Symbolica browser WebAssembly example

This standalone crate exposes a small JSON-based Symbolica API with
`wasm-bindgen`. Build it with `wasm-pack`, then serve this directory over HTTP:

```sh
rustup target add wasm32-unknown-unknown
wasm-pack build --target web
python -m http.server 8000
```

Open <http://localhost:8000>. [`index.html`](index.html) imports the generated
`pkg/symbolica_wasm.js` module and calls `evaluate_json`.

## JIT compilation

With the feature `jit` (Symbolica's `wasm_jit_bindgen`), evaluators are JIT-compiled to
WebAssembly modules, which Symbolica's JavaScript glue instantiates next to the example's
module; see `jit_evaluate` in [`src/jit.rs`](src/jit.rs):

```sh
wasm-pack build --target web -- --features jit
```

The binary must be processed by the wasm-bindgen CLI of the same version as the
`wasm-bindgen` crate in `Cargo.lock` (`wasm-pack` installs a matching CLI; with a
`wasm-bindgen` CLI on your `PATH`, pin the crate with
`cargo update -p wasm-bindgen --precise <CLI version>`). Do not build with
`-C target-cpu=native` in `RUSTFLAGS`: it disables WebAssembly features that wasm-bindgen
needs. Browsers compile large modules synchronously only in a worker: JIT-compile large
evaluators in a Web Worker.

[`tests/jit.mjs`](tests/jit.mjs) is a smoke test of the wasm-bindgen host in Node: it
compares JIT-compiled evaluators with Symbolica's interpreter (math functions, callbacks into
Rust, non-inlined functions, memory growth, clones):

```sh
RUSTFLAGS='--cfg getrandom_backend="custom"' cargo build --target wasm32-unknown-unknown --features jit
wasm-bindgen --target web --out-dir pkg-jit target/wasm32-unknown-unknown/debug/symbolica_wasm.wasm
node tests/jit.mjs pkg-jit
```

`tools/check_wasm.sh --e2e` in the repository root runs these steps, next to the checks of
Symbolica's other WebAssembly builds.
