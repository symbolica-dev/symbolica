// Smoke test of the WebAssembly JIT through the wasm-bindgen host (feature `jit` of this
// example), in Node:
//
//   RUSTFLAGS='--cfg getrandom_backend="custom"' \
//       cargo build --target wasm32-unknown-unknown --features jit
//   wasm-bindgen --target web --out-dir pkg-jit \
//       target/wasm32-unknown-unknown/debug/symbolica_wasm.wasm
//   node tests/jit.mjs pkg-jit
//
// (or `wasm-pack build --target web --dev --out-dir pkg-jit -- --features jit`). The
// wasm-bindgen CLI must have the version of the `wasm-bindgen` crate in Cargo.lock.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const pkg = path.resolve(process.argv[2] ?? "pkg-jit");
const wasm = await import(pathToFileURL(path.join(pkg, "symbolica_wasm.js")).href);
wasm.initSync({ module: fs.readFileSync(path.join(pkg, "symbolica_wasm_bg.wasm")) });

let failures = 0;
const check = (ok, what) => {
    console.log(`${ok ? "ok  " : "FAIL"} ${what}`);
    if (!ok) failures++;
};

// The checks of src/jit.rs: JIT-compiled evaluators against the interpreter.
for (const line of wasm.jit_smoke().trim().split("\n")) {
    check(line.startsWith("ok"), line.replace(/^(ok|FAIL) +/, ""));
}

// The public entry point.
const out = wasm.jit_evaluate("x^2 + sin(y)", "x, y", new Float64Array([1, 0, 2, Math.PI / 2]));
check(out.length === 2 && out[0] === 1 && Math.abs(out[1] - 5) < 1e-15, `jit_evaluate: ${out}`);
let threw = false;
try {
    wasm.jit_evaluate("x^2", "x, y", new Float64Array([1, 2, 3]));
} catch {
    threw = true;
}
check(threw, "jit_evaluate reports errors");

console.log(failures === 0 ? "all JIT tests passed" : `${failures} JIT test(s) failed`);
process.exit(failures === 0 ? 0 : 1);
