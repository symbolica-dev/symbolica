#!/usr/bin/env bash
# Build a Pyodide wheel of Symbolica, with the WebAssembly JIT for evaluators.
#
# Requirements:
# - pyodide-build >= 0.39 (`pip install pyodide-build`). Its `pyodide` CLI downloads the
#   cross-build environment of the target Pyodide version on first use (tested with
#   Pyodide 314.0.7 and emscripten 5.0.3).
# - A Rust toolchain that satisfies Symbolica's MSRV, with the `wasm32-unknown-emscripten`
#   target (`rustup target add wasm32-unknown-emscripten`). The stable toolchain is used by
#   default; the toolchain pinned by older cross-build environments is too old.
#
# Environment variables:
#   SYMBOLICA_PYODIDE_CLI        the pyodide CLI (default: `pyodide` on PATH)
#   SYMBOLICA_PYODIDE_FEATURES   Cargo features (default: python_api,wasm,wasm_jit,bincode,
#                                tracing/release_max_level_info). Without `wasm_jit`,
#                                evaluators are always interpreted.
#   SYMBOLICA_PYODIDE_PROFILE    Cargo profile (default: dev; dev-optim or release are faster)
#   SYMBOLICA_PYODIDE_TOOLCHAIN  rustup toolchain (default: stable)
#   SYMBOLICA_PYODIDE_EXPORTS    symbols that the extension module exports (default: pyinit)
#
# Other arguments are passed to `pyodide build`, for example `-o dist`. Test the wheel with
# tools/smoke_pyodide_symbolica.mjs.
set -euo pipefail

pyodide="${SYMBOLICA_PYODIDE_CLI:-pyodide}"
if ! command -v "${pyodide}" >/dev/null 2>&1; then
    echo "error: pyodide CLI not found. Install it with: pip install 'pyodide-build>=0.39'" >&2
    exit 1
fi

features="${SYMBOLICA_PYODIDE_FEATURES:-python_api,wasm,wasm_jit,bincode,tracing/release_max_level_info}"
profile="${SYMBOLICA_PYODIDE_PROFILE:-dev}"
exports="${SYMBOLICA_PYODIDE_EXPORTS:-pyinit}"
export RUSTUP_TOOLCHAIN="${SYMBOLICA_PYODIDE_TOOLCHAIN:-stable}"

# pyodide-build passes the flags of the emscripten target (such as -sSIDE_MODULE=2) in
# CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS, which RUSTFLAGS would override. This
# also keeps flags for the host, such as `-C target-cpu=native`, out of the WebAssembly build.
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
export MATURIN_PEP517_ARGS="--no-default-features --features ${features} --profile ${profile} --target wasm32-unknown-emscripten"

cd "$(dirname "$0")/.."
"${pyodide}" build . --exports "${exports}" "$@"
