#!/usr/bin/env bash
# Check that Symbolica builds for WebAssembly targets, with and without the WebAssembly JIT.
#
# Usage: tools/check_wasm.sh [--e2e] [--only <pattern>]
#
# Runs `cargo check` of the library for
# - wasm32-unknown-unknown: `wasm`, `wasm,wasm_jit` (no JIT host) and
#   `wasm,wasm_jit_bindgen` (wasm-bindgen host);
# - wasm32-unknown-emscripten: `wasm`, `wasm,wasm_jit` (emscripten host) and the features of
#   the Pyodide wheel, `wasm,python_api,bincode` with and without `wasm_jit`;
# - `native_code_generation` on wasm32-unknown-unknown, which must fail with Symbolica's own
#   error message;
# and
# - checks examples/wasm with and without its `jit` feature;
# - builds examples/typst-plugin, with and without Symbolica's `wasm_jit`, and checks that the
#   plugin imports nothing but Typst's plugin protocol (Typst refuses other imports, such as
#   those of wasm-bindgen or a JIT host). This step needs `node`.
#
# With `--e2e`, it also builds examples/wasm with the `jit` feature, processes it with the
# `wasm-bindgen` CLI and runs the JIT smoke test of examples/wasm/tests/jit.mjs in Node.
# The CLI must have the version of the `wasm-bindgen` crate in examples/wasm/Cargo.lock
# (pin it with `cargo update -p wasm-bindgen --precise <CLI version>` in examples/wasm).
# `--only <pattern>` runs only the steps whose name matches the extended regex <pattern>.
#
# Requirements: the `wasm32-unknown-unknown` and `wasm32-unknown-emscripten` targets
# (`rustup target add wasm32-unknown-unknown wasm32-unknown-emscripten`) of a toolchain that
# satisfies Symbolica's MSRV. The emscripten SDK is not needed for these checks; see
# tools/build_pyodide_wheel.sh and tools/smoke_pyodide_symbolica.mjs for the Pyodide wheel.
#
# Environment variables:
#   CARGO_TARGET_DIR            build directory (default: target/wasm-check)
#   PYO3_CROSS_PYTHON_VERSION   Python version of the Pyodide checks (default: 3.14)
#
# RUSTFLAGS is replaced for every step, so that flags for the host, such as
# `-C target-cpu=native`, do not reach the WebAssembly builds. Warnings are counted but do not
# fail a step. Logs are written to $CARGO_TARGET_DIR/check-logs.
set -uo pipefail

e2e=0
only=""
while [ $# -gt 0 ]; do
    case "$1" in
        --e2e) e2e=1 ;;
        --only)
            shift
            only="${1:-}"
            ;;
        -h | --help)
            sed -n '2,/^set -uo/p' "$0" | sed '$d; s/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "error: unknown argument '$1' (see --help)" >&2
            exit 2
            ;;
    esac
    shift
done

root="$(cd "$(dirname "$0")/.." && pwd)"
target_dir="${CARGO_TARGET_DIR:-${root}/target/wasm-check}"
mkdir -p "${target_dir}"
target_dir="$(cd "${target_dir}" && pwd)"
export CARGO_TARGET_DIR="${target_dir}"
export PYO3_CROSS_PYTHON_VERSION="${PYO3_CROSS_PYTHON_VERSION:-3.14}"
unset CARGO_ENCODED_RUSTFLAGS
logs="${target_dir}/check-logs"
mkdir -p "${logs}"

if command -v rustup >/dev/null 2>&1; then
    installed="$(rustup target list --installed 2>/dev/null)"
    for t in wasm32-unknown-unknown wasm32-unknown-emscripten; do
        if ! grep -qx "${t}" <<<"${installed}"; then
            echo "error: the Rust target ${t} is not installed: rustup target add ${t}" >&2
            exit 2
        fi
    done
fi

# getrandom 0.3 needs a backend on wasm32-unknown-unknown; the examples provide a custom one.
unknown_flags='--cfg getrandom_backend="custom"'
emscripten_flags=''

passed=()
failed=()
skipped=()

# Whether the step `name` is selected by --only.
selected() {
    [ -z "${only}" ] || grep -Eq -- "${only}" <<<"$1"
}

# Print a summary of the warnings and errors in a log.
summarize() {
    local log="$1"
    local warnings
    warnings="$(grep -Ec '^warning: .*generated [0-9]+ warnings?' "${log}" || true)"
    grep -E '^warning: `[^`]+` \((lib|lib test|build script)\) generated [0-9]+ warnings?' "${log}" |
        sed 's/ (run `cargo fix.*//; s/^/    /'
    if [ "${warnings}" = 0 ]; then
        echo "    no warnings"
    fi
}

# The directory `dir` relative to the repository root.
relative() {
    if [ "$1" = "${root}" ]; then echo .; else echo "${1#"${root}"/}"; fi
}

# Run `cargo <args>` in directory `dir` with RUSTFLAGS `flags` as step `name`.
run_cargo() {
    local name="$1" dir="$2" flags="$3"
    shift 3
    selected "${name}" || return 0
    local log="${logs}/${name}.log"
    echo "=== ${name}"
    echo "    (cd $(relative "${dir}") && cargo $*)"
    if (cd "${dir}" && RUSTFLAGS="${flags}" cargo "$@") >"${log}" 2>&1; then
        echo "    PASS"
        summarize "${log}"
        passed+=("${name}")
    else
        echo "    FAIL (log: ${log})"
        grep -E -A8 '^error' "${log}" | head -40 | sed 's/^/    /'
        failed+=("${name}")
    fi
}

# Run `cargo <args>` as step `name`, which must fail with an error that contains `message`.
run_cargo_failure() {
    local name="$1" dir="$2" flags="$3" message="$4"
    shift 4
    selected "${name}" || return 0
    local log="${logs}/${name}.log"
    echo "=== ${name} (must fail)"
    echo "    (cd $(relative "${dir}") && cargo $*)"
    if (cd "${dir}" && RUSTFLAGS="${flags}" cargo "$@") >"${log}" 2>&1; then
        echo "    FAIL: the build succeeded (log: ${log})"
        failed+=("${name}")
    elif grep -qF -- "${message}" "${log}"; then
        echo "    PASS: failed with \"${message}\""
        passed+=("${name}")
    else
        echo "    FAIL: the build failed without \"${message}\" (log: ${log})"
        grep -E -A8 '^error' "${log}" | head -20 | sed 's/^/    /'
        failed+=("${name}")
    fi
}

# Check that the WebAssembly module `wasm` only imports from the module `allowed`.
check_imports() {
    local name="$1" wasm="$2" allowed="$3"
    selected "${name}" || return 0
    echo "=== ${name}"
    if ! command -v node >/dev/null 2>&1; then
        echo "    SKIP: node is not installed"
        skipped+=("${name}")
        return 0
    fi
    local out
    if out="$(node -e '
        const fs = require("fs");
        const [file, allowed] = process.argv.slice(1);
        const imports = WebAssembly.Module.imports(new WebAssembly.Module(fs.readFileSync(file)));
        for (const i of imports) console.log(`${i.module}.${i.name} (${i.kind})`);
        process.exit(imports.every((i) => i.module === allowed) ? 0 : 1);
    ' "${wasm}" "${allowed}" 2>&1)"; then
        echo "    PASS: all imports are from ${allowed}"
        passed+=("${name}")
    else
        echo "    FAIL: imports of ${wasm}:"
        failed+=("${name}")
    fi
    sed 's/^/      /' <<<"${out}"
}

# ---- The library ----
lib_check=(check --lib --no-default-features)
for features in wasm wasm,wasm_jit wasm,wasm_jit_bindgen; do
    run_cargo "unknown-${features//,/-}" "${root}" "${unknown_flags}" \
        "${lib_check[@]}" --target wasm32-unknown-unknown --features "${features}"
done
for features in wasm wasm,wasm_jit wasm,python_api,bincode wasm,python_api,bincode,wasm_jit; do
    run_cargo "emscripten-${features//,/-}" "${root}" "${emscripten_flags}" \
        "${lib_check[@]}" --target wasm32-unknown-emscripten --features "${features}"
done
run_cargo_failure "unknown-native_code_generation" "${root}" "${unknown_flags}" \
    "The \`native_code_generation\` feature is not available on WebAssembly targets" \
    "${lib_check[@]}" --target wasm32-unknown-unknown --features wasm,native_code_generation

# ---- The examples (own workspaces and lock files) ----
wasm_example="${root}/examples/wasm"
run_cargo "example-wasm" "${wasm_example}" "${unknown_flags}" \
    check --target wasm32-unknown-unknown
run_cargo "example-wasm-jit" "${wasm_example}" "${unknown_flags}" \
    check --target wasm32-unknown-unknown --features jit

typst_example="${root}/examples/typst-plugin"
typst_wasm="${target_dir}/wasm32-unknown-unknown/debug/symbolica_typst_plugin.wasm"
for variant in "" "symbolica/wasm_jit"; do
    suffix="${variant:+-${variant#symbolica/}}"
    name="example-typst-plugin${suffix}"
    # The import check needs the build: run both if either is selected.
    selected "${name}" || selected "${name}-imports" || continue
    selection="${only}"
    only=""
    rm -f "${typst_wasm}"
    run_cargo "${name}" "${typst_example}" "${unknown_flags}" \
        build --target wasm32-unknown-unknown ${variant:+--features "${variant}"}
    if [ -f "${typst_wasm}" ]; then
        check_imports "${name}-imports" "${typst_wasm}" typst_env
    else
        echo "=== ${name}-imports"
        echo "    FAIL: ${typst_wasm} was not built"
        failed+=("${name}-imports")
    fi
    only="${selection}"
done

# ---- JIT smoke test of examples/wasm ----
if [ "${e2e}" = 1 ] && selected "example-wasm-jit-e2e"; then
    name="example-wasm-jit-e2e"
    run_cargo "${name}-build" "${wasm_example}" "${unknown_flags}" \
        build --target wasm32-unknown-unknown --features jit
    echo "=== ${name}"
    module="${target_dir}/wasm32-unknown-unknown/debug/symbolica_wasm.wasm"
    pkg="${target_dir}/pkg-jit"
    lock_version="$(grep -A1 '^name = "wasm-bindgen"$' "${wasm_example}/Cargo.lock" 2>/dev/null |
        sed -n 's/^version = "\(.*\)"$/\1/p')"
    cli_version="$(wasm-bindgen --version 2>/dev/null | awk '{print $2}')"
    if ! command -v node >/dev/null 2>&1 || [ -z "${cli_version}" ]; then
        echo "    SKIP: node and the wasm-bindgen CLI are needed"
        skipped+=("${name}")
    elif [ ! -f "${module}" ]; then
        echo "    FAIL: ${module} was not built"
        failed+=("${name}")
    elif [ -n "${lock_version}" ] && [ "${lock_version}" != "${cli_version}" ]; then
        echo "    FAIL: the wasm-bindgen CLI has version ${cli_version}, but examples/wasm/Cargo.lock"
        echo "    has ${lock_version}: cargo update -p wasm-bindgen --precise ${cli_version}"
        failed+=("${name}")
    elif ! wasm-bindgen --target web --out-dir "${pkg}" "${module}" >"${logs}/${name}.log" 2>&1; then
        echo "    FAIL: wasm-bindgen (log: ${logs}/${name}.log)"
        failed+=("${name}")
    elif node "${wasm_example}/tests/jit.mjs" "${pkg}" >>"${logs}/${name}.log" 2>&1; then
        echo "    PASS ($(grep -c '^ok' "${logs}/${name}.log") checks, log: ${logs}/${name}.log)"
        passed+=("${name}")
    else
        echo "    FAIL (log: ${logs}/${name}.log)"
        grep '^FAIL' "${logs}/${name}.log" | sed 's/^/    /'
        failed+=("${name}")
    fi
fi

echo
echo "passed: ${#passed[@]}, failed: ${#failed[@]}, skipped: ${#skipped[@]}"
if [ "${#failed[@]}" -gt 0 ]; then
    printf '  failed: %s\n' "${failed[@]}"
    exit 1
fi
