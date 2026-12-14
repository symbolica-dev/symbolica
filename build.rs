use std::{
    path::{Path, PathBuf},
    process::Command,
};

fn git(directory: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .current_dir(directory)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?.trim().to_string();
    (!text.is_empty()).then_some(text)
}

/// Whether `directory` is the top level of its own git checkout. A vendored
/// copy inside another repository is not: its version and rebuild triggers
/// must not follow the enclosing repository's history.
fn is_own_checkout(directory: &Path) -> bool {
    let Some(top) = git(directory, &["rev-parse", "--show-toplevel"]) else {
        return false;
    };
    match (Path::new(&top).canonicalize(), directory.canonicalize()) {
        (Ok(top), Ok(directory)) => top == directory,
        _ => false,
    }
}

/// Files whose change can change `git describe`: `HEAD`, the checked-out
/// branch ref (or `packed-refs` when that ref is packed) and the tags. Not the
/// whole `refs` directory: another branch or worktree moving must not
/// rebuild this crate.
pub(crate) fn git_metadata_paths(directory: &Path) -> Vec<PathBuf> {
    let git_path = |entry: &str| {
        git(
            directory,
            &["rev-parse", "--path-format=absolute", "--git-path", entry],
        )
        .map(PathBuf::from)
    };
    let mut paths = vec![];
    if let Some(head) = git_path("HEAD") {
        paths.push(head);
    }
    if let Some(branch) = git(directory, &["symbolic-ref", "-q", "HEAD"]) {
        match git_path(&branch) {
            Some(file) if file.exists() => paths.push(file),
            _ => paths.extend(git_path("packed-refs")),
        }
    }
    paths.extend(git_path("refs/tags"));
    paths.into_iter().filter(|path| path.exists()).collect()
}

fn get_git_version(directory: &Path) -> Option<String> {
    git(directory, &["describe", "--tags", "--always"])
}

/// Derive the JIT configuration flags from the enabled features and the target:
///
/// - `symbolica_jit_native`: the SymJIT backend that emits machine code
///   (`native_code_generation` on a target that is not WebAssembly);
/// - `symbolica_jit_wasm`: the symjit-wasm backend that emits WebAssembly modules for a
///   JavaScript host (`wasm_jit` on a WebAssembly target);
/// - `symbolica_jit_wasm_bindgen`: the WebAssembly JIT runs its modules through the
///   wasm-bindgen host (`wasm_jit_bindgen` on `wasm32-unknown-unknown`);
/// - `symbolica_jit_wasm_emscripten`: the WebAssembly JIT runs its modules through the
///   emscripten host, for example in Pyodide (`wasm_jit` on `wasm32-unknown-emscripten`). It
///   needs no link arguments: the host installs its JavaScript glue at the first JIT
///   compilation with `emscripten_run_script`;
/// - `symbolica_jit`: the public JIT API (`jit_compile`, `JITCompiledEvaluator`) is available.
///   On a WebAssembly target without a JavaScript host (for example WASI or a Typst plugin),
///   JIT compilation returns an error.
///
/// `wasm_jit` on a native target only provides the translation to WebAssembly modules.
fn emit_jit_cfgs() {
    for cfg in [
        "symbolica_jit",
        "symbolica_jit_native",
        "symbolica_jit_wasm",
        "symbolica_jit_wasm_bindgen",
        "symbolica_jit_wasm_emscripten",
    ] {
        println!("cargo::rustc-check-cfg=cfg({cfg})");
    }
    let feature = |name: &str| std::env::var_os(format!("CARGO_FEATURE_{name}")).is_some();
    let wasm = std::env::var("CARGO_CFG_TARGET_FAMILY")
        .unwrap_or_default()
        .split(',')
        .any(|family| family == "wasm");

    let target = |name: &str| std::env::var(format!("CARGO_CFG_TARGET_{name}")).unwrap_or_default();

    let native = feature("NATIVE_CODE_GENERATION") && !wasm;
    let wasm_jit = feature("WASM_JIT") && wasm;
    if native {
        println!("cargo::rustc-cfg=symbolica_jit_native");
    }
    if wasm_jit {
        println!("cargo::rustc-cfg=symbolica_jit_wasm");
        if feature("WASM_JIT_BINDGEN") && target("ARCH") == "wasm32" && target("OS") == "unknown" {
            println!("cargo::rustc-cfg=symbolica_jit_wasm_bindgen");
        }
        if target("ARCH") == "wasm32" && target("OS") == "emscripten" {
            println!("cargo::rustc-cfg=symbolica_jit_wasm_emscripten");
        }
    }
    if native || wasm_jit {
        println!("cargo::rustc-cfg=symbolica_jit");
    }
}

fn main() {
    emit_jit_cfgs();

    let cargo_version = std::env::var("CARGO_PKG_VERSION").unwrap();
    let directory =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_else(|| ".".into()));
    let own = is_own_checkout(&directory);

    let version = own
        .then(|| get_git_version(&directory))
        .flatten()
        .unwrap_or(cargo_version);

    println!("cargo:rustc-env=SYMBOLICA_VERSION=symbolica-{}", version);
    if own {
        for path in git_metadata_paths(&directory) {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
}
