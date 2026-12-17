# Host crate example

A Rust crate built on Symbolica (such as spenso) can ship its own C functions to Julia without
a second copy of Symbolica: it builds one `cdylib` that links `symbolica_capi` as an `rlib`.
That library exports all `sym_*` functions next to the crate's own ones. SymbolicaCAPI.jl loads
it in place of `libsymbolica_capi`, and a companion Julia package calls the crate's functions
through `SymbolicaCAPI.Host`. Both sides share one Symbolica state (symbols, attributes,
namespaces, license) and pass expressions as `SymAtom*` handles, without copying.

```rust
symbolica_capi::export_symbolica_capi!(); // links all `sym_*` functions

#[unsafe(no_mangle)]
pub unsafe extern "C" fn demo_ext_make_tagged(arg: *const SymAtom, out: *mut *mut SymAtom) -> i32 {
    unsafe { produce(out, || { let a = atom(arg)?; Ok(tag().call((a, a))) }) }
}
```

```julia
f = Host.dlsym(:demo_ext_make_tagged)
out = Ref{Ptr{Host.CAtom}}(C_NULL)
GC.@preserve e Host.check(ccall(f, Cint, (Ptr{Host.CAtom}, Ref{Ptr{Host.CAtom}}),
    Host.atom_handle(e), out))
tagged = Host.wrap_atom(out[])  # an Expression, freed by SymbolicaCAPI's finalizer
```

## Build and test

```sh
cd julia/capi/rust
cargo build --release -p symbolica-host-plugin
SYMBOLICA_CAPI_LIB=$PWD/target/release/libsymbolica_host_plugin.so \
    julia --project=../SymbolicaCAPI ../examples/host_plugin/test_host_plugin.jl
```

This crate is a non-default member of the SymbolicaCAPI workspace, so it reuses its compiled
dependencies and builds in seconds. A real host is its own workspace and must:

- depend on the same `symbolica` as `symbolica_capi` (it is re-exported as
  `symbolica_capi::symbolica`), and copy the `[patch.crates-io]` section of
  `../../rust/Cargo.toml`, since Cargo ignores the patches of dependencies;
- keep `panic = "unwind"`, since every entry point turns panics into status codes;
- follow the conventions of `symbolica_capi.h` in its own functions: return a status code
  (use `guard` or `produce`), report failures through the last error, and hand out handles
  that `sym_atom_free` releases (`write_handle`);
- define its symbols with attributes in `symbolica::initialize!`. Otherwise a client can
  define the same name first without attributes (`S("crate::name")` in Julia), after which
  `symbol!("name"; Symmetric)` fails.

Load only the host library: a second library that links its own Symbolica has a separate
state, and its handles must never be passed to the other one.
