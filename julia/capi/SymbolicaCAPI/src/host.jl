# Access to the loaded library for companion packages.

"""
    Host

The library loaded by SymbolicaCAPI, for companion packages that call C functions of a host
crate: a Rust `cdylib` that links `symbolica_capi` and exports its `sym_*` functions next to
its own (see `julia/capi/examples/host_plugin`). With `SYMBOLICA_CAPI_LIB` pointing to that
library, both share one Symbolica state, and expressions are exchanged as `Ptr{CAtom}`
handles without copying:

```julia
using SymbolicaCAPI: Host, Expression, @syms
const make_tagged = Ref{Ptr{Cvoid}}()
__init__() = make_tagged[] = Host.dlsym(:demo_ext_make_tagged)

function tagged(e)
    out = Ref{Ptr{Host.CAtom}}(C_NULL)
    GC.@preserve e Host.check(ccall(make_tagged[], Cint,
        (Ptr{Host.CAtom}, Ref{Ptr{Host.CAtom}}), Host.atom_handle(e), out))
    Host.wrap_atom(out[])
end
```

Host functions must follow the conventions of `symbolica_capi.h`: return a status code, report
failures through `sym_last_error`, and hand out handles that `sym_atom_free` releases.
"""
module Host

import Libdl
import ..SymbolicaCAPI
using ..SymbolicaCAPI: CAtom, Expression, Symbolic

function loaded_handle()
    h = SymbolicaCAPI._LIB_HANDLE[]
    h == C_NULL && error("the Symbolica library is not loaded")
    h
end

"The `Libdl` handle of the library that SymbolicaCAPI loaded."
library_handle() = loaded_handle()

"The path of the library that SymbolicaCAPI loaded."
library_path() = (loaded_handle(); SymbolicaCAPI._LIB_PATH[])

"""
    dlsym(name::Symbol) -> Ptr{Cvoid}

The address of the function `name` in the loaded library. Throws if it is missing.
"""
function dlsym(name::Symbol)
    p = dlsym_optional(name)
    p === nothing && error("symbol `$name` is not exported by $(library_path()). Set ",
        "SYMBOLICA_CAPI_LIB to a host library that exports it.")
    p
end

"""
    dlsym_optional(name::Symbol) -> Union{Ptr{Cvoid}, Nothing}

The address of the function `name` in the loaded library, or `nothing`.
"""
function dlsym_optional(name::Symbol)
    p = Libdl.dlsym_e(loaded_handle(), name)
    p == C_NULL ? nothing : p
end

"Whether the loaded library exports `name`."
has_symbol(name::Symbol) = dlsym_optional(name) !== nothing

"""
    wrap_atom(ptr::Ptr{CAtom}) -> Expression

Take ownership of a new expression handle returned by a host function. It is freed with
`sym_atom_free` when the result is garbage collected.
"""
function wrap_atom(ptr::Ptr{CAtom})
    ptr == C_NULL && throw(ArgumentError("null expression handle"))
    SymbolicaCAPI.wrap_atom(ptr)
end

"""
    atom_handle(e) -> Ptr{CAtom}

The handle of an expression, borrowed: keep `e` alive with `GC.@preserve` while the host
uses it, and do not free it. Throws if `e` has been freed.
"""
atom_handle(e::Symbolic) = SymbolicaCAPI.handle(Expression(e))

"""
    check(code::Cint)

Throw the error of a failed host call (`code != 0`), with the message of `last_error()`:
an `ArgumentError` for invalid arguments and an `ErrorException` otherwise.
"""
check(code::Integer) = SymbolicaCAPI.check(Cint(code))

"The message of the last failed call on this thread."
last_error() = SymbolicaCAPI.last_error()

"The ABI version of the `sym_*` functions of the loaded library."
abi_version() = Int(ccall(SymbolicaCAPI.ptr_sym_abi_version[], UInt32, ()))

end
