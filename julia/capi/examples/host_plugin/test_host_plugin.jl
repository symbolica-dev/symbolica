# End-to-end test of a host crate: SymbolicaCAPI loads `libsymbolica_host_plugin`, which
# exports all `sym_*` functions and the `demo_ext_*` functions of `src/lib.rs`, and both sides
# share one Symbolica state and exchange expression handles without copying.
#
#     cargo build --release -p symbolica-host-plugin --manifest-path julia/capi/rust/Cargo.toml
#     julia --project=julia/capi/SymbolicaCAPI julia/capi/examples/host_plugin/test_host_plugin.jl
#
# `SYMBOLICA_CAPI_LIB` defaults to the release build of the plugin.

import Libdl

const PLUGIN_NAME = (Sys.iswindows() ? "" : "lib") * "symbolica_host_plugin." * Libdl.dlext
if !haskey(ENV, "SYMBOLICA_CAPI_LIB")
    ENV["SYMBOLICA_CAPI_LIB"] =
        normpath(joinpath(@__DIR__, "..", "..", "rust", "target", "release", PLUGIN_NAME))
end

using Test
using SymbolicaCAPI
using SymbolicaCAPI: Host
using SymbolicaCAPI.Host: CAtom

# Thin wrappers of the host functions, as a companion package would write them.
const DEMO = (
    abi_version = Ref{Ptr{Cvoid}}(),
    make_tagged = Ref{Ptr{Cvoid}}(),
    same_symbol_id = Ref{Ptr{Cvoid}}(),
    symbol_id = Ref{Ptr{Cvoid}}(),
    lookup_symbol = Ref{Ptr{Cvoid}}(),
)
for (name, ref) in pairs(DEMO)
    ref[] = Host.dlsym(Symbol(:demo_ext_, name))
end

demo_abi_version() = ccall(DEMO.abi_version[], UInt32, ())

function make_tagged(e)
    e = Expression(e)
    out = Ref{Ptr{CAtom}}(C_NULL)
    GC.@preserve e Host.check(ccall(DEMO.make_tagged[], Cint,
        (Ptr{CAtom}, Ref{Ptr{CAtom}}), Host.atom_handle(e), out))
    Host.wrap_atom(out[])
end

function same_symbol_id(a, b)
    a, b = Expression(a), Expression(b)
    out = Ref{Cint}(-1)
    GC.@preserve a b Host.check(ccall(DEMO.same_symbol_id[], Cint,
        (Ptr{CAtom}, Ptr{CAtom}, Ref{Cint}), Host.atom_handle(a), Host.atom_handle(b), out))
    out[] == 1
end

function symbol_id(a)
    a = Expression(a)
    out = Ref{UInt32}(0)
    GC.@preserve a Host.check(ccall(DEMO.symbol_id[], Cint, (Ptr{CAtom}, Ref{UInt32}),
        Host.atom_handle(a), out))
    out[]
end

function lookup_symbol(name::AbstractString)
    name = String(name)
    out = Ref{Ptr{CAtom}}(C_NULL)
    Host.check(ccall(DEMO.lookup_symbol[], Cint, (Ptr{UInt8}, Csize_t, Ref{Ptr{CAtom}}),
        name, sizeof(name), out))
    Host.wrap_atom(out[])
end

@testset "host plugin" begin
    @testset "one library with the whole C ABI" begin
        @test basename(Host.library_path()) == PLUGIN_NAME
        @test realpath(Host.library_path()) == realpath(ENV["SYMBOLICA_CAPI_LIB"])
        @test Host.abi_version() == 1
        @test Host.has_symbol(:demo_ext_abi_version)
        @test !Host.has_symbol(:demo_ext_nonexistent)
        @test demo_abi_version() == 1
        for f in SymbolicaCAPI.CAPI_FUNCTIONS
            Host.has_symbol(f) || error("$f is missing from $(Host.library_path())")
        end
        @test length(SymbolicaCAPI.CAPI_FUNCTIONS) == 289
        # Exports of the plugin, header and capi.jl agree (needs `nm`).
        abi = Module()
        Base.include(abi, joinpath(@__DIR__, "..", "..", "tools", "check_abi.jl"))
        if Sys.which("nm") !== nothing
            exported = Base.invokelatest(abi.extract_cdylib_exports, Host.library_path())
            @test exported == Set(String.(SymbolicaCAPI.CAPI_FUNCTIONS))
        end
        @test Base.invokelatest(abi.check_abi, normpath(joinpath(@__DIR__, "..", ".."))) == 289
    end

    @testset "one symbol table" begin
        @syms x y
        @test same_symbol_id(x, x)
        @test same_symbol_id(x, S("x"))
        @test !same_symbol_id(x, y)
        # A symbol defined in Julia is found by name in Rust, with the same ID...
        fresh = S("host_plugin_fresh_$(rand(UInt32))")
        found = lookup_symbol("julia::" * string(fresh))
        @test found == fresh
        @test symbol_id(found) == symbol_id(fresh)
        @test symbol_id(x) != symbol_id(y)
        # ...and a name never defined is not.
        @test_throws ArgumentError lookup_symbol("julia::host_plugin_never_defined_xyz")
        @test occursin("is not defined", Host.last_error())
        @test_throws ArgumentError symbol_id(x + 1)
        @test occursin("expected a variable", Host.last_error())
        @test_throws ArgumentError lookup_symbol("not qualified")
    end

    @testset "zero-copy expressions" begin
        @syms x y a_ b_
        tag = S("symbolica_host_plugin::demo_tag")
        t = make_tagged(x + 1)
        @test t isa Expression
        @test t == tag(x + 1, x + 1)
        # The attribute set in Rust applies to expressions built in Julia.
        @test tag(y, x) == tag(x, y)
        @test expand(t) == t
        @test expand(make_tagged(x) * (x + y)) == tag(x, x) * x + tag(x, x) * y
        @test replace(t, tag(a_, b_) => a_ * b_) == (x + 1)^2
        @test iszero(expand(replace(t, tag(a_, b_) => a_ * b_) - (x^2 + 2x + 1)))
        @test occursin("demo_tag", Print.latex(t))
        @test occursin("<mi>demo_tag</mi>", Print.mathml(t))
        @test occursin("demo_tag", repr(MIME"text/html"(), MathMLViewer(t)))
        @test derivative(make_tagged(x^2), x) isa Expression
        # Results of the plugin are owned by Julia and freed by its finalizer.
        for _ in 1:1000
            make_tagged(x)
        end
        GC.gc()
        @test make_tagged(y) == tag(y, y)
    end
end
