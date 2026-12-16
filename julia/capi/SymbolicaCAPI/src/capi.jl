# Loading of the Rust library and the conventions of its C ABI.

const ABI_VERSION = 1

# Opaque C types, which make handles of different kinds incompatible.
struct CAtom end
struct CMatches end
struct CPoly end
struct CFactors end
struct CEvaluator end
struct CCompiledEvaluator end
struct CViewer end

const CAPI_FUNCTIONS = (
    :sym_abi_version, :sym_version, :sym_last_error, :sym_string_free, :sym_is_licensed,
    :sym_set_license_key,
    # expressions
    :sym_atom_free, :sym_symbol, :sym_atom_parse, :sym_atom_from_i64, :sym_atom_from_ratio,
    :sym_atom_from_f64, :sym_atom_from_complex_f64, :sym_atom_from_decimal, :sym_atom_call,
    :sym_atom_eq, :sym_atom_hash, :sym_atom_byte_size, :sym_atom_to_string,
    :sym_atom_number_kind, :sym_atom_type, :sym_atom_nargs, :sym_atom_arg, :sym_atom_head,
    :sym_atom_to_ratio, :sym_atom_to_complex_f64,
    :sym_atom_neg, :sym_atom_add, :sym_atom_sub, :sym_atom_mul, :sym_atom_div, :sym_atom_pow,
    :sym_atom_sin, :sym_atom_cos, :sym_atom_tan, :sym_atom_exp, :sym_atom_log, :sym_atom_sqrt,
    :sym_atom_expand, :sym_atom_expand_in, :sym_atom_factor, :sym_atom_together,
    :sym_atom_cancel, :sym_atom_derivative, :sym_atom_collect, :sym_atom_collect_symbol,
    :sym_atom_apart, :sym_atom_coefficient, :sym_atom_series, :sym_solve_linear_system,
    :sym_atom_replace, :sym_atom_matches, :sym_matches_free, :sym_matches_len,
    :sym_matches_bindings, :sym_matches_get, :sym_atom_evaluate, :sym_atom_evaluate_complex,
    # polynomials
    :sym_poly_free, :sym_poly_from_atom, :sym_poly_to_atom, :sym_poly_to_string, :sym_poly_eq,
    :sym_poly_neg, :sym_poly_add, :sym_poly_sub, :sym_poly_mul, :sym_poly_div, :sym_poly_rem,
    :sym_poly_gcd, :sym_poly_pow, :sym_poly_content, :sym_poly_nterms, :sym_poly_nvars,
    :sym_poly_variable, :sym_poly_degree, :sym_poly_factor, :sym_factors_free,
    :sym_factors_len, :sym_factors_constant, :sym_factors_get,
    # evaluators
    :sym_evaluator_new, :sym_evaluator_free, :sym_evaluator_shape, :sym_evaluator_evaluate,
    :sym_evaluator_evaluate_complex, :sym_evaluator_compile, :sym_compiled_free,
    :sym_compiled_shape, :sym_compiled_evaluate, :sym_compiled_evaluate_complex,
    # paged MathML viewer
    :sym_pager_javascript, :sym_viewer_from_atom, :sym_viewer_from_poly, :sym_viewer_free,
    :sym_viewer_is_compact, :sym_viewer_initial_page, :sym_viewer_handle_message,
    :sym_viewer_static_html,
)

# The address of every function is looked up once, in `__init__`. This keeps the library
# path a run-time choice without a lookup in every call.
pointer_name(f::Symbol) = Symbol(:ptr_, f)
for f in CAPI_FUNCTIONS
    @eval const $(pointer_name(f)) = Ref{Ptr{Cvoid}}(C_NULL)
end

function library_path()
    haskey(ENV, "SYMBOLICA_CAPI_LIB") && return ENV["SYMBOLICA_CAPI_LIB"]
    target = normpath(joinpath(@__DIR__, "..", "..", "rust", "target"))
    name = (Sys.iswindows() ? "" : "lib") * "symbolica_capi." * Libdl.dlext
    for profile in ("release", "debug")
        path = joinpath(target, profile, name)
        isfile(path) && return path
    end
    error("$name was not found in $target. Run `cargo build --release` in ",
        "$(dirname(target)), or set SYMBOLICA_CAPI_LIB to the path of the library.")
end

function load_library()
    path = library_path()
    library = Libdl.dlopen(path)
    abi = ccall(Libdl.dlsym(library, :sym_abi_version), UInt32, ())
    abi == ABI_VERSION || error("$path has ABI version $abi, but $ABI_VERSION is required")
    for f in CAPI_FUNCTIONS
        getglobal(@__MODULE__, pointer_name(f))[] = Libdl.dlsym(library, f)
    end
end

last_error() = unsafe_string(ccall(ptr_sym_last_error[], Cstring, ()))

# No task switch can happen between the failing call and this one, so that the message is
# read on the thread that stored it.
@noinline function throw_error(code::Cint)
    message = last_error()
    throw(code == 1 ? ArgumentError(message) : ErrorException(message))
end
check(code::Cint) = code == 0 ? nothing : throw_error(code)

function foreign_call(call::Expr, options...)
    pointer = Expr(:ref, pointer_name(call.args[1]))
    target = Expr(:call, Expr(:$, pointer), call.args[2:end]...)
    invocation = Expr(:macrocall, Symbol("@ccall"), LineNumberNode(@__LINE__, @__FILE__),
        options..., Expr(:(::), target, :Cint))
    esc(:(check($invocation)))
end

"""
    @capi sym_function(arg::CType, ...)

Call a function that returns a status code and throw if it failed.
"""
macro capi(call)
    foreign_call(call)
end

"""
    @capi_long sym_function(arg::CType, ...)

Like `@capi`, for calls that may take long. The garbage collector can run on other threads
meanwhile (requires Julia 1.12).
"""
macro capi_long(call)
    options = VERSION >= v"1.12" ? (Expr(:(=), :gc_safe, true),) : ()
    foreign_call(call, options...)
end

"Read and free a string that the library allocated."
function take_string(s::Ref{Ptr{Cchar}})
    ptr = s[]
    try
        unsafe_string(ptr)
    finally
        ccall(ptr_sym_string_free[], Cvoid, (Ptr{Cchar},), ptr)
    end
end

# Every Julia object that owns a handle stores it in the atomic field `ptr` and has `release!`
# as its finalizer. Explicit `finalize(x)` frees the handle early, after which subsequent use of
# `x` throws; callers must not race explicit `finalize(x)` against concurrent uses on other threads.

function release!(x)
    ptr = @atomicswap x.ptr = C_NULL
    ptr == C_NULL || ccall(free_function(typeof(x)), Cvoid, (Ptr{Cvoid},), ptr)
    nothing
end

@inline function handle(x)
    ptr = @atomic :monotonic x.ptr
    ptr == C_NULL && throw(ArgumentError("this $(typeof(x)) has been freed"))
    ptr
end

# Arrays of handles. `ccall` keeps the converted value, and hence all objects, alive.
struct HandleArray{T, C}
    objects::Vector{T}
    ptrs::Vector{Ptr{C}}
end

"Version of the Symbolica library."
version() = unsafe_string(ccall(ptr_sym_version[], Cstring, ()))

"""
    is_licensed()

Whether a valid license is active. The key is taken from [`set_license_key`](@ref) or the
environment variable `SYMBOLICA_LICENSE`. Without a license, Symbolica is restricted to one
instance and one core.
"""
function is_licensed()
    out = Ref{Cint}(0)
    @capi sym_is_licensed(out::Ref{Cint})
    out[] != 0
end

"""
    set_license_key(key)

Activate a license. This must happen before any other use of Symbolica, and only one key can
be used per session.
"""
function set_license_key(key::AbstractString)
    key = String(key)
    @capi_long sym_set_license_key(key::Ptr{UInt8}, sizeof(key)::Csize_t)
end
