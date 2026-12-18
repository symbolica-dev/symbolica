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
struct CRenderOptions end
struct CPrintFragment end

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
    # finite-field polynomials
    :sym_ffpoly_free, :sym_ffpoly_from_atom, :sym_ffpoly_to_atom, :sym_ffpoly_to_string,
    :sym_ffpoly_eq, :sym_ffpoly_neg, :sym_ffpoly_add, :sym_ffpoly_sub, :sym_ffpoly_mul,
    :sym_ffpoly_div, :sym_ffpoly_rem, :sym_ffpoly_gcd, :sym_ffpoly_pow, :sym_ffpoly_nterms,
    :sym_ffpoly_degree, :sym_ffpoly_prime, :sym_ffpoly_factor, :sym_fffactors_free,
    :sym_fffactors_len, :sym_fffactors_constant, :sym_fffactors_get,
    # rational polynomials (Z and Zp64)
    :sym_ratpoly_free, :sym_ratpoly_from_atom, :sym_ratpoly_to_atom, :sym_ratpoly_to_string,
    :sym_ratpoly_eq, :sym_ratpoly_neg, :sym_ratpoly_add, :sym_ratpoly_sub, :sym_ratpoly_mul,
    :sym_ratpoly_div, :sym_ratpoly_pow, :sym_ratpoly_numerator, :sym_ratpoly_denominator,
    :sym_ffratpoly_free, :sym_ffratpoly_from_atom, :sym_ffratpoly_to_atom,
    :sym_ffratpoly_to_string, :sym_ffratpoly_eq, :sym_ffratpoly_neg, :sym_ffratpoly_add,
    :sym_ffratpoly_sub, :sym_ffratpoly_mul, :sym_ffratpoly_div, :sym_ffratpoly_pow,
    :sym_ffratpoly_numerator, :sym_ffratpoly_denominator, :sym_ffratpoly_prime,
    # series
    :sym_series_free, :sym_series_from_atom, :sym_series_to_atom, :sym_series_to_string,
    :sym_series_eq, :sym_series_neg, :sym_series_add, :sym_series_sub, :sym_series_mul,
    :sym_series_div, :sym_series_pow, :sym_series_rpow, :sym_series_sin, :sym_series_cos,
    :sym_series_exp, :sym_series_log, :sym_series_derivative, :sym_series_integrate,
    :sym_series_coefficient, :sym_series_relative_order, :sym_series_absolute_order,
    # exact symbolic & finite-field matrices
    :sym_matrix_free, :sym_matrix_new, :sym_matrix_shape, :sym_matrix_get, :sym_matrix_add,
    :sym_matrix_sub, :sym_matrix_mul, :sym_matrix_transpose, :sym_matrix_det, :sym_matrix_inv,
    :sym_matrix_solve, :sym_matrix_row_reduce, :sym_matrix_from_ratpoly,
    :sym_matrix_get_ratpoly, :sym_matrix_det_ratpoly,
    :sym_ffmatrix_free, :sym_ffmatrix_new, :sym_ffmatrix_shape, :sym_ffmatrix_prime,
    :sym_ffmatrix_get, :sym_ffmatrix_add, :sym_ffmatrix_sub, :sym_ffmatrix_mul,
    :sym_ffmatrix_transpose, :sym_ffmatrix_det, :sym_ffmatrix_inv, :sym_ffmatrix_solve,
    :sym_ffmatrix_row_reduce,
    # general symbolic solver
    :sym_solve, :sym_solutionset_free, :sym_solutionset_len, :sym_solutionset_is_complete,
    :sym_solutionset_sol_len, :sym_solutionset_sol_get, :sym_solutionset_to_string,
    # conditions and conditional replacement
    :sym_condition_free, :sym_condition_and, :sym_condition_or, :sym_condition_not,
    :sym_condition_req_type, :sym_condition_req_lit, :sym_condition_req_len,
    :sym_condition_relation, :sym_atom_replace_cond,
    # transformers
    :sym_transformer_new, :sym_transformer_free, :sym_transformer_push_expand,
    :sym_transformer_push_collect, :sym_transformer_push_collect_symbol,
    :sym_transformer_push_factor, :sym_transformer_push_together,
    :sym_transformer_push_cancel, :sym_transformer_push_apart,
    :sym_transformer_push_derivative, :sym_transformer_push_replace,
    :sym_transformer_push_repeat, :sym_transformer_concat, :sym_transformer_execute,
    # numerical integration
    :sym_integrator_continuous, :sym_integrator_free, :sym_integrator_dims,
    :sym_integrator_integrate_cfunc, :sym_integrator_integrate_compiled,
    :sym_integrator_sample_batch, :sym_integrator_update,
    # graphs
    :sym_graph_new, :sym_graph_free, :sym_graph_add_node, :sym_graph_add_edge,
    :sym_graph_counts, :sym_graph_is_connected, :sym_graph_is_isomorphic,
    :sym_graph_canonize, :sym_graph_to_dot, :sym_graph_to_mermaid,
    # binary serialization
    :sym_atom_serialize, :sym_atom_deserialize, :sym_bytes_free,
    # structured rendering, PrintFragment templates & unified MathML viewers
    :sym_render_options_free, :sym_render_options_from_config,
    :sym_fragment_free, :sym_fragment_clone, :sym_fragment_text, :sym_fragment_styled,
    :sym_fragment_raw, :sym_fragment_arg, :sym_fragment_index, :sym_fragment_arguments,
    :sym_fragment_arg_range, :sym_fragment_accent, :sym_fragment_fenced, :sym_fragment_infix,
    :sym_fragment_infix_between, :sym_fragment_fraction, :sym_fragment_root,
    :sym_fragment_subscript, :sym_fragment_superscript, :sym_fragment_scripts,
    :sym_fragment_tensor, :sym_fragment_sequence, :sym_fragment_with_precedence,
    :sym_fragment_as_head, :sym_fragment_validate, :sym_symbol_with_display,
    :sym_symbol_with_display_pair, :sym_fragment_tensor_with_indices, :sym_fragment_validate_for,
    :sym_render_atom, :sym_render_poly, :sym_render_ffpoly, :sym_render_ratpoly,
    :sym_render_ffratpoly, :sym_render_series, :sym_render_matrix, :sym_render_ffmatrix,
    :sym_viewer_from_ffpoly, :sym_viewer_from_ratpoly, :sym_viewer_from_ffratpoly,
    :sym_viewer_from_series, :sym_viewer_from_matrix, :sym_viewer_from_ffmatrix,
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

# The library opened by `load_library`, for companion packages; see `Host`.
const _LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const _LIB_PATH = Ref{String}("")

function load_library()
    path = library_path()
    library = Libdl.dlopen(path)
    # Validate and resolve every symbol before publishing anything, so that a failed load
    # neither leaks the library handle nor leaves the function pointers half initialized.
    pointers = try
        abi = ccall(Libdl.dlsym(library, :sym_abi_version), UInt32, ())
        abi == ABI_VERSION || error("$path has ABI version $abi, but $ABI_VERSION is required")
        Ptr{Cvoid}[Libdl.dlsym(library, f) for f in CAPI_FUNCTIONS]
    catch
        Libdl.dlclose(library)
        rethrow()
    end
    for (f, p) in zip(CAPI_FUNCTIONS, pointers)
        getglobal(@__MODULE__, pointer_name(f))[] = p
    end
    _LIB_PATH[] = try
        Libdl.dlpath(library)
    catch
        abspath(path)
    end
    _LIB_HANDLE[] = library
    nothing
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

# `deepcopy` must never duplicate the pointer of a handle, which would then be freed twice.
# Logically immutable handles define `Base.deepcopy_internal(x, ::IdDict) = x`: the copy is the
# same object, with one finalizer. Handles with mutable native state refuse to be copied.
@noinline _refuse_deepcopy(x) = throw(ArgumentError(
    "a $(nameof(typeof(x))) owns mutable native state and cannot be deep-copied; " *
    "create a new one instead"))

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
