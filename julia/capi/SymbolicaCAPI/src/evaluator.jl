# Numerical evaluation of expressions at many points.

"""
    AbstractEvaluator

Supertype of [`Evaluator`](@ref), [`CompiledEvaluator`](@ref) and
[`DifferentiableEvaluator`](@ref). All of them support the same calls, which dispatch on the
element and container type of the input:

| input                                   | result                     |
|:----------------------------------------|:---------------------------|
| `NTuple{n_params, <:Real}`              | `NTuple{n_outputs, Float64}` (a `Vector` for an `Evaluator`) |
| `NTuple{n_params, <:Number}` (complex)  | `NTuple{n_outputs, ComplexF64}` (a `Vector` for an `Evaluator`) |
| `AbstractVector{<:Real}`                | `Vector{Float64}`          |
| `AbstractVector{<:Complex}`             | `Vector{ComplexF64}`       |
| `AbstractMatrix{<:Real}` (sample per column) | `Matrix{Float64}`     |
| `AbstractMatrix{<:Complex}`             | `Matrix{ComplexF64}`       |

Use them as `evaluate(ev, x)`, `ev(x)`, `ev(x1, x2, ...)`, in place as `evaluate!(out, ev, x)`
or `ev(out, x)`, and force the number type with `evaluate(ComplexF64, ev, x)`.
"""
abstract type AbstractEvaluator end

"""
    Evaluator(expressions, params; optimization_level = 2, cores = 1)

An optimized evaluator of one or more expressions, as a function of the variables or functions
`params`, which can also be given as Julia `Symbol`s, as in `Evaluator(x^2 + y, [:x, :y])`. A
single expression can be given without a vector.

The optimization level determines the effort to reduce the number of operations: 0 does not
search for a factorized form, 1 tries one, 2 tries 10 and 3 tries 100. `cores` threads are used for
this, which requires a license.

An evaluator can be used by several threads at the same time. See [`AbstractEvaluator`](@ref)
and [`evaluate`](@ref) for its use and [`compile`](@ref) for a faster version.
"""
mutable struct Evaluator <: AbstractEvaluator
    @atomic ptr::Ptr{CEvaluator}
    const n_params::Int
    const n_outputs::Int

    function Evaluator(expressions::AbstractVector, params::AbstractVector;
            optimization_level::Integer = 2, cores::Integer = 1)
        0 <= optimization_level <= 3 ||
            throw(ArgumentError("the optimization level must be between 0 and 3"))
        iterations = (0, 1, 10, 100)[optimization_level + 1]
        cpe_iterations = optimization_level == 0 ? 0 : -1 # unlimited
        expressions = Expression[expressions...]
        params = Expression[Expression(p) for p in params] # `Expression(:x)` is the variable x
        out = Ref{Ptr{CEvaluator}}(C_NULL)
        @capi_long sym_evaluator_new(
            expressions::Ptr{Ptr{CAtom}}, length(expressions)::Csize_t,
            params::Ptr{Ptr{CAtom}}, length(params)::Csize_t,
            iterations::Csize_t, cpe_iterations::Int64, cores::Csize_t,
            out::Ref{Ptr{CEvaluator}})
        finalizer(release!, new(out[], length(params), length(expressions)))
    end
end
Evaluator(e::Number, params::AbstractVector; options...) =
    Evaluator(Expression[e], params; options...)

"""
    compile(ev::Evaluator; optimization_level = 3) -> CompiledEvaluator{NIn, NOut}

Compile to machine code in memory. This uses the SymJIT compiler that is part of the library, so
that no external compiler is needed. The input and output arities `(NIn, NOut)` are type
parameters, so that evaluation at a tuple, `ev((x, y))` or `ev(x, y)`, returns an
`NTuple{NOut}` without allocating (see also the `StaticArrays` extension).
"""
mutable struct CompiledEvaluator{NIn, NOut} <: AbstractEvaluator
    @atomic ptr::Ptr{CCompiledEvaluator}

    global function compile(ev::Evaluator; optimization_level::Integer = 3)
        0 <= optimization_level <= 3 ||
            throw(ArgumentError("optimization_level must be between 0 and 3"))
        out = Ref{Ptr{CCompiledEvaluator}}(C_NULL)
        @capi_long sym_evaluator_compile(
            ev::Ptr{CEvaluator}, optimization_level::UInt8, out::Ref{Ptr{CCompiledEvaluator}})
        finalizer(release!, new{ev.n_params, ev.n_outputs}(out[]))
    end
end

@inline function Base.getproperty(ev::CompiledEvaluator{NIn, NOut}, name::Symbol) where {NIn, NOut}
    name === :n_params && return NIn
    name === :n_outputs && return NOut
    getfield(ev, name)
end
Base.propertynames(::CompiledEvaluator) = (:ptr, :n_params, :n_outputs)

"Number of input parameters of an evaluator."
n_params(ev::Evaluator) = ev.n_params
@inline n_params(::CompiledEvaluator{NIn, NOut}) where {NIn, NOut} = NIn
@inline n_params(::Type{<:CompiledEvaluator{NIn}}) where {NIn} = NIn

"Number of outputs of an evaluator."
n_outputs(ev::Evaluator) = ev.n_outputs
@inline n_outputs(::CompiledEvaluator{NIn, NOut}) where {NIn, NOut} = NOut
@inline n_outputs(::Type{<:CompiledEvaluator{NIn, NOut}}) where {NIn, NOut} = NOut

free_function(::Type{Evaluator}) = ptr_sym_evaluator_free[]
free_function(::Type{<:CompiledEvaluator}) = ptr_sym_compiled_free[]
Base.deepcopy_internal(x::Union{Evaluator, CompiledEvaluator}, ::IdDict) = x
Base.cconvert(::Type{Ptr{CEvaluator}}, ev::Evaluator) = ev
Base.unsafe_convert(::Type{Ptr{CEvaluator}}, ev::Evaluator) = handle(ev)
Base.cconvert(::Type{Ptr{CCompiledEvaluator}}, ev::CompiledEvaluator) = ev
Base.unsafe_convert(::Type{Ptr{CCompiledEvaluator}}, ev::CompiledEvaluator) = handle(ev)

Base.show(io::IO, ev::AbstractEvaluator) =
    print(io, nameof(typeof(ev)), "(", n_params(ev), " parameters, ", n_outputs(ev), " outputs)")
Base.broadcastable(ev::AbstractEvaluator) = Ref(ev)

# The number type in which an input is evaluated.
const EvalNumber = Union{Float64, ComplexF64}

for (T, C, real_call, complex_call) in (
        (:Evaluator, :CEvaluator, :sym_evaluator_evaluate, :sym_evaluator_evaluate_complex),
        (:CompiledEvaluator, :CCompiledEvaluator, :sym_compiled_evaluate,
            :sym_compiled_evaluate_complex)),
    (N, call) in ((:Float64, real_call), (:ComplexF64, complex_call))

    @eval unsafe_evaluate!(out::DenseArray{$N}, ev::$T, inputs::DenseArray{$N}, samples::Int) =
        @capi_long $call(
            ev::Ptr{$C}, inputs::Ptr{$N}, out::Ptr{$N}, samples::Csize_t)
end

# Static arity: evaluation at a tuple on the stack, without allocation.

@inline function _evaluate_tuple(::Type{T}, ev::CompiledEvaluator{NIn, NOut},
        x::NTuple{NIn, T}) where {T <: EvalNumber, NIn, NOut}
    in_ref = Ref{NTuple{NIn, T}}(x)
    out_ref = Ref{NTuple{NOut, T}}()
    GC.@preserve in_ref out_ref begin
        if T === Float64
            @capi sym_compiled_evaluate(
                ev::Ptr{CCompiledEvaluator},
                Base.unsafe_convert(Ptr{Float64}, in_ref)::Ptr{Float64},
                Base.unsafe_convert(Ptr{Float64}, out_ref)::Ptr{Float64},
                Csize_t(1)::Csize_t)
        else
            @capi sym_compiled_evaluate_complex(
                ev::Ptr{CCompiledEvaluator},
                Base.unsafe_convert(Ptr{ComplexF64}, in_ref)::Ptr{ComplexF64},
                Base.unsafe_convert(Ptr{ComplexF64}, out_ref)::Ptr{ComplexF64},
                Csize_t(1)::Csize_t)
        end
    end
    out_ref[]
end

# The element type is the narrowest of `Float64` and `ComplexF64` that holds all inputs.
_tuple_vector(x::Tuple{Vararg{Real}}) = Float64[x...]
_tuple_vector(x::Tuple{Vararg{Number}}) = ComplexF64[x...]

"""
    evaluate(ev::AbstractEvaluator, x) -> outputs
    evaluate(T, ev::AbstractEvaluator, x) -> outputs

Evaluate at the point `x` (a tuple or vector of `n_params` numbers) or at many points: a matrix
of size `(n_params, n_samples)`, whose result has the size `(n_outputs, n_samples)`. Every
*column* is a sample: as Julia arrays are column-major, this is the native layout of Symbolica
and a `Matrix{Float64}` is passed without a copy. Use `permutedims` for data with a sample in
every row.

Real inputs are evaluated in `Float64` and complex ones in `ComplexF64`; pass
`T = ComplexF64` to evaluate real inputs over the complex numbers. A
[`CompiledEvaluator`](@ref) and a [`DifferentiableEvaluator`](@ref) return an
`NTuple{n_outputs}` for a tuple input, without allocating. See [`AbstractEvaluator`](@ref).

Evaluators are callable: `ev(x)` is `evaluate(ev, x)`, `ev(x1, x2, ...)` is
`evaluate(ev, (x1, x2, ...))` and `ev(out, x)` is `evaluate!(out, ev, x)`.
"""
@inline evaluate(ev::CompiledEvaluator{NIn}, x::NTuple{NIn, Real}) where {NIn} =
    _evaluate_tuple(Float64, ev, map(Float64, x))
@inline evaluate(ev::CompiledEvaluator{NIn}, x::NTuple{NIn, Number}) where {NIn} =
    _evaluate_tuple(ComplexF64, ev, map(ComplexF64, x))
evaluate(ev::CompiledEvaluator, x::Tuple{Vararg{Number}}) = throw(DimensionMismatch(
    "expected $(n_params(ev)) parameters, got $(length(x))"))
evaluate(ev::Evaluator, x::Tuple{Vararg{Number}}) = evaluate(ev, _tuple_vector(x))

evaluate(ev::AbstractEvaluator, inputs::AbstractVecOrMat{<:Real}) =
    _evaluate_as(Float64, ev, inputs)
evaluate(ev::AbstractEvaluator, inputs::AbstractVecOrMat{<:Complex}) =
    _evaluate_as(ComplexF64, ev, inputs)
evaluate(ev::AbstractEvaluator, inputs::AbstractVecOrMat{<:Number}) =
    _evaluate_as(all(x -> x isa Real, inputs) ? Float64 : ComplexF64, ev, inputs)

@inline evaluate(::Type{T}, ev::CompiledEvaluator{NIn}, x::NTuple{NIn, Number}) where {
    T <: EvalNumber, NIn} = _evaluate_tuple(T, ev, map(T, x))
evaluate(::Type{T}, ev::CompiledEvaluator, x::Tuple{Vararg{Number}}) where {T <: EvalNumber} =
    throw(DimensionMismatch("expected $(n_params(ev)) parameters, got $(length(x))"))
evaluate(::Type{T}, ev::Evaluator, x::Tuple{Vararg{Number}}) where {T <: EvalNumber} =
    _evaluate_as(T, ev, T[x...])
evaluate(::Type{T}, ev::AbstractEvaluator, inputs::AbstractVecOrMat{<:Number}) where {
    T <: EvalNumber} = _evaluate_as(T, ev, inputs)

_evaluate_as(::Type{T}, ev::AbstractEvaluator, input::DenseVector{T}) where {T <: EvalNumber} =
    evaluate!(Vector{T}(undef, n_outputs(ev)), ev, input)
_evaluate_as(::Type{T}, ev::AbstractEvaluator, inputs::DenseMatrix{T}) where {T <: EvalNumber} =
    evaluate!(Matrix{T}(undef, n_outputs(ev), size(inputs, 2)), ev, inputs)
_evaluate_as(::Type{T}, ev::AbstractEvaluator, inputs::AbstractVecOrMat) where {T <: EvalNumber} =
    _evaluate_as(T, ev, convert(Array{T}, inputs))

"""
    evaluate!(outputs, ev, inputs) -> outputs

In-place version of [`evaluate`](@ref) for a vector (one point) or a matrix (a point per
column). `outputs` contains `Float64` or `ComplexF64`, and `inputs` are converted to it. With
dense arrays of the same element type nothing is allocated; they must not overlap.
"""
function evaluate!(outputs::DenseVecOrMat{T}, ev::AbstractEvaluator,
        inputs::DenseVecOrMat{T}) where {T <: EvalNumber}
    samples = size(inputs, 2)
    size(inputs, 1) == n_params(ev) || throw(DimensionMismatch(
        "expected $(n_params(ev)) parameters per sample (column), got $(size(inputs, 1))"))
    (size(outputs, 1), size(outputs, 2)) == (n_outputs(ev), samples) ||
        throw(DimensionMismatch("expected outputs of size $((n_outputs(ev), samples)), " *
                                "got $(size(outputs))"))
    Base.mightalias(outputs, inputs) &&
        throw(ArgumentError("the inputs and outputs must not overlap"))
    unsafe_evaluate!(outputs, ev, inputs, samples)
    outputs
end

function evaluate!(outputs::AbstractVecOrMat{T}, ev::AbstractEvaluator,
        inputs::AbstractVecOrMat{<:Number}) where {T <: EvalNumber}
    result = _evaluate_as(T, ev, inputs)
    size(outputs, 1) == size(result, 1) && size(outputs, 2) == size(result, 2) ||
        throw(DimensionMismatch("expected outputs of size $(size(result)), got $(size(outputs))"))
    copyto!(outputs, result)
    outputs
end

# Callable evaluators. The argument types are disjoint: containers for `ev(x)` and
# `ev(out, x)`, numbers for `ev(x1, x2, ...)`.
(ev::AbstractEvaluator)(x::Union{AbstractVecOrMat, Tuple}) = evaluate(ev, x)
(ev::AbstractEvaluator)(out::AbstractVecOrMat, x::AbstractVecOrMat) = evaluate!(out, ev, x)
(ev::AbstractEvaluator)(x1::Number, xs::Number...) = evaluate(ev, (x1, xs...))
