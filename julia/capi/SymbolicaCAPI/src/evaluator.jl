# Numerical evaluation of expressions at many points.

abstract type AbstractEvaluator end

"""
    Evaluator(expressions, params; optimization_level = 2, cores = 1)

An optimized evaluator of one or more expressions, as a function of the variables or functions
`params`. A single expression can be given without a vector.

The optimization level determines the effort to reduce the number of operations: 0 does not
search for a factorized form, 1 tries one, 2 tries 10 and 3 tries 100. `cores` threads are used for
this, which requires a license.

An evaluator can be used by several threads at the same time. See [`evaluate`](@ref) for its use
and [`compile`](@ref) for a faster version.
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
        expressions, params = Expression[expressions...], Expression[params...]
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
    compile(ev::Evaluator; optimization_level = 3) -> CompiledEvaluator

Compile to machine code in memory. This uses the SymJIT compiler that is part of the library, so
that no external compiler is needed.
"""
mutable struct CompiledEvaluator <: AbstractEvaluator
    @atomic ptr::Ptr{CCompiledEvaluator}
    const n_params::Int
    const n_outputs::Int

    global function compile(ev::Evaluator; optimization_level::Integer = 3)
        0 <= optimization_level <= 3 ||
            throw(ArgumentError("optimization_level must be between 0 and 3"))
        out = Ref{Ptr{CCompiledEvaluator}}(C_NULL)
        @capi_long sym_evaluator_compile(
            ev::Ptr{CEvaluator}, optimization_level::UInt8, out::Ref{Ptr{CCompiledEvaluator}})
        finalizer(release!, new(out[], ev.n_params, ev.n_outputs))
    end
end

free_function(::Type{Evaluator}) = ptr_sym_evaluator_free[]
free_function(::Type{CompiledEvaluator}) = ptr_sym_compiled_free[]
Base.cconvert(::Type{Ptr{CEvaluator}}, ev::Evaluator) = ev
Base.unsafe_convert(::Type{Ptr{CEvaluator}}, ev::Evaluator) = handle(ev)
Base.cconvert(::Type{Ptr{CCompiledEvaluator}}, ev::CompiledEvaluator) = ev
Base.unsafe_convert(::Type{Ptr{CCompiledEvaluator}}, ev::CompiledEvaluator) = handle(ev)

Base.show(io::IO, ev::AbstractEvaluator) =
    print(io, nameof(typeof(ev)), "(", ev.n_params, " parameters, ", ev.n_outputs, " outputs)")

for (T, C, real_call, complex_call) in (
        (:Evaluator, :CEvaluator, :sym_evaluator_evaluate, :sym_evaluator_evaluate_complex),
        (:CompiledEvaluator, :CCompiledEvaluator, :sym_compiled_evaluate,
            :sym_compiled_evaluate_complex)),
    (N, call) in ((:Float64, real_call), (:ComplexF64, complex_call))

    @eval unsafe_evaluate!(out::DenseArray{$N}, ev::$T, inputs::DenseArray{$N}, samples::Int) =
        @capi_long $call(
            ev::Ptr{$C}, inputs::Ptr{$N}, out::Ptr{$N}, samples::Csize_t)
end

"""
    evaluate!(outputs, ev, inputs) -> outputs

In-place version of [`evaluate`](@ref) that does not allocate. Both arrays contain either
`Float64` or `ComplexF64` and must not overlap.
"""
function evaluate!(outputs::DenseVecOrMat{T}, ev::AbstractEvaluator,
        inputs::DenseVecOrMat{T}) where {T <: Union{Float64, ComplexF64}}
    samples = size(inputs, 2)
    size(inputs, 1) == ev.n_params || throw(DimensionMismatch(
        "expected $(ev.n_params) parameters per sample (column), got $(size(inputs, 1))"))
    (size(outputs, 1), size(outputs, 2)) == (ev.n_outputs, samples) ||
        throw(DimensionMismatch("expected outputs of size $((ev.n_outputs, samples)), " *
                                "got $(size(outputs))"))
    Base.mightalias(outputs, inputs) &&
        throw(ArgumentError("the inputs and outputs must not overlap"))
    unsafe_evaluate!(outputs, ev, inputs, samples)
    outputs
end

"""
    evaluate(ev, inputs::AbstractMatrix{<:Real}) -> Matrix{Float64}

Evaluate at many points. `inputs` has the size `(n_params, n_samples)` and the result the size
`(n_outputs, n_samples)`: every *column* is a sample. As Julia arrays are column-major, this is
the native layout of Symbolica and a `Matrix{Float64}` is passed without a copy. Use
`permutedims` for data with a sample in every row.

    evaluate(ev, input::AbstractVector{<:Real}) -> Vector{Float64}

Evaluate at a single point.

Complex inputs are forwarded to [`evaluate_complex`](@ref).
"""
evaluate(ev::AbstractEvaluator, inputs::AbstractVecOrMat{<:Real}) =
    evaluate_as(Float64, ev, inputs)
evaluate(ev::AbstractEvaluator, inputs::AbstractVecOrMat{<:Complex}) =
    evaluate_complex(ev, inputs)

"""
    evaluate_complex(ev, inputs::AbstractMatrix) -> Matrix{ComplexF64}
    evaluate_complex(ev, input::AbstractVector) -> Vector{ComplexF64}

Evaluate over the complex numbers, with the same layout as [`evaluate`](@ref).
"""
evaluate_complex(ev::AbstractEvaluator, inputs::AbstractVecOrMat{<:Number}) =
    evaluate_as(ComplexF64, ev, inputs)

evaluate_as(::Type{T}, ev::AbstractEvaluator, inputs::AbstractVecOrMat) where {T} =
    evaluate_as(T, ev, convert(Array{T}, inputs))
evaluate_as(::Type{T}, ev::AbstractEvaluator, input::DenseVector{T}) where {T} =
    evaluate!(Vector{T}(undef, ev.n_outputs), ev, input)
evaluate_as(::Type{T}, ev::AbstractEvaluator, inputs::DenseMatrix{T}) where {T} =
    evaluate!(Matrix{T}(undef, ev.n_outputs, size(inputs, 2)), ev, inputs)
