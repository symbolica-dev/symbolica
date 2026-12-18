module SymbolicaCAPIStaticArraysExt

using StaticArrays: SVector, SMatrix
using SymbolicaCAPI: SymbolicaCAPI, CompiledEvaluator, DifferentiableEvaluator, evaluate,
    _evaluate_tuple

# Evaluation at an `SVector` goes through `_evaluate_tuple` on the stack: no heap allocation.

@inline SymbolicaCAPI.evaluate(ev::CompiledEvaluator{NIn, NOut},
    x::SVector{NIn, <:Real}) where {NIn, NOut} =
    SVector{NOut, Float64}(_evaluate_tuple(Float64, ev, NTuple{NIn, Float64}(x)))
@inline SymbolicaCAPI.evaluate(ev::CompiledEvaluator{NIn, NOut},
    x::SVector{NIn, <:Complex}) where {NIn, NOut} =
    SVector{NOut, ComplexF64}(_evaluate_tuple(ComplexF64, ev, NTuple{NIn, ComplexF64}(x)))
# Plain real numbers only for a `DifferentiableEvaluator`: vectors of `ForwardDiff.Dual` (also
# an `SVector`) go to the ForwardDiff extension, without a method ambiguity.
const _PlainReal = Union{AbstractFloat, Integer, Rational, AbstractIrrational}

@inline SymbolicaCAPI.evaluate(de::DifferentiableEvaluator{NIn},
    x::SVector{NIn, <:_PlainReal}) where {NIn} = evaluate(de.value, x)
@inline SymbolicaCAPI.evaluate(de::DifferentiableEvaluator{NIn},
    x::SVector{NIn, <:Complex}) where {NIn} = evaluate(de.value, x)

@inline (ev::CompiledEvaluator{NIn})(x::SVector{NIn, <:Number}) where {NIn} = evaluate(ev, x)

@inline (de::DifferentiableEvaluator{NIn})(x::SVector{NIn, <:_PlainReal}) where {NIn} =
    evaluate(de.value, x)

# SciML out-of-place ODE form `du = f(u, p, t)`, with the packing rules of the in-place form
# `ev(du, u, p, t)` (see `SymbolicaCAPI._ode_mode`): the inputs of `ev` are `(u...)`,
# `(u..., p...)`, `(u..., p..., t)` or `(u..., t)`. For `p` of static length (`nothing`, a
# real number, an `SVector` or a tuple) the choice is made at compile time and nothing is
# allocated; a `Vector` of parameters is packed at run time, also without allocation.
@inline function (ev::CompiledEvaluator{NIn, NOut})(
        u::SVector{NU, <:Real}, p, t::Real) where {NIn, NOut, NU}
    xt = _ode_inputs(Val(NIn), NTuple{NU, Float64}(u), p, t)
    SVector{NOut, Float64}(_evaluate_tuple(Float64, ev, xt))
end

@inline function _ode_inputs(::Val{NIn}, ut::NTuple{NU, Float64}, p,
        t::Real) where {NIn, NU}
    NIn == NU && return ut # `p` and `t` are ignored
    _ode_pack(Val(NIn), ut, _ode_params(p), t)
end

# The parameters as a tuple of static length, or a vector of dynamic length.
@inline _ode_params(::Nothing) = ()
@inline _ode_params(p::Real) = (Float64(p),)
@inline _ode_params(p::SVector{NP, <:Real}) where {NP} = NTuple{NP, Float64}(p)
@inline _ode_params(p::Tuple{Vararg{Real}}) = map(Float64, p)
@inline _ode_params(p::NamedTuple{<:Any, <:Tuple{Vararg{Real}}}) = map(Float64, Tuple(p))
@inline _ode_params(p::AbstractVector{<:Real}) = p
@inline function _ode_real(v, p)
    v isa Real || SymbolicaCAPI._unsupported_ode_parameters(p)
    Float64(v)
end
function _ode_params(p::Union{Tuple, NamedTuple})
    vals = p isa NamedTuple ? Tuple(p) : p
    map(v -> _ode_real(v, p), vals)
end
function _ode_params(p::AbstractVector)
    Float64[_ode_real(v, p) for v in p]
end
# Only `SciMLBase.NullParameters` has no parameters; anything else is an `ArgumentError`.
@inline function _ode_params(p)
    SymbolicaCAPI._is_null_parameters(p) && return ()
    SymbolicaCAPI._unsupported_ode_parameters(p)
end

@inline function _ode_pack(::Val{NIn}, ut::NTuple{NU, Float64}, pt::NTuple{NP, Float64},
        t::Real) where {NIn, NU, NP}
    NP > 0 && NIn == NU + NP && return (ut..., pt...)
    NIn == NU + NP + 1 && return (ut..., pt..., Float64(t))
    NP > 0 && NIn == NU + 1 && return (ut..., Float64(t))
    SymbolicaCAPI._ode_mismatch(NIn, NU, NP)
end

@inline function _ode_pack(::Val{NIn}, ut::NTuple{NU, Float64}, p::AbstractVector{<:Real},
        t::Real) where {NIn, NU}
    np = length(p)
    with_params = SymbolicaCAPI._ode_mode(NIn, NU, np) != 3
    offset = firstindex(p) - NU - 1
    ntuple(Val(NIn)) do i
        i <= NU && return @inbounds ut[i]
        with_params && i <= NU + np && return Float64(@inbounds p[offset + i])
        Float64(t)
    end
end

@inline function SymbolicaCAPI.jacobian(
        de::DifferentiableEvaluator{NIn, NOut, NJac}, x::SVector{NIn, <:Real}) where {NIn, NOut, NJac}
    SMatrix{NOut, NIn, Float64, NJac}(
        _evaluate_tuple(Float64, de.jacobian, NTuple{NIn, Float64}(x)))
end

@inline function SymbolicaCAPI.value_and_jacobian(
        de::DifferentiableEvaluator{NIn, NOut, NJac}, x::SVector{NIn, <:Real}) where {NIn, NOut, NJac}
    xt = NTuple{NIn, Float64}(x)
    val = SVector{NOut, Float64}(_evaluate_tuple(Float64, de.value, xt))
    jac = SMatrix{NOut, NIn, Float64, NJac}(_evaluate_tuple(Float64, de.jacobian, xt))
    (val, jac)
end

end
