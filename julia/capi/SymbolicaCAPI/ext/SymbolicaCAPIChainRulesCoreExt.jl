module SymbolicaCAPIChainRulesCoreExt

using ChainRulesCore
using SymbolicaCAPI

function ChainRulesCore.rrule(de::DifferentiableEvaluator, x::AbstractVector{<:Real})
    y, J = value_and_jacobian(de, x)
    function differentiable_evaluator_pullback(Δy)
        Δ = unthunk(Δy)
        Δ isa AbstractZero && return (NoTangent(), ZeroTangent())
        return (NoTangent(), J' * Δ)
    end
    return y, differentiable_evaluator_pullback
end

# The tangents are a `Tuple`, which avoids an ambiguity with `frule(::RuleConfig, args...)`.
function ChainRulesCore.frule((_, Δx)::Tuple, de::DifferentiableEvaluator,
        x::AbstractVector{<:Real})
    y, J = value_and_jacobian(de, x)
    Δ = unthunk(Δx)
    Δ isa AbstractZero && return (y, ZeroTangent())
    return y, J * Δ
end

end
