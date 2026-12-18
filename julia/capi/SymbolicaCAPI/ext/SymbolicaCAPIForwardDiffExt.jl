module SymbolicaCAPIForwardDiffExt

using ForwardDiff
using SymbolicaCAPI
using SymbolicaCAPI: DifferentiableEvaluator

# Forward-mode dual numbers through a `DifferentiableEvaluator`: the values and the symbolic
# Jacobian are evaluated at the primal point, and the partials are propagated by `J * ∂x`.
# Covers `evaluate(de, x)` and `de(x)` for any vector of duals (also an `SVector`), so that
# `ForwardDiff.jacobian(v -> evaluate(de, v), x)` works.
function SymbolicaCAPI.evaluate(de::DifferentiableEvaluator,
        x::AbstractVector{ForwardDiff.Dual{T, V, N}}) where {T, V, N}
    n = length(x)
    n == de.n_params || throw(DimensionMismatch("expected $(de.n_params) inputs, got $n"))
    xv = Vector{Float64}(undef, n)
    for (k, xi) in enumerate(x)
        xv[k] = Float64(ForwardDiff.value(xi))
    end
    y, J = value_and_jacobian(de, xv)
    m = de.n_outputs
    out = Vector{ForwardDiff.Dual{T, Float64, N}}(undef, m)
    @inbounds for i in 1:m
        partials = ntuple(N) do k
            acc = 0.0
            for (j, xj) in enumerate(x)
                acc += J[i, j] * Float64(ForwardDiff.partials(xj, k))
            end
            acc
        end
        out[i] = ForwardDiff.Dual{T}(y[i], ForwardDiff.Partials(partials))
    end
    return out
end

(de::DifferentiableEvaluator)(x::AbstractVector{<:ForwardDiff.Dual}) = evaluate(de, x)

end
