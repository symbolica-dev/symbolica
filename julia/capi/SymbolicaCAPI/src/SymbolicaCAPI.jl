"""
Native Julia bindings for the computer algebra system [Symbolica](https://symbolica.io),
built on a typed C ABI (see `rust/include/symbolica_capi.h`).

```julia
using SymbolicaCAPI
@syms x y f n_
e = (x + y)^2 + f(x)
expand(e)
replace(e, f(S("a_")) => S("a_")^3)
replace(f(1) + f(3), @rule f(n_) => n_^2 when n_ > 2)
Polynomial(e, GF(17))
g = S("g"; symmetric = true, print = Print.tensor("g", "__"))
```

Besides the top-level functions, the API is organized in submodules, which are exported but
whose functions are used qualified (or brought into scope with `using SymbolicaCAPI.Print`):

- [`Print`](@ref): `PrintFragment` notation templates and the mode formatters
  `Print.latex`, `Print.typst`, `Print.mathematica`, `Print.sympy`, `Print.mathml`,
  `Print.canonical`;
- [`Patterns`](@ref): pattern conditions (`is_type`, `is_literal`, `has_length`, relations),
  also available unqualified inside [`@rule`](@ref);
- [`Transforms`](@ref): composable [`Transformer`](@ref) steps;
- [`SymGraphs`](@ref): multigraphs with canonical labeling;
- [`Vegas`](@ref): adaptive Monte Carlo integration with [`integrate`](@ref).
- [`Host`](@ref): the loaded library, for companion packages of Rust crates that export
  their own C functions next to the `sym_*` ones.

Symbolic values own memory in the Rust library. Create them at run time (for packages: in
functions or in `__init__`), as they cannot be stored in a precompilation cache.
"""
module SymbolicaCAPI

import Libdl

# Library and license
export version, is_licensed, set_license_key

# Symbols and expressions
export Expression, E, Sym, S, @syms, to_number
export atom_type, atom_nargs, atom_arguments, atom_head

# Algebra on expressions
export expand, derivative, collect_terms, collect_symbol, factor, together, cancel, apart,
    series, coefficient, matches

# Coefficient domains, polynomials and rational polynomials
export AbstractCoefficientDomain, IntegerDomain, RationalDomain, AtomDomain, coeff_domain
export FiniteField, GF, prime
export AbstractSymPoly, SymPoly, Polynomial, FiniteFieldPolynomial,
    content, degree, nterms, variables
export AbstractSymRatPoly, SymRatPoly, RationalPolynomial, FiniteFieldRationalPolynomial

# Series, matrices and solving
export Series, integrate, relative_order, absolute_order
export SymMatrix, determinant, rref
export Solution, SolutionSet, solve, solve_linear, is_complete

# Rules and transformers
export Rule, @rule, Transformer

# Numerical evaluation
export AbstractEvaluator, Evaluator, CompiledEvaluator, DifferentiableEvaluator,
    evaluate, evaluate!, compile, n_params, n_outputs,
    jacobian, jacobian!, value_and_jacobian, value_and_jacobian!

# Display
export PrintFragment, RenderOptions, PrintContext, Formatted, render, MathMLViewer, paged

# Submodules
export Print, Patterns, Transforms, SymGraphs, Vegas, Host

include("capi.jl")
include("expression.jl")
include("host.jl")
include("polynomial.jl")
include("evaluator.jl")
include("algebra_ext.jl")
include("workflow_ext.jl")
include("display.jl")
include("render.jl")

# Public but not exported: `Condition` would clash with `Base.Condition`, and `Renderable` is
# a dispatch helper for extensions.
@static if VERSION >= v"1.11"
    eval(Expr(:public, :Condition, :Renderable))
end

function __init__()
    load_library()
    _init_render_callback()
end

end
