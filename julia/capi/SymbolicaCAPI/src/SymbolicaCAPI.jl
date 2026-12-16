"""
Native Julia bindings for the computer algebra system [Symbolica](https://symbolica.io),
built on a typed C ABI (see `rust/include/symbolica_capi.h`).

```julia
using SymbolicaCAPI
@syms x y f
e = (x + y)^2 + f(x)
expand(e)
replace(e, f(S("a_")) => S("a_")^3)
```

Symbolic values own memory in the Rust library. Create them at run time (for packages: in
functions or in `__init__`), as they cannot be stored in a precompilation cache.
"""
module SymbolicaCAPI

import Libdl

export Expression, E, Sym, S, @syms, Polynomial, Evaluator, CompiledEvaluator
export version, is_licensed, set_license_key
export to_latex, to_canonical_string, to_number
export atom_type, atom_nargs, atom_arguments, atom_head
export MathMLViewer, paged
export expand, derivative, collect_terms, collect_symbol, factor, together, cancel, apart,
    series, coefficient, solve_linear_system, matches
export to_polynomial, to_expression, content, degree, nterms, variables
export evaluate, evaluate!, evaluate_complex, compile

include("capi.jl")
include("expression.jl")
include("polynomial.jl")
include("evaluator.jl")
include("display.jl")

__init__() = load_library()

end
