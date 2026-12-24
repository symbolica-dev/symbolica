### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 2a2b3c4d-0002-4000-8000-000000000002
begin
    using Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))
    using SymbolicaCAPI
    using Printf
end

# ╔═╡ 2a2b3c4d-0001-4000-8000-000000000001
md"""
# Symbolica in Julia — Interactive Showcase

A live tour of **Symbolica** running natively in Julia via `SymbolicaCAPI` — a typed C ABI (`extern "C"` + `ccall`) backed by Symbolica's pure-Rust `integer-malachite` and `float-astro` arithmetic engines (zero `libgmp`/`libmpfr`/`libjulia` dependencies), in-memory **SymJIT** compilation, structured **`PrintFragment`** notation, interactive **MathML** paging, and 8 zero-cost weak-dependency Julia ecosystem extensions.
"""

# ╔═╡ 2a2b3c4d-0003-4000-8000-000000000003
md"""
| Runtime | Value |
|---|---|
| **Symbolica** | $(Markdown.Code(version())) ($(Markdown.Code(is_licensed() ? "Licensed" : "Unlicensed (single-core mode)"))) |
| **Julia** | $(Markdown.Code(string(VERSION))) ($(Markdown.Code(string(Threads.nthreads()))) thread(s)) |
| **Backend** | Pure-Rust `integer-malachite` + `float-astro` + SymJIT (`Libdl` only) |
| **Weak-dep extensions** | `TermInterface`, `ChainRulesCore`, `ForwardDiff`, `Graphs`, `Latexify`, `LinearAlgebra`, `Serialization`, `StaticArrays` |
"""

# ╔═╡ 2a2b3c4d-0004-4000-8000-000000000004
begin
    # Dependency-free interactive slider compatible with Pluto `@bind` and plain `julia` execution.
    struct RangeSlider{T}
        values::Vector{T}
        default::T
        label::String
    end

    RangeSlider(values; default = first(values), label = "") =
        RangeSlider(collect(values), default, String(label))

    Base.get(s::RangeSlider) = s.default

    function Base.show(io::IO, ::MIME"text/html", s::RangeSlider)
        idx = something(findfirst(==(s.default), s.values), 1)
        js_vals = "[" * join(string.(s.values), ",") * "]"
        print(io, """
        <span style="display:inline-flex;align-items:center;gap:10px;font-family:system-ui,sans-serif;font-size:0.92rem;">
          <label style="font-weight:600;">$(s.label)</label>
          <input type="range" min="1" max="$(length(s.values))" step="1" value="$idx"
                 style="vertical-align:middle;accent-color:#2563eb;"
                 oninput="const vals = $js_vals; const v = vals[this.valueAsNumber - 1]; this.nextElementSibling.textContent = v; this.parentElement.value = v; this.parentElement.dispatchEvent(new CustomEvent('input'));" />
          <code style="min-width:4ch;text-align:right;font-weight:600;">$(s.default)</code>
          <script>
            (function(el){
              const vals = $js_vals;
              el.value = vals[$(idx - 1)];
            })(currentScript.parentElement);
          </script>
        </span>
        """)
    end

    function benchmark_evaluators(ev_interp, ev_jit, batch_n)
        n_out = ev_interp.n_outputs
        xs = [0.1 + 0.8 * mod(i * 0.61803398875, 1.0) for i in 1:batch_n]
        ys = [0.2 + 0.7 * mod(i * 0.75487766625, 1.0) for i in 1:batch_n]
        in_real = vcat(xs', ys')
        in_cplx = complex.(in_real, 0.25 .* reverse(in_real; dims = 2))

        out_ir = Matrix{Float64}(undef, n_out, batch_n)
        out_jr = Matrix{Float64}(undef, n_out, batch_n)
        out_ic = Matrix{ComplexF64}(undef, n_out, batch_n)
        out_jc = Matrix{ComplexF64}(undef, n_out, batch_n)

        evaluate!(out_ir, ev_interp, in_real)
        evaluate!(out_jr, ev_jit, in_real)
        evaluate!(out_ic, ev_interp, in_cplx)
        evaluate!(out_jc, ev_jit, in_cplx)

        min_elapsed(fn) = minimum(@elapsed(fn()) for _ in 1:5)
        t_ir = min_elapsed(() -> evaluate!(out_ir, ev_interp, in_real))
        t_jr = min_elapsed(() -> evaluate!(out_jr, ev_jit, in_real))
        t_ic = min_elapsed(() -> evaluate!(out_ic, ev_interp, in_cplx))
        t_jc = min_elapsed(() -> evaluate!(out_jc, ev_jit, in_cplx))

        max_err_r = maximum(abs.(out_ir .- out_jr) ./ max.(abs.(out_ir), 1e-15))
        max_err_c = maximum(abs.(out_ic .- out_jc) ./ max.(abs.(out_ic), 1e-15))

        function bar_row(label, ms, max_ms, color)
            pct = max(2.0, 100.0 * ms / max_ms)
            ns = 1e6 * ms / batch_n
            """
            <div style="display:grid;grid-template-columns:210px 1fr 165px;align-items:center;gap:10px;margin:6px 0;font-family:system-ui,sans-serif;font-size:0.88rem;">
              <div>$label</div>
              <div style="background:rgba(128,128,128,0.18);height:14px;border-radius:4px;overflow:hidden;">
                <div style="width:$(@sprintf("%.1f", pct))%;height:100%;background:$color;border-radius:4px;"></div>
              </div>
              <div style="font-family:monospace;text-align:right;">$(@sprintf("%.3f ms (%.1f ns/pt)", ms, ns))</div>
            </div>
            """
        end

        max_ms = max(t_ir, t_ic) * 1e3
        HTML("""
        <div style="border:1px solid rgba(128,128,128,0.28);border-radius:8px;padding:14px 16px;">
          <div style="font-weight:600;margin-bottom:8px;">
            $(n_out)-output Evaluator on $(batch_n) samples (zero-copy <code>evaluate!</code>, min of 5 runs)
          </div>
          $(bar_row("Evaluator (real)", 1e3 * t_ir, max_ms, "#64748b"))
          $(bar_row("CompiledEvaluator (real)", 1e3 * t_jr, max_ms, "#2563eb"))
          $(bar_row("Evaluator (complex)", 1e3 * t_ic, max_ms, "#94a3b8"))
          $(bar_row("CompiledEvaluator (complex)", 1e3 * t_jc, max_ms, "#0d9488"))
          <div style="margin-top:10px;font-size:0.84rem;opacity:0.85;">
            SymJIT speedup: <strong>$(@sprintf("%.1f×", t_ir / t_jr))</strong> real, <strong>$(@sprintf("%.1f×", t_ic / t_jc))</strong> complex ·
            Max relative diff: real <code>$(@sprintf("%.2e", max_err_r))</code>, complex <code>$(@sprintf("%.2e", max_err_c))</code>.
          </div>
        </div>
        """)
    end
end

# ╔═╡ 2a2b3c4d-0005-4000-8000-000000000005
md"""
---
## 1. Symbols, Exact Arithmetic & Native MathML Rendering

Every Symbolica object (`Expression`, `Polynomial`, `FiniteFieldPolynomial`, `RationalPolynomial`, `Series`, `SymMatrix`) renders directly as native MathML in Pluto, and standard Julia operators, `BigInt`, `Rational`, `π`, and `ℯ` dispatch naturally. Julia `Symbol`s name Symbolica symbols directly — `S(:x)`, `derivative(e, :x)`, `evaluate(e, :x => 2.0)`, `Symbol(S(:x)) === :x` — and quoted Julia code converts node by node with `Expression(:(...))`.
"""

# ╔═╡ 2a2b3c4d-0006-4000-8000-000000000006
@syms x y z t

# ╔═╡ 2a2b3c4d-0007-4000-8000-000000000007
@bind binomial_n RangeSlider(2:180; default = 5, label = "Binomial power n:")

# ╔═╡ 2a2b3c4d-0008-4000-8000-000000000008
binomial_expanded = expand((x + y)^binomial_n)

# ╔═╡ 2a2b3c4d-0009-4000-8000-000000000009
binomial_refactored = factor(binomial_expanded)

# ╔═╡ 2a2b3c4d-0010-4000-8000-000000000010
exact_big = E(big(2)^100 // 3) + Expression(1 // 7)

# ╔═╡ 2a2b3c4d-0011-4000-8000-000000000011
roundtrip_exact = to_number(exact_big)

# ╔═╡ 2a2b3c4d-0012-4000-8000-000000000012
md"""
---
## 2. Symbolic Calculus, First-Class `Series` & Rational Algebra

`Series{AtomDomain}` tracks truncation order $O(x^N)$ natively through arithmetic, composition (`exp`, `log`, `sin`, `cos`), `derivative`, and `integrate`.
"""

# ╔═╡ 2a2b3c4d-0013-4000-8000-000000000013
calc_expr = Expression(:(exp(x) * sin(x) / (1 + x^2)))

# ╔═╡ 2a2b3c4d-0014-4000-8000-000000000014
calc_deriv = together(derivative(calc_expr, :x))

# ╔═╡ 2a2b3c4d-0015-4000-8000-000000000015
@bind taylor_depth RangeSlider(3:40; default = 7, label = "Taylor series order:")

# ╔═╡ 2a2b3c4d-0016-4000-8000-000000000016
taylor_series = Series(sin(x) / (1 - x), x, 0, taylor_depth)

# ╔═╡ 2a2b3c4d-0017-4000-8000-000000000017
series_identity = Series(sin(x), x, 0, 7)^2 + Series(cos(x), x, 0, 7)^2

# ╔═╡ 2a2b3c4d-0018-4000-8000-000000000018
series_roundtrip = exp(log(Series(1 + x, x, 0, 6)))

# ╔═╡ 2a2b3c4d-0019-4000-8000-000000000019
calc_apart = apart(1 / (x^4 - 1), x)

# ╔═╡ 2a2b3c4d-0020-4000-8000-000000000020
calc_collected = collect_terms(expand((x + y + 1)^3), x)

# ╔═╡ 2a2b3c4d-0021-4000-8000-000000000021
md"""
---
## 3. Structured Custom Printing (`PrintFragment`), Symmetries & Physics Notation

Attach a mode-agnostic **`PrintFragment`** template to any symbol via `S(name; attributes..., print = frag)`, built from the `Print` constructors (`Print.tensor`, `Print.cal`, `Print.bold`, `Print.ket`, `Print.slashed`, ...) and the operators `*` (juxtaposition), `^` (superscript), `/` (fraction) and `a[sub]`/`a[sub, sup]`. You define notation **once** — tensors, bold indexed vectors, calligraphic operators, Dirac kets, Feynman slash — and Symbolica renders it across ANSI REPL, LaTeX, Typst, and interactive pageable MathML. The bare symbol gets a matching display automatically (`g`, not `g_metric`), or an explicit one with `print = (var = ..., call = ...)`.
"""

# ╔═╡ 2a2b3c4d-0022-4000-8000-000000000022
@syms μ ν ρ

# ╔═╡ 2a2b3c4d-0023-4000-8000-000000000023
g = S(:g_metric; symmetric = true, print = Print.tensor(:g, "__"))

# ╔═╡ 2a2b3c4d-0024-4000-8000-000000000024
ε = S("eps_lc"; antisymmetric = true, print = Print.tensor("ε", "__"))

# ╔═╡ 2a2b3c4d-0025-4000-8000-000000000025
ℒ = S(:L_linear; linear = true, print = Print.cal(:L) * Print.parens(Print.args()))

# ╔═╡ 2a2b3c4d-0026-4000-8000-000000000026
g(μ, ν) + ε(μ, ν) + ℒ(2x + 3y)

# ╔═╡ 2a2b3c4d-0027-4000-8000-000000000027
(metric_symmetry = g(ν, μ) - g(μ, ν), levi_civita_antisymmetry = ε(ν, μ) + ε(μ, ν))

# ╔═╡ 2a2b3c4d-0092-4000-8000-000000000092
(bare_metric = g, bare_levi_civita = ε, bare_lagrangian = ℒ)

# ╔═╡ 2a2b3c4d-0028-4000-8000-000000000028
md"""
### Bosonic normal ordering under $[a, a^\dagger] = 1$
A `linear` non-commutative product rendered via `Print.args(1; sep = :space)` hides its internal wrapper completely, while `Print.text("a") ^ "†"` renders $a^\dagger$ natively everywhere — also as a bare symbol:
"""

# ╔═╡ 2a2b3c4d-0029-4000-8000-000000000029
@bind n_pairs RangeSlider(1:5; default = 3, label = "Normal-order aᵏ (a†)ᵏ, k =")

# ╔═╡ 2a2b3c4d-0030-4000-8000-000000000030
a_op = S(:a_boson; print = :a)

# ╔═╡ 2a2b3c4d-0031-4000-8000-000000000031
adag_op = S("adag_boson"; print = Print.text("a") ^ "†")

# ╔═╡ 2a2b3c4d-0032-4000-8000-000000000032
nc = S("nc_boson"; linear = true,
    print = (var = Print.upright("N"), call = Print.precedence(Print.args(1; sep = :space), :atom)))

# ╔═╡ 2a2b3c4d-0093-4000-8000-000000000093
(annihilation = a_op, creation = adag_op, number_operator = nc(adag_op, a_op))

# ╔═╡ 2a2b3c4d-0033-4000-8000-000000000033
normal_rules = [
    nc(S("l___"), a_op, adag_op, S("r___")) => nc(S("l___"), adag_op, a_op, S("r___")) + nc(S("l___"), S("r___")),
    nc() => 1,
]

# ╔═╡ 2a2b3c4d-0034-4000-8000-000000000034
normal_ordered = expand(replace(nc(fill(a_op, n_pairs)..., fill(adag_op, n_pairs)...), normal_rules; repeat = true))

# ╔═╡ 2a2b3c4d-0035-4000-8000-000000000035
md"""
### Dirac kets, Feynman slash, mixed tensors & live scoped overrides
Use `Formatted(expr; printer = (atom, ctx) -> ...)` to override how any symbol prints locally in one cell — without mutating global symbol state:
"""

# ╔═╡ 2a2b3c4d-0036-4000-8000-000000000036
p_vec = S(:p_vec_disp; print = Print.bold(:p)[Print.index(1)])

# ╔═╡ 2a2b3c4d-0037-4000-8000-000000000037
dot_op = S("dot_disp"; print = (var = "·", call = Print.infix("·")))

# ╔═╡ 2a2b3c4d-0038-4000-8000-000000000038
ket = S("ket_disp"; print = (var = "ψ", call = Print.ket(Print.args())))

# ╔═╡ 2a2b3c4d-0039-4000-8000-000000000039
slashed = S("slash_disp"; print = (var = Print.slashed("∂"), call = Print.slashed(Print.arg(1))))

# ╔═╡ 2a2b3c4d-0040-4000-8000-000000000040
T_tens = S("T_tens_disp"; print = Print.tensor("T", "^_^"))

# ╔═╡ 2a2b3c4d-0094-4000-8000-000000000094
(momentum = p_vec, dot = dot_op, state = ket, feynman_slash = slashed, tensor = T_tens)

# ╔═╡ 2a2b3c4d-0041-4000-8000-000000000041
physics_expr = dot_op(p_vec(0), p_vec(1)) + slashed(p_vec(0)) * ket(x, y) + T_tens(μ, ν, ρ)

# ╔═╡ 2a2b3c4d-0042-4000-8000-000000000042
Formatted(physics_expr; printer = (a, ctx) -> (atom_type(a) === :fun && atom_head(a) == ket) ? Print.bra(Print.args()) : nothing)

# ╔═╡ 2a2b3c4d-0043-4000-8000-000000000043
md"""
| Output format | Rendered expression |
|---|---|
| **LaTeX** | $(Markdown.Code(Print.latex(physics_expr))) |
| **Typst** | $(Markdown.Code(Print.typst(physics_expr))) |
| **Mathematica** | $(Markdown.Code(Print.mathematica(x^2 + sin(y) / 2))) |
| **SymPy** | $(Markdown.Code(Print.sympy(x^2 + sin(y) / 2))) |
"""

# ╔═╡ 2a2b3c4d-0044-4000-8000-000000000044
md"""
### Conditional `@rule` rewriting & composable `Transformer` pipelines
Conditions read like Julia: `n_ isa Number` (or `Sym`, `Function`) restricts a wildcard to an atom kind, and comparisons are checked after substitution.
"""

# ╔═╡ 2a2b3c4d-0045-4000-8000-000000000045
f_rw, n_w = S(:f, :n_)

# ╔═╡ 2a2b3c4d-0046-4000-8000-000000000046
cond_rule = @rule f_rw(n_w) => n_w^2 when n_w isa Number && n_w > 2

# ╔═╡ 2a2b3c4d-0047-4000-8000-000000000047
replace(f_rw(1) + f_rw(5) + f_rw(x), cond_rule)

# ╔═╡ 2a2b3c4d-0048-4000-8000-000000000048
rewrite_pipe = Transforms.collect(x) ∘ Transforms.expand()

# ╔═╡ 2a2b3c4d-0049-4000-8000-000000000049
((x + y)^3 + 2x) |> rewrite_pipe

# ╔═╡ 2a2b3c4d-0050-4000-8000-000000000050
md"""
---
## 4. Parametric Domains: `Polynomial{D}`, `GF(P)`, `SymMatrix{R}` & General `solve`

Julia's type system encodes coefficient domains (`RationalDomain`, `IntegerDomain`, `GF(P)`) and matrix rings (`SymMatrix{Expression}`, `SymMatrix{RationalPolynomial}`, `SymMatrix{GF(P)}`) directly in type parameters: `Polynomial(e, GF(17))` and `Polynomial{GF(17)}(e)` build the same polynomial over a prime field, and `inv`, `\`, `determinant`, `rref` and `solve` dispatch to native Rust `Zp64` and rational-polynomial linear algebra with native MathML `<mtable>` display.
"""

# ╔═╡ 2a2b3c4d-0051-4000-8000-000000000051
@bind ff_prime RangeSlider([5, 7, 11, 13, 17, 101]; default = 7, label = "Finite field prime P =")

# ╔═╡ 2a2b3c4d-0052-4000-8000-000000000052
fp_frobenius = Polynomial{GF(ff_prime)}(x + y)^ff_prime

# ╔═╡ 2a2b3c4d-0053-4000-8000-000000000053
fp_factored = factor(Polynomial(x^4 - 1, GF(ff_prime)))

# ╔═╡ 2a2b3c4d-0054-4000-8000-000000000054
rat_poly = RationalPolynomial((x^3 - y^3) / (x^2 - y^2))

# ╔═╡ 2a2b3c4d-0055-4000-8000-000000000055
@bind poly_power RangeSlider(3:10; default = 6, label = "Multivariate polynomial (1 + x + y + z)ⁿ, n =")

# ╔═╡ 2a2b3c4d-0056-4000-8000-000000000056
p_expanded = Polynomial(1 + x + y + z; vars = [x, y, z])^poly_power

# ╔═╡ 2a2b3c4d-0057-4000-8000-000000000057
(terms = nterms(p_expanded), degree_x = degree(p_expanded, :x), factored = factor(p_expanded))

# ╔═╡ 2a2b3c4d-0058-4000-8000-000000000058
@syms a b c d

# ╔═╡ 2a2b3c4d-0059-4000-8000-000000000059
M_sym = SymMatrix{RationalPolynomial}([a b; c d])

# ╔═╡ 2a2b3c4d-0060-4000-8000-000000000060
M_inv = inv(M_sym)

# ╔═╡ 2a2b3c4d-0061-4000-8000-000000000061
determinant(M_sym)

# ╔═╡ 2a2b3c4d-0095-4000-8000-000000000095
M_sym \ [RationalPolynomial(1), RationalPolynomial(0)]

# ╔═╡ 2a2b3c4d-0062-4000-8000-000000000062
M_ff = SymMatrix([1 2 1; 0 1 3; 2 3 1], GF(ff_prime))

# ╔═╡ 2a2b3c4d-0063-4000-8000-000000000063
M_ff_inv = inv(M_ff)

# ╔═╡ 2a2b3c4d-0064-4000-8000-000000000064
(domain = coeff_domain(M_ff), det = determinant(M_ff), check = M_ff * M_ff_inv, solution = solve(M_ff, [1, 2, 3]))

# ╔═╡ 2a2b3c4d-0096-4000-8000-000000000096
(rref = rref(SymMatrix([1 2 3; 2 4 6; 1 0 1])), frobenius_gf17 = Polynomial((x + 1)^17, GF(17)) == Polynomial{GF(17)}(x^17 + 1))

# ╔═╡ 2a2b3c4d-0065-4000-8000-000000000065
@syms p q r u v w

# ╔═╡ 2a2b3c4d-0066-4000-8000-000000000066
lin_sol = solve_linear([p * u + v + w - 1, u + q * v - w - 2, u - v + r * w - 3], [u, v, w])

# ╔═╡ 2a2b3c4d-0067-4000-8000-000000000067
lin_sol[1]

# ╔═╡ 2a2b3c4d-0068-4000-8000-000000000068
(quadratic_roots = solve([x^2 - 5x + 6], [x]), complex_roots = solve(x^2 + 1, x; domain = :complex))

# ╔═╡ 2a2b3c4d-0069-4000-8000-000000000069
md"""
---
## 5. Interactive MathML Paged Viewer & AST (`TermInterface.jl`)

Large expressions, polynomials, series, and matrices automatically mount Symbolica's shared `paging.js` MathML viewer over Pluto's JS link (page arrows, page-size selector, clickable `[n]` omission expansion, hover previews, pinned popups, and zoom). Wrap any value explicitly with `paged(val; page_size = 15)`.
"""

# ╔═╡ 2a2b3c4d-0070-4000-8000-000000000070
big_sum = expand((1 + x + y + z)^8)

# ╔═╡ 2a2b3c4d-0071-4000-8000-000000000071
nested_expr = sum(sin(expand((x + y + k)^4)) / (1 + x^k) for k in 1:6)

# ╔═╡ 2a2b3c4d-0072-4000-8000-000000000072
paged(p_expanded; page_size = 15)

# ╔═╡ 2a2b3c4d-0073-4000-8000-000000000073
(type = atom_type(calc_expr), nargs = atom_nargs(calc_expr), args = atom_arguments(calc_expr))

# ╔═╡ 2a2b3c4d-0074-4000-8000-000000000074
md"""
---
## 6. SymJIT Native Compilation, Zero-Allocation Static Arities & Symbolic Jacobians

`Evaluator` applies Horner + CSE optimization, and `compile(ev)` lowers to native machine code in memory via **SymJIT** as a statically typed `CompiledEvaluator{NIn, NOut}`. Every evaluator shares one calling convention — `ev(x, y)`, `ev((x, y))`, `ev(vector)`, `ev(matrix)` (a sample per column), `evaluate(ComplexF64, ev, x)` and in-place `evaluate!(out, ev, x)` — and a compiled evaluator at a tuple (or a `StaticArrays` `SVector` via the weak-dep extension) runs with **0 bytes allocated**. `DifferentiableEvaluator{NIn, NOut, NJac}` bundles an exact SymJIT Jacobian for `ForwardDiff` and `ChainRulesCore`.
"""

# ╔═╡ 2a2b3c4d-0075-4000-8000-000000000075
eval_exprs = [
    expand((x + y + 1)^6) / (1 + x^2 + y^2),
    x^2 * sin(y) + exp(-x^2) / (1 + y^2),
    expand((2x - y + 1)^5) + cos(x * y),
]

# ╔═╡ 2a2b3c4d-0076-4000-8000-000000000076
ev_interp = Evaluator(eval_exprs, [x, y]; optimization_level = 2)

# ╔═╡ 2a2b3c4d-0077-4000-8000-000000000077
ev_jit = compile(ev_interp; optimization_level = 3)

# ╔═╡ 2a2b3c4d-0078-4000-8000-000000000078
@bind batch_n RangeSlider([1_000, 5_000, 10_000, 50_000, 100_000]; default = 10_000, label = "Batch size (samples):")

# ╔═╡ 2a2b3c4d-0079-4000-8000-000000000079
benchmark_evaluators(ev_interp, ev_jit, batch_n)

# ╔═╡ 2a2b3c4d-0080-4000-8000-000000000080
(compiled_type = typeof(ev_jit), stack_eval = ev_jit(0.5, 0.7), complex_eval = ev_jit(0.5 + 0.1im, 0.7),
    single_point = evaluate(eval_exprs[2], :x => 0.5, :y => 0.7))

# ╔═╡ 2a2b3c4d-0081-4000-8000-000000000081
diff_ev = DifferentiableEvaluator([x^2 * y, sin(x) + y^3], [x, y])

# ╔═╡ 2a2b3c4d-0082-4000-8000-000000000082
diff_val, diff_jac = value_and_jacobian(diff_ev, [2.0, 3.0])

# ╔═╡ 2a2b3c4d-0083-4000-8000-000000000083
md"""
---
## 7. Adaptive VEGAS Integration, Graph Canonicalization & Binary Serialization

`Vegas.Integrator` drives Symbolica's Rust VEGAS integrator from either a zero-allocation native Julia `@cfunction` callback or a direct SymJIT `CompiledEvaluator`. `SymGraphs.Graph` computes McKay canonical forms & automorphism groups (with `Graphs.jl` interop), and `Vector{UInt8}(e)` / `Expression(bytes)` preserve custom symbol attributes across sessions.
"""

# ╔═╡ 2a2b3c4d-0084-4000-8000-000000000084
vegas_exact = (2 / pi)^2

# ╔═╡ 2a2b3c4d-0085-4000-8000-000000000085
vegas_jl = integrate(v -> sin(pi * v[1]) * sin(pi * v[2]),
    Vegas.Integrator(2; bins = 32, min_samples_for_update = 500);
    samples = 5_000, iterations = 5, seed = 42)

# ╔═╡ 2a2b3c4d-0086-4000-8000-000000000086
vegas_jit = integrate(compile(Evaluator(sin(E(π) * x) * sin(E(π) * y), [x, y])),
    Vegas.Integrator(2; bins = 32, min_samples_for_update = 500);
    samples = 5_000, iterations = 5, seed = 42)

# ╔═╡ 2a2b3c4d-0087-4000-8000-000000000087
md"""
| Integrand backend | Estimate | Error | $\chi^2 / \mathrm{dof}$ |
|---|---:|---:|---:|
| **Exact $(2/\pi)^2$** | $(Markdown.Code(@sprintf("%.8f", vegas_exact))) | — | — |
| **Julia `@cfunction` callback** | $(Markdown.Code(@sprintf("%.8f", vegas_jl.estimate))) | $(Markdown.Code("± " * @sprintf("%.2e", vegas_jl.error))) | $(Markdown.Code(@sprintf("%.2f", vegas_jl.chi_sq))) |
| **SymJIT `CompiledEvaluator`** | $(Markdown.Code(@sprintf("%.8f", vegas_jit.estimate))) | $(Markdown.Code("± " * @sprintf("%.2e", vegas_jit.error))) | $(Markdown.Code(@sprintf("%.2f", vegas_jit.chi_sq))) |
"""

# ╔═╡ 2a2b3c4d-0088-4000-8000-000000000088
g_c4 = let gr = SymGraphs.Graph()
    for _ in 1:4; SymGraphs.add_node!(gr); end
    for i in 1:4; SymGraphs.add_edge!(gr, i, mod1(i + 1, 4)); end
    gr
end

# ╔═╡ 2a2b3c4d-0089-4000-8000-000000000089
g_canon, g_aut = SymGraphs.canonicalize(g_c4)

# ╔═╡ 2a2b3c4d-0090-4000-8000-000000000090
(nodes = SymGraphs.nnodes(g_c4), edges = SymGraphs.nedges(g_c4), loops = SymGraphs.nloops(g_c4), automorphisms = g_aut, connected = SymGraphs.is_connected(g_c4))

# ╔═╡ 2a2b3c4d-0091-4000-8000-000000000091
Expression(Vector{UInt8}(g(ν, μ) + x^3 * sin(y)))

# ╔═╡ Cell order:
# ╟─2a2b3c4d-0001-4000-8000-000000000001
# ╠═2a2b3c4d-0002-4000-8000-000000000002
# ╟─2a2b3c4d-0003-4000-8000-000000000003
# ╟─2a2b3c4d-0004-4000-8000-000000000004
# ╟─2a2b3c4d-0005-4000-8000-000000000005
# ╠═2a2b3c4d-0006-4000-8000-000000000006
# ╟─2a2b3c4d-0007-4000-8000-000000000007
# ╠═2a2b3c4d-0008-4000-8000-000000000008
# ╠═2a2b3c4d-0009-4000-8000-000000000009
# ╠═2a2b3c4d-0010-4000-8000-000000000010
# ╠═2a2b3c4d-0011-4000-8000-000000000011
# ╟─2a2b3c4d-0012-4000-8000-000000000012
# ╠═2a2b3c4d-0013-4000-8000-000000000013
# ╠═2a2b3c4d-0014-4000-8000-000000000014
# ╟─2a2b3c4d-0015-4000-8000-000000000015
# ╠═2a2b3c4d-0016-4000-8000-000000000016
# ╠═2a2b3c4d-0017-4000-8000-000000000017
# ╠═2a2b3c4d-0018-4000-8000-000000000018
# ╠═2a2b3c4d-0019-4000-8000-000000000019
# ╠═2a2b3c4d-0020-4000-8000-000000000020
# ╟─2a2b3c4d-0021-4000-8000-000000000021
# ╠═2a2b3c4d-0022-4000-8000-000000000022
# ╠═2a2b3c4d-0023-4000-8000-000000000023
# ╠═2a2b3c4d-0024-4000-8000-000000000024
# ╠═2a2b3c4d-0025-4000-8000-000000000025
# ╠═2a2b3c4d-0026-4000-8000-000000000026
# ╠═2a2b3c4d-0027-4000-8000-000000000027
# ╠═2a2b3c4d-0092-4000-8000-000000000092
# ╟─2a2b3c4d-0028-4000-8000-000000000028
# ╟─2a2b3c4d-0029-4000-8000-000000000029
# ╠═2a2b3c4d-0030-4000-8000-000000000030
# ╠═2a2b3c4d-0031-4000-8000-000000000031
# ╠═2a2b3c4d-0032-4000-8000-000000000032
# ╠═2a2b3c4d-0093-4000-8000-000000000093
# ╠═2a2b3c4d-0033-4000-8000-000000000033
# ╠═2a2b3c4d-0034-4000-8000-000000000034
# ╟─2a2b3c4d-0035-4000-8000-000000000035
# ╠═2a2b3c4d-0036-4000-8000-000000000036
# ╠═2a2b3c4d-0037-4000-8000-000000000037
# ╠═2a2b3c4d-0038-4000-8000-000000000038
# ╠═2a2b3c4d-0039-4000-8000-000000000039
# ╠═2a2b3c4d-0040-4000-8000-000000000040
# ╠═2a2b3c4d-0094-4000-8000-000000000094
# ╠═2a2b3c4d-0041-4000-8000-000000000041
# ╠═2a2b3c4d-0042-4000-8000-000000000042
# ╟─2a2b3c4d-0043-4000-8000-000000000043
# ╟─2a2b3c4d-0044-4000-8000-000000000044
# ╠═2a2b3c4d-0045-4000-8000-000000000045
# ╠═2a2b3c4d-0046-4000-8000-000000000046
# ╠═2a2b3c4d-0047-4000-8000-000000000047
# ╠═2a2b3c4d-0048-4000-8000-000000000048
# ╠═2a2b3c4d-0049-4000-8000-000000000049
# ╟─2a2b3c4d-0050-4000-8000-000000000050
# ╟─2a2b3c4d-0051-4000-8000-000000000051
# ╠═2a2b3c4d-0052-4000-8000-000000000052
# ╠═2a2b3c4d-0053-4000-8000-000000000053
# ╠═2a2b3c4d-0054-4000-8000-000000000054
# ╟─2a2b3c4d-0055-4000-8000-000000000055
# ╠═2a2b3c4d-0056-4000-8000-000000000056
# ╠═2a2b3c4d-0057-4000-8000-000000000057
# ╠═2a2b3c4d-0058-4000-8000-000000000058
# ╠═2a2b3c4d-0059-4000-8000-000000000059
# ╠═2a2b3c4d-0060-4000-8000-000000000060
# ╠═2a2b3c4d-0061-4000-8000-000000000061
# ╠═2a2b3c4d-0095-4000-8000-000000000095
# ╠═2a2b3c4d-0062-4000-8000-000000000062
# ╠═2a2b3c4d-0063-4000-8000-000000000063
# ╠═2a2b3c4d-0064-4000-8000-000000000064
# ╠═2a2b3c4d-0096-4000-8000-000000000096
# ╠═2a2b3c4d-0065-4000-8000-000000000065
# ╠═2a2b3c4d-0066-4000-8000-000000000066
# ╠═2a2b3c4d-0067-4000-8000-000000000067
# ╠═2a2b3c4d-0068-4000-8000-000000000068
# ╟─2a2b3c4d-0069-4000-8000-000000000069
# ╠═2a2b3c4d-0070-4000-8000-000000000070
# ╠═2a2b3c4d-0071-4000-8000-000000000071
# ╠═2a2b3c4d-0072-4000-8000-000000000072
# ╠═2a2b3c4d-0073-4000-8000-000000000073
# ╟─2a2b3c4d-0074-4000-8000-000000000074
# ╠═2a2b3c4d-0075-4000-8000-000000000075
# ╠═2a2b3c4d-0076-4000-8000-000000000076
# ╠═2a2b3c4d-0077-4000-8000-000000000077
# ╟─2a2b3c4d-0078-4000-8000-000000000078
# ╠═2a2b3c4d-0079-4000-8000-000000000079
# ╠═2a2b3c4d-0080-4000-8000-000000000080
# ╠═2a2b3c4d-0081-4000-8000-000000000081
# ╠═2a2b3c4d-0082-4000-8000-000000000082
# ╟─2a2b3c4d-0083-4000-8000-000000000083
# ╠═2a2b3c4d-0084-4000-8000-000000000084
# ╠═2a2b3c4d-0085-4000-8000-000000000085
# ╠═2a2b3c4d-0086-4000-8000-000000000086
# ╟─2a2b3c4d-0087-4000-8000-000000000087
# ╠═2a2b3c4d-0088-4000-8000-000000000088
# ╠═2a2b3c4d-0089-4000-8000-000000000089
# ╠═2a2b3c4d-0090-4000-8000-000000000090
# ╠═2a2b3c4d-0091-4000-8000-000000000091
