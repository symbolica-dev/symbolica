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

# ╔═╡ 1a2b3c4d-0002-4000-8000-000000000002
begin
    using Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))
    using SymbolicaCAPI
    using Printf
end

# ╔═╡ 1a2b3c4d-0001-4000-8000-000000000001
md"""
# Symbolica in Julia — Interactive Showcase

A live tour of **Symbolica** running natively in Julia via `SymbolicaCAPI` — a typed C ABI (`extern "C"` + `ccall`) backed by Symbolica's pure-Rust `integer-malachite` and `float-astro` arithmetic engines (zero `libgmp`/`libmpfr` or `libjulia` coupling) and in-memory **SymJIT** native compilation.
"""

# ╔═╡ 1a2b3c4d-0003-4000-8000-000000000003
md"""
| Runtime | Value |
|---|---|
| **Symbolica** | `$(version())` (`$(is_licensed() ? "Licensed" : "Unlicensed (single-core mode)")`) |
| **Julia** | `$(VERSION)` (`$(Threads.nthreads())` thread(s)) |
| **Backend** | Pure-Rust `integer-malachite` + `float-astro` + SymJIT (`Libdl` only) |
"""

# ╔═╡ 1a2b3c4d-0004-4000-8000-000000000004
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

# ╔═╡ 1a2b3c4d-0005-4000-8000-000000000005
md"""
---
## 1. Symbols, Exact Arithmetic & Native LaTeX Rendering

`Expression` and `Polynomial` implement `MIME"text/latex"`, so every cell renders directly as typeset math. Standard Julia operators, `BigInt`, `Rational`, `π`, and `ℯ` dispatch naturally.
"""

# ╔═╡ 1a2b3c4d-0006-4000-8000-000000000006
@syms x y z t

# ╔═╡ 1a2b3c4d-0007-4000-8000-000000000007
@bind binomial_n RangeSlider(2:180; default = 4, label = "Binomial power n:")

# ╔═╡ 1a2b3c4d-0008-4000-8000-000000000008
binomial_expanded = expand((x + y)^binomial_n)

# ╔═╡ 1a2b3c4d-0009-4000-8000-000000000009
binomial_refactored = factor(binomial_expanded)

# ╔═╡ 1a2b3c4d-0010-4000-8000-000000000010
exact_big = E(big(2)^100 // 3) + Expression(1 // 7)

# ╔═╡ 1a2b3c4d-0011-4000-8000-000000000011
roundtrip_exact = to_number(exact_big)

# ╔═╡ 1a2b3c4d-0012-4000-8000-000000000012
md"""
---
## 2. Symbolic Calculus, Series Expansion & Rational Algebra
"""

# ╔═╡ 1a2b3c4d-0013-4000-8000-000000000013
calc_expr = exp(x) * sin(x) / (1 + x^2)

# ╔═╡ 1a2b3c4d-0014-4000-8000-000000000014
calc_deriv = together(derivative(calc_expr, x))

# ╔═╡ 1a2b3c4d-0015-4000-8000-000000000015
@bind taylor_depth RangeSlider(3:150; default = 7, label = "Taylor series order:")

# ╔═╡ 1a2b3c4d-0016-4000-8000-000000000016
calc_series = series(sin(x) / (1 - x), x, 0, taylor_depth)

# ╔═╡ 1a2b3c4d-0017-4000-8000-000000000017
calc_apart = apart(1 / (x^4 - 1), x)

# ╔═╡ 1a2b3c4d-0018-4000-8000-000000000018
calc_together = together(1 / (x - 1) + 2 / (x + 1) - 3 / (x^2 - 1))

# ╔═╡ 1a2b3c4d-0019-4000-8000-000000000019
calc_collected = collect_terms(expand((x + y + 1)^3), x)

# ╔═╡ 1a2b3c4d-0020-4000-8000-000000000020
md"""
---
## 3. Symmetries & Pattern Matching / Rewriting

Symbolica attaches algebraic attributes (`symmetric`, `antisymmetric`, `cyclesymmetric`, `linear`, `real`, `integer`, `positive`, `scalar`) directly to symbols, and supports wildcard matching (`a_`, `a__`, `a___`) with single-pass or fixed-point (`repeat = true`) rewriting.
"""

# ╔═╡ 1a2b3c4d-0021-4000-8000-000000000021
g_sym = S("g_sym"; symmetric = true)

# ╔═╡ 1a2b3c4d-0022-4000-8000-000000000022
sym_cancel = g_sym(y, x) - g_sym(x, y)

# ╔═╡ 1a2b3c4d-0023-4000-8000-000000000023
eps_anti = S("eps_anti"; antisymmetric = true)

# ╔═╡ 1a2b3c4d-0024-4000-8000-000000000024
anti_cancel = eps_anti(y, x) + eps_anti(x, y)

# ╔═╡ 1a2b3c4d-0025-4000-8000-000000000025
lin_op = S("L_lin"; linear = true)

# ╔═╡ 1a2b3c4d-0026-4000-8000-000000000026
lin_expanded = lin_op(2x + 3y)

# ╔═╡ 1a2b3c4d-0027-4000-8000-000000000027
p_fun = S("P")

# ╔═╡ 1a2b3c4d-0028-4000-8000-000000000028
found_matches = matches(p_fun(x, 1) + p_fun(y, 2) + p_fun(z, 3), p_fun(S("a_"), S("b_")))

# ╔═╡ 1a2b3c4d-0029-4000-8000-000000000029
md"""
### Bosonic normal ordering under `[a, adag] = 1`
Using a `linear` non-commutative product `nc` and triple wildcards (`l___`, `r___`), a single rewrite rule normal-orders any operator string `a^k (adag)^k`:
"""

# ╔═╡ 1a2b3c4d-0030-4000-8000-000000000030
@bind n_pairs RangeSlider(1:5; default = 3, label = "Normal-order a^k (adag)^k, k =")

# ╔═╡ 1a2b3c4d-0031-4000-8000-000000000031
@syms a_op adag_op

# ╔═╡ 1a2b3c4d-0032-4000-8000-000000000032
nc = S("nc"; linear = true)

# ╔═╡ 1a2b3c4d-0033-4000-8000-000000000033
normal_rules = [
    nc(S("l___"), a_op, adag_op, S("r___")) => nc(S("l___"), adag_op, a_op, S("r___")) + nc(S("l___"), S("r___")),
    nc() => 1,
]

# ╔═╡ 1a2b3c4d-0034-4000-8000-000000000034
normal_ordered = expand(replace(nc(fill(a_op, n_pairs)..., fill(adag_op, n_pairs)...), normal_rules; repeat = true))

# ╔═╡ 1a2b3c4d-0035-4000-8000-000000000035
md"""
---
## 4. Symbolic Parametric Linear Systems
"""

# ╔═╡ 1a2b3c4d-0036-4000-8000-000000000036
@syms p q r u v w

# ╔═╡ 1a2b3c4d-0037-4000-8000-000000000037
lin_eqs = [
    p * u + v + w - 1,
    u + q * v - w - 2,
    u - v + r * w - 3,
]

# ╔═╡ 1a2b3c4d-0038-4000-8000-000000000038
lin_sol = solve_linear_system(lin_eqs, [u, v, w])

# ╔═╡ 1a2b3c4d-0039-4000-8000-000000000039
lin_sol[1]

# ╔═╡ 1a2b3c4d-0040-4000-8000-000000000040
lin_residuals = [together(replace(eq, [u => lin_sol[1], v => lin_sol[2], w => lin_sol[3]])) for eq in lin_eqs]

# ╔═╡ 1a2b3c4d-0041-4000-8000-000000000041
md"""
---
## 5. Fast Multivariate Polynomials
"""

# ╔═╡ 1a2b3c4d-0042-4000-8000-000000000042
@bind poly_power RangeSlider(3:10; default = 6, label = "Polynomial power (1 + x + y + z)^n, n =")

# ╔═╡ 1a2b3c4d-0043-4000-8000-000000000043
p_base = to_polynomial(1 + x + y + z; vars = [x, y, z])

# ╔═╡ 1a2b3c4d-0044-4000-8000-000000000044
p_expanded = p_base^poly_power

# ╔═╡ 1a2b3c4d-0045-4000-8000-000000000045
(terms = nterms(p_expanded), degree_x = degree(p_expanded, x))

# ╔═╡ 1a2b3c4d-0046-4000-8000-000000000046
p_factored = factor(p_expanded)

# ╔═╡ 1a2b3c4d-0047-4000-8000-000000000047
p_gcd = gcd(to_polynomial((x^2 - y^2) * (x + 2z)), to_polynomial((x - y) * (x + 2z)^2))

# ╔═╡ 1a2b3c4d-0048-4000-8000-000000000048
md"""
---
## 6. SymJIT Compiled Numerical Evaluators (Zero-Copy Batch Evaluation)

`Evaluator` optimizes symbolic expressions with Horner schemes and CSE, and `compile(ev)` lowers them directly to native machine code in memory via **SymJIT** (no external C/C++ compiler).
"""

# ╔═╡ 1a2b3c4d-0049-4000-8000-000000000049
eval_exprs = [
    expand((x + y + 1)^6) / (1 + x^2 + y^2),
    x^2 * sin(y) + exp(-x^2) / (1 + y^2),
    expand((2x - y + 1)^5) + cos(x * y),
]

# ╔═╡ 1a2b3c4d-0050-4000-8000-000000000050
ev_interp = Evaluator(eval_exprs, [x, y]; optimization_level = 2)

# ╔═╡ 1a2b3c4d-0051-4000-8000-000000000051
ev_jit = compile(ev_interp; optimization_level = 3)

# ╔═╡ 1a2b3c4d-0052-4000-8000-000000000052
@bind batch_n RangeSlider([1_000, 5_000, 10_000, 50_000, 100_000]; default = 10_000, label = "Batch size (samples):")

# ╔═╡ 1a2b3c4d-0053-4000-8000-000000000053
benchmark_evaluators(ev_interp, ev_jit, batch_n)

# ╔═╡ 1a2b3c4d-0054-4000-8000-000000000054
md"""
---
## 7. Interactive MathML Paged Expression Viewer & AST / `TermInterface.jl`

Large `Expression` and `Polynomial` outputs automatically mount Symbolica's shared `paging.js` MathML viewer over Pluto's built-in JS link (page arrows, page-size selector, clickable `[n]` omission markers, hover previews, pinned popups, and zoom). You can also wrap any expression explicitly with `paged(expr; page_size = 15)`.
"""

# ╔═╡ 1a2b3c4d-0055-4000-8000-000000000055
big_sum = expand((1 + x + y + z)^8)

# ╔═╡ 1a2b3c4d-0056-4000-8000-000000000056
nested_expr = sum(sin(expand((x + y + k)^4)) / (1 + x^k) for k in 1:6)

# ╔═╡ 1a2b3c4d-0057-4000-8000-000000000057
paged(p_expanded; page_size = 15)

# ╔═╡ 1a2b3c4d-0058-4000-8000-000000000058
(type = atom_type(calc_expr), nargs = atom_nargs(calc_expr), args = atom_arguments(calc_expr))

# ╔═╡ Cell order:
# ╟─1a2b3c4d-0001-4000-8000-000000000001
# ╠═1a2b3c4d-0002-4000-8000-000000000002
# ╟─1a2b3c4d-0003-4000-8000-000000000003
# ╟─1a2b3c4d-0004-4000-8000-000000000004
# ╟─1a2b3c4d-0005-4000-8000-000000000005
# ╠═1a2b3c4d-0006-4000-8000-000000000006
# ╠═1a2b3c4d-0007-4000-8000-000000000007
# ╠═1a2b3c4d-0008-4000-8000-000000000008
# ╠═1a2b3c4d-0009-4000-8000-000000000009
# ╠═1a2b3c4d-0010-4000-8000-000000000010
# ╠═1a2b3c4d-0011-4000-8000-000000000011
# ╟─1a2b3c4d-0012-4000-8000-000000000012
# ╠═1a2b3c4d-0013-4000-8000-000000000013
# ╠═1a2b3c4d-0014-4000-8000-000000000014
# ╠═1a2b3c4d-0015-4000-8000-000000000015
# ╠═1a2b3c4d-0016-4000-8000-000000000016
# ╠═1a2b3c4d-0017-4000-8000-000000000017
# ╠═1a2b3c4d-0018-4000-8000-000000000018
# ╠═1a2b3c4d-0019-4000-8000-000000000019
# ╟─1a2b3c4d-0020-4000-8000-000000000020
# ╠═1a2b3c4d-0021-4000-8000-000000000021
# ╠═1a2b3c4d-0022-4000-8000-000000000022
# ╠═1a2b3c4d-0023-4000-8000-000000000023
# ╠═1a2b3c4d-0024-4000-8000-000000000024
# ╠═1a2b3c4d-0025-4000-8000-000000000025
# ╠═1a2b3c4d-0026-4000-8000-000000000026
# ╠═1a2b3c4d-0027-4000-8000-000000000027
# ╠═1a2b3c4d-0028-4000-8000-000000000028
# ╟─1a2b3c4d-0029-4000-8000-000000000029
# ╟─1a2b3c4d-0030-4000-8000-000000000030
# ╠═1a2b3c4d-0031-4000-8000-000000000031
# ╠═1a2b3c4d-0032-4000-8000-000000000032
# ╠═1a2b3c4d-0033-4000-8000-000000000033
# ╠═1a2b3c4d-0034-4000-8000-000000000034
# ╟─1a2b3c4d-0035-4000-8000-000000000035
# ╠═1a2b3c4d-0036-4000-8000-000000000036
# ╠═1a2b3c4d-0037-4000-8000-000000000037
# ╠═1a2b3c4d-0038-4000-8000-000000000038
# ╠═1a2b3c4d-0039-4000-8000-000000000039
# ╠═1a2b3c4d-0040-4000-8000-000000000040
# ╟─1a2b3c4d-0041-4000-8000-000000000041
# ╟─1a2b3c4d-0042-4000-8000-000000000042
# ╠═1a2b3c4d-0043-4000-8000-000000000043
# ╠═1a2b3c4d-0044-4000-8000-000000000044
# ╠═1a2b3c4d-0045-4000-8000-000000000045
# ╠═1a2b3c4d-0046-4000-8000-000000000046
# ╠═1a2b3c4d-0047-4000-8000-000000000047
# ╟─1a2b3c4d-0048-4000-8000-000000000048
# ╠═1a2b3c4d-0049-4000-8000-000000000049
# ╠═1a2b3c4d-0050-4000-8000-000000000050
# ╠═1a2b3c4d-0051-4000-8000-000000000051
# ╟─1a2b3c4d-0052-4000-8000-000000000052
# ╠═1a2b3c4d-0053-4000-8000-000000000053
# ╟─1a2b3c4d-0054-4000-8000-000000000054
# ╠═1a2b3c4d-0055-4000-8000-000000000055
# ╠═1a2b3c4d-0056-4000-8000-000000000056
# ╠═1a2b3c4d-0057-4000-8000-000000000057
# ╠═1a2b3c4d-0058-4000-8000-000000000058
