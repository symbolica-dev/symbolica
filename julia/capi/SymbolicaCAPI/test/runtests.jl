using LinearAlgebra, Test
using SymbolicaCAPI

@syms x y z f g a
const x_, x__, x___, y_ = S("x_", "x__", "x___", "y_")

same(a, b) = iszero(expand(a - b))

# An input vector whose `getindex` reenters the ODE right-hand side of another evaluator.
struct ReentrantInput <: AbstractVector{Float64}
    data::Vector{Float64}
    inner::Any
    log::Vector{Float64}
end
Base.size(v::ReentrantInput) = size(v.data)
function Base.getindex(v::ReentrantInput, i::Int)
    push!(v.log, v.inner(zeros(1), [10.0, 20.0, 30.0, 40.0], 5.0, 0.0)[1])
    v.data[i]
end

@testset "SymbolicaCAPI" begin

@testset "library" begin
    @test occursin(r"\d+\.\d+", version())
    @test is_licensed() isa Bool
    @test isempty(Test.detect_ambiguities(SymbolicaCAPI, Base, Core))
    @test isempty(Test.detect_ambiguities(SymbolicaCAPI; recursive = true))
    # In a separate process, since only one key can be set per session. The signature of this key
    # is rejected offline.
    script = """
        using SymbolicaCAPI
        try
            set_license_key("SO-invalid")
        catch e
            exit(e isa ErrorException && !isempty(e.msg) ? 42 : 1)
        end
        """
    project = dirname(@__DIR__)
    process = run(ignorestatus(`$(Base.julia_cmd()) --project=$project -e $script`))
    @test process.exitcode == 42
end

@testset "exports do not clash" begin
    # Every exported name resolves to SymbolicaCAPI's binding next to Base and LinearAlgebra,
    # without "both ... export" warnings, and `Condition` stays `Base.Condition`.
    script = """
        using SymbolicaCAPI, LinearAlgebra
        for n in names(SymbolicaCAPI)
            Base.isexported(SymbolicaCAPI, n) || continue
            getglobal(Main, n) === getglobal(SymbolicaCAPI, n) || exit(3)
        end
        Condition === Base.Condition || exit(4)
        SymbolicaCAPI.Condition === SymbolicaCAPI.Patterns.Condition || exit(5)
        VERSION < v"1.11" || Base.ispublic(SymbolicaCAPI, :Condition) || exit(6)
        Base.isexported(SymbolicaCAPI, :Condition) && exit(7)
        @syms n_ f_c
        r = @rule f_c(n_) => n_ when n_ > 1
        replace(f_c(2), r) == 2 || exit(8)
        """
    project = dirname(@__DIR__)
    err = IOBuffer()
    process = run(pipeline(ignorestatus(`$(Base.julia_cmd()) --project=$project -e $script`);
        stderr = err))
    stderr_text = String(take!(err))
    @test process.exitcode == 0
    @test !occursin("WARNING", stderr_text)
    @test !Base.isexported(SymbolicaCAPI, :Condition)
    for legacy in (:to_latex, :to_typst, :to_mathml, :to_canonical_string, :to_polynomial,
            :to_expression, :to_rational_polynomial, :series_obj, :matrix_det, :matrix_inv,
            :row_reduce, :solve_linear_system, :evaluate_complex, :evaluate_tuple,
            :serialize_bytes, :deserialize_expression, :pf_text, :validate_fragment,
            :push_expand!, :cond_gt, :SymGraph, :NumericalIntegrator, :is_type)
        @test !Base.isexported(SymbolicaCAPI, legacy)
    end
end

@testset "symbols" begin
    @test x isa Sym
    @test x == S("x") && hash(x) == hash(S("x"))
    @test x != y
    @test x != f(x)
    @test string(x) == "x"
    @test Expression(x) isa Expression
    @test x == E("x") && E("x") == x && isequal(x, E("x"))
    @test S("p", "q") == (S("p"), S("q"))

    @test f(x, y) isa Expression
    @test f(x, y) == E("f(x,y)")
    @test f(1, 2 // 3) == E("f(1,2/3)")
    @test f() == E("f()")
    @test E("f")(x) == f(x)
    @test_throws ArgumentError (x + y)(x)

    @syms sym symmetric = true
    @test sym(y, x) == sym(x, y)
    @syms asym antisymmetric = true
    @test asym(y, x) == -asym(x, y)
    @test asym(x, x) == 0
    @syms cyc cyclesymmetric = true
    @test cyc(z, x, y) == cyc(x, y, z)
    @test cyc(y, x, z) != cyc(x, y, z)
    @syms lin linear = true
    @test lin(x + 2y) == lin(x) + 2lin(y)
    @syms c scalar = true
    @test lin(c * x) == c * lin(x)
    @syms r real = true
    @test E("conj(r)") == r
    @syms pos positive = true
    @test sqrt(pos^2) == pos
    @test sqrt(x^2) != x
    @test S("n"; integer = true) isa Sym

    @test S("sym") == sym # no attributes: keep the definition
    @test_throws ErrorException S("sym"; linear = true)
    @test_throws ArgumentError S("s2"; symmetric = true, antisymmetric = true)
    @test_throws ErrorException S("1a")
    @test_throws ErrorException S("")
    @test_throws ErrorException S("a\0b")

    @test (@syms u) isa Sym
    @test (@syms u v) == (S("u"), S("v"))
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@syms))
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@syms f(x)))
end

@testset "construction and numbers" begin
    @test E("x^2 + sin(y)") == x^2 + sin(y)
    @test_throws ErrorException E("x^^2+(")
    @test_throws ErrorException E("")
    @test_throws ArgumentError E("x\0y")
    @test_throws ArgumentError E(String([0xff, 0xfe]))
    message = try E("x^^2+(") catch e; e.msg end
    @test occursin("missing", message) && !occursin('\e', message)
    @test E(SubString("x+y+z", 1, 3)) == x + y

    n = big(3)^200 + 1
    for v in (0, -1, typemin(Int64), typemax(Int64), typemax(UInt64), typemin(Int128), true,
        n, -n, n // (big(2)^150), -1 // 3, typemin(Int64) // 3)
        @test to_number(E(v)) == v
        @test Rational{BigInt}(E(v)) == v
        @test E(Print.canonical(E(v))) == E(v)
    end
    @test to_number(E(n)) isa BigInt
    @test to_number(E(1 // 3)) isa Rational{BigInt}
    @test BigInt(E(n) * E(n)) == n^2
    @test to_number(E(1 // n) + E(1 // 3)) == 1 // n + 1 // big(3)
    @test_throws ArgumentError E(1 // 0)

    for v in (0.1, -2.5e-300, 1.7e308, 1.0f0 / 3, Float16(0.5), big"0.1")
        @test to_number(E(v)) === Float64(v)
    end
    @test precision(BigFloat) > 53 && E(big"0.1") != E(0.1)
    @test startswith(string(E(big"0.1")), "1." * "0"^60)
    for v in (1 + 2im, 1 // 2 - 3im, 1.5 + 2.5im, im, n * im)
        @test to_number(E(v)) == v
    end
    @test E(1.5 + 2.5im) isa Expression
    @test Int(E(3)) === 3
    @test Rational(E(3)) == 3
    @test Float64(E(1 // 4)) === 0.25
    @test ComplexF64(E(im)) === 1.0im
    @test Float64[E(1), E(1 // 2)] == [1, 0.5]
    @test_throws InexactError Int(E(1 // 2))
    @test_throws InexactError Float64(E(im))
    @test_throws ArgumentError to_number(x + 1)

    @test E(π) == E("pi")
    @test ℯ^x == exp(x) && log(E(ℯ)) == 1
end

@testset "arithmetic and promotion" begin
    @test x + y == y + x
    @test x - x == 0
    @test x * x == x^2
    @test x / x == 1
    @test -x == -1 * x
    @test +x == x
    @test inv(x) == x^-1 == 1 / x
    @test x^0 == 1
    @test x^(1 // 2) == sqrt(x)
    @test 2^x == E("2^x")
    @test x^y == E("x^y")
    p = -3
    @test x^p == 1 / x^3
    @test x + 1 == 1 + x == E("x+1")
    @test 1 // 2 * x == x / 2
    @test big(2)^100 * x == E("1267650600228229401496703205376*x")
    @test x + 0.5 == E("x+0.5")
    @test x + im == x + E(im)
    @test π * x == x * E("pi")
    @test (1 + 2im) * x == x + 2im * x

    @test x + 1 - x == 1
    @test E(2) == 2 && E(2) != 2.0 && E(2.0) == 2.0
    @test x != 1
    @test !isequal(E(2), 2) && !isequal(2, E(2)) && isequal(E(2), E(2))
    @test hash(x + y) == hash(y + x)
    @test length(unique([x + y, y + x, E("x+y"), x - y])) == 2
    d = Dict(x + y => 1, x => 2)
    @test d[y+x] == 1 && d[E("x")] == 2

    @test typeof([x, 1, y + 1]) == Vector{Expression}
    @test sum([x, y, x]) == 2x + y
    @test sum(Expression[]) == 0
    @test prod([x, y]) == x * y
    @test [x y; z 1] * [x, 2] == [x^2 + 2y, x * z + 2]
    @test [x, y] .+ 1 == [x + 1, y + 1]
    @test same(tr([x y; z x]), 2x)
end

@testset "functions" begin
    for fn in (sin, cos, tan, exp, log, sqrt)
        @test fn(x) == E("$fn(x)")
        @test fn(x + 1) isa Expression
        @test evaluate(fn(x), Dict(x => 0.7)) ≈ fn(0.7)
    end
    @test sin(E(0)) == 0 && cos(E(0)) == 1 && exp(E(0)) == 1 && log(E(1)) == 0
    @test sqrt(E(4)) == 2
end

@testset "printing" begin
    e = x^2 / y
    @test string(e) == repr(e) == "x^2/y"
    @test !occursin('\e', string(E(im) * x + π))
    @test Print.latex(e) == raw"\frac{x^{2}}{y}"
    @test repr(MIME"text/latex"(), e) == raw"$$\frac{x^{2}}{y}$$"
    @test repr(MIME"text/latex"(), x) == raw"$$x$$"
    @test occursin("julia::", Print.canonical(e))
    @test E(Print.canonical(e)) == e

    long = sum(x^i for i in 1:200)
    limited = repr(MIME"text/plain"(), long; context = :limit => true)
    @test length(limited) < length(repr(MIME"text/plain"(), long)) == length(string(long))
    @test sizeof(long) > sizeof(Expression(x)) > 0
end

@testset "algebra" begin
    @test expand((x + y)^2) == x^2 + 2x * y + y^2
    @test expand((x + y)^2 * (y + z)^2, x) != expand((x + y)^2 * (y + z)^2)
    @test derivative(x^2 * sin(x), x) == 2x * sin(x) + x^2 * cos(x)
    @test derivative(f(x)^2, f(x)) == 2f(x)
    @test derivative(E(1), x) == 0
    @test collect_terms(x * y + x * z + x^2 + y, x) == x * (y + z) + x^2 + y
    @test collect_symbol(f(1) * y + f(1) * z + f(2), f) == f(1) * (y + z) + f(2)
    @test factor(x^2 - 1) == (x - 1) * (x + 1)
    @test together(1 / x + 1 / y) == (x + y) / (x * y)
    @test cancel((x^2 - 1) / (x - 1)) == x + 1
    @test apart(1 / (x * (x + 1)), x) == 1 / x - 1 / (x + 1)

    @test Expression(series(exp(x), x, 0, 4)) == 1 + x + x^2 / 2 + x^3 / 6 + x^4 / 24
    @test Expression(series(log(x), x, 1, 2)) == (x - 1) - (x - 1)^2 / 2
    @test Expression(series(sqrt(x) * (1 + x^2), x, 0, 3 // 2)) == sqrt(x)
    @test Expression(series(1 / x + exp(x), x, 0, 3; absolute = false)) == 1 / x + 1 + x

    e = (x + 1)^3 * y + x + z / x
    @test coefficient(e, x) == 3y + 1
    @test coefficient(e, x, 2) == 3y
    @test coefficient(e, x, 0) == y
    @test coefficient(e, x, -1) == z
    @test coefficient(e, x, 7) == 0

    for op in (expand, derivative, collect_terms, collect_symbol, apart)
        @test_throws ArgumentError op(e, x + y)
    end
    @test_throws ArgumentError coefficient(e, x^2)
    @test_throws ArgumentError series(e, x + y, 0, 2)
end

@testset "linear systems" begin
    @test solve_linear([x + y - 3, x - y - 1], [x, y]) == [2, 1]
    solution = solve_linear([a * x + y - 3, x - y - 1], [x, y])
    @test solution == [4 / (1 + a), (3 - a) / (1 + a)]
    n = big(10)^40
    @test solve_linear([n * x - 1], [x]) == [1 // n]
    @test solve_linear([f(1) - 2, x - f(1)], [x, f(1)]) == [2, 2]
    # consistent, but with more equations than variables
    @test solve_linear([x - 1, 2x - 2], [x]) == [1]

    @test_throws "inconsistent" solve_linear([x + y - 3, x + y - 1], [x, y])
    @test_throws "underdetermined" solve_linear([x + y - 3], [x, y])
    @test_throws "linear" solve_linear([x^2 - 3], [x])
    @test_throws ErrorException solve_linear([x * y - 3, x + y], [x, y])
    @test_throws ErrorException solve_linear(Expression[], [x])
    @test_throws ArgumentError solve_linear([x - 1], [x + 1])
end

@testset "patterns" begin
    @test replace(f(x) + f(y), f(x_) => x_^2) == x^2 + y^2
    @test replace(f(1, 2, 3), f(x__) => g(x__)) == g(1, 2, 3)
    @test replace(f(), f(x__) => g(x__)) == f()
    @test replace(f(), f(x___) => g(x___)) == g()
    @test replace(f(1, 2, 3), f(x_, x__) => g(x__, x_)) == g(2, 3, 1)
    @test replace(x + y, [x => y, y => x]) == x + y
    @test replace(x + y, x => 1, y => 2 // 3) == 5 // 3
    @test replace(x, Pair[]) == x
    @test replace(x, y => z) == x
    @test replace(sin(x)^2 + cos(x)^2, sin(x_)^2 => 1 - cos(x_)^2) == 1

    @test replace(f(f(f(x))), f(x_) => x_) == f(f(x))
    @test replace(f(f(f(x))), f(x_) => x_; repeat = true) == x
    fib = [f(0) => 0, f(1) => 1]
    @test replace(f(1) + f(0), fib; repeat = true) == 1
    @test_throws ArgumentError replace(f(1), f(x_) => y_)

    @test matches(f(1, x), f(x_, y_)) == [Dict("x_" => E(1), "y_" => E(x))]
    @test Set(m["x_"] for m in matches(f(1) + f(2) + g(3), f(x_))) == Set([E(1), E(2)])
    @test isempty(matches(f(1), g(x_)))
    @test matches(f(x), f(x)) == [Dict{String, Expression}()]
end

@testset "single-point evaluation" begin
    e = x^2 * sin(y) + π
    @test evaluate(e, Dict(x => 2.0, y => 0.5)) isa Float64
    @test evaluate(e, Dict(x => 2.0, y => 0.5)) ≈ 4sin(0.5) + π
    @test evaluate(e, Dict(x => 2, y => 1 // 2)) ≈ 4sin(0.5) + π
    @test evaluate(e, Dict(x => 1 + 2im, y => 0.5)) ≈ (1 + 2im)^2 * sin(0.5) + π
    @test evaluate(f(x) + x, Dict(f(x) => 2.0, x => 1.0)) == 3
    @test evaluate(E(1 // 4), Dict()) == 0.25
    @test evaluate(ComplexF64, sqrt(x), Dict(x => -4)) ≈ 2im
    @test isnan(evaluate(sqrt(x), Dict(x => -4)))
    @test_throws "parameter map" evaluate(e, Dict(x => 1.0))
    @test_throws "not real" evaluate(x * im, Dict(x => 1.0))
end

@testset "polynomials" begin
    p, q = Polynomial(3 // 2 * (x + y)^2), Polynomial(x + y)
    @test p isa Polynomial
    @test Expression(p) == E(p) == expand(3 // 2 * (x + y)^2)
    @test p == Polynomial(3 // 2) * q^2
    @test p + q - q == p
    @test p - p == zero(p) && -p + p == zero(p)
    @test q^0 == one(q)
    @test q + 1 == Polynomial(x + y + 1) == 1 + q
    @test 2q == q * 2 == q + q
    @test nterms(p) == 3 && nterms(zero(p)) == 0
    @test degree(p, x) == 2 && degree(p, z) == 0
    @test variables(p) == [x, y]
    @test variables(Polynomial(x * y; vars = [y, x])) == [y, x]
    @test string(q) in ("x+y", "y+x")
    @test Print.latex(q) in ("x+y", "y+x")
    @test startswith(repr(MIME"text/latex"(), q), "\$\$")

    # independent of the variable order and of unused variables
    for other in (Polynomial(x + y; vars = [y, x]), Polynomial(x + y; vars = [z, x]))
        @test q == other && hash(q) == hash(other)
        @test q - other == zero(q)
        @test gcd(p, other) == gcd(p, q)
        @test div(p, other) == div(p, q)
    end

    @test div(p, q) == 3 // 2 * q && rem(p, q) == zero(p)
    @test divrem(p + 1, q) == (3 // 2 * q, one(p))
    @test gcd(p, Polynomial(x^2 - y^2)) == q
    @test_throws "division by zero" div(p, zero(p))
    @test_throws "division by zero" rem(p, 0)

    @test content(Polynomial(4x + 6y)) == 2
    @test content(p) isa Rational{BigInt} && content(p) == 3 // 2
    @test content(zero(p)) == 0

    c, factors = factor(Polynomial(6(x - 1)^2 * (x + y)^3 / 5))
    @test c * prod(f^n for (f, n) in factors) == Polynomial(6(x - 1)^2 * (x + y)^3 / 5)
    @test c isa Rational{BigInt} && factors isa Vector{<:Tuple{Polynomial, Int}}
    @test sort(last.(factors)) == [2, 3]
    @test factor(zero(p)) == (0, []) && factor(Polynomial(7)) == (7, [])
    big_poly = Polynomial((1 + x + y + z)^8)
    @test nterms(big_poly) == binomial(11, 3)
    @test factor(big_poly) == (1, [(Polynomial(1 + x + y + z), 8)])

    @test variables(Polynomial(sin(x)^2 + y)) ⊆ [sin(x), E(y)]
    @test Expression(Polynomial(sin(x)^2 + 1 / x)) == sin(x)^2 + 1 / x

    @test_throws ErrorException Polynomial(0.5x)
    @test_throws ArgumentError Polynomial(x; vars = [x + y])
    @test_throws ArgumentError Polynomial(x; vars = [x, x])
    @test_throws DomainError q^-1
    # exponents would overflow
    @test_throws "degree" Polynomial(x^2)^40000
    @test_throws "degree" Polynomial(x^40000) * Polynomial(x^40000)
    @test_throws "degree" Polynomial(x^70000)
end

@testset "panics are contained" begin
    @test_throws "panic" factor(x^(2^32) + 1)
    @test Polynomial(x^2) == Polynomial(x)^2 # still usable
end

@testset "evaluators" begin
    exprs = [x^2 * sin(y) + exp(x) / (1 + y^2), expand((x + y + 1)^6), cos(x * y) - x^(1 // 3)]
    truth(x, y) = [x^2 * sin(y) + exp(x) / (1 + y^2), (x + y + 1)^6, cos(x * y) - x^(1 / 3)]
    n = 1003 # not a multiple of any SIMD width
    inputs = 0.1 .+ 0.8 .* reshape(mod.((1:2n) .* 0.618034, 1), 2, n)
    expected = reduce(hcat, truth(c...) for c in eachcol(inputs))
    complex_inputs = complex.(inputs, 0.3 .* reverse(inputs; dims = 2))
    complex_expected = reduce(hcat, truth(c...) for c in eachcol(complex_inputs))

    ev = Evaluator(exprs, [x, y])
    @test string(ev) == "Evaluator(2 parameters, 3 outputs)"
    compiled = compile(ev)
    for e in (ev, compiled, (compile(ev; optimization_level = l) for l in 0:2)...)
        out = evaluate(e, inputs)
        @test out isa Matrix{Float64} && size(out) == (3, n)
        @test out ≈ expected rtol = 1e-13
        single = evaluate(e, inputs[:, 7])
        @test single isa Vector{Float64} && single ≈ expected[:, 7]
        complex_out = evaluate(ComplexF64, e, complex_inputs)
        @test complex_out isa Matrix{ComplexF64}
        @test complex_out ≈ complex_expected rtol = 1e-12
        @test evaluate(e, complex_inputs) == complex_out
        @test evaluate(ComplexF64, e, complex_inputs[:, 7]) ≈ complex_expected[:, 7]
        @test evaluate(ComplexF64, e, inputs) ≈ expected

        buffer = similar(out)
        @test evaluate!(buffer, e, inputs) === buffer && buffer == out
        @test evaluate(e, view(inputs, :, 3:9)) ≈ expected[:, 3:9]
        @test evaluate(e, permutedims(inputs)') ≈ expected
        @test size(evaluate(e, zeros(2, 0))) == (3, 0)

        @test_throws DimensionMismatch evaluate(e, zeros(3, 4))
        @test_throws DimensionMismatch evaluate(e, [1.0])
        @test_throws DimensionMismatch evaluate!(zeros(3, 4), e, zeros(2, 5))
    end
    @test evaluate(ev, inputs) ≈ evaluate(compiled, inputs) rtol = 1e-14
    square = Evaluator([x + y, x - y], [x, y])
    m = ones(2, 2)
    @test_throws ArgumentError evaluate!(m, square, m)

    for level in 0:3
        e = Evaluator(exprs[2], [x, y]; optimization_level = level)
        @test evaluate(e, inputs) ≈ expected[2:2, :]
    end
    @test evaluate(Evaluator(f(x) + x, [x, f(x)]), [1.0, 2.0]) == [3]
    @test evaluate(Evaluator(E(3), Expression[]), zeros(0, 4)) == fill(3.0, 1, 4)

    with_i = Evaluator(im * x + 1, [x])
    for e in (with_i, compile(with_i))
        @test evaluate(ComplexF64, e, [2.0]) == [1 + 2im]
        @test_throws "complex" evaluate(e, [2.0])
    end

    # A compiled evaluator does not depend on the evaluator it came from.
    finalize(ev)
    @test_throws ArgumentError evaluate(ev, inputs)
    @test evaluate(compiled, inputs) ≈ expected

    @test_throws "parameter map" Evaluator(x + z, [x])
    @test_throws ArgumentError Evaluator(Expression[], [x])
    @test_throws ArgumentError Evaluator(x, [x]; optimization_level = 4)
end

@testset "memory management" begin
    e = x + 1
    finalize(e)
    finalize(e) # no double free
    @test_throws ArgumentError string(e)
    @test_throws ArgumentError e + 1
    @test_throws ArgumentError f(x, e)
    p = Polynomial(x)
    finalize(p)
    @test_throws ArgumentError p + p

    # Handles are freed, so that the resident memory stays bounded.
    function churn(n)
        total = E(0)
        for i in 1:n
            t = f(x + i, y^i) * i
            total = i % 100 == 0 ? t : total + t
            i % 10 == 0 && Polynomial(x^i + i * y)
            i % 5000 == 0 && GC.gc()
        end
        evaluate(Evaluator(x^2, [x]), [2.0]) == [4] || error("wrong result")
        total
    end
    rss() = parse(Int, split(read("/proc/self/statm", String))[2]) * 4096
    reference = churn(20_000)
    GC.gc()
    Sys.islinux() && (before = rss())
    for _ in 1:5
        @test churn(20_000) == reference
    end
    GC.gc()
    Sys.islinux() && @test rss() - before < 50 * 2^20

    survivors = [x^i + i for i in 1:10_000]
    GC.gc()
    @test all(i -> survivors[i] == x^i + i, eachindex(survivors))
end

@testset "threads" begin
    # Meaningful with several threads, e.g. `julia -t4`.
    ev = Evaluator(x^2 + y, [x, y])
    compiled = compile(ev)
    ok = fill(false, 64)
    Threads.@threads for i in eachindex(ok)
        e = sum(f(x + j, i) for j in 1:200)
        GC.gc(false)
        ok[i] = length(matches(e, f(x_, i))) == 200 &&
                evaluate(ev, [i, 1.0]) == evaluate(compiled, [i, 1.0]) == [i^2 + 1] &&
                (try E("x+(") catch err; err isa ErrorException end)
    end
    @test all(ok)
end

@testset "review regressions" begin
    # Exponents beyond 16 bits: `Polynomial` rejects them, while `solve_linear` handles them
    @test_throws ErrorException Polynomial((x^60_000 + 1)^2)
    sol = solve_linear([(y^60_000 + 1)^2 * x - 1], [x])
    @test length(sol) == 1
    @test sol[1] == 1 / (1 + 2 * y^60_000 + y^120_000)

    # i32 exponents in collect_terms, collect_symbol, and coefficient
    @test collect_terms(y * x^40_000 + 2 * x^40_000 + x, x) == (y + 2) * x^40_000 + x
    @test collect_symbol(y * x^40_000 + 2 * x^40_000, x) == (y + 2) * x^40_000
    @test coefficient(3 * y * x^40_000 + x, x, 40_000) == 3 * y

    # Identity replacement must terminate under repeat = true
    @test replace(x, x => x; repeat = true) == x
    @test replace(x + y, [x => x]; repeat = true) == x + y

    # Non-finite floats are rejected
    @test_throws ArgumentError E(NaN)
    @test_throws ArgumentError E(Inf)
    @test_throws ArgumentError E(-Inf)
    @test_throws ArgumentError E(complex(NaN, 1.0))
    @test_throws ArgumentError E(BigFloat(Inf))

    # compile optimization_level bounds validation
    ev = Evaluator(x + 1, [x])
    @test_throws ArgumentError compile(ev; optimization_level = -1)
    @test_throws ArgumentError compile(ev; optimization_level = 4)
end

@testset "AST inspection" begin
    @test atom_type(E(42)) === :num
    @test atom_nargs(E(42)) == 0
    @test isempty(atom_arguments(E(42)))

    @test atom_type(x) === :var
    @test atom_nargs(x) == 0
    @test atom_head(x) == x

    s = x + y + 1
    @test atom_type(s) === :add
    @test atom_nargs(s) == 3
    @test sum(atom_arguments(s)) == s

    m = 3 * x * y
    @test atom_type(m) === :mul
    @test atom_nargs(m) == 3
    @test prod(atom_arguments(m)) == m

    pw = x^3
    @test atom_type(pw) === :pow
    @test atom_nargs(pw) == 2
    @test atom_arguments(pw) == [Expression(x), Expression(3)]

    fn = f(x, y + 1)
    @test atom_type(fn) === :fun
    @test atom_nargs(fn) == 2
    @test atom_head(fn) == f
    @test atom_arguments(fn) == [Expression(x), y + 1]
    @test_throws ArgumentError atom_head(E(5))
end

@testset "MathML paged viewer" begin
    @test occursin("export function mount", SymbolicaCAPI.pager_javascript())

    small_v = MathMLViewer(x + y)
    @test SymbolicaCAPI.is_compact(small_v)
    @test occursin("<math ", SymbolicaCAPI.static_html(small_v))
    @test occursin("<math ", repr(MIME"text/html"(), x + y))

    big = expand((1 + x + y + z)^6) # 84 terms
    v = paged(big; page_size = 10)
    @test !SymbolicaCAPI.is_compact(v)
    init_json = SymbolicaCAPI.initial_page_json(v)
    @test occursin("\"total\":84", init_json)
    @test occursin("\"start\":0", init_json)
    @test occursin("\"end\":10", init_json)

    # Navigate next -> previous -> change size -> dispose
    next_resp = SymbolicaCAPI.handle_message_json(v, "{\"action\":\"next\"}")
    @test occursin("\"start\":10", next_resp)
    @test occursin("\"end\":20", next_resp)
    @test occursin("\"previous\":true", next_resp)

    prev_resp = SymbolicaCAPI.handle_message_json(v, "{\"action\":\"previous\"}")
    @test occursin("\"start\":0", prev_resp)

    size_resp = SymbolicaCAPI.handle_message_json(v, "{\"action\":\"size\",\"value\":25}")
    @test occursin("\"end\":25", size_resp)

    # Polynomial viewer
    pv = paged(Polynomial(big); page_size = 12)
    @test !SymbolicaCAPI.is_compact(pv)
    p_json = SymbolicaCAPI.initial_page_json(pv)
    @test occursin("\"total\":84", p_json)
    @test occursin("\"end\":12", p_json)

    # Simulate Pluto :pluto_with_js_link rendering + callback + cancellation cleanup
    cb_ref = Ref{Any}(nothing)
    cancel_ref = Ref{Any}(nothing)
    fake_link = (io, cb, on_cancel) -> begin
        cb_ref[] = cb
        cancel_ref[] = on_cancel
        write(io, "FAKE_JS_LINK")
    end
    buf = IOBuffer()
    show(IOContext(buf, :pluto_with_js_link => fake_link), MIME"text/html"(), big)
    rendered = String(take!(buf))
    @test occursin("FAKE_JS_LINK", rendered)
    @test occursin("symbolica-mathml-viewer", rendered)
    @test occursin("export function mount", cb_ref[]("__symbolica_pager_js__"))
    @test occursin("\"start\":25", cb_ref[]("{\"action\":\"next\"}"))
    cancel_ref[]()
    @test cb_ref[]("{\"action\":\"dispose\"}") == "null"
end

@testset "C ABI 3-way parity" begin
    abi_tool = normpath(joinpath(@__DIR__, "..", "..", "tools", "check_abi.jl"))
    mod = Module()
    Base.include(mod, abi_tool)
    n_syms = Base.invokelatest(mod.check_abi, normpath(joinpath(@__DIR__, "..", "..")))
    @test n_syms >= 200
end

@testset "Host" begin
    @test Host.library_handle() isa Ptr{Cvoid} && Host.library_handle() != C_NULL
    @test isfile(Host.library_path())
    @test Host.abi_version() == SymbolicaCAPI.ABI_VERSION
    @test Host.CAtom === SymbolicaCAPI.CAtom
    @test Host.has_symbol(:sym_abi_version)
    @test !Host.has_symbol(:nonexistent_sym_xyz)
    @test Host.dlsym(:sym_abi_version) == SymbolicaCAPI.ptr_sym_abi_version[]
    @test Host.dlsym_optional(:sym_atom_free) == SymbolicaCAPI.ptr_sym_atom_free[]
    @test Host.dlsym_optional(:nonexistent_sym_xyz) === nothing
    @test_throws ErrorException Host.dlsym(:nonexistent_sym_xyz)

    # Borrowed handles go into C calls, and owned results come back through `wrap_atom`.
    e = x + 2y
    p = Host.atom_handle(e)
    @test p isa Ptr{Host.CAtom} && p != C_NULL
    @test Host.atom_handle(Sym(x.expression)) == Host.atom_handle(x.expression)
    out = Ref{Ptr{Host.CAtom}}(C_NULL)
    GC.@preserve e Host.check(ccall(Host.dlsym(:sym_atom_neg), Cint,
        (Ptr{Host.CAtom}, Ref{Ptr{Host.CAtom}}), Host.atom_handle(e), out))
    neg = Host.wrap_atom(out[])
    @test neg isa Expression && neg == -e
    @test_throws ArgumentError Host.wrap_atom(Ptr{Host.CAtom}(C_NULL))

    # The error channel and status codes of the library.
    code = ccall(Host.dlsym(:sym_atom_neg), Cint, (Ptr{Host.CAtom}, Ref{Ptr{Host.CAtom}}),
        C_NULL, out)
    @test code == 1 && out[] == C_NULL
    @test occursin("null", Host.last_error())
    @test_throws ArgumentError Host.check(code)
    @test Host.check(Cint(0)) === nothing

    freed = x + 3
    finalize(freed)
    @test_throws ArgumentError Host.atom_handle(freed)
end

@testset "finite-field and rational polynomials" begin
    p1 = Polynomial(x^2 - 1, FiniteField{7})
    p2 = Polynomial(x - 1, 7)
    @test prime(p1) == 7
    @test p1 isa FiniteFieldPolynomial{UInt64(7)}
    @test div(p1, p2) == Polynomial(x + 1, 7)
    @test rem(p1, p2) == Polynomial(E(0), 7)
    @test gcd(p1, Polynomial((x - 1) * (x + 2), 7)) == p2
    c_ff, facs_ff = factor(Polynomial(2 * (x^2 - 1), 7))
    @test c_ff == 2
    @test length(facs_ff) == 2
    @test Expression(Polynomial(E(10) * x, 7)) == 3 * x
    @test_throws ArgumentError Polynomial(x, 4)

    r1 = RationalPolynomial((x^2 - 1) / (x - 1))
    @test r1 == RationalPolynomial(x + 1)
    r2 = RationalPolynomial(1 / (x + 1)) + RationalPolynomial(1 / (x - 1))
    @test Expression(numerator(r2)) == 2 * x || Expression(numerator(r2)) == -2 * x
    @test Expression(r2^-1) == (x^2 - 1) / (2 * x)

    rf1 = RationalPolynomial((x^2 - 1) / (x - 1), 7)
    @test prime(rf1) == 7
    @test rf1 == RationalPolynomial(x + 1, 7)
end

@testset "first-class Series" begin
    s_sin = Series(sin(x), x, 0, 7)
    s_cos = Series(cos(x), x, 0, 7)
    @test Expression(s_sin^2 + s_cos^2) == 1
    @test derivative(s_sin) == Series(cos(x), x, 0, 6)
    @test integrate(s_cos) == Series(sin(x), x, 0, 8)
    @test coefficient(s_sin, 3) == -1 // 6
    @test absolute_order(s_sin) == 8
    @test relative_order(s_sin) == 7
    @test Expression(exp(log(Series(1 + x, x, 0, 5)))) == 1 + x
    @test occursin("x", repr(MIME"text/latex"(), s_sin))
end

@testset "SymMatrix" begin
    @syms a b c d
    M = SymMatrix([a b; c d])
    @test M isa AbstractMatrix{Expression}
    @test size(M) == (2, 2)
    @test M[1, 2] == b
    @test expand(determinant(M)) == a * d - b * c
    Minv = inv(M)
    I2 = M * Minv
    @test I2[1, 1] == 1 && I2[2, 2] == 1 && I2[1, 2] == 0 && I2[2, 1] == 0
    rhs = [E(1), E(0)]
    sol = M \ rhs
    @test together(a * sol[1] + b * sol[2] - 1) == 0
    @test together(c * sol[1] + d * sol[2]) == 0
    singular = SymMatrix([E(1) E(2); E(2) E(4)])
    @test rank(singular) == 1
    @test rref(singular) == SymMatrix([E(1) E(2); E(0) E(0)])
end

@testset "general solve" begin
    sols = solve([x^2 - 5x + 6], [x])
    @test is_complete(sols)
    @test length(sols) == 2
    vals = sort([Int64(s[x]) for s in sols])
    @test vals == [2, 3]

    real_sols = solve(x^2 + 1, x; domain = :real)
    @test isempty(real_sols)
    cplx_sols = solve(x^2 + 1, x; domain = :complex)
    @test length(cplx_sols) == 2
end


@testset "Polynomial{D, C} and RationalPolynomial{D, C} constructors" begin
    e = x^2 + 8
    q = Polynomial(e)
    @test q isa Polynomial{RationalDomain} && coeff_domain(q) === RationalDomain
    @test Polynomial{RationalDomain}(e) == q == Polynomial(q)
    @test convert(Polynomial, e) == q && convert(Expression, q) == e
    @test Expression(q) == e

    F = GF(17)
    p = Polynomial(e, F)
    @test p isa FiniteFieldPolynomial{UInt64(17)} && p isa Polynomial{F}
    @test Polynomial{F}(e) == p == Polynomial(e, 17) == convert(Polynomial{F}, e)
    @test Polynomial{F}(q) == p # reduce a rational polynomial modulo 17
    @test prime(p) == 17 && coeff_domain(p) === F
    @test Polynomial(x^2 + 18, F) == Polynomial(x^2 + 1, F)
    @test zero(Polynomial{F}) == Polynomial(0, F) && one(p) == Polynomial(1, F)
    @test zero(Polynomial) == Polynomial(0) && one(q) == Polynomial(1)
    @test p + 9 == Polynomial(x^2, F)
    @test_throws ArgumentError p + Polynomial(x, GF(19))
    @test_throws ArgumentError q + p
    @test SymPoly{F}(e) == p && SymPoly{RationalDomain}(e) == q

    r = RationalPolynomial((x^2 - 1) / (x - 1))
    @test r isa RationalPolynomial{IntegerDomain} && coeff_domain(r) === IntegerDomain
    @test r == RationalPolynomial(x + 1) == RationalPolynomial{IntegerDomain}(x + 1)
    @test RationalPolynomial{RationalDomain}(x + 1) == r
    @test Polynomial(r) == Polynomial(x + 1)
    @test_throws InexactError Polynomial(RationalPolynomial(1 / x))
    rf = RationalPolynomial{F}(1 / (x + 1))
    @test rf isa FiniteFieldRationalPolynomial{UInt64(17)}
    @test rf == RationalPolynomial(1 / (x + 1), F) == RationalPolynomial(1 / (x + 1), 17)
    @test Expression(inv(rf)) == x + 1
    @test zero(RationalPolynomial) == RationalPolynomial(0)
    @test one(RationalPolynomial{F}) == RationalPolynomial(1, F)
    @test convert(RationalPolynomial, x) == RationalPolynomial(x)
    @test numerator(rf) == one(Polynomial{F}) && denominator(rf) == Polynomial(x + 1, F)
end

@testset "Series, parsing, numbers and bytes" begin
    s = series(exp(x), x, 0, 4)
    @test s isa Series && s == Series(exp(x), x, 0, 4)
    @test s[2] == 1 // 2 && absolute_order(s) == 5
    @test Series(s) === s

    @test parse(Expression, "x + y^2") == x + y^2
    @test tryparse(Expression, "x+(") === nothing
    @test tryparse(Expression, "x+1") == x + 1
    @test_throws ErrorException parse(Expression, "x+(")

    @test Int(E(7)) === 7 && Int64(E(-3)) === -3 && UInt8(E(200)) === UInt8(200)
    @test BigInt(E(big(10)^30)) == big(10)^30
    @test Rational(E(2 // 3)) == 2 // 3 && Rational(E(1)) isa Rational{BigInt} && Rational{Int}(E(2 // 3)) === 2 // 3
    @test Float64(E(1 // 8)) === 0.125 && Float32(E(1 // 2)) === 0.5f0
    @test ComplexF64(E(1 + 2im)) === 1.0 + 2.0im && Complex(E(3)) == 3 + 0im
    @test convert(Int, E(4)) === 4
    @test_throws InexactError Int(E(1 // 3))
    @test_throws ArgumentError Float64(x)

    g_s = S("g_ser"; symmetric = true)
    orig = g_s(x, y) + x^3 * sin(y)
    bytes = Vector{UInt8}(orig)
    @test bytes isa Vector{UInt8} && !isempty(bytes)
    @test Expression(bytes) == orig
    @test Expression(view(bytes, :)) == orig
    @test Expression(Vector{UInt8}(x)) == x
end

@testset "Print fragments" begin
    P = SymbolicaCAPI.Print
    @syms μ ν ρ
    reg(name, frag) = S("print_" * name; print = frag)
    modes(e) = (string(e), P.latex(e), P.typst(e), P.mathematica(e), P.sympy(e), P.mathml(e))

    # Constructors and their LaTeX
    for (frag, latex) in ((P.text("q"), "q"), (P.bold("p"), raw"\mathbf{p}"),
            (P.italic("x"), raw"\mathit{x}"), (P.upright("d"), raw"\mathrm{d}"),
            (P.cal("L"), raw"\mathcal{L}"), (P.bb("R"), raw"\mathbb{R}"),
            (P.frak("g"), raw"\mathfrak{g}"), (P.styled("Z", :bold, :italic), raw"\boldsymbol{Z}"),
            (P.hat("x"), raw"\hat{x}"), (P.tilde("x"), raw"\tilde{x}"), (P.bar("x"), raw"\bar{x}"),
            (P.vec("v"), raw"\vec{v}"), (P.dot("x"), raw"\dot{x}"), (P.ddot("x"), raw"\ddot{x}"),
            (P.slashed("D"), raw"\slashed{D}"), (P.cancel("x"), raw"\cancel{x}"),
            (P.overline("x"), raw"\overline{x}"), (P.underline("x"), raw"\underline{x}"),
            (P.accent("x", :hat), raw"\hat{x}"),
            (P.parens("x"), "(x)"), (P.brackets("x"), "[x]"), (P.braces("x"), raw"\{x\}"),
            (P.abs("x"), "|x|"), (P.ket("ψ"), "|ψ⟩"), (P.bra("ψ"), "⟨ψ|"),
            (P.fenced("⟨", "a", "⟩"), "⟨a⟩"), (P.raw("RAW"), "RAW"), (P.head("H"), "H"),
            (P.sub("a", "b"), "a_{b}"), (P.sup("a", "b"), "a^{b}"),
            (P.scripts("A"; sub = "i", sup = "j"), "A_{i}^{j}"), (P.fraction("a", "b"), raw"\frac{a}{b}"),
            (P.root("x"), raw"\sqrt{x}"), (P.root("x", "3"), raw"\sqrt[3]{x}"),
            (P.infix("a", "+", "b"), "a+b"), (P.seq("a", "b"), "ab"),
            (P.precedence("a", :atom), "a"))
        @test frag isa PrintFragment
        @test P.latex(reg("lit_" * string(hash(latex), base = 36), frag)) == latex
    end

    # Operators: *, ^, /, getindex (strings are promoted)
    @test P.latex(reg("op_mul", P.text("a") * "b" * P.bold("c"))) == raw"ab\mathbf{c}"
    @test P.latex(reg("op_pow", P.text("a") ^ "†")) == "a^{†}"
    @test P.latex(reg("op_pown", P.text("a") ^ 2)) == "a^{2}"
    @test P.latex(reg("op_div", P.text("a") / "b")) == raw"\frac{a}{b}"
    @test P.latex(reg("op_div2", "a" / P.text("b"))) == raw"\frac{a}{b}"
    @test P.latex(reg("op_sub", P.bold("p")["1"])) == raw"\mathbf{p}_{1}"
    @test P.latex(reg("op_subsup", P.text("A")["i", "j"])) == "A_{i}^{j}"

    # Argument fragments
    vec_p = reg("vec_p", P.bold("p")[P.index(1)])
    @test P.latex(vec_p(0)) == raw"\mathbf{p}_{i}" && P.latex(vec_p(1)) == raw"\mathbf{p}_{j}"
    @test occursin("<msub>", P.mathml(vec_p(0)))
    frac = reg("frac", P.arg(1) / P.arg(2))
    @test P.latex(frac(x, y)) == raw"\frac{x}{y}"
    dot_op = reg("dot_op", (var = "·", call = P.infix("·")))
    @test P.latex(dot_op(vec_p(0), vec_p(1))) == raw"\mathbf{p}_{i}\cdot \mathbf{p}_{j}"
    @test string(dot_op(x, y, z)) == "x·y·z"
    spaced = reg("spaced", P.precedence(P.args(1; sep = :space), :atom))
    @test string(spaced(x, y)) == "x y"
    tail = reg("tail", P.text("h") * P.parens(P.args(2:3)))
    @test string(tail(x, y, z)) == "h(y,z)"
    prod_f = reg("prod_f", P.factors(1))
    @test string(prod_f(x + y, x)) == "(x+y)*x"
    @test string(reg("prod_r", P.factors(1:2))(x + y, z)) == "(x+y)*z"
    @test_throws ArgumentError P.args(0)
    @test_throws ArgumentError P.arg(0)
    @test_throws ArgumentError P.index(0)
    @test_throws ArgumentError P.args(1; sep = :semicolon)

    # Tensors
    T = reg("T", P.tensor("T", "^_^"))
    @test P.latex(T(μ, ν, ρ)) == "T^{μ}{}_{ν}{}^{ρ}"
    @test occursin("<mmultiscripts>", P.mathml(T(μ, ν, ρ)))
    @test P.latex(reg("Ti", P.tensor("T", "^_"; indices = true))(0, 1)) == "T^{i}{}_{j}"
    @test P.latex(reg("Tx", P.tensor("T", "^_"; indices = [P.arg(2), P.arg(1)]))(x, y)) ==
          "T^{y}{}_{x}"
    @test_throws ArgumentError P.tensor("T", "^_"; indices = 3)

    # Validation
    @test P.validate(P.arg(1)) isa PrintFragment
    @test_throws ArgumentError P.validate(P.arg(1) * P.arg(1))
    @test P.validate(P.arg(2); atom = f(x, y)) isa PrintFragment
    @test_throws ArgumentError P.validate(P.arg(3); atom = f(x, y))
    @test_throws ArgumentError P.styled("x", :upright, :italic)
    @test_throws ArgumentError P.styled("x", :wobbly)
    @test_throws ArgumentError P.styled("x")
    @test_throws ArgumentError P.accent("x", :wobbly)
    @test_throws ArgumentError P.precedence("x", :wobbly)
    @test_throws ArgumentError P.scripts("x")
    @test_throws ArgumentError P.seq("a", 1)

    # Every mode renders a registered template
    ket = reg("ket", P.ket(P.args()))
    for out in modes(ket(x, y))
        @test occursin("x", out) && occursin("y", out)
    end
    sl = reg("slash", P.slashed(P.arg(1)))
    @test occursin("slashed", P.latex(sl(x))) && occursin("linear-gradient", P.mathml(sl(x)))
    @test occursin("bold", P.typst(vec_p(0)))

    # `using SymbolicaCAPI.Print` brings the constructors (not abs/vec/dot/cancel) into scope.
    m = Module()
    Core.eval(m, :(using SymbolicaCAPI, SymbolicaCAPI.Print))
    @test Core.eval(m, :(tensor === Print.tensor && ket === Print.ket && latex === Print.latex))
    @test Core.eval(m, :(abs === Base.abs && vec === Base.vec))
end

@testset "bare-symbol display" begin
    P = SymbolicaCAPI.Print
    @syms μ ν
    g_m = S("g_metric"; symmetric = true, print = P.tensor("g", "__"))
    @test string(g_m) == "g" && P.latex(g_m) == "g" && P.mathml(g_m) == "<mrow><mi>g</mi></mrow>"
    @test P.latex(g_m(μ, ν)) == raw"g_{μ\,ν}"
    @test g_m(ν, μ) == g_m(μ, ν)
    @test occursin("g_metric", P.canonical(g_m)) && E(P.canonical(g_m)) == g_m # ignores the display

    L_op = S("L_cal"; linear = true, print = P.cal("L") * P.parens(P.args()))
    @test string(L_op) == "ℒ" && P.latex(L_op) == raw"\mathcal{L}"
    @test string(L_op(x)) == "ℒ(x)" && L_op(2x) == 2L_op(x)

    adag = S("adag_disp"; print = P.text("a") ^ "†")
    @test P.latex(adag) == "a^{†}" && occursin("<msup><mi>a</mi><mi>†</mi></msup>", P.mathml(adag))
    @test string(adag) == "a^(†)"

    # An explicit `(var = ..., call = ...)` pair
    psi = S("psi_ket"; print = (var = "ψ", call = P.ket(P.args())))
    @test string(psi) == "ψ" && string(psi(x, y)) == "|x,y⟩"
    sl = S("slash_pair"; print = (var = P.slashed("D"), call = P.slashed(P.arg(1))))
    @test P.latex(sl) == raw"\slashed{D}"
    # A call template that references arguments, without `var`, keeps the symbol's name.
    fac = S("fac_name"; print = P.factors(1))
    @test string(fac) == "fac_name"

    # Live re-registration updates both displays
    live = S("live_disp"; print = (var = "A", call = P.text("A") * P.parens(P.args())))
    @test string(live) == "A" && string(live(x)) == "A(x)"
    live2 = S("live_disp"; print = (var = "B", call = P.text("B") * P.brackets(P.args())))
    @test live2 == live
    @test string(live) == "B" && string(live(x)) == "B[x]"
    L_live = S("L_live_update"; linear = true, print = P.cal("L"))
    e_live = L_live(2x)
    L_live2 = S("L_live_update"; linear = true,
        print = P.precedence(P.cal("L") * P.parens(P.args()), :atom))
    @test L_live2 == L_live && occursin("ℒ(x)", string(e_live))
    @test S("L_live_update"; linear = true) == L_live
    @test_throws ErrorException S("L_live_update"; symmetric = true, print = P.text("L"))

    # Invalid specifications
    @test_throws ArgumentError S("bad_var"; print = (var = P.arg(1), call = P.text("q")))
    @test_throws ArgumentError S("bad_key"; print = (foo = "q",))
    @test_throws ArgumentError S("no_call"; print = (var = "q",))
    @test_throws ArgumentError S("bad_type"; print = 42)
    @test string(S("plain_str"; print = "Ω")) == "Ω"
end

@testset "rendering, RenderOptions, PrintContext and Formatted" begin
    P = SymbolicaCAPI.Print
    e_p = x^2 + sin(y) / 2
    @test occursin("sin", P.typst(e_p))
    @test occursin("Sin[", P.mathematica(e_p))
    @test occursin("**", P.sympy(e_p))
    @test occursin("<msup>", P.mathml(e_p))
    @test occursin("sin", repr(MIME"text/typst"(), e_p))
    @test P.latex(e_p) == render(e_p; mode = :latex) == render(e_p; options = RenderOptions(mode = :latex))
    @test repr(MIME"text/latex"(), Polynomial(x + 1)) == "\$\$" * P.latex(Polynomial(x + 1)) * "\$\$"
    @test_throws ArgumentError render(x; mode = :klingon)
    @test_throws ArgumentError render(x; printer_order = :sideways)

    # IOContext :color enables ANSI escape sequences in text/plain (not in string(e))
    @test !occursin("\e[", string(e_p))
    @test occursin("\e[", sprint(show, MIME"text/plain"(), e_p; context = :color => true))
    @test !occursin("\e[", sprint(show, MIME"text/plain"(), e_p; context = :color => false))
    opts_io = sprint(show, MIME"text/plain"(), e_p;
        context = :symbolica_options => RenderOptions(mode = :latex))
    @test opts_io == P.latex(e_p)

    # Scoped printers with PrintContext
    @syms q_scoped
    poly_q = Polynomial(q_scoped^2 + 3 * q_scoped + 1; vars = [q_scoped])
    roles = Symbol[]
    scoped_cb = (a, ctx) -> begin
        push!(roles, ctx.role)
        @assert ctx isa PrintContext
        (ctx.role === :variable && a == q_scoped) ? P.text("u") : nothing
    end
    @test render(poly_q; mode = :latex, printer = scoped_cb) == "1+3u+u^{2}"
    @test :variable in roles
    @test P.latex(poly_q; printer = scoped_cb) == "1+3u+u^{2}"
    @test render(q_scoped; mode = :latex, printer = scoped_cb) == "q_scoped"
    @test render(x; printer = (a, ctx) -> "X") == "X"
    ket_sym = S("ket_scoped"; print = P.ket(P.args()))
    over_cb = (a, ctx) -> (atom_type(a) === :fun && atom_head(a) == ket_sym) ?
        P.bra(P.args()) : nothing
    expr_ket = ket_sym(x, y)
    @test occursin("⟨", render(expr_ket; printer = over_cb, printer_order = :scoped_first))
    @test occursin("⟩", render(expr_ket; printer = over_cb, printer_order = :registered_first))
    @test occursin("⟨", sprint(show, MIME"text/plain"(), expr_ket;
        context = :symbolica_printer => over_cb))
    @test_throws ErrorException render(x; printer = (a, ctx) -> error("boom_print"))
    @test_throws ArgumentError render(x; printer = (a, ctx) -> 42)
    # Matrix entries are rational functions: the printer sees the atoms inside them.
    M_e = SymMatrix([x y; y x])
    out_e = render(M_e; mode = :latex, printer = (a, ctx) -> a == x ? "u" : nothing)
    @test occursin("u", out_e) && occursin("y", out_e) && !occursin("x", replace(out_e, "matrix" => ""))

    fmt = Formatted(poly_q; mode = :latex, printer = scoped_cb)
    @test repr(MIME"text/latex"(), fmt) == "\$\$1+3u+u^{2}\$\$"
    @test P.latex(fmt) == "1+3u+u^{2}"
    @test occursin("u", P.typst(fmt)) && occursin("<mi>u</mi>", P.mathml(fmt))
    @test occursin("<math", repr(MIME"text/html"(), fmt))
    @test string(Formatted(x^2; mode = :latex)) == "x^{2}"

    # Unified MathML viewers and HTML across every algebraic type
    M_s = SymMatrix([x E(1); E(0) y])
    M_f = SymMatrix([1 2; 3 4], GF(7))
    for obj in (Polynomial(x^2 + 1, GF(7)), RationalPolynomial((x + 1) / (y - 1)),
            RationalPolynomial((x + 1) / (y - 1), GF(7)), Series(sin(x), x, 0, 5), M_s, M_f)
        @test occursin("<math", repr(MIME"text/html"(), obj))
        @test occursin("html", SymbolicaCAPI.initial_page_json(paged(obj; page_size = 5)))
        @test !isempty(P.latex(obj))
    end
    @test occursin("matrix", P.latex(M_s)) || occursin("array", P.latex(M_s))
    @test occursin("mat(", P.typst(M_s))
    @test occursin("5", render(SymMatrix([5 2; 3 4], GF(7)); symmetric_finite_field = false))
    @test occursin("-2", render(SymMatrix([5 2; 3 4], GF(7)); symmetric_finite_field = true))
    @test occursin("-2", render(Polynomial(5 * x, GF(7)); symmetric_finite_field = true))

    # Inline compact HTML (for tuples/trees in Pluto) avoids block div & overflow scrollbars
    compact_html = sprint(show, MIME"text/html"(), x; context = :compact => true)
    @test occursin("symbolica-mathml-inline", compact_html)
    @test !occursin("overflow-x", compact_html)
    block_html = repr(MIME"text/html"(), x)
    @test occursin("symbolica-mathml-block", block_html)
    @test occursin("overflow-y:hidden", block_html)
    @test occursin("pluto-tree .symbolica-mathml-block", block_html)
end

@testset "SymMatrix linear algebra" begin
    @syms a b c d
    M = SymMatrix([a b; c d])
    @test same(determinant(M), a * d - b * c) && same(det(M), a * d - b * c)
    @test determinant([1 2; 3 4]) == -2
    Minv = inv(M)
    @test all(iszero(together(e)) for e in (M * Minv - SymMatrix([E(1) E(0); E(0) E(1)])))
    sol = M \ [E(1), E(0)]
    @test sol isa Vector{Expression}
    @test solve(M, [E(1), E(0)]) == sol
    @test transpose(M) == SymMatrix([a c; b d]) == M'
    @test -M == SymMatrix([-a -b; -c -d])

    N = SymMatrix([1 2; 3 4])
    @test inv(N) == SymMatrix([-2 1; 3 // 2 -1 // 2])
    @test N \ [1, 2] == [0, 1 // 2]
    @test N \ SymMatrix([1 0; 0 1]) == inv(N)
    @test rref(N) == SymMatrix([1 0; 0 1]) && rank(N) == 2
    @test rref([1 2; 2 4]) == SymMatrix([1 2; 0 0])
    @test SymbolicaCAPI._rank([1 2; 2 4]) == 1
    @test N * [1, 1] == [3, 7]
    @test_throws ErrorException inv(SymMatrix([1 2; 2 4]))

    M_ff = SymMatrix([1 2; 3 4], GF(7))
    F7 = GF(7)
    @test M_ff == SymMatrix{F7}([1 2; 3 4]) == SymMatrix([F7(1) F7(2); F7(3) F7(4)])
    @test determinant(M_ff) == F7(5) && det(M_ff) == F7(5) && rank(M_ff) == 2
    x_ff = solve(M_ff, [F7(1), F7(2)])
    @test x_ff isa Vector{F7} && M_ff * x_ff == [F7(1), F7(2)]
    @test M_ff * inv(M_ff) == SymMatrix([1 0; 0 1], F7)
    rref_ff = rref(SymMatrix([1 2; 2 4], 7))
    @test rref_ff[1, 1] == F7(1) && rref_ff[2, 1] == F7(0)
    @test_throws ArgumentError M_ff + SymMatrix([1 0; 0 1], 11)

    @syms a_rp b_rp c_rp d_rp
    M_rp = SymMatrix{RationalPolynomial}([a_rp b_rp; c_rp d_rp])
    @test M_rp isa AbstractMatrix{<:RationalPolynomial}
    @test M_rp[1, 2] isa RationalPolynomial
    @test determinant(M_rp) == det(M_rp) == RationalPolynomial(a_rp * d_rp - b_rp * c_rp)
    I_rp = M_rp * inv(M_rp)
    @test I_rp[1, 1] == RationalPolynomial(1) && I_rp[1, 2] == RationalPolynomial(0)
    sol_rp = M_rp \ [RationalPolynomial(1), RationalPolynomial(0)]
    @test M_rp * sol_rp == [RationalPolynomial(1), RationalPolynomial(0)]

    @test solve_linear([x + y - 3, x - y - 1], [x, y]) == [2, 1]
end

@testset "@rule conditions and Patterns" begin
    n_ = S("n_")
    Pt = SymbolicaCAPI.Patterns
    c_num = Pt.is_type(n_, :num) & Pt.gt(n_, 2)
    @test c_num isa SymbolicaCAPI.Condition && c_num isa Pt.Condition
    @test replace(f(1) + f(5), f(n_) => n_^2; condition = c_num) == f(1) + 25
    @test replace(f(1) + f(5), f(n_) => n_^2; condition = !c_num) == 1 + f(5)

    base = f(1) + f(2) + f(3) + f(4) + f(5) + f(x)
    rw(r) = replace(base, r)
    @test rw(@rule f(n_) => n_ + 10 when is_type(n_, :num)) == 65 + f(x)
    @test rw(@rule f(n_) => g(n_) when is_type(n_, :num) && n_ > 2) ==
          f(1) + f(2) + g(3) + g(4) + g(5) + f(x)
    @test rw(@rule f(n_) => g(n_) when n_ >= 4 || n_ == 1) ==
          g(1) + f(2) + f(3) + g(4) + g(5) + f(x)
    @test rw(@rule f(n_) => g(n_) when n_ < 2) == g(1) + f(2) + f(3) + f(4) + f(5) + f(x)
    @test rw(@rule f(n_) => g(n_) when n_ <= 2) == g(1) + g(2) + f(3) + f(4) + f(5) + f(x)
    @test rw(@rule f(n_) => g(n_) when n_ != 3 && is_type(n_, :num)) ==
          g(1) + g(2) + f(3) + g(4) + g(5) + f(x)
    @test rw(@rule f(n_) => g(n_) when 1 < n_ <= 3) == f(1) + g(2) + g(3) + f(4) + f(5) + f(x)
    @test rw(@rule f(n_) => g(n_) when !is_type(n_, :num)) ==
          f(1) + f(2) + f(3) + f(4) + f(5) + g(x)
    @test rw(@rule f(n_) => g(n_) when is_literal(n_)) isa Expression
    @test rw(@rule(f(n_) => 2 * n_, is_type(n_, :num) & Pt.gt(n_, 2))) ==
          f(1) + f(2) + 6 + 8 + 10 + f(x)
    @test rw(@rule f(n_) => n_) == 15 + x

    @test replace(f(1, 2, 3) + f(1), @rule f(x__) => g(x__) when has_length(x__, 2, 3)) ==
          g(1, 2, 3) + f(1)
    @test replace(f(1, 2, 3) + f(1), @rule f(x__) => g(x__) when has_length(x__, 3)) ==
          g(1, 2, 3) + f(1)
    r1 = @rule f(n_) => g(n_) when n_ > 3
    r2 = @rule g(n_) => n_
    @test replace(f(5) + f(1), r1, r2) == 5 + f(1)
    @test replace(f(5) + f(1), [r1, r2]) == 5 + f(1)
    @test occursin("when", string(r1))
    @test_throws ArgumentError Pt.is_type(n_, :wobbly)
    @test_throws ArgumentError Pt.has_length(n_, 3, 1)
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@rule f(n_) => n_ unless n_ > 1))
    @test_throws ArgumentError macroexpand(@__MODULE__, :(@rule f(n_)))

    # Patterns can be brought into scope.
    m = Module()
    Core.eval(m, :(using SymbolicaCAPI, SymbolicaCAPI.Patterns))
    @test Core.eval(m, :(is_type === Patterns.is_type && gt === Patterns.gt))
    @test Core.eval(m, :(Condition === Base.Condition))
end

@testset "Transforms" begin
    T = SymbolicaCAPI.Transforms
    t = T.collect(x) ∘ T.expand()
    @test t isa Transformer
    @test t((x + y)^2 + x) == x^2 + (2y + 1) * x + y^2
    @test ((x + y)^2 + x |> t) == x^2 + (2y + 1) * x + y^2
    @test T.pipeline(T.expand(), T.collect(x))((x + y)^2 + x) == t((x + y)^2 + x)
    @test T.pipeline()(x + 1) == x + 1 && Transformer()(x) == x
    @test T.expand(x)((x + 1) * (y + 1)^2) == x * (y + 1)^2 + (y + 1)^2
    @test T.factor()(x^2 - 1) == (x - 1) * (x + 1)
    @test T.together()(1 / x + 1 / y) == (x + y) / (x * y)
    @test T.cancel()((x^2 - 1) / (x - 1)) == x + 1
    @test T.apart(x)(1 / (x * (x + 1))) == 1 / x - 1 / (x + 1)
    @test T.derivative(x)(x^3) == 3x^2
    @test T.collect_symbol(f)(f(1) * y + f(1) * z) == f(1) * (y + z)
    @test T.replace(f(x_) => x_^2)(f(3)) == 9
    @test T.replace(f(x_), g(x_))(f(3)) == g(3)
    n_ = S("n_")
    @test T.replace(@rule f(n_) => n_ when n_ > 2)(f(1) + f(3)) == f(1) + 3
    @test T.replace(f(n_) => n_; condition = Patterns.lt(n_, 2))(f(1) + f(3)) == 1 + f(3)
    @test_throws ArgumentError T.replace(@rule(f(n_) => n_); condition = Patterns.lt(n_, 2))
    @test T.replace(f(x_) => x_; repeat = true)(f(f(f(y)))) == y
    @test T.repeat(T.replace(f(x_) => x_))(f(f(f(y)))) == y
    step = T.replace(f(x_) => x_)
    @test (step^2)(f(f(f(y)))) == f(y)
    @test (step^0)(f(y)) == f(y)
    @test step^1 === step
    @test_throws DomainError step^-1
    @test T.derivative(x)^3 isa Transformer && (T.derivative(x)^3)(x^4) == 24x
    @test T.expand()(2) == 2
end

@testset "SymGraphs and Vegas" begin
    G = SymbolicaCAPI.SymGraphs
    @test G.Graph === G.SymGraph
    g1 = G.Graph()
    for _ in 1:4
        G.add_node!(g1)
    end
    @test [G.add_edge!(g1, i, mod1(i + 1, 4)) for i in 1:4] == 1:4
    g2 = G.SymGraph()
    for _ in 1:4
        G.add_node!(g2)
    end
    G.add_edge!(g2, 1, 3); G.add_edge!(g2, 3, 2); G.add_edge!(g2, 2, 4); G.add_edge!(g2, 4, 1)
    @test G.nnodes(g1) == 4 && G.nedges(g1) == 4 && G.nloops(g1) == 1
    @test G.is_connected(g1)
    @test G.is_isomorphic(g1, g2)
    cg, aut = G.canonicalize(g1)
    @test aut == 8 # D4 dihedral group of the 4-cycle
    @test G.is_isomorphic(g1, cg) && G.canonicalize(g2).aut_size == 8
    @test occursin("graph", G.to_dot(g1)) && occursin("graph", G.to_mermaid(g1))
    @test string(g1) == "SymGraph(4 nodes, 4 edges, 1 loop)"
    @test_throws ArgumentError G.add_edge!(g1, 0, 1)
    g3 = G.Graph()
    G.add_node!(g3, 1); G.add_node!(g3, 2)
    @test !G.is_connected(g3)
    G.add_edge!(g3, 1, 2; directed = true, data = 7)
    @test G.is_connected(g3)

    # ∫_0^1 ∫_0^1 sin(πx) sin(πy) dx dy = (2/π)^2
    V = SymbolicaCAPI.Vegas
    @test V.Integrator === V.NumericalIntegrator
    exact = (2 / pi)^2
    res_jl = integrate(v -> sin(pi * v[1]) * sin(pi * v[2]),
        V.Integrator(2; bins = 32, min_samples_for_update = 500);
        samples = 4_000, iterations = 5, seed = 42)
    @test isapprox(res_jl.estimate, exact; atol = 5 * max(res_jl.error, 1e-3))
    scale = 2.0
    res_closure = integrate(v -> scale * sin(pi * v[1]) * sin(pi * v[2]),
        V.Integrator(2; bins = 32); samples = 4_000, iterations = 5, seed = 42)
    @test isapprox(res_closure.estimate, 2exact; atol = 5 * max(res_closure.error, 2e-3))
    cev = compile(Evaluator(sin(E(π) * x) * sin(E(π) * y), [x, y]))
    grid = V.Integrator(2; bins = 32, min_samples_for_update = 500)
    @test ndims(grid) == 2 && string(grid) == "NumericalIntegrator(2 dims)"
    res_jit = integrate(cev, grid; samples = 4_000, iterations = 5, seed = 42)
    @test isapprox(res_jit.estimate, exact; atol = 5 * max(res_jit.error, 1e-3))
    de = DifferentiableEvaluator(sin(E(π) * x) * sin(E(π) * y), [x, y])
    res_de = integrate(de, V.Integrator(2); samples = 4_000, iterations = 5, seed = 42)
    @test isapprox(res_de.estimate, exact; atol = 5 * max(res_de.error, 1e-3))
    @test_throws ErrorException integrate(v -> error("integrand"), V.Integrator(1); samples = 10)

    manual = V.Integrator(1; bins = 16, min_samples_for_update = 10)
    est = nothing
    for it in 1:5
        pts, wts = V.sample_batch(manual, 2_000; seed = it)
        @test size(pts) == (1, 2_000) && length(wts) == 2_000
        est = V.update!(manual, pts, wts, vec(pts) .^ 2)
    end
    @test isapprox(est.estimate, 1 / 3; atol = 5 * max(est.error, 1e-3))
    @test_throws DimensionMismatch V.update!(manual, zeros(2, 3), zeros(3), zeros(3))
    @test_throws ArgumentError V.Integrator(0)
end

@testset "unified evaluator dispatch" begin
    exprs = [x^2 + y, sin(x * y)]
    ev = Evaluator(exprs, [x, y])
    cev = compile(ev)
    de = DifferentiableEvaluator(exprs, [x, y])
    truth(a, b) = [a^2 + b, sin(a * b)]
    @test cev isa CompiledEvaluator{2, 2} && de isa DifferentiableEvaluator{2, 2, 4}
    @test ev isa AbstractEvaluator && cev isa AbstractEvaluator && de isa AbstractEvaluator
    @test n_params(cev) == 2 && n_outputs(cev) == 2 && cev.n_params == 2 && de.n_outputs == 2
    @test n_params(CompiledEvaluator{3, 1}) == 3 && n_outputs(CompiledEvaluator{3, 1}) == 1
    @test string(cev) == "CompiledEvaluator(2 parameters, 2 outputs)"
    @test string(de) == "DifferentiableEvaluator(2 parameters, 2 outputs)"

    for e in (ev, cev, de)
        # Vectors and varargs
        @test evaluate(e, [2.0, 3.0]) ≈ truth(2.0, 3.0)
        @test e([2.0, 3.0]) ≈ truth(2.0, 3.0)
        @test collect(e(2.0, 3.0)) ≈ truth(2.0, 3.0)
        @test collect(e(2, 3)) ≈ truth(2.0, 3.0)
        @test collect(e((2.0, 3.0))) ≈ truth(2.0, 3.0)
        @test evaluate(e, [2, 3]) ≈ truth(2.0, 3.0)
        # Complex
        zc = (1.0 + 2.0im, 3.0 - 1.0im)
        @test evaluate(e, collect(zc)) isa Vector{ComplexF64}
        @test evaluate(e, collect(zc)) ≈ truth(zc...)
        @test collect(e(zc...)) ≈ truth(zc...)
        @test evaluate(ComplexF64, e, [2.0, 3.0]) isa Vector{ComplexF64}
        @test collect(evaluate(ComplexF64, e, (2.0, 3.0))) ≈ truth(2.0, 3.0)
        @test evaluate(e, Number[2.0, 1im]) ≈ truth(2.0, 1im)
        # Matrices: one sample per column
        X = [1.0 2.0 3.0; 0.5 0.25 0.125]
        out = evaluate(e, X)
        @test out isa Matrix{Float64} && size(out) == (2, 3)
        @test out ≈ reduce(hcat, truth(c...) for c in eachcol(X))
        @test e(X) == out
        buf = similar(out)
        @test evaluate!(buf, e, X) === buf && buf == out
        buf2 = zeros(2, 3)
        @test e(buf2, X) === buf2 && buf2 == out
        cbuf = zeros(ComplexF64, 2, 3)
        @test evaluate!(cbuf, e, X) ≈ out
        @test evaluate!(zeros(2), e, [1, 2]) ≈ truth(1.0, 2.0)
        @test_throws DimensionMismatch evaluate(e, zeros(3, 2))
        @test_throws DimensionMismatch evaluate!(zeros(3), e, [1.0, 2.0])
    end
    @test cev(2.0, 3.0) isa NTuple{2, Float64} && de(2.0, 3.0) isa NTuple{2, Float64}
    @test ev(2.0, 3.0) isa Vector{Float64}
    @test cev(1.0 + 0im, 2.0) isa NTuple{2, ComplexF64}
    @test_throws DimensionMismatch cev(1.0, 2.0, 3.0)
    @test_throws DimensionMismatch cev((1.0,))
    @test_throws DimensionMismatch evaluate(ComplexF64, cev, (1.0,))
    @test_throws DimensionMismatch ev(1.0, 2.0, 3.0)

    # Zero allocations at a tuple for compiled evaluators
    alloc_tuple(c, pt) = @allocated evaluate(c, pt)
    alloc_call(c, a, b) = @allocated c(a, b)
    alloc_ctuple(c, pt) = @allocated evaluate(ComplexF64, c, pt)
    for c in (cev, de)
        alloc_tuple(c, (2.0, 3.0)); alloc_call(c, 2.0, 3.0); alloc_ctuple(c, (2.0, 3.0))
        @test alloc_tuple(c, (2.0, 3.0)) == 0
        @test alloc_tuple(c, (2, 3)) == 0
        @test alloc_call(c, 2.0, 3.0) == 0
        @test alloc_ctuple(c, (2.0, 3.0)) == 0
    end
    buf = zeros(2)
    inp = [2.0, 3.0]
    alloc_inplace(c, o, i) = @allocated evaluate!(o, c, i)
    alloc_inplace(cev, buf, inp)
    @test alloc_inplace(cev, buf, inp) == 0

    # Jacobians
    val, J = value_and_jacobian(de, [2.0, 3.0])
    @test val ≈ truth(2.0, 3.0)
    @test J ≈ [4.0 1.0; 3cos(6.0) 2cos(6.0)]
    @test jacobian(de, (2.0, 3.0)) ≈ J
    Jb, yb = zeros(2, 2), zeros(2)
    @test jacobian!(Jb, de, [2.0, 3.0]) === Jb && Jb ≈ J
    @test value_and_jacobian!(yb, Jb, de, [2.0, 3.0]) == (yb, Jb) && yb ≈ val
    @test jacobian(de, [1.0 + 1im, 2.0]) isa Matrix{ComplexF64}

    # SciML in-place ODE right-hand side: du/dt = [y, -x - p*y]
    @syms p_ode t_ode
    ode_cev = compile(Evaluator([y, -x - p_ode * y], [x, y, p_ode]))
    du = zeros(2)
    @test ode_cev(du, [1.0, 2.0], [0.5], 0.0) === du && du ≈ [2.0, -2.0]
    ode_t = compile(Evaluator([y * t_ode, -x], [x, y, t_ode]))
    @test ode_t(zeros(2), [1.0, 2.0], nothing, 3.0) ≈ [6.0, -1.0]

    # Single-point evaluation of an expression
    @test evaluate(x^2 + y, x => 2, y => 1) == 5.0
    @test evaluate(ComplexF64, sqrt(x), x => -1.0) ≈ 1im
end

@testset "review fixes: handles, ODE scratch, display, rules, domains" begin
    P = SymbolicaCAPI.Print

    # deepcopy never duplicates a native pointer
    @syms dc_a dc_b
    de_dc = DifferentiableEvaluator([dc_a * dc_b], [dc_a, dc_b])
    ev_dc = Evaluator([dc_a + dc_b], [dc_a, dc_b])
    immutable_handles = Any[x^2 + 1, Polynomial(x + 1), RationalPolynomial(1 / (x + 1)),
        Polynomial(x + 1, GF(7)), RationalPolynomial(1 / (x + 1), GF(7)),
        series(exp(x), x, 0, 3), SymMatrix([1 2; 3 4]), SymMatrix([1 2; 3 4], GF(7)), ev_dc,
        compile(ev_dc), de_dc, P.text("t"), SymbolicaCAPI.Patterns.is_literal(x_),
        @rule(f(x_) => x_), solve([x^2 - 1], [x]),
        SymbolicaCAPI._build_native_options(RenderOptions(mode = :latex))]
    for h in immutable_handles
        @test deepcopy(h) === h
    end
    v_dc = [x, immutable_handles[2]]
    @test deepcopy(v_dc) !== v_dc && deepcopy(v_dc)[2] === v_dc[2]
    for h in (Transformer(), SymGraphs.SymGraph(), Vegas.NumericalIntegrator(1),
            MathMLViewer(x + y))
        @test_throws ArgumentError deepcopy(h)
        @test_throws ArgumentError deepcopy([h])
    end
    e_dc = x + 3
    d_dc = deepcopy(e_dc)
    finalize(e_dc)
    @test_throws ArgumentError Host.atom_handle(d_dc) # freed once, never dangling
    e_dc2 = deepcopy(x + 4)
    GC.gc()
    @test e_dc2 == x + 4

    # In-place ODE: exclusive scratch buffers, also when reentered from `getindex`
    @syms o_a o_b o_c o_d o_e o_p o_t
    inner = compile(Evaluator([o_a + o_b + o_c + o_d + o_e], [o_a, o_b, o_c, o_d, o_e]))
    outer = compile(Evaluator([o_a + o_b + o_p], [o_a, o_b, o_p]))
    inner_results = Float64[]
    u_re = ReentrantInput([1.0, 2.0], inner, inner_results)
    @test outer(zeros(1), u_re, [3.0], 0.0) == [6.0]
    @test inner_results == [105.0, 105.0]
    du_view = view(zeros(3), 1:2:1)
    @test outer(du_view, u_re, 3.0, 0.0) == [6.0]
    @test outer(zeros(1), [1.0, 2.0], [3.0], 0.0) == [6.0]

    ode = compile(Evaluator([o_b, -o_a - o_p * o_b], [o_a, o_b, o_p]))
    ode_t = compile(Evaluator([o_b * o_t, -o_a], [o_a, o_b, o_t]))
    ode_pt = compile(Evaluator([o_b * o_t, -o_a - o_p * o_b], [o_a, o_b, o_p, o_t]))
    du, u = zeros(2), [1.0, 2.0]
    for p in ([0.5], 0.5, (0.5,), (p = 0.5,))
        @test ode(du, u, p, 0.0) == [2.0, -2.0]
        @test ode_pt(du, u, p, 3.0) == [6.0, -2.0]
    end
    @test ode_t(du, u, nothing, 3.0) == [6.0, -1.0]
    @test ode_t(du, u, (), 3.0) == [6.0, -1.0]
    @test ode_t(du, u, [0.5, 0.25], 3.0) == [6.0, -1.0] # (u..., t)
    # SciMLBase.NullParameters is matched by name, without the dependency.
    null_params = Core.eval(Module(), :(struct NullParameters end; NullParameters()))
    @test ode_t(du, u, null_params, 3.0) == [6.0, -1.0]
    @test ode(du, u, Any[0.5], 0.0) == [2.0, -2.0]
    @test_throws ArgumentError ode(du, u, ["bad"], 0.0)
    @test_throws ArgumentError ode(du, u, (:bad,), 0.0)
    @test_throws ArgumentError ode(du, u, (p = "bad",), 0.0)
    @test_throws ArgumentError ode_t(du, u, Dict(:p => 1.0), 3.0)
    @test compile(Evaluator([o_b, -o_a], [o_a, o_b]))(du, u, Dict(:p => 1.0), 0.0) == [2.0, -1.0]
    @test_throws DimensionMismatch ode_pt(du, u, [0.5, 0.25, 0.125], 0.0)
    alloc_ode(c, d, v, p, t) = @allocated c(d, v, p, t)
    du_nd = view(zeros(4), 1:2:3)
    for (c, p) in ((ode, [0.5]), (ode, 0.5), (ode, (0.5,)), (ode_t, nothing), (ode_pt, [0.5]))
        alloc_ode(c, du, u, p, 1.0); alloc_ode(c, du_nd, u, p, 1.0)
        @test alloc_ode(c, du, u, p, 1.0) == 0
        @test alloc_ode(c, du_nd, u, p, 1.0) == 0
    end

    # Strict rendering of bare symbols whose call template references arguments
    for (k, frag) in enumerate((P.arg(1), P.args(), P.infix("+"), P.ket(P.arg(1))))
        name = "strict_bare_$k"
        s = S(name; print = frag)
        @test render(s; strict = true) == name
        @test render(s) == name
    end
    @test render(S("strict_bare_1")(x); strict = true) == "x"

    # A symbol used before its display: a single static template, or a clear error
    pre = S("pre_used_disp")
    @test_throws ErrorException S("pre_used_disp";
        print = (var = "V", call = P.text("C") * P.parens(P.args())))
    @test string(pre) == "pre_used_disp"
    pre_label = S("pre_used_label")
    @test string(S("pre_used_label"; print = (var = "Ω₂", call = "Ω₂"))) == "Ω₂"
    @test string(pre_label) == "Ω₂"
    pre_ket = S("pre_used_ket")
    S("pre_used_ket"; print = P.ket(P.args()))
    @test string(pre_ket(x, y)) == "|x,y⟩"
    @test string(pre_ket) == "pre_used_ket"

    # The display registry is keyed by symbol: `julia::sin` is not the built-in `sin`
    jsin = S("julia::sin"; print = "LOCAL")
    @test string(jsin) == "LOCAL"
    @test_throws ErrorException S("sin"; print = "NEW")
    @test string(jsin) == "LOCAL" && string(sin(x)) == "sin(x)"
    @test string(S("julia::sin"; print = "LOCAL2")) == "LOCAL2"
    @test string(sin(x)) == "sin(x)"

    # Literal and reversed powers of fragments
    @test P.latex(S("pow_m1"; print = P.text("t")^-1)) == "t^{-1}"
    @test P.latex(S("pow_m2"; print = P.text("t")^-2)) == "t^{-2}"
    @test P.latex(S("pow_p2"; print = P.text("t")^2)) == "t^{2}"
    @test P.latex(S("pow_rev"; print = "q"^P.text("i"))) == "q^{i}"

    # @rule: chained comparisons evaluate each operand once; conditions must be Conditions
    @syms f_rule n_
    mid_calls = Ref(0)
    mid() = (mid_calls[] += 1; n_)
    r_mid = @rule f_rule(n_) => n_^2 when 0 < mid() < 5
    @test mid_calls[] == 1
    @test replace(f_rule(3) + f_rule(7), r_mid) == 9 + f_rule(7)
    @test_throws ArgumentError @rule(f_rule(n_) => n_, nothing)
    @test_throws ArgumentError @rule f_rule(n_) => n_ when true
    @test_throws ArgumentError @rule f_rule(n_) => n_ when nothing
    r_gt = @rule f_rule(n_) => n_^2 when gt(n_, 1)
    @test replace(f_rule(1) + f_rule(3), r_gt) == f_rule(1) + 9
    @test replace(f_rule(1) + f_rule(3), @rule f_rule(n_) => 0 when le(n_, 1) | eq(n_, 3)) == 0

    # Polynomial domains: convert and zero preserve the type, scalars promote
    QPoly = typeof(Polynomial(x))
    ZRat = typeof(RationalPolynomial(x))
    @test_throws ArgumentError convert(Polynomial{IntegerDomain}, 1)
    @test_throws ArgumentError convert(Polynomial{IntegerDomain, SymbolicaCAPI.CPoly}, 1)
    @test_throws ArgumentError zero(Polynomial{IntegerDomain})
    @test_throws ArgumentError one(Polynomial{IntegerDomain})
    @test_throws ArgumentError convert(RationalPolynomial{RationalDomain}, 1)
    @test_throws ArgumentError zero(RationalPolynomial{RationalDomain})
    @test Polynomial{IntegerDomain}(x + 1) == Polynomial(x + 1) # domain hint
    for T in (QPoly, ZRat, Polynomial{RationalDomain}, typeof(Polynomial(x, GF(7))))
        @test zero(T) isa T && one(T) isa T && convert(T, 2) isa T
    end
    pp = promote(Polynomial(x), 1)
    @test pp isa Tuple{QPoly, QPoly} && pp[2] == Polynomial(1)
    @test promote(Polynomial(x), 1 // 2)[2] == Polynomial(1 // 2)
    rv = [RationalPolynomial(x), 1]
    @test rv isa Vector{ZRat} && rv[2] == RationalPolynomial(1)
    F7 = GF(7)
    p7 = Polynomial(x, F7)
    @test p7 + F7(2) == Polynomial(x + 2, F7) == F7(2) + p7
    @test p7 - F7(2) == Polynomial(x + 5, F7) && F7(2) - p7 == Polynomial(2 - x, F7)
    @test p7 * F7(3) == Polynomial(3x, F7) == F7(3) * p7
    @test promote(p7, F7(3))[2] == Polynomial(3, F7) && [p7, F7(3)] isa Vector{typeof(p7)}
    @test Polynomial{F7}(F7(3)) == Polynomial(3, F7)
    r7 = RationalPolynomial(x, F7)
    @test r7 / F7(2) == RationalPolynomial(4x, F7) && F7(1) / r7 == RationalPolynomial(1 / x, F7)
    @test r7 + F7(1) == RationalPolynomial(x + 1, F7) && [r7, F7(1)] isa Vector{typeof(r7)}

    # GF(p) requires a prime
    for c in (1, 2, 9, 15, 21, 561, 1_373_653, 3_215_031_751, 4_759_123_141,
            3_825_123_056_546_413_051, 0xffffffffffffffff)
        @test_throws ArgumentError GF(c)
    end
    for q in (3, 5, 7, 17, 1_000_000_007, 2^31 - 1, 2^61 - 1, 0xffffffffffffffc5)
        @test GF(q) == FiniteField{UInt64(q)}
    end
    @test_throws ArgumentError FiniteField{9}(1)
    @test_throws ArgumentError Polynomial(x, 15)

    # isequal agrees with hash on FiniteField
    @test GF(7)(1) == 1 && !isequal(GF(7)(1), 1) && !isequal(1, GF(7)(1))
    @test isequal(GF(7)(1), FiniteField{7}(1)) && hash(GF(7)(1)) == hash(FiniteField{7}(1))
    @test length(Set(Any[GF(7)(1), 1])) == 2
end

@testset "Julia Symbol identifiers" begin
    # Symbols name Symbolica symbols.
    @test S(:x) == x && S(:x) isa Sym && Expression(:x) == x && E(:x) == x
    @test Expression(:x) isa Expression && E("x + y") == x + y
    @test S(:x, "y", :z) == (x, y, z) && S("x", :y) == (x, y) && S(:x, :y) == (x, y)
    s_attr = S(:sym_attr_julia; symmetric = true)
    @test s_attr(y, x) == s_attr(x, y)
    @test S(:sym_attr_a, "sym_attr_b"; antisymmetric = true)[2](x, y) ==
          -S(:sym_attr_b)(y, x)

    # Symbol(...) gives the local name, ignoring the namespace and display templates.
    @test Symbol(S(:x)) === :x && Symbol(x) === :x && Symbol(S(:n_)) === :n_
    @test Symbol(S(:g_disp_sym; print = Print.tensor(:g, "__"))) === :g_disp_sym
    @test Symbol(S(:sym_attr_julia)) === :sym_attr_julia
    @test Symbol(S("spenso_ns_test::foo")) === :foo
    @test Symbol(E(:x)) === :x && Symbol(E("y")) === :y
    @test_throws ArgumentError Symbol(x + 1)
    @test_throws ArgumentError Symbol(f(x))
    @test_throws ArgumentError Symbol(E(2))
    @test Symbol("a", "b") === :ab && Symbol(:a, 1) === :a1 # Base methods unchanged

    # Variable arguments.
    @test derivative(x^2 * y, :x) == 2x * y
    @test coefficient(x^2 * y + x, :x, 2) == y && coefficient(x^2 * y + 3x, :x) == 3
    @test collect_terms(x * y + x * z, :x) == x * (y + z)
    @test collect_symbol(f(x) * y + f(z) * y + f(z), :f) == collect_symbol(
        f(x) * y + f(z) * y + f(z), f)
    @test same(apart(1 / (x * (x + 1)), :x), 1 / x - 1 / (x + 1))
    @test expand((x + y)^2 * (z + 1), :z) == expand((x + y)^2 * (z + 1), z)

    # Single-point evaluation with Symbol keys.
    @test evaluate(x^2 + y, :x => 2.0, :y => 3.0) == 7.0
    @test evaluate(x^2 + y, Dict(:x => 2.0, :y => 3.0)) == 7.0
    @test evaluate(x^2 + y, :x => 2.0, y => 3.0) == 7.0
    @test evaluate(ComplexF64, sqrt(x), :x => -1.0) ≈ im
    @test evaluate(Float64, x * y, Dict(:x => 2, :y => 4)) == 8.0
    @test evaluate(x + y, :x => 1.0, :y => 2.0im) == 1.0 + 2.0im

    # Polynomials.
    p = Polynomial(x^2 * y + y; vars = [:y, :x])
    @test variables(p) == [y, x] && degree(p, :x) == 2 && degree(p, :y) == 1
    @test p == Polynomial(x^2 * y + y; vars = [y, x])
    pf = Polynomial(x^3 + 5, GF(7); vars = [:x])
    @test degree(pf, :x) == 3 && degree(pf, x) == 3
    @test Polynomial(x + y, 7; vars = (:x, :y)) isa FiniteFieldPolynomial
    @test variables(Polynomial(x + y; vars = [:y, x])) == [y, x]
    @test Expression(RationalPolynomial(x / y; vars = [:y, :x])) == x / y

    # Series and solving.
    @test Expression(series(sin(x), :x, 0, 5)) == Expression(series(sin(x), x, 0, 5))
    @test Series(exp(x), :x, 0, 3) isa Series
    sols = solve([x + y - 3, x - y - 1], [:x, :y])
    sol = first(sols)
    @test sol[:x] == 2 && sol[:y] == 1 && sol[x] == 2
    @test haskey(sol, :x) && !haskey(sol, :julia_not_solved_for)
    @test get(sol, :y, nothing) == 1 && get(sol, :julia_not_solved_for, 0) == 0
    @test length(solve(x^2 - 4, :x)) == 2 && length(solve([x^2 - 4], :x)) == 2
    @test solve_linear([x + y - 3, x - y - 1], [:x, :y]) == [2, 1]
    @test solve_linear([x + y - 3, x - y - 1], [:x, y]) == [2, 1]

    # Evaluators.
    ev = Evaluator(x^2 + y, [:x, :y])
    @test evaluate(ev, (2.0, 3.0)) == [7.0] && n_params(ev) == 2
    @test compile(Evaluator([x * y, x + y], [:x, y]))(2.0, 3.0) == (6.0, 5.0)
    de = DifferentiableEvaluator([x^2 + y], [:x, :y])
    @test jacobian(de, (2.0, 3.0)) == [4.0 1.0]
    @test value_and_jacobian(DifferentiableEvaluator(x * y, [:x, :y]), [2.0, 3.0])[2] ==
          [3.0 2.0]

    # Transforms.
    Tr = SymbolicaCAPI.Transforms
    @test (Tr.collect(:x) ∘ Tr.expand())(x * (y + 1) + x) == x * (2 + y)
    @test Tr.derivative(:x)(x^3) == 3x^2
    @test Tr.expand(:x)(x * (y + 1) + (y + 1)^2) == Tr.expand(x)(x * (y + 1) + (y + 1)^2)
    cs = f(x) * y + f(z) * y
    @test Tr.collect_symbol(:f)(cs) == Tr.collect_symbol(f)(cs)
    @test same(Tr.apart(:x)(1 / (x * (x + 1))), 1 / x - 1 / (x + 1))
end

@testset "Expression(::Expr)" begin
    @test Expression(:(x^2 + 2x * y + sin(π * z) + f(x, 1 // 3))) ==
          x^2 + 2x * y + sin(E(π) * z) + S(:f)(x, 1 // 3)
    @test E(:(x^2 + 2x*y + sin(π * z) + f(x, 1//3))) isa Expression
    @test E(:(pi + π + ℯ + im)) == 2E(π) + E(ℯ) + E(im)
    @test E(:(a - b)) == a - S(:b) && E(:(-x)) == -x && E(:(+x)) == x
    @test E(:(x / y)) == x / y && E(:(x // 2)) == x / 2 && E(:(1 // 3)) == E(1 // 3)
    @test E(:(inv(x) + sqrt(y))) == 1 / x + sqrt(y)
    @test E(:(cos(x) + tan(y) + exp(z) + log(x))) == cos(x) + tan(y) + exp(z) + log(x)
    @test E(:(abs(x) + conj(y))) == E("abs(x) + conj(y)")
    @test E(:(x * y * z + x + y + z)) == x * y * z + x + y + z
    @test E(:(2.5x)) == 2.5 * x && E(:($(big(2)^100) * x)) == big(2)^100 * x
    @test E(:(f(g(x), y, 3))) == f(g(x), y, 3)
    @test E(:(expr_new_fun(x))) == S(:expr_new_fun)(x)
    @test E(:(2 * x^(1 // 2))) == 2 * x^(1 // 2)
    # Interpolated values are kept.
    v = y + 1
    @test E(:($v * x + $(1 // 2))) == (y + 1) * x + 1 // 2
    @test E(:($f(x, 2))) == f(x, 2) && E(:(f(x))) == f(x)

    for bad in (:(begin x end), :(let a = 1; a end), :(function h(t) t end),
            :(@time x), :(x = 1), :(f(x; k = 1)), :(f(x...)), :(Base.sin(x)), :(x[1]),
            :(sin(x, y)), :(x - y ≠ 0), :(x < y), :(x == y), :(-(x, y, z)), :(abs()),
            :(x > 0 ? 1 : 2), :(f("text")), :((x, y)), :([x, y]), :(x && y))
        @test_throws ArgumentError Expression(bad)
    end
end

@testset "Print and RenderOptions take Symbols" begin
    # Render a fresh symbol displayed with `spec`.
    counter = Ref(0)
    function fr(spec, args...)
        s = S(Symbol(:print_sym_test_, counter[] += 1); print = spec)
        Print.latex(isempty(args) ? s : s(args...))
    end
    @test fr(:a) == fr("a") == fr(Print.text(:a)) == fr(Print.text("a")) == "a"
    @test fr(Print.bold(:p)) == fr(Print.bold("p")) == "\\mathbf{p}"
    @test fr(Print.cal(:L)) == "\\mathcal{L}"
    @test fr(Print.styled(:v, :bold, :upright)) == fr(Print.styled("v", :bold, :upright))
    for st in (Print.italic, Print.upright, Print.bb, Print.frak)
        @test fr(st(:R)) == fr(st("R"))
    end
    @test fr(Print.raw(:xyz)) == fr(Print.raw("xyz"))

    # Operators with one `PrintFragment` operand.
    ta = Print.text(:a)
    @test fr(ta^:b) == fr(ta^"b") && fr(:a^Print.text(:b)) == fr("a"^Print.text("b"))
    @test fr(ta * :b) == fr(:a * Print.text(:b)) == fr(Print.seq("a", "b"))
    @test fr(ta / :b) == fr(:a / Print.text(:b)) == fr(Print.fraction("a", "b"))
    @test fr(ta[:i]) == fr(ta["i"]) && fr(ta[:i, :j]) == fr(ta["i", "j"])
    @test fr(Print.bold(:p)[Print.index(1)], 0) == fr(Print.bold("p")[Print.index(1)], 0)

    # Call templates and `print = (var = ..., call = ...)`.
    @test fr(Print.tensor(:T, Symbol("^_")), x, y) == fr(Print.tensor("T", "^_"), x, y)
    @test fr(Print.infix(:∘), x, y) == fr(Print.infix("∘"), x, y)
    @test fr(Print.infix(Print.arg(1), :⊗, Print.arg(2)), x, y) ==
          fr(Print.infix(Print.arg(1), "⊗", Print.arg(2)), x, y)
    @test fr(Print.fenced(Symbol("⟨"), Print.args(), Symbol("|")), x) ==
          fr(Print.fenced("⟨", Print.args(), "|"), x)
    @test fr((var = :g, call = Print.tensor(:g, "__"))) == "g"
    @test fr((var = :g, call = Print.tensor(:g, "__")), x, y) ==
          fr((var = "g", call = Print.tensor("g", "__")), x, y)
    g2 = S(:print_sym_metric; symmetric = true,
        print = (var = :g, call = Print.tensor(:g, "__")))
    @test Print.latex(g2) == "g" && Print.latex(g2(y, x)) == Print.latex(g2(x, y))
    @test_throws ArgumentError S(:print_sym_bad; print = 1)
    @test_throws ArgumentError S(:print_sym_bad2; print = (var = :g,))

    # RenderOptions.
    @test RenderOptions(hide_namespace = :julia).hide_namespace == "julia"
    @test RenderOptions(hide_namespace = "julia").hide_namespace == "julia"
    @test RenderOptions(hide_namespace = SubString("julia", 1)).hide_namespace == "julia"
    @test RenderOptions().hide_namespace === nothing
    @test render(x + S("print_ns_test::w"); hide_namespace = :julia) ==
          render(x + S("print_ns_test::w"); hide_namespace = "julia")
    @test render(x; options = RenderOptions(hide_namespace = :julia), mode = :latex) ==
          render(x; options = RenderOptions(hide_namespace = "julia"), mode = :latex)
    @test_throws MethodError RenderOptions(hide_namespace = 1)
    @test_throws MethodError RenderOptions(ntuple(_ -> nothing, fieldcount(RenderOptions) + 1)...)
    @test_throws ArgumentError Expression(Expr(:call))
    @test evaluate(x, :x => 1.0, x => 2.0) == 2.0
    @test evaluate(x, x => 1.0, :x => 2.0) == 2.0
    @test_throws ArgumentError evaluate(x, Dict{Any, Float64}(:x => 1.0, x => 2.0))

    # No piracy of Base types.
    @test_throws MethodError :a * :b
    @test_throws MethodError :a ^ :b
    @test_throws MethodError :a / :b
    @test_throws MethodError (:a)[:b]
    @test "a" * "b" == "ab" && "a"^2 == "aa" && 'a' * "b" == "ab"
end

@testset "type-based dispatch: is_type and MIME render" begin
    Pt = SymbolicaCAPI.Patterns
    n_, v_ = S(:n_, :v_)
    @test Pt.is_type(n_, Number) isa SymbolicaCAPI.Condition
    @test Pt.is_type(n_, Sym) isa Pt.Condition && Pt.is_type(n_, Function) isa Pt.Condition
    for T in (Integer, Real, Float64, Expression, String, Any)
        @test_throws ArgumentError Pt.is_type(n_, T)
    end
    base = f(1) + f(5) + f(x) + f(g(x)) + f(x + y)
    rw(r) = replace(base, r)
    @test rw(@rule f(n_) => n_^2 when n_ isa Number && n_ > 2) ==
          f(1) + 25 + f(x) + f(g(x)) + f(x + y)
    @test rw(@rule f(n_) => n_^2 when n_ isa Number && n_ > 2) ==
          rw(@rule f(n_) => n_^2 when is_type(n_, :num) && n_ > 2)
    @test rw(@rule f(v_) => v_ when v_ isa Sym) == f(1) + f(5) + x + f(g(x)) + f(x + y)
    @test rw(@rule f(v_) => v_ when v_ isa Function) == f(1) + f(5) + f(x) + g(x) + f(x + y)
    @test rw(@rule f(v_) => 0 when !(v_ isa Number)) == f(1) + f(5)
    @test rw(@rule f(v_) => 0 when v_ isa Sym || v_ isa Number) == f(g(x)) + f(x + y)
    @test rw(@rule(f(v_) => 0, v_ isa Sym)) == f(1) + f(5) + f(g(x)) + f(x + y)
    for kind in (:num, :var, :fun, :add, :mul, :pow)
        @test rw(@rule f(v_) => 0 when is_type(v_, kind)) isa Expression
    end
    @test rw(@rule f(v_) => 0 when is_type(v_, :add)) == f(1) + f(5) + f(x) + f(g(x))
    @test_throws ArgumentError @rule f(v_) => 0 when v_ isa Integer
    T_num = Number
    @test rw(@rule f(v_) => 0 when v_ isa T_num) == f(x) + f(g(x)) + f(x + y)

    # MIME-dispatched render.
    e = x^2 + sin(y) / 2
    @test render(MIME("text/latex"), e) == Print.latex(e) == render(e; mode = :latex)
    @test render(MIME("text/typst"), e) == Print.typst(e)
    @test render(MIME("text/mathml"), e) == Print.mathml(e)
    @test render(MIME("text/plain"), e) == render(e) == render(e; mode = :symbolica)
    @test render(MIME"text/latex"(), x; printer = (a, ctx) -> a == x ? "χ" : nothing) == "χ"
    @test render(MIME("text/latex"), e; mode = :typst) == Print.latex(e) # the MIME wins
    p = Polynomial(x^2 + 1)
    @test render(MIME("text/latex"), p) == Print.latex(p)
    @test render(MIME("text/latex"), Series(exp(x), x, 0, 3)) ==
          Print.latex(Series(exp(x), x, 0, 3))
    fx = Formatted(x + y; printer = (a, ctx) -> a == x ? "χ" : nothing)
    @test render(MIME("text/latex"), fx) == Print.latex(fx) == "χ+y"
    @test render(MIME("text/typst"), fx) == Print.typst(fx)
    @test render(MIME("text/mathml"), fx) == Print.mathml(fx)
    @test render(MIME("text/plain"), fx) == sprint(show, fx)
    @test render(MIME("text/latex"), fx; printer = nothing) == Print.latex(x + y)
    @test_throws MethodError render(MIME("text/html"), e)
    @test_throws MethodError render(MIME("text/latex"), "x")
end

@testset "no ambiguities and no Base piracy" begin
    @test isempty(Test.detect_ambiguities(SymbolicaCAPI; recursive = true))
    @test isempty(Test.detect_ambiguities(SymbolicaCAPI, Base, Core))
    own(m::Module) = m === SymbolicaCAPI || (m !== parentmodule(m) && own(parentmodule(m)))
    owned(T) = T isa UnionAll ? owned(Base.unwrap_unionall(T)) :
        T isa Union ? owned(T.a) && owned(T.b) :
        T isa DataType && (own(parentmodule(T)) ||
            any(p -> p isa TypeVar ? owned(p.ub) : p isa Type && owned(p), T.parameters))
    names_to_check = union(names(Base),
        [:literal_pow, :cconvert, :unsafe_convert, :deepcopy_internal, :promote_rule])
    pirated = Method[]
    for n in names_to_check
        isdefined(Base, n) || continue
        fn = getglobal(Base, n)
        fn isa Union{Function, Type} || continue
        for m in methods(fn)
            own(parentmodule(m)) || continue
            sig = Base.unwrap_unionall(m.sig)
            any(owned, sig.parameters[2:end]) || push!(pirated, m)
        end
    end
    @test isempty(pirated)
end
end
