using LinearAlgebra, Test
using SymbolicaCAPI

@syms x y z f g a
const x_, x__, x___, y_ = S("x_", "x__", "x___", "y_")

same(a, b) = iszero(expand(a - b))

@testset "SymbolicaCAPI" begin

@testset "library" begin
    @test occursin(r"\d+\.\d+", version())
    @test is_licensed() isa Bool
    @test isempty(Test.detect_ambiguities(SymbolicaCAPI, Base, Core))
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
        @test E(to_canonical_string(E(v))) == E(v)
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
    @test to_latex(e) == raw"\frac{x^{2}}{y}"
    @test repr(MIME"text/latex"(), e) == raw"$$\frac{x^{2}}{y}$$"
    @test repr(MIME"text/latex"(), x) == raw"$$x$$"
    @test occursin("julia::", to_canonical_string(e))
    @test E(to_canonical_string(e)) == e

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

    @test series(exp(x), x, 0, 4) == 1 + x + x^2 / 2 + x^3 / 6 + x^4 / 24
    @test series(log(x), x, 1, 2) == (x - 1) - (x - 1)^2 / 2
    @test series(sqrt(x) * (1 + x^2), x, 0, 3 // 2) == sqrt(x)
    @test series(1 / x + exp(x), x, 0, 3; absolute = false) == 1 / x + 1 + x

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
    @test solve_linear_system([x + y - 3, x - y - 1], [x, y]) == [2, 1]
    solution = solve_linear_system([a * x + y - 3, x - y - 1], [x, y])
    @test solution == [4 / (1 + a), (3 - a) / (1 + a)]
    n = big(10)^40
    @test solve_linear_system([n * x - 1], [x]) == [1 // n]
    @test solve_linear_system([f(1) - 2, x - f(1)], [x, f(1)]) == [2, 2]
    # consistent, but with more equations than variables
    @test solve_linear_system([x - 1, 2x - 2], [x]) == [1]

    @test_throws "inconsistent" solve_linear_system([x + y - 3, x + y - 1], [x, y])
    @test_throws "underdetermined" solve_linear_system([x + y - 3], [x, y])
    @test_throws "linear" solve_linear_system([x^2 - 3], [x])
    @test_throws ErrorException solve_linear_system([x * y - 3, x + y], [x, y])
    @test_throws ErrorException solve_linear_system(Expression[], [x])
    @test_throws ArgumentError solve_linear_system([x - 1], [x + 1])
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
    @test evaluate_complex(sqrt(x), Dict(x => -4)) ≈ 2im
    @test isnan(evaluate(sqrt(x), Dict(x => -4)))
    @test_throws "parameter map" evaluate(e, Dict(x => 1.0))
    @test_throws "not real" evaluate(x * im, Dict(x => 1.0))
end

@testset "polynomials" begin
    p, q = to_polynomial(3 // 2 * (x + y)^2), to_polynomial(x + y)
    @test p isa Polynomial
    @test to_expression(p) == E(p) == expand(3 // 2 * (x + y)^2)
    @test p == to_polynomial(3 // 2) * q^2
    @test p + q - q == p
    @test p - p == zero(p) && -p + p == zero(p)
    @test q^0 == one(q)
    @test q + 1 == to_polynomial(x + y + 1) == 1 + q
    @test 2q == q * 2 == q + q
    @test nterms(p) == 3 && nterms(zero(p)) == 0
    @test degree(p, x) == 2 && degree(p, z) == 0
    @test variables(p) == [x, y]
    @test variables(to_polynomial(x * y; vars = [y, x])) == [y, x]
    @test string(q) in ("x+y", "y+x")
    @test to_latex(q) in ("x+y", "y+x")
    @test startswith(repr(MIME"text/latex"(), q), "\$\$")

    # independent of the variable order and of unused variables
    for other in (to_polynomial(x + y; vars = [y, x]), to_polynomial(x + y; vars = [z, x]))
        @test q == other && hash(q) == hash(other)
        @test q - other == zero(q)
        @test gcd(p, other) == gcd(p, q)
        @test div(p, other) == div(p, q)
    end

    @test div(p, q) == 3 // 2 * q && rem(p, q) == zero(p)
    @test divrem(p + 1, q) == (3 // 2 * q, one(p))
    @test gcd(p, to_polynomial(x^2 - y^2)) == q
    @test_throws "division by zero" div(p, zero(p))
    @test_throws "division by zero" rem(p, 0)

    @test content(to_polynomial(4x + 6y)) == 2
    @test content(p) isa Rational{BigInt} && content(p) == 3 // 2
    @test content(zero(p)) == 0

    c, factors = factor(to_polynomial(6(x - 1)^2 * (x + y)^3 / 5))
    @test c * prod(f^n for (f, n) in factors) == to_polynomial(6(x - 1)^2 * (x + y)^3 / 5)
    @test c isa Rational{BigInt} && factors isa Vector{Tuple{Polynomial, Int}}
    @test sort(last.(factors)) == [2, 3]
    @test factor(zero(p)) == (0, []) && factor(to_polynomial(7)) == (7, [])
    big_poly = to_polynomial((1 + x + y + z)^8)
    @test nterms(big_poly) == binomial(11, 3)
    @test factor(big_poly) == (1, [(to_polynomial(1 + x + y + z), 8)])

    @test variables(to_polynomial(sin(x)^2 + y)) ⊆ [sin(x), E(y)]
    @test to_expression(to_polynomial(sin(x)^2 + 1 / x)) == sin(x)^2 + 1 / x

    @test_throws ErrorException to_polynomial(0.5x)
    @test_throws ArgumentError to_polynomial(x; vars = [x + y])
    @test_throws ArgumentError to_polynomial(x; vars = [x, x])
    @test_throws DomainError q^-1
    # exponents would overflow
    @test_throws "degree" to_polynomial(x^2)^40000
    @test_throws "degree" to_polynomial(x^40000) * to_polynomial(x^40000)
    @test_throws "degree" to_polynomial(x^70000)
end

@testset "panics are contained" begin
    @test_throws "panic" factor(x^(2^32) + 1)
    @test to_polynomial(x^2) == to_polynomial(x)^2 # still usable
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
        complex_out = evaluate_complex(e, complex_inputs)
        @test complex_out isa Matrix{ComplexF64}
        @test complex_out ≈ complex_expected rtol = 1e-12
        @test evaluate(e, complex_inputs) == complex_out
        @test evaluate_complex(e, complex_inputs[:, 7]) ≈ complex_expected[:, 7]
        @test evaluate_complex(e, inputs) ≈ expected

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
        @test evaluate_complex(e, [2.0]) == [1 + 2im]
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
    p = to_polynomial(x)
    finalize(p)
    @test_throws ArgumentError p + p

    # Handles are freed, so that the resident memory stays bounded.
    function churn(n)
        total = E(0)
        for i in 1:n
            t = f(x + i, y^i) * i
            total = i % 100 == 0 ? t : total + t
            i % 10 == 0 && to_polynomial(x^i + i * y)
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
    # u16 polynomial exponent overflow in to_polynomial and solve_linear_system
    @test_throws ErrorException to_polynomial((x^60_000 + 1)^2)
    sol = solve_linear_system([(y^60_000 + 1)^2 * x - 1], [x])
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
    pv = paged(to_polynomial(big); page_size = 12)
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

end
