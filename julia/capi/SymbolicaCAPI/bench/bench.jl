# Benchmarks of the C ABI bindings. Run with
#
#     julia --project=SymbolicaCAPI SymbolicaCAPI/bench/bench.jl [repetitions]
#
# Every benchmark runs once to compile the Julia code and then `repetitions` times. The minimum is
# the least disturbed by other processes; the median shows how noisy the machine is.

using SymbolicaCAPI
using SymbolicaCAPI: ptr_sym_abi_version
using Printf, Statistics

const REPETITIONS = isempty(ARGS) ? 20 : parse(Int, ARGS[1])

"Time `f()`, of which the result must satisfy `valid`, and print the time per `n` operations."
function bench(f, name, n = 1; valid = Returns(true), repetitions = REPETITIONS)
    valid(f()) || error("wrong result in: $name")
    times = map(1:repetitions) do _
        GC.gc(false)
        start = time_ns()
        f()
        Float64(time_ns() - start)
    end
    allocated = @allocated f()
    @printf("  %-46s %10.3f ms %10.3f ms %12.1f ns %10.1f KiB\n", name, minimum(times) / 1e6,
        median(times) / 1e6, minimum(times) / n, allocated / 1024)
    minimum(times)
end

section(title) = @printf("\n%s\n  %-46s %13s %13s %15s %14s\n",
    title, "", "minimum", "median", "per operation", "Julia heap")

@syms x y z f g x_

println("Symbolica $(version()), licensed: $(is_licensed()), Julia $VERSION, ",
    "$(Sys.CPU_NAME), load average $(round(Sys.loadavg()[1]; digits = 1)) ",
    "on $(Sys.CPU_THREADS) CPUs, $REPETITIONS repetitions")

# ------------------------------------------------------------------------------------------------
const OPS = 10_000
section("1. Expression arithmetic, $OPS operations")

function abi_calls(n)
    total = UInt32(0)
    for _ in 1:n
        total += ccall(ptr_sym_abi_version[], UInt32, ())
    end
    total
end
function repeat_op(op, a, b, n)
    local result
    for _ in 1:n
        result = op(a, b)
    end
    result
end
function running_sum(n)
    total = E(0)
    for i in 1:n
        total += i
    end
    total
end

let a = E(x), b = E(y)
    bench(() -> abi_calls(OPS), "bare ccall, no guard (FFI floor)", OPS; valid = ==(OPS))
    bench(() -> repeat_op(==, a, b, OPS), "a == b (guarded call, no new handle)", OPS; valid = !)
    bench(() -> repeat_op((a, _) -> -a, a, b, OPS), "-a", OPS; valid = isequal(-a))
    bench(() -> repeat_op(+, a, b, OPS), "a + b", OPS; valid = isequal(b + a))
    bench(() -> repeat_op(*, a, b, OPS), "a * b", OPS; valid = isequal(b * a))
    bench(() -> repeat_op(^, a, 2, OPS), "a^2", OPS; valid = isequal(a * a))
    bench(() -> repeat_op(+, a, 1, OPS), "a + 1 (converts an Int: two calls)", OPS;
        valid = isequal(1 + a))
    bench(() -> running_sum(OPS), "total += i", OPS; valid = ==(OPS * (OPS + 1) ÷ 2))
end

# ------------------------------------------------------------------------------------------------
for (power, terms) in ((8, 165), (10, 286))
    section("2. Expand and factor (1+x+y+z)^$power, $terms terms")
    let e = (1 + x + y + z)^power, expanded = expand(e), p = Polynomial(expanded),
        base = Polynomial(1 + x + y + z)

        bench(() -> expand(e), "expand(::Expression)"; valid = isequal(expanded))
        bench(() -> factor(expanded), "factor(::Expression)"; valid = isequal(e))
        bench(() -> Polynomial(expanded), "Polynomial(::Expression)"; valid = q -> nterms(q) == terms)
        bench(() -> Polynomial(expanded, GF(17)), "Polynomial(::Expression, GF(17))";
            valid = q -> q == Polynomial{GF(17)}(p))
        bench(() -> base^power, "Polynomial ^"; valid = ==(p))
        bench(() -> factor(p), "factor(::Polynomial)";
            valid = r -> r[1] == 1 && only(r[2]) == (base, power))
        bench(() -> Expression(p), "Expression(::Polynomial)"; valid = isequal(expanded))
    end
end

# ------------------------------------------------------------------------------------------------
const REPLACEMENTS = 1_000
section("3. Pattern replacement, $REPLACEMENTS replacements")

let targets = [f(i, y) for i in 1:REPLACEMENTS], large = sum(targets),
    pattern = f(x_, y), rhs = g(x_^2 + 1), results = [g(i^2 + 1) for i in 1:REPLACEMENTS]

    bench(() -> [replace(t, pattern => rhs) for t in targets],
        "$REPLACEMENTS calls, one match each", REPLACEMENTS; valid = r -> all(isequal.(r, results)))
    bench(() -> replace(large, pattern => rhs),
        "one call, $REPLACEMENTS matches", REPLACEMENTS; valid = isequal(sum(results)))
end

# ------------------------------------------------------------------------------------------------
const SAMPLES = 10_000
section("4. Batch evaluation, $SAMPLES samples (operation = sample)")

native(x, y, z) = (1 + x + y + z)^8 / (1 + x^2 * y^2) + sin(x * y) * exp(-z^2) +
                  sqrt(1 + x^2 + y^2) * (x + y * z)^5
function native!(out, inputs)
    for i in axes(inputs, 2)
        out[1, i] = native(inputs[1, i], inputs[2, i], inputs[3, i])
    end
    out
end

let e = native(x, y, z), params = [x, y, z], ev = Evaluator(expand(e), params),
    compiled = compile(ev), inputs = [sin(i * j) for i in 1:3, j in 1:SAMPLES],
    out = zeros(1, SAMPLES), complex = ComplexF64.(inputs), complex_out = zeros(ComplexF64, 1, SAMPLES),
    reference = native!(zeros(1, SAMPLES), inputs), close = r -> isapprox(r, reference; rtol = 1e-10)

    println("  (1+x+y+z)^8/(1+x^2*y^2) + sin(x*y)*exp(-z^2) + sqrt(1+x^2+y^2)*(x+y*z)^5, expanded")
    few = min(REPETITIONS, 5)
    bench(() -> Evaluator(expand(e), params), "construct Evaluator (Horner, CSE)"; repetitions = few)
    bench(() -> compile(ev), "compile (SymJIT)"; repetitions = few)
    bench(() -> evaluate!(out, ev, inputs), "Evaluator", SAMPLES; valid = close)
    interpreted = copy(out)
    bench(() -> evaluate!(out, compiled, inputs), "CompiledEvaluator", SAMPLES; valid = close)
    @printf("  largest relative difference, interpreted vs compiled: %.1e\n",
        maximum(abs.(out .- interpreted) ./ abs.(interpreted)))
    bench(() -> evaluate(compiled, inputs), "CompiledEvaluator, allocating", SAMPLES; valid = close)
    bench(() -> evaluate!(complex_out, ev, complex), "Evaluator, complex", SAMPLES; valid = close)
    bench(() -> evaluate!(complex_out, compiled, complex), "CompiledEvaluator, complex", SAMPLES;
        valid = close)
    bench(() -> native!(out, inputs), "reference: the factored form in Julia", SAMPLES; valid = close)

    single, single_out = inputs[:, 1], zeros(1)
    bench(() -> for _ in 1:SAMPLES
            evaluate!(single_out, compiled, single)
        end, "CompiledEvaluator, one call per sample", SAMPLES)
    point = (single[1], single[2], single[3])
    bench(() -> for _ in 1:SAMPLES
            compiled(point...)
        end, "CompiledEvaluator at a tuple, ev(x, y, z)", SAMPLES)
end
