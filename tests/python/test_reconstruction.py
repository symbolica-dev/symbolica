"""Run against a freshly built extension with pytest."""

import json

import pytest

from symbolica import (
    E,
    FiniteFieldPolynomial,
    FiniteFieldRationalPolynomial,
    Polynomial,
    RationalPolynomial,
    ReconstructionError,
    S,
    UnusablePrime,
)

x, y, z = S("x", "y", "z")
P61 = 2305843009213693951  # 2^61 - 1
HIDDEN = "(3*x^2*y-5/7*y+1)/(x*y^2+2*x-11)"
STATS_KEYS = {
    "selected_methods",
    "probes",
    "poles",
    "attempts",
    "primes",
    "used_primes",
    "unusable_primes",
    "unused_probes",
    "batches",
    "replayed_probes",
    "unused_replay_samples",
    "selection_probes",
    "sparse_rows",
    "sparse_row_fallbacks",
    "cache_hits",
    "univariate_interpolations",
    "degree_interpolations",
    "separation_fallbacks",
    "linear_solves",
    "bma_sequences",
    "successful_images",
    "support_resets",
    "support_reuses",
    "support_fallbacks",
    "factor_reductions",
    "factor_hypotheses",
    "denominator_fallbacks",
    "candidate_refutations",
    "inconsistent_primes",
}
METHODS = {
    "automatic",
    "cuyt_lee",
    "cuyt_lee_pruned",
    "balanced_zippel",
    "balanced_zippel_separated",
    "hu_monagan",
    "polynomial_bma",
}


class Recorder:
    """A black box for HIDDEN that records its calls."""

    def __init__(self, undefined_every=None):
        self.calls = []
        self.undefined_every = undefined_every

    def __call__(self, prime, point):
        assert isinstance(prime, int) and isinstance(point, list)
        assert all(isinstance(c, int) and 0 <= c < prime for c in point)
        self.calls.append((prime, tuple(point)))
        x, y = point
        if self.undefined_every and x % self.undefined_every == 0:
            return None
        den = (x * y * y + 2 * x - 11) % prime
        if den == 0:
            return None
        num = 3 * x * x * y - 5 * pow(7, -1, prime) * y + 1
        return num * pow(den, -1, prime)


def hidden():
    return E(HIDDEN).to_rational_polynomial([x, y])


def test_rational_function_over_q():
    black_box = Recorder()
    f = RationalPolynomial.reconstruct(black_box, [x, y])
    assert f == hidden()
    # Over Q the reconstruction chooses several primes.
    assert len({prime for prime, _ in black_box.calls}) >= 2


def test_rational_function_over_zp():
    black_box = Recorder()
    f = FiniteFieldRationalPolynomial.reconstruct(black_box, [x, y], P61)
    assert f == hidden().to_finite_field(P61)
    assert {prime for prime, _ in black_box.calls} == {P61}
    # Each distinct point is requested at most once.
    assert len(set(black_box.calls)) == len(black_box.calls)


def test_polynomial_over_q():
    def black_box(prime, point):
        x, y = point
        return pow(x, 30, prime) * y * pow(7, -1, prime) + 3 * pow(y, 5, prime) - 1

    p = Polynomial.reconstruct(black_box, [x, y])
    assert p == E("x^30*y/7+3*y^5-1").to_polynomial(vars=[x, y])


def test_polynomial_over_zp():
    prime = 1000003

    def black_box(p, point):
        assert p == prime
        x, y = point
        return x**3 * y + 5 * x - 2 - prime  # unreduced and negative values are fine

    f = FiniteFieldPolynomial.reconstruct(black_box, [x, y], prime)
    assert f == E("x^3*y+5*x-2").to_polynomial(modulus=prime, vars=[x, y])


def test_none_marks_points_without_a_value():
    black_box = Recorder(undefined_every=50)
    f, stats = RationalPolynomial.reconstruct(black_box, [x, y], return_stats=True)
    assert f == hidden()
    assert stats["probes"] == len(black_box.calls)


def test_black_box_exception_propagates_unchanged():
    class Stop(Exception):
        pass

    error = Stop("stop")
    calls = 0

    def black_box(prime, point):
        nonlocal calls
        calls += 1
        if calls == 5:
            raise error
        return point[0] + 1

    with pytest.raises(Stop) as info:
        RationalPolynomial.reconstruct(black_box, [x])
    assert info.value is error
    assert calls == 5


def test_wrong_return_type_raises_type_error():
    calls = 0

    def black_box(prime, point):
        nonlocal calls
        calls += 1
        return 1.5

    with pytest.raises(TypeError):
        FiniteFieldRationalPolynomial.reconstruct(black_box, [x], P61)
    assert calls == 1
    with pytest.raises(TypeError):
        RationalPolynomial.reconstruct(1, [x])


@pytest.mark.parametrize(
    "settings",
    [
        dict(method="unknown"),
        dict(method="polynomial_bma"),  # a rational output without hints
        dict(verification_points=0),
        dict(verification_primes=0),
        dict(initial_degree_bound=0),
        dict(initial_degree_bound=70000),
        dict(degree_race_limit=-1),
        dict(degree_race_limit=65536),
        dict(max_degree=-1),
        dict(max_probes=0),
        dict(max_attempts=0),
        dict(max_primes=1),
        dict(max_time=-1.0),
        dict(bma_degree_bounds=[3], method="hu_monagan"),
        dict(denominator_hints=[E("3")]),
        dict(denominator_hints=[E("z+1")]),
        dict(denominator_hints=[(E("x+1"), 0)]),
        dict(denominator_hints=[E("1/x")]),
    ],
)
def test_invalid_settings_raise_value_error(settings):
    black_box = Recorder()
    with pytest.raises(ValueError):
        RationalPolynomial.reconstruct(black_box, [x, y], **settings)
    assert black_box.calls == []


def test_invalid_fields_and_variables_raise_value_error():
    black_box = Recorder()
    with pytest.raises(ValueError):
        FiniteFieldRationalPolynomial.reconstruct(black_box, [x, y], 1000001)  # not a prime
    with pytest.raises(ValueError):
        FiniteFieldPolynomial.reconstruct(black_box, [x, y], 2)
    with pytest.raises(ValueError):
        RationalPolynomial.reconstruct(black_box, [])
    with pytest.raises(ValueError):
        RationalPolynomial.reconstruct(black_box, [x + y])
    assert black_box.calls == []


def test_limits_raise_reconstruction_error():
    assert issubclass(ReconstructionError, RuntimeError)
    black_box = Recorder()
    with pytest.raises(ReconstructionError) as info:
        RationalPolynomial.reconstruct(black_box, [x, y], max_probes=3)
    assert len(black_box.calls) == 3
    # The kind of the error, and the work of the failed call.
    assert info.value.kind == "probe_limit"
    assert set(info.value.stats) == STATS_KEYS
    assert info.value.stats["probes"] == 3

    calls = []

    def large(prime, point):
        calls.append(point)
        return small_and_large(prime, point)[1]

    with pytest.raises(ReconstructionError) as info:
        RationalPolynomial.reconstruct(large, [x, y], max_primes=2)
    assert info.value.kind == "prime_limit"
    assert info.value.stats["probes"] == len(calls) > 0
    assert info.value.stats["primes"] == 2

    # The degree of HIDDEN exceeds 1.
    with pytest.raises(ReconstructionError) as info:
        FiniteFieldRationalPolynomial.reconstruct(Recorder(), [x, y], P61, max_degree=1)
    assert info.value.kind == "degree_limit"
    with pytest.raises(ReconstructionError) as info:
        FiniteFieldRationalPolynomial.reconstruct(
            Recorder(), [x, y], P61, max_attempts=1, max_degree=1
        )
    assert info.value.kind == "attempt_limit"
    with pytest.raises(ReconstructionError) as info:
        FiniteFieldRationalPolynomial.reconstruct(
            lambda prime, point: None, [x, y], P61, max_degree=1
        )
    assert info.value.kind == "no_values"


def test_reconstruction_errors_made_elsewhere_have_no_kind_or_stats():
    import pickle

    error = ReconstructionError("made in Python")
    assert error.kind is None and error.stats is None
    # The attributes survive pickling.
    with pytest.raises(ReconstructionError) as info:
        RationalPolynomial.reconstruct(Recorder(), [x, y], max_probes=3)
    copy = pickle.loads(pickle.dumps(info.value))
    assert (copy.kind, copy.stats, str(copy)) == (
        info.value.kind,
        info.value.stats,
        str(info.value),
    )


def test_time_limit_raises_reconstruction_error():
    # A limit of zero has passed before the first black-box call.
    black_box = Recorder()
    for batch in (False, True):
        with pytest.raises(ReconstructionError, match="time limit") as info:
            RationalPolynomial.reconstruct(black_box, [x, y], max_time=0.0, batch=batch)
        assert info.value.kind == "time_limit"
        assert info.value.stats["probes"] == 0
        # With several functions, the error has the work of each as well.
        with pytest.raises(ReconstructionError, match="time limit") as info:
            RationalPolynomial.reconstruct_multiple(
                lambda prime, point: [black_box(prime, point)], [x, y], max_time=0.0, batch=batch
            )
        assert info.value.kind == "time_limit"
        assert set(info.value.stats) == STATS_KEYS | {"output_stats"}
    assert black_box.calls == []


def test_a_time_limit_keeps_the_work_of_the_call():
    import time

    black_box = Recorder()

    def slow(prime, point):
        # The time limit passes during the fifth call.
        if len(black_box.calls) == 4:
            time.sleep(0.2)
        return black_box(prime, point)

    with pytest.raises(ReconstructionError) as info:
        RationalPolynomial.reconstruct_multiple(
            lambda prime, point: [slow(prime, point)], [x, y], max_time=0.1
        )
    assert info.value.kind == "time_limit"
    stats = info.value.stats
    assert stats["probes"] == len(black_box.calls) == 5
    assert len(stats["output_stats"]) == 1
    assert stats["output_stats"][0]["probes"] == stats["probes"]


def test_not_a_polynomial_raises_reconstruction_error():
    with pytest.raises(ReconstructionError, match="not a polynomial") as info:
        Polynomial.reconstruct(Recorder(), [x, y])
    assert info.value.kind == "not_a_polynomial"
    assert info.value.stats["probes"] > 0
    with pytest.raises(ReconstructionError, match="not a polynomial") as info:
        FiniteFieldPolynomial.reconstruct(Recorder(), [x, y], P61)
    assert info.value.kind == "not_a_polynomial"


def test_return_stats():
    black_box = Recorder()
    f, stats = RationalPolynomial.reconstruct(black_box, [x, y], return_stats=True)
    assert f == hidden()
    assert set(stats) == STATS_KEYS
    assert stats["probes"] == len(black_box.calls)
    assert stats["primes"] >= 2
    assert stats["selected_methods"]
    assert set(stats["selected_methods"]) <= METHODS
    assert all(
        isinstance(stats[key], int) for key in STATS_KEYS - {"selected_methods", "used_primes", "inconsistent_primes"}
    )
    assert len(stats["used_primes"]) == stats["primes"]
    assert stats["batches"] == stats["unused_probes"] == 0

    black_box = Recorder()
    _, stats = FiniteFieldRationalPolynomial.reconstruct(
        black_box, [x, y], P61, method="cuyt_lee", return_stats=True
    )
    assert stats["probes"] == len(black_box.calls)
    assert stats["selected_methods"] == ["cuyt_lee"]


@pytest.mark.parametrize(
    "method", sorted(METHODS - {"polynomial_bma", "hu_monagan"})
)
def test_every_rational_method(method):
    assert RationalPolynomial.reconstruct(Recorder(), [x, y], method=method) == hidden()


def test_same_settings_give_the_same_calls():
    first, second = Recorder(), Recorder()
    RationalPolynomial.reconstruct(first, [x, y])
    RationalPolynomial.reconstruct(second, [x, y])
    assert first.calls == second.calls
    third = Recorder()
    RationalPolynomial.reconstruct(third, [x, y], seed=12345)
    assert third.calls != first.calls


def test_denominator_hints_save_probes_and_keep_the_result():
    def black_box(prime, point):
        x, y = point
        den = pow(x + y + 1, 6, prime) * (x * y + 3) % prime
        return None if den == 0 else (x**3 + 2 * y) * pow(den, -1, prime)

    expected = E("(x^3+2*y)/((x+y+1)^6*(x*y+3))").to_rational_polynomial([x, y])
    plain, plain_stats = RationalPolynomial.reconstruct(black_box, [x, y], return_stats=True)
    assert plain == expected
    hints = [
        [(E("x+y+1"), 6)],
        [(E("x/2+y/2+1/2").to_polynomial(), 6), E("x*y+3")],  # rational coefficients
        [(E("x+y+1"), 6), E("x-y+5")],  # partly wrong
    ]
    for hint in hints:
        hinted, stats = RationalPolynomial.reconstruct(
            black_box, [x, y], denominator_hints=hint, return_stats=True
        )
        assert hinted == expected
        assert stats["probes"] < plain_stats["probes"]

    hinted = FiniteFieldRationalPolynomial.reconstruct(
        black_box, [x, y], P61, denominator_hints=[(E("x+y+1"), 6)]
    )
    assert hinted == expected.to_finite_field(P61)


def test_the_variables_order_is_respected():
    def black_box(prime, point):
        a, b = point
        return a * a + 3 * b

    p = Polynomial.reconstruct(black_box, [y, x])
    assert p == E("y^2+3*x").to_polynomial(vars=[y, x])
    q = Polynomial.reconstruct(black_box, [x, y])
    assert q == E("x^2+3*y").to_polynomial(vars=[x, y])


class BatchRecorder:
    """A batch black box from a per-point black box, which records its batches."""

    def __init__(self, black_box):
        self.black_box = black_box
        self.batches = []

    def __call__(self, prime, points):
        assert isinstance(points, list) and all(isinstance(p, list) for p in points)
        self.batches.append((prime, [tuple(p) for p in points]))
        return [self.black_box(prime, p) for p in points]

    def calls(self):
        return [(prime, p) for prime, points in self.batches for p in points]


@pytest.mark.parametrize("over_q", [True, False])
def test_batches_without_lookahead_are_the_points_of_single_calls(over_q):
    def run(black_box, **settings):
        if over_q:
            return RationalPolynomial.reconstruct(black_box, [x, y], return_stats=True, **settings)
        return FiniteFieldRationalPolynomial.reconstruct(
            black_box, [x, y], P61, return_stats=True, **settings
        )

    single = Recorder()
    f, stats = run(single)
    batched = BatchRecorder(Recorder())
    g, batch_stats = run(batched, batch=True, lookahead="none")
    assert f == g
    assert batched.calls() == single.calls
    assert batch_stats["probes"] == stats["probes"] == len(single.calls)
    assert batch_stats["batches"] == len(single.calls)
    assert batch_stats["unused_probes"] == 0

    batched = BatchRecorder(Recorder())
    g, batch_stats = run(batched, batch=True)  # lookahead="certain"
    assert f == g
    assert batch_stats["batches"] == len(batched.batches) < len(single.calls)
    assert len(set(batched.calls())) == len(batched.calls()) == batch_stats["probes"]
    assert batch_stats["probes"] == stats["probes"] + batch_stats["unused_probes"]
    assert set(single.calls) <= set(batched.calls())


def three_functions(prime, point):
    """f0 = HIDDEN, f1 = x^3 y + 1 and f2 = 1 / (x + y + 3), with poles of f2 alone."""
    x, y = point
    den = (x + y + 3) % prime
    return [
        Recorder()(prime, point),
        x**3 * y + 1,
        None if den == 0 else pow(den, -1, prime),
    ]


THREE = [HIDDEN, "x^3*y+1", "1/(x+y+3)"]


def test_denominator_fallback_is_distinct_from_a_wrong_numerator():
    p = 2305843009213693967  # the first prime above 2^61

    # The same first image suggests 1/(2*x+3)^24 for both outputs.
    def black_box(prime, point):
        t = point[0]
        d = pow(2 * t + 3, 24, prime)
        other = (d + p * t) % prime
        return [
            pow(other, -1, prime) if other else None,
            (p + 1) * pow(d, -1, prime) if d else None,
        ]

    results, stats = RationalPolynomial.reconstruct_multiple(black_box, [x], return_stats=True)
    assert results[0] == E(f"1/((2*x+3)^24+{p}*x)").to_rational_polynomial([x])
    assert results[1] == E(f"{p + 1}/(2*x+3)^24").to_rational_polynomial([x])
    assert stats["candidate_refutations"] == 2
    assert stats["denominator_fallbacks"] == 1
    first, second = stats["output_stats"]
    assert first["denominator_fallbacks"] == 1
    assert second["denominator_fallbacks"] == 0
    assert second["factor_reductions"] == 1


def test_reconstruct_multiple_equals_reconstruct_per_function():
    calls = []

    def black_box(prime, point):
        calls.append(point)
        return three_functions(prime, point)

    method = "balanced_zippel"
    results, stats = RationalPolynomial.reconstruct_multiple(
        black_box, [x, y], method=method, return_stats=True
    )
    assert stats["probes"] == len(calls)
    assert set(stats) == STATS_KEYS | {"output_stats"}
    assert len(stats["output_stats"]) == 3
    assert all(set(s) == STATS_KEYS for s in stats["output_stats"])
    for i, (result, function) in enumerate(zip(results, THREE)):
        single, single_stats = RationalPolynomial.reconstruct(
            lambda prime, point: three_functions(prime, point)[i],
            [x, y],
            method=method,
            return_stats=True,
        )
        assert result == single == E(function).to_rational_polynomial([x, y])
        assert stats["output_stats"][i]["probes"] == single_stats["probes"]
    # The functions share their points.
    assert stats["probes"] < sum(s["probes"] for s in stats["output_stats"])

    # Batches with lookahead, on several cores if the license allows them.
    batched, batch_stats = RationalPolynomial.reconstruct_multiple(
        BatchRecorder(three_functions), [x, y], method=method, batch=True, n_cores=2,
        return_stats=True,
    )
    assert batched == results
    assert [s["probes"] for s in batch_stats["output_stats"]] == [
        s["probes"] for s in stats["output_stats"]
    ]

    zp = FiniteFieldPolynomial.reconstruct_multiple(
        lambda prime, point: three_functions(prime, point)[1:2], [x, y], P61
    )
    assert zp == [E("x^3*y+1").to_polynomial(modulus=P61, vars=[x, y])]


def test_reconstruct_multiple_keeps_the_failures_of_single_functions():
    def black_box(prime, point):
        return three_functions(prime, point)[1:]

    polynomial, failure = Polynomial.reconstruct_multiple(black_box, [x, y])
    assert polynomial == E("x^3*y+1").to_polynomial(vars=[x, y])
    assert isinstance(failure, ReconstructionError)
    assert "not a polynomial" in str(failure)
    # An entry of the list has a kind; its work is in output_stats.
    assert failure.kind == "not_a_polynomial"
    assert failure.stats is None

    lengths = iter([2, 2, 1])
    with pytest.raises(ValueError):
        RationalPolynomial.reconstruct_multiple(
            lambda prime, point: black_box(prime, point)[: next(lengths, 2)], [x, y]
        )


def test_output_denominator_hints_apply_to_their_function():
    def black_box(prime, point):
        x, y = point
        den = pow(x + y + 1, 6, prime) * (x * y + 3) % prime
        return [x + 2 * y, None if den == 0 else (x**3 + 2 * y) * pow(den, -1, prime)]

    expected = [
        E("x+2*y").to_rational_polynomial([x, y]),
        E("(x^3+2*y)/((x+y+1)^6*(x*y+3))").to_rational_polynomial([x, y]),
    ]
    plain, plain_stats = RationalPolynomial.reconstruct_multiple(
        black_box, [x, y], return_stats=True
    )
    hinted, stats = RationalPolynomial.reconstruct_multiple(
        black_box, [x, y], output_denominator_hints={1: [(E("x+y+1"), 6)]}, return_stats=True
    )
    assert plain == hinted == expected
    assert stats["output_stats"][1]["probes"] < plain_stats["output_stats"][1]["probes"]
    hinted = FiniteFieldRationalPolynomial.reconstruct_multiple(
        black_box, [x, y], P61, output_denominator_hints={1: [(E("x+y+1"), 6)]}
    )
    assert hinted == [e.to_finite_field(P61) for e in expected]
    with pytest.raises(ValueError):
        RationalPolynomial.reconstruct_multiple(
            black_box, [x, y], output_denominator_hints={2: [E("x+1")]}
        )


@pytest.mark.parametrize("batch", [False, True])
def test_unusable_prime(batch):
    primes = []

    def black_box(prime, point):
        # This black box cannot work modulo the first prime that it sees.
        if not primes:
            primes.append(prime)
        if prime == primes[0]:
            raise UnusablePrime()
        return Recorder()(prime, point)

    def wrap(black_box):
        return BatchRecorder(black_box) if batch else black_box

    f, stats = RationalPolynomial.reconstruct(wrap(black_box), [x, y], batch=batch, return_stats=True)
    assert f == hidden()
    assert stats["unusable_primes"] == 1 and stats["used_primes"][0] == primes[0]
    primes.clear()
    [g], stats = RationalPolynomial.reconstruct_multiple(
        wrap(lambda prime, point: [black_box(prime, point)]), [x, y], batch=batch,
        return_stats=True,
    )
    assert g == f and stats["unusable_primes"] == 1

    # A finite field has no other prime.
    primes.clear()
    with pytest.raises(ReconstructionError, match="UnusablePrime") as info:
        FiniteFieldRationalPolynomial.reconstruct(wrap(black_box), [x, y], P61, batch=batch)
    assert info.value.kind == "unusable_prime"
    assert info.value.stats["probes"] >= 1


def test_batch_errors():
    class Stop(Exception):
        pass

    error = Stop("stop")
    black_box = BatchRecorder(Recorder())

    def failing(prime, points):
        if len(black_box.batches) == 3:
            raise error
        return black_box(prime, points)

    with pytest.raises(Stop) as info:
        RationalPolynomial.reconstruct(failing, [x, y], batch=True)
    assert info.value is error
    assert len(black_box.batches) == 3

    def short(prime, points):
        return black_box(prime, points)[:-1]

    with pytest.raises(ValueError, match="values for a batch"):
        RationalPolynomial.reconstruct(short, [x, y], batch=True)
    with pytest.raises(ValueError, match="values for a batch"):
        RationalPolynomial.reconstruct_multiple(short, [x, y], batch=True)
    with pytest.raises(TypeError):
        RationalPolynomial.reconstruct(lambda prime, points: 1, [x, y], batch=True)


@pytest.mark.parametrize("n_cores", [1, 4])
def test_speculative_batches_may_leave_out_the_optional_points(n_cores):
    certain = BatchRecorder(Recorder())
    f, stats = RationalPolynomial.reconstruct(certain, [x, y], batch=True, return_stats=True)

    recorder = BatchRecorder(Recorder())
    optional = []

    def required_only(prime, points, required):
        assert 1 <= required <= len(points)
        optional.append(len(points) - required)
        return recorder(prime, points[:required])

    g, speculative = RationalPolynomial.reconstruct(
        required_only, [x, y], batch=True, lookahead="speculative", n_cores=n_cores,
        return_stats=True,
    )
    assert g == f
    # n_cores sets how far ahead the reconstruction reads.
    assert (sum(optional) > 0) == (n_cores > 1)
    # The function used the same points.
    assert speculative["probes"] - speculative["unused_probes"] == (
        stats["probes"] - stats["unused_probes"]
    )

    # Several functions, with one value list per answered point.
    results, stats = RationalPolynomial.reconstruct_multiple(
        BatchRecorder(three_functions), [x, y], batch=True, return_stats=True
    )
    speculative_results, speculative = RationalPolynomial.reconstruct_multiple(
        lambda prime, points, required: [three_functions(prime, p) for p in points[:required]],
        [x, y],
        batch=True,
        lookahead="speculative",
        n_cores=n_cores,
        return_stats=True,
    )
    assert speculative_results == results
    assert [s["probes"] for s in speculative["output_stats"]] == [
        s["probes"] for s in stats["output_stats"]
    ]

    def too_short(prime, points, required):
        return recorder(prime, points[: required - 1])

    with pytest.raises(ValueError, match="required"):
        RationalPolynomial.reconstruct(too_short, [x, y], batch=True, lookahead="speculative")


def test_invalid_batch_settings_raise_value_error():
    black_box = Recorder()
    for settings in [dict(n_cores=2), dict(n_cores=0, batch=True), dict(lookahead="all")]:
        with pytest.raises(ValueError):
            RationalPolynomial.reconstruct(black_box, [x, y], **settings)
        with pytest.raises(ValueError):
            Polynomial.reconstruct_multiple(black_box, [x, y], **settings)
    with pytest.raises(ValueError, match="batch=True"):
        FiniteFieldRationalPolynomial.reconstruct(black_box, [x, y], P61, n_cores=4)
    assert black_box.calls == []


@pytest.mark.parametrize("batch", [False, True])
def test_interrupt_stops_the_call(batch):
    import _thread

    black_box = Recorder()

    def interrupting(prime, point):
        if len(black_box.calls) == 5:
            _thread.interrupt_main()
        return black_box(prime, point)

    with pytest.raises(KeyboardInterrupt):
        if batch:
            RationalPolynomial.reconstruct(BatchRecorder(interrupting), [x, y], batch=True)
        else:
            RationalPolynomial.reconstruct(interrupting, [x, y])
    assert len(black_box.calls) <= 6


PROGRESS_KEYS = STATS_KEYS | {"prime", "finished", "done", "outputs"}


class Progress:
    """A progress callable that records what it receives, and stops when `stop` holds."""

    def __init__(self, stop=lambda info: False):
        self.infos = []
        self.stop = stop

    def __call__(self, info):
        assert set(info) == PROGRESS_KEYS
        self.infos.append(info)
        return self.stop(info)

    def finished(self):
        return [entry for info in self.infos for entry in info["finished"]]


def small_and_large(prime, point):
    """(x + y) / 2, and 10^40 x / (x - y + 1), whose coefficient needs several primes."""
    x, y = point
    den = (x - y + 1) % prime
    return [
        (x + y) * pow(2, -1, prime),
        None if den == 0 else 10**40 * x * pow(den, -1, prime),
    ]


SMALL_AND_LARGE = ["(x+y)/2", "10^40*x/(x-y+1)"]


@pytest.mark.parametrize("batch", [False, True])
def test_progress_reports_each_prime_and_the_result(batch):
    black_box = Recorder()
    plain = Recorder()
    progress = Progress()
    if batch:
        black_box, plain = BatchRecorder(black_box), BatchRecorder(plain)
    f, stats = RationalPolynomial.reconstruct(
        black_box, [x, y], batch=batch, progress=progress, return_stats=True
    )
    g, plain_stats = RationalPolynomial.reconstruct(
        plain, [x, y], batch=batch, return_stats=True
    )
    # The callable changes neither the result nor the calls of the black box.
    assert f == g == hidden()
    assert stats == plain_stats
    calls = black_box.calls() if batch else black_box.calls
    assert calls == (plain.calls() if batch else plain.calls)
    # A call per phase, at the primes of the call.
    assert [info["prime"] for info in progress.infos] == stats["used_primes"]
    assert progress.finished() == [(0, f)]
    assert progress.infos[-1]["done"] == 1
    assert all(info["outputs"] == 1 for info in progress.infos)
    assert progress.infos[-1]["probes"] == stats["probes"]


@pytest.mark.parametrize("batch", [False, True])
def test_progress_gives_the_results_of_reconstruct_multiple_early(batch):
    black_box = BatchRecorder(small_and_large) if batch else small_and_large
    progress = Progress()
    results = RationalPolynomial.reconstruct_multiple(
        black_box, [x, y], batch=batch, n_cores=2 if batch else 1, progress=progress
    )
    expected = [E(f).to_rational_polynomial([x, y]) for f in SMALL_AND_LARGE]
    assert results == expected
    # The small function first, then the large one, each once.
    assert progress.finished() == [(0, expected[0]), (1, expected[1])]
    first = next(i for i, info in enumerate(progress.infos) if info["finished"])
    assert progress.infos[first]["done"] == 1
    assert first < len(progress.infos) - 1

    # Over a finite field, a call per function.
    progress = Progress()
    results = FiniteFieldRationalPolynomial.reconstruct_multiple(
        three_functions, [x, y], P61, progress=progress
    )
    assert [info["finished"] for info in progress.infos] == [
        [(i, result)] for i, result in enumerate(results)
    ]
    assert all(info["prime"] == P61 for info in progress.infos)


def test_progress_reports_failures_as_exceptions():
    def black_box(prime, point):
        return three_functions(prime, point)[1:]

    progress = Progress()
    polynomial, failure = Polynomial.reconstruct_multiple(black_box, [x, y], progress=progress)
    finished = dict(progress.finished())
    assert finished[0] == polynomial
    assert isinstance(finished[1], ReconstructionError)
    assert str(finished[1]) == str(failure)
    assert finished[1].kind == failure.kind == "not_a_polynomial"
    assert finished[1].stats is None


@pytest.mark.parametrize("batch", [False, True])
def test_a_truthy_progress_stops_the_call(batch):
    calls = []

    def counted(prime, point):
        calls.append(point)
        return small_and_large(prime, point)

    black_box = BatchRecorder(counted) if batch else counted
    progress = Progress(lambda info: info["done"] > 0)
    small, large = RationalPolynomial.reconstruct_multiple(
        black_box, [x, y], batch=batch, progress=progress
    )
    assert small == E(SMALL_AND_LARGE[0]).to_rational_polynomial([x, y])
    assert isinstance(large, ReconstructionError)
    assert "stopped" in str(large)
    assert large.kind == "stopped"
    # No call of the black box after the stop.
    assert progress.infos[-1]["probes"] == len(calls)

    def large(prime, point):
        return small_and_large(prime, point)[1]

    with pytest.raises(ReconstructionError, match="stopped") as info:
        RationalPolynomial.reconstruct(
            BatchRecorder(large) if batch else large,
            [x, y],
            batch=batch,
            progress=lambda info: True,
        )
    assert info.value.kind == "stopped"
    assert info.value.stats["primes"] == 1


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("multiple", [False, True])
def test_progress_exception_propagates_unchanged(batch, multiple):
    class Stop(Exception):
        pass

    error = Stop("stop")
    calls = []

    def black_box(prime, point):
        calls.append(point)
        values = small_and_large(prime, point)
        return values if multiple else values[1]

    calls_at_error = []

    def progress(info):
        calls_at_error.append(len(calls))
        raise error

    if batch:
        black_box = BatchRecorder(black_box)
    reconstruct = (
        RationalPolynomial.reconstruct_multiple if multiple else RationalPolynomial.reconstruct
    )
    with pytest.raises(Stop) as info:
        reconstruct(black_box, [x, y], batch=batch, progress=progress)
    assert info.value is error
    # The progress callable was called once, and the black box not again.
    assert calls_at_error == [len(calls)]


def test_progress_must_be_callable():
    black_box = Recorder()
    with pytest.raises(TypeError, match="progress"):
        RationalPolynomial.reconstruct(black_box, [x, y], progress=1)
    with pytest.raises(TypeError, match="progress"):
        FiniteFieldPolynomial.reconstruct_multiple(black_box, [x, y], P61, progress="no")
    assert black_box.calls == []


class Logged:
    """A black box that records its answers as JSON lines, as a black box that
    records them in a file would, and fails after `limit` calls."""

    def __init__(self, black_box, batch=False, limit=None):
        self.black_box = black_box
        self.batch = batch
        self.limit = limit
        self.lines = []
        self.calls = 0

    def record(self, entry):
        self.lines.append(json.dumps(entry))

    def answer(self, prime, point):
        self.calls += 1
        if self.limit is not None and self.calls > self.limit:
            raise RuntimeError("crashed")
        try:
            value = self.black_box(prime, point)
        except UnusablePrime:
            self.record([prime, None, None])
            raise
        self.record([prime, point, value])
        return value

    def __call__(self, prime, points, required=None):
        if not self.batch:
            return self.answer(prime, points)
        # A speculative batch black box answers the required points only.
        if required is not None:
            points = points[:required]
        return [self.answer(prime, point) for point in points]

    def samples(self):
        return [json.loads(line) for line in self.lines]


def without_replay(stats):
    return {
        key: value
        for key, value in stats.items()
        if key not in ("replayed_probes", "unused_replay_samples", "batches", "output_stats")
    }


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("multiple", [False, True])
def test_replay_resumes_a_call_without_calling_the_black_box_again(batch, multiple):
    def black_box(prime, point):
        values = small_and_large(prime, point)
        return values if multiple else values[1]

    reconstruct = (
        RationalPolynomial.reconstruct_multiple if multiple else RationalPolynomial.reconstruct
    )
    run = lambda box, **settings: reconstruct(
        box, [x, y], batch=batch, return_stats=True, **settings
    )

    first = Logged(black_box, batch)
    expected, stats = run(first)
    assert stats["replayed_probes"] == 0 and stats["unused_replay_samples"] == 0
    assert first.calls == stats["probes"] == len(first.lines)

    # All of it: the black box is not called.
    again = Logged(black_box, batch)
    result, replayed = run(again, replay=first.samples())
    assert result == expected and again.calls == 0
    assert replayed["replayed_probes"] == stats["probes"]
    assert replayed["unused_replay_samples"] == 0
    assert without_replay(replayed) == without_replay(stats)
    if multiple:
        assert replayed["output_stats"] == stats["output_stats"]

    # A call that crashed after some calls resumes from its record.
    crashed = Logged(black_box, batch, limit=7)
    with pytest.raises(RuntimeError, match="crashed"):
        run(crashed)
    resumed = Logged(black_box, batch)
    result, stats_resumed = run(resumed, replay=crashed.samples())
    assert result == expected
    assert stats_resumed["replayed_probes"] == len(crashed.lines) == 7
    assert resumed.calls == stats["probes"] - 7
    assert stats_resumed["unused_replay_samples"] == 0

    # The record of another seed matches other points.
    other = Logged(black_box, batch)
    run(other, seed=1)
    mixed = Logged(black_box, batch)
    result, stats_mixed = run(mixed, replay=other.samples())
    assert result == expected
    assert mixed.calls + stats_mixed["replayed_probes"] == stats_mixed["probes"]
    assert stats_mixed["unused_replay_samples"] > 0


@pytest.mark.parametrize("lookahead", ["certain", "speculative"])
def test_replay_of_batches_on_several_cores(lookahead):
    run = lambda box, **settings: RationalPolynomial.reconstruct_multiple(
        box, [x, y], batch=True, n_cores=2, lookahead=lookahead, return_stats=True, **settings
    )
    first = Logged(small_and_large, batch=True)
    expected, stats = run(first)
    assert first.calls == stats["probes"]
    again = Logged(small_and_large, batch=True)
    result, replayed = run(again, replay=first.samples())
    assert result == expected
    assert again.calls + replayed["replayed_probes"] == replayed["probes"]
    if lookahead == "certain":
        assert again.calls == 0 and replayed["unused_replay_samples"] == 0
        assert without_replay(replayed) == without_replay(stats)


@pytest.mark.parametrize("batch", [False, True])
def test_replay_resumes_a_call_stopped_by_progress(batch):
    run = lambda box, **settings: RationalPolynomial.reconstruct_multiple(
        box, [x, y], batch=batch, **settings
    )
    full = Logged(small_and_large, batch)
    expected = run(full)
    # Stop at the first report, after the first prime.
    stopped = Logged(small_and_large, batch)
    partial = run(stopped, progress=lambda info: True)
    assert any(isinstance(r, ReconstructionError) for r in partial)
    assert 0 < stopped.calls < full.calls
    resumed = Logged(small_and_large, batch)
    result, stats = run(resumed, replay=stopped.samples(), return_stats=True)
    assert result == expected
    assert resumed.calls == full.calls - stopped.calls
    assert stats["replayed_probes"] == stopped.calls
    assert stats["unused_replay_samples"] == 0


def reject_foreign(info):
    """The `progress` of the recipe of `replay`: stop at a record of another
    call."""
    return info["unused_replay_samples"] > 0 or info["replayed_probes"] == 0


@pytest.mark.parametrize("batch", [False, True])
def test_progress_rejects_a_record_of_another_call_after_one_prime(batch):
    run = lambda box, **settings: RationalPolynomial.reconstruct_multiple(
        box, [x, y], batch=batch, **settings
    )
    full = Logged(small_and_large, batch)
    expected = run(full)
    other = Logged(small_and_large, batch)
    run(other, seed=1)

    # `progress` sees the entries of another seed left unused at the first
    # prime in its first call, and never more than the call returns.
    seen = []
    watched = lambda info: seen.append(
        (info["replayed_probes"], info["unused_replay_samples"])
    )
    result, stats = run(
        Logged(small_and_large, batch),
        replay=other.samples(),
        progress=watched,
        return_stats=True,
    )
    assert result == expected
    assert seen[0][1] > 0
    assert all(a[0] <= b[0] and a[1] <= b[1] for a, b in zip(seen, seen[1:]))
    assert seen[-1][1] <= stats["unused_replay_samples"]
    _, unwatched = run(Logged(small_and_large, batch), replay=other.samples(), return_stats=True)
    assert unwatched == stats

    # The recipe stops the call after one prime.
    strict = Logged(small_and_large, batch)
    partial, stats = run(
        strict, replay=other.samples(), progress=reject_foreign, return_stats=True
    )
    assert all(isinstance(r, ReconstructionError) and r.kind == "stopped" for r in partial)
    assert stats["primes"] == 1 and 0 < strict.calls < full.calls

    # It accepts the record of the call itself, whole or of a stopped call.
    stopped = Logged(small_and_large, batch)
    run(stopped, progress=lambda info: True)
    for samples in [full.samples(), stopped.samples()]:
        again = Logged(small_and_large, batch)
        assert run(again, replay=samples, progress=reject_foreign) == expected
        assert again.calls == full.calls - len(samples)


def test_progress_sees_no_unused_entry_over_a_finite_field():
    black_box = Recorder()
    other = Logged(black_box)
    FiniteFieldRationalPolynomial.reconstruct(other, [x, y], P61, seed=1)
    seen = []
    _, stats = FiniteFieldRationalPolynomial.reconstruct(
        Logged(black_box),
        [x, y],
        P61,
        replay=other.samples(),
        progress=lambda info: seen.append(info["unused_replay_samples"]),
        return_stats=True,
    )
    # The call has one prime, which it leaves when it returns.
    assert seen and all(unused == 0 for unused in seen)
    assert stats["unused_replay_samples"] > 0


def test_replay_over_a_finite_field_and_of_polynomials():
    for reconstruct, black_box in [
        (FiniteFieldRationalPolynomial.reconstruct, Recorder()),
        (FiniteFieldPolynomial.reconstruct, lambda p, pt: (pt[0] ** 5 + 3 * pt[1]) % p),
    ]:
        first = Logged(black_box)
        expected, stats = reconstruct(first, [x, y], P61, return_stats=True)
        again = Logged(black_box)
        result, replayed = reconstruct(
            again, [x, y], P61, replay=first.samples(), return_stats=True
        )
        assert result == expected and again.calls == 0
        assert replayed["replayed_probes"] == stats["probes"]
    first = Logged(lambda p, pt: [pt[0] * pt[1] % p, pt[0] + 1])
    expected = Polynomial.reconstruct_multiple(first, [x, y])
    again = Logged(first.black_box)
    result = Polynomial.reconstruct_multiple(again, [x, y], replay=first.samples())
    assert result == expected and again.calls == 0


@pytest.mark.parametrize("batch", [False, True])
def test_replay_of_an_unusable_prime(batch):
    primes = []

    def black_box(prime, point):
        if not primes:
            primes.append(prime)
        if prime == primes[0]:
            raise UnusablePrime()
        return Recorder()(prime, point)

    first = Logged(black_box, batch)
    f, stats = RationalPolynomial.reconstruct(first, [x, y], batch=batch, return_stats=True)
    assert [primes[0], None, None] in first.samples()
    again = Logged(black_box, batch)
    g, replayed = RationalPolynomial.reconstruct(
        again, [x, y], batch=batch, replay=first.samples(), return_stats=True
    )
    assert g == f == hidden() and again.calls == 0
    assert replayed["unusable_primes"] == stats["unusable_primes"] == 1
    # Tuples serve as well as lists.
    h = RationalPolynomial.reconstruct(
        again, [x, y], batch=batch, replay=[tuple(e) for e in first.samples()]
    )
    assert h == f and again.calls == 0


def test_invalid_replays_raise_before_the_black_box_is_called():
    black_box = Recorder()
    p = 2305843009213693967  # the first prime above 2^61
    for replay, error in [
        (5, TypeError),
        ([5], TypeError),
        ([(p, [1, 2])], ValueError),
        ([(p, [1, 2], 3, 4)], ValueError),
        ([(1, [1, 2], 3)], ValueError),
        ([(p, "ab", 3)], ValueError),
        ([(p, [1, -2], 3)], ValueError),
        ([(p, None, 3)], ValueError),
        ([(p, [1, 2], [3])], TypeError),
        ([(p, [1, 2], "3")], TypeError),
        ([(p, [1, p], 3)], ValueError),
        ([(p, [1, 2, 3], 3)], ValueError),
        ([(p, [1, 2], 3), (p, [1, 2], 4)], ValueError),
    ]:
        with pytest.raises(error):
            RationalPolynomial.reconstruct(black_box, [x, y], replay=replay)
    for replay, error in [
        ([(p, [1, 2], 3)], TypeError),
        ([(p, [1, 2], [3, "4"])], TypeError),
        ([(p, [1, 2], [3]), (p, [1, 3], [3, 4])], ValueError),
        ([(p, [1, 2], [])], ValueError),
    ]:
        with pytest.raises(error):
            RationalPolynomial.reconstruct_multiple(
                lambda prime, point: [black_box(prime, point)], [x, y], replay=replay
            )
    assert black_box.calls == []
    # Values are reduced modulo the prime, as those of the black box are.
    f = RationalPolynomial.reconstruct(black_box, [x, y], replay=[(p, [1, 2], -1)])
    assert f == hidden()


# Rational numbers.

from symbolica import Expression  # noqa: E402

from threading_helpers import requires_license  # noqa: E402

def number_mod(numerator, denominator, prime):
    return numerator * pow(denominator, -1, prime) % prime


class NumberRecorder:
    """A black box of the numbers `values`, pairs of a numerator and a
    denominator, that records the primes of its calls."""

    def __init__(self, *values, single=True):
        self.values = values
        self.single = single
        self.primes = []

    def __call__(self, prime):
        assert isinstance(prime, int) and prime > 2**61
        self.primes.append(prime)
        numbers = [number_mod(n, d, prime) for n, d in self.values]
        return numbers[0] if self.single else numbers


def inconsistent(prime):
    """A black box that is not the reduction of one number (unlike `prime %
    q`, which is that of `-q * (prime // q)` while `prime // q` stays)."""
    return prime * 7919 % 1000003


def test_number():
    black_box = NumberRecorder((22 * 3 - 7, 21))
    r, stats = Expression.reconstruct_number(black_box, return_stats=True)
    assert isinstance(r, Expression)
    assert r == E("59/21")
    # A value and its check, at increasing primes.
    assert stats["probes"] == 2 == len(black_box.primes)
    assert stats["used_primes"] == black_box.primes
    assert black_box.primes == sorted(black_box.primes)
    assert set(stats) == STATS_KEYS
    assert stats["attempts"] == 0 and stats["selected_methods"] == []

    for n, d in [(0, 1), (-1, 1), (-(10**50) - 3, 7), (2**200 + 1, 3**90), (1, 2**100)]:
        assert Expression.reconstruct_number(NumberRecorder((n, d))) == Expression.num(n) / d
    # A large number needs more primes: about one per 61 bits.
    _, stats = Expression.reconstruct_number(
        NumberRecorder((2**200 + 1, 3**90)), return_stats=True
    )
    assert 6 <= stats["probes"] <= 9
    # Any int is reduced modulo the prime.
    assert Expression.reconstruct_number(lambda prime: -3 - 5 * prime) == E("-3")


def test_number_calls_are_deterministic():
    first, second = NumberRecorder((10**40, 7)), NumberRecorder((10**40, 7))
    assert Expression.reconstruct_number(first) == Expression.reconstruct_number(second)
    assert first.primes == second.primes


def test_number_none_and_unusable_primes():
    seen = []

    def black_box(prime):
        seen.append(prime)
        if len(seen) == 1:
            raise UnusablePrime
        if len(seen) == 2:
            return None
        return number_mod(5, 3, prime)

    r, stats = Expression.reconstruct_number(black_box, return_stats=True)
    assert r == E("5/3")
    assert stats["unusable_primes"] == 1 and stats["poles"] == 1
    assert stats["probes"] == 4

    # Four primes in a row without a value end the call.
    with pytest.raises(ReconstructionError) as info:
        Expression.reconstruct_number(lambda prime: None)
    assert info.value.kind == "prime_limit"
    assert info.value.stats["poles"] == info.value.stats["probes"] == 4

    def unusable(prime):
        raise UnusablePrime

    with pytest.raises(ReconstructionError) as info:
        Expression.reconstruct_number(unusable)
    assert info.value.kind == "prime_limit"
    assert info.value.stats["unusable_primes"] == 8


def test_number_limits_and_errors():
    # An inconsistent black box never gives a result.
    random = inconsistent
    with pytest.raises(ReconstructionError) as info:
        Expression.reconstruct_number(random, max_primes=5)
    assert info.value.kind == "prime_limit"
    assert info.value.stats["probes"] == 5 == info.value.stats["primes"]

    with pytest.raises(ReconstructionError) as info:
        Expression.reconstruct_number(random, max_time=0.0)
    assert info.value.kind == "time_limit"
    assert info.value.stats["probes"] == 0

    class Stop(Exception):
        pass

    error = Stop()
    calls = []

    def failing(prime):
        calls.append(prime)
        raise error

    with pytest.raises(Stop) as raised:
        Expression.reconstruct_number(failing)
    assert raised.value is error and len(calls) == 1

    with pytest.raises(TypeError, match="int or None"):
        Expression.reconstruct_number(lambda prime: "1")
    with pytest.raises(TypeError, match="black_box\\(prime\\)"):
        Expression.reconstruct_number(1)
    for settings in [
        dict(max_primes=1),
        dict(max_primes=-1),
        dict(n_cores=0),
        dict(lookahead="always"),
        dict(max_time=-1.0),
    ]:
        with pytest.raises(ValueError):
            Expression.reconstruct_number(random, **settings)
        with pytest.raises(ValueError):
            Expression.reconstruct_numbers(lambda prime: [random(prime)], **settings)
    with pytest.raises(TypeError):
        Expression.reconstruct_number(random, seed=1)


def test_numbers():
    values = [(1, 3), (-5, 2), (10**40, 3), (0, 1)]
    black_box = NumberRecorder(*values, single=False)
    numbers, stats = Expression.reconstruct_numbers(black_box, return_stats=True)
    assert numbers == [Expression.num(n) / d for n, d in values]
    # Each number has the work of a call of its own.
    assert set(stats) == STATS_KEYS | {"output_stats"}
    for (n, d), output_stats in zip(values, stats["output_stats"]):
        _, alone = Expression.reconstruct_number(NumberRecorder((n, d)), return_stats=True)
        assert output_stats == alone
    assert stats["probes"] == len(black_box.primes) == max(
        s["probes"] for s in stats["output_stats"]
    )
    assert Expression.reconstruct_numbers(lambda prime: []) == []


def test_numbers_keep_the_failures_of_single_numbers():
    def black_box(prime):
        return [number_mod(2, 3, prime), None, inconsistent(prime)]

    small, none, never = Expression.reconstruct_numbers(black_box, max_primes=6)
    assert small == E("2/3")
    assert isinstance(none, ReconstructionError) and none.kind == "prime_limit"
    assert isinstance(never, ReconstructionError) and never.kind == "prime_limit"
    assert none.stats is None and never.stats is None

    with pytest.raises(ValueError, match="values"):
        lengths = iter([2, 1])
        Expression.reconstruct_numbers(lambda prime: [1, 2][: next(lengths, 2)])
    # A black box without values: the error of the first number.
    with pytest.raises(ReconstructionError) as info:
        Expression.reconstruct_numbers(lambda prime: None)
    assert info.value.kind == "prime_limit"
    assert info.value.stats["output_stats"][0]["poles"] == 4


def test_number_progress():
    progress = Progress()
    black_box = NumberRecorder((10**40, 7))
    r, stats = Expression.reconstruct_number(black_box, progress=progress, return_stats=True)
    assert r == E("10^40/7")
    assert [info["prime"] for info in progress.infos] == black_box.primes
    assert progress.finished() == [(0, r)]
    assert progress.infos[-1]["probes"] == stats["probes"]

    # A truthy return value stops the call.
    progress = Progress(lambda info: True)
    with pytest.raises(ReconstructionError) as info:
        Expression.reconstruct_number(NumberRecorder((10**40, 7)), progress=progress)
    assert info.value.kind == "stopped" and info.value.stats["probes"] == 1

    progress = Progress(lambda info: info["done"] > 0)
    small, large = Expression.reconstruct_numbers(
        NumberRecorder((1, 2), (10**40, 7), single=False), progress=progress
    )
    assert small == E("1/2")
    assert isinstance(large, ReconstructionError) and large.kind == "stopped"
    assert progress.finished()[0] == (0, small)


@requires_license
@pytest.mark.parametrize("lookahead", ["none", "certain", "speculative"])
@pytest.mark.parametrize("n_cores", [2, 3])
def test_numbers_on_several_cores(n_cores, lookahead):
    import threading

    values = [(1, 3), (2**200 + 1, 3**90)]
    serial = NumberRecorder(*values, single=False)
    expected, serial_stats = Expression.reconstruct_numbers(serial, return_stats=True)
    lock = threading.Lock()
    threads = set()
    black_box = NumberRecorder(*values, single=False)

    def recorded(prime):
        with lock:
            threads.add(threading.get_ident())
            return black_box(prime)

    numbers, stats = Expression.reconstruct_numbers(
        recorded, n_cores=n_cores, lookahead=lookahead, return_stats=True
    )
    assert numbers == expected
    assert stats["output_stats"] == serial_stats["output_stats"]
    # The black box is called on worker threads, at the primes of one core and a
    # few more, each once.
    assert threading.get_ident() not in threads
    j = len(serial.primes)
    calls = {
        "none": j,
        "certain": n_cores * -(-j // n_cores),
        "speculative": j + n_cores - 1,
    }[lookahead]
    assert sorted(black_box.primes) == first_primes(calls)
    assert stats["probes"] == calls
    assert stats["unused_probes"] == calls - j
    # And the same for a single number.
    r = Expression.reconstruct_number(
        lambda prime: recorded(prime)[1], n_cores=n_cores, lookahead=lookahead
    )
    assert r == expected[1]


def first_primes(count):
    """The first `count` primes of the sequence of numbers."""
    primes = []

    def recorded(prime):
        primes.append(prime)
        return inconsistent(prime)

    with pytest.raises(ReconstructionError):
        Expression.reconstruct_number(recorded, max_primes=count)
    return primes


@requires_license
def test_numbers_on_several_cores_overlap():
    import threading

    # The calls of a window wait for each other: they only return if they
    # overlap.
    barrier = threading.Barrier(4, timeout=30)

    def black_box(prime):
        barrier.wait()
        return number_mod(3, 4, prime)

    assert Expression.reconstruct_number(black_box, n_cores=4) == E("3/4")


@requires_license
@pytest.mark.parametrize("lookahead", ["none", "certain", "speculative"])
def test_number_exceptions_on_several_cores(lookahead):
    import threading
    import time

    primes = first_primes(4)

    class Stop(Exception):
        pass

    # An exception or a wrong type at a prime that is not read is ignored, as
    # on one core: 1/2 needs two primes.
    for unread in [Stop("unread"), "not a number"]:

        def black_box(prime):
            if prime == primes[3]:
                if isinstance(unread, Exception):
                    raise unread
                return unread
            return number_mod(1, 2, prime)

        assert Expression.reconstruct_number(black_box) == E("1/2")
        assert Expression.reconstruct_number(black_box, n_cores=4, lookahead=lookahead) == E(
            "1/2"
        )

    # The exception of the first prime that is read is raised, as on one core,
    # also when a later prime raises first; the black box is still called at
    # the primes that were handed out, and only there.
    errors = {primes[0]: Stop("first"), primes[1]: Stop("second")}
    lock = threading.Lock()
    calls = []

    def failing(prime):
        with lock:
            calls.append(prime)
        if prime == primes[0]:
            time.sleep(0.2)
        if prime in errors:
            raise errors[prime]
        return number_mod(1, 2, prime)

    with pytest.raises(Stop) as raised:
        Expression.reconstruct_number(failing)
    assert raised.value is errors[primes[0]] and calls == primes[:1]
    calls.clear()
    with pytest.raises(Stop) as raised:
        Expression.reconstruct_number(failing, n_cores=4, lookahead=lookahead)
    assert raised.value is errors[primes[0]]
    assert sorted(calls) == primes[: {"none": 1, "certain": 4, "speculative": 4}[lookahead]]

    with pytest.raises(TypeError):
        Expression.reconstruct_numbers(lambda prime: 1, n_cores=2, lookahead=lookahead)


@requires_license
def test_progress_exception_stops_numbers_on_several_cores():
    class Stop(Exception):
        pass

    for n_cores in [1, 4]:
        error = Stop()
        calls = []

        def progress(info):
            calls.append(info["prime"])
            if len(calls) == 2:
                raise error
            # Not called after it stopped the call: this would replace `error`.
            assert len(calls) < 2

        with pytest.raises(Stop) as raised:
            Expression.reconstruct_number(inconsistent, n_cores=n_cores, progress=progress)
        assert raised.value is error and len(calls) == 2

        # Nor after a truthy return value.
        progress = Progress(lambda info: len(progress.infos) == 2)
        (stopped,) = Expression.reconstruct_numbers(
            lambda prime: [inconsistent(prime)], n_cores=n_cores, progress=progress
        )
        assert isinstance(stopped, ReconstructionError) and stopped.kind == "stopped"
        assert len(progress.infos) == 2


@requires_license
def test_interrupt_stops_numbers_on_several_cores():
    import _thread

    calls = []

    def black_box(prime):
        calls.append(prime)
        if len(calls) == 3:
            _thread.interrupt_main()
        return inconsistent(prime)

    with pytest.raises(KeyboardInterrupt):
        Expression.reconstruct_number(black_box, n_cores=2, lookahead="none")
    assert len(calls) <= 5

    # A progress callable is not called after the interrupt, so it cannot
    # replace the KeyboardInterrupt.
    calls.clear()
    primes = []

    def progress(info):
        assert info["prime"] is not None, "called after the interrupt"
        primes.append(info["prime"])

    with pytest.raises(KeyboardInterrupt):
        Expression.reconstruct_number(
            black_box, n_cores=2, lookahead="none", progress=progress
        )
    assert len(primes) <= len(calls) <= 5


class LoggedNumbers:
    """A black box of numbers that records its answers as JSON lines, as
    `Logged` does for functions, and fails after `limit` calls. With
    `point`, the entries have the empty point of a number, as those of
    functions have their point."""

    def __init__(self, black_box, limit=None, point=False):
        import threading

        self.black_box = black_box
        self.limit = limit
        self.point = point
        self.lines = []
        self.calls = 0
        self.lock = threading.Lock()

    def record(self, entry):
        with self.lock:
            self.lines.append(json.dumps(entry))

    def __call__(self, prime):
        with self.lock:
            self.calls += 1
            calls = self.calls
        if self.limit is not None and calls > self.limit:
            raise RuntimeError("crashed")
        try:
            value = self.black_box(prime)
        except UnusablePrime:
            self.record([prime, None, None])
            raise
        self.record([prime, [], value] if self.point else [prime, value])
        return value

    def samples(self):
        return [json.loads(line) for line in self.lines]


NUMBERS = [(1, 3), (2**200 + 1, 3**90), (0, 1)]


@pytest.mark.parametrize("point", [False, True])
@pytest.mark.parametrize("multiple", [False, True])
def test_replay_of_numbers(multiple, point):
    # Entries `(prime, value)` and `(prime, [], value)` replay alike.
    def logged(black_box, **settings):
        return LoggedNumbers(black_box, point=point, **settings)

    if multiple:
        black_box = NumberRecorder(*NUMBERS, single=False)
        reconstruct = Expression.reconstruct_numbers
    else:
        black_box = NumberRecorder(NUMBERS[1])
        reconstruct = Expression.reconstruct_number
    run = lambda box, **settings: reconstruct(box, return_stats=True, **settings)

    first = logged(black_box)
    expected, stats = run(first)
    assert stats["replayed_probes"] == 0 and stats["unused_replay_samples"] == 0
    assert first.calls == stats["probes"] == len(first.lines) > 3

    # All of it: the black box is not called.
    again = logged(black_box)
    result, replayed = run(again, replay=first.samples())
    assert result == expected and again.calls == 0
    assert replayed["replayed_probes"] == stats["probes"]
    assert replayed["unused_replay_samples"] == 0
    assert without_replay(replayed) == without_replay(stats)
    if multiple:
        assert replayed["output_stats"] == stats["output_stats"]

    # A call that crashed after some calls resumes from its record.
    crashed = logged(black_box, limit=3)
    with pytest.raises(RuntimeError, match="crashed"):
        run(crashed)
    resumed = logged(black_box)
    result, resumed_stats = run(resumed, replay=crashed.samples())
    assert result == expected
    assert resumed_stats["replayed_probes"] == 3 == len(crashed.lines)
    assert resumed.calls == stats["probes"] - 3
    assert resumed_stats["unused_replay_samples"] == 0

    # And one that a progress callable stopped after the first prime.
    stopped = logged(black_box)
    try:
        partial = reconstruct(stopped, progress=lambda info: True)
        assert any(isinstance(r, ReconstructionError) for r in partial)
    except ReconstructionError as error:
        assert error.kind == "stopped"
    assert stopped.calls == 1
    resumed = logged(black_box)
    result, resumed_stats = run(resumed, replay=stopped.samples())
    assert result == expected and resumed.calls == stats["probes"] - 1

    # A failure at a limit has the replay counters in its stats.
    if not multiple:
        with pytest.raises(ReconstructionError) as info:
            reconstruct(again, replay=first.samples(), max_primes=2)
        error_stats = info.value.stats
        assert info.value.kind == "prime_limit" and set(error_stats) == STATS_KEYS
        assert error_stats["replayed_probes"] == 2 and again.calls == 0
        assert error_stats["unused_replay_samples"] == stats["probes"] - 2


def test_replay_of_numbers_at_unusable_primes():
    seen = []

    def black_box(prime):
        seen.append(prime)
        if len(seen) == 1:
            raise UnusablePrime
        if len(seen) == 2:
            return None
        return number_mod(5, 3, prime)

    first = LoggedNumbers(black_box)
    r, stats = Expression.reconstruct_number(first, return_stats=True)
    samples = first.samples()
    assert samples[:2] == [[seen[0], None, None], [seen[1], None]]
    again = LoggedNumbers(black_box)
    s, replayed = Expression.reconstruct_number(
        again, replay=[tuple(e) for e in samples], return_stats=True
    )
    assert s == r == E("5/3") and again.calls == 0
    assert replayed["unusable_primes"] == stats["unusable_primes"] == 1
    assert replayed["poles"] == stats["poles"] == 1

    # The two forms mix, and `(prime, None)` is a value None, not an
    # unusable prime.
    mixed = [(seen[0], None, None), (seen[1], [], None)] + samples[2:]
    s, replayed = Expression.reconstruct_number(again, replay=mixed, return_stats=True)
    assert s == r and again.calls == 0
    assert replayed["unusable_primes"] == 1 and replayed["poles"] == 1
    s, replayed = Expression.reconstruct_number(
        again, replay=[(seen[0], None)] + samples[1:], return_stats=True
    )
    assert s == r and again.calls == 0
    assert replayed["unusable_primes"] == 0 and replayed["poles"] == 2

    # The same for several numbers.
    def numbers(prime):
        return [black_box(prime), number_mod(1, 2, prime)]

    seen.clear()
    first = LoggedNumbers(numbers)
    r, stats = Expression.reconstruct_numbers(first, return_stats=True)
    samples = first.samples()
    assert samples[:2] == [[seen[0], None, None], [seen[1], [None, 1 + seen[1] // 2]]]
    again = LoggedNumbers(numbers)
    s, replayed = Expression.reconstruct_numbers(again, replay=samples, return_stats=True)
    assert s == r == [E("5/3"), E("1/2")] and again.calls == 0
    assert replayed["unusable_primes"] == stats["unusable_primes"] == 1


def test_invalid_replays_of_numbers_raise_before_the_black_box_is_called():
    black_box = NumberRecorder((1, 3))
    p = 2305843009213693967  # the first prime above 2^61
    for replay, error in [
        ([(p, [1], 3)], ValueError),
        ([(p, [], 3), (p, [], 4)], ValueError),
        ([(p, [], [3])], TypeError),
        ([(p, None, 3)], ValueError),
        ([(p,)], ValueError),
        ([(p, [], 3, 4)], ValueError),
        ([(1, 3)], ValueError),
        ([(p, [3])], TypeError),
        ([(p, "3")], TypeError),
        ([(p, 3), (p, 4)], ValueError),
        ([(p, 3), (p, [], 4)], ValueError),
    ]:
        with pytest.raises(error):
            Expression.reconstruct_number(black_box, replay=replay)
    for replay, error in [
        ([(p, [], 3)], TypeError),
        ([(p, 3)], TypeError),
        ([(p, [], [1, 2]), (p + 2, [], [1])], ValueError),
        ([(p, [1, 2]), (p + 2, [1])], ValueError),
        ([(p, [], [])], ValueError),
        ([(p, [])], ValueError),
    ]:
        with pytest.raises(error):
            Expression.reconstruct_numbers(lambda prime: [black_box(prime)], replay=replay)
    assert black_box.primes == []


@requires_license
@pytest.mark.parametrize("lookahead", ["none", "certain", "speculative"])
def test_replay_of_numbers_on_several_cores(lookahead):
    black_box = NumberRecorder(*NUMBERS, single=False)
    run = lambda box, **settings: Expression.reconstruct_numbers(
        box, n_cores=2, lookahead=lookahead, return_stats=True, **settings
    )
    first = LoggedNumbers(black_box)
    expected, stats = run(first)
    assert first.calls == stats["probes"]
    # The primes of numbers are fixed, also those evaluated ahead.
    again = LoggedNumbers(black_box)
    result, replayed = run(again, replay=first.samples())
    assert result == expected and again.calls == 0
    assert replayed["unused_replay_samples"] == 0
    assert without_replay(replayed) == without_replay(stats)

    # The record of one core is used in full on two.
    serial = LoggedNumbers(black_box)
    Expression.reconstruct_numbers(serial)
    mixed = LoggedNumbers(black_box)
    result, mixed_stats = run(mixed, replay=serial.samples())
    assert result == expected
    assert mixed_stats["replayed_probes"] == serial.calls
    assert mixed.calls == stats["probes"] - serial.calls
    assert mixed_stats["unused_replay_samples"] == 0


def test_degree_race_limit_applies_in_both_directions():
    def pair(prime, point):
        t = point[0]
        a = (pow(t, 100, prime) + 7) % prime
        b = (pow(t, 5, prime) + 3) % prime
        return [a * pow(b, -1, prime) if b else None, b * pow(a, -1, prime) if a else None]

    def run(**options):
        return FiniteFieldRationalPolynomial.reconstruct_multiple(
            pair, [x], P61, method="balanced_zippel", seed=3, return_stats=True, **options
        )

    expected, stats = run()
    for limit in [None, 5, 4, 0]:
        results, limited = run(degree_race_limit=limit)
        assert results == expected
        if limit in (None, 5):
            assert limited["probes"] == stats["probes"]
        else:
            assert all(s["probes"] > stats["probes"] for s in limited["output_stats"])


def test_replay_of_another_degree_race_setting():
    # A record of a call with the degree race (the default) serves a call
    # without it, at the points that the two share.
    first = Logged(small_and_large)
    RationalPolynomial.reconstruct_multiple(first, [x, y])
    expected, stats = RationalPolynomial.reconstruct_multiple(
        small_and_large, [x, y], degree_race=False, return_stats=True
    )
    again = Logged(small_and_large)
    result, replayed = RationalPolynomial.reconstruct_multiple(
        again, [x, y], degree_race=False, replay=first.samples(), return_stats=True
    )
    assert result == expected
    assert again.calls + replayed["replayed_probes"] == replayed["probes"] == stats["probes"]
    assert replayed["replayed_probes"] > 0


def test_distinct_verification_primes():
    for cls in (RationalPolynomial, Polynomial):
        f = lambda prime, point: point[0] + 1
        _, single = cls.reconstruct(f, [x], return_stats=True)
        result, stats = cls.reconstruct(
            f, [x], verification_primes=3, return_stats=True
        )
        assert stats["probes"] == single["probes"] + 6
        assert stats["primes"] == 4
        assert len(set(stats["used_primes"])) == 4
        assert cls.reconstruct_multiple(
            lambda p, point: [f(p, point)] * 2, [x], verification_primes=2
        ) == [result, result]
        with pytest.raises(ReconstructionError):
            cls.reconstruct(f, [x], verification_primes=2, max_primes=2)

    number, stats = Expression.reconstruct_number(
        lambda prime: 3, verification_primes=2, return_stats=True
    )
    assert number == E("3")
    assert stats["primes"] == 3
    assert Expression.reconstruct_numbers(
        lambda prime: [3, 4], verification_primes=2
    ) == [E("3"), E("4")]


def test_verification_skips_missing_and_unusable_primes():
    checks = []

    def oracle(prime, point):
        if prime > 2**62:
            if not checks or checks[-1] != prime:
                checks.append(prime)
            if len(checks) == 2:
                raise UnusablePrime()
            if len(checks) == 3:
                return None
        return point[0] + 1

    _, stats = RationalPolynomial.reconstruct(
        oracle, [x], verification_primes=2, return_stats=True
    )
    assert len(checks) == 4
    assert stats["successful_images"] == 1
    assert stats["unusable_primes"] == 1


@pytest.mark.parametrize("field", [False, True])
def test_shared_denominator_groups(field):
    def values(prime, point):
        t = point[0]
        den = pow(t - 5, 60, prime)
        if not den:
            return None
        inv = pow(den, -1, prime)
        return [((pow(t + i + 3, 60, prime) + i + 17) * inv) % prime for i in range(6)]

    def run(**options):
        if field:
            return FiniteFieldRationalPolynomial.reconstruct_multiple(
                values, [x], P61, seed=3, return_stats=True, **options
            )
        return RationalPolynomial.reconstruct_multiple(
            values, [x], seed=3, return_stats=True, **options
        )

    expected, plain = run()
    results, grouped = run(shared_denominator_groups=[range(6)])
    assert results == expected
    assert grouped["probes"] + 50 == plain["probes"]
    with pytest.raises(ValueError, match="shared_denominator_groups"):
        run(shared_denominator_groups=[[0, -1]])


@pytest.mark.parametrize("cls", [RationalPolynomial, Polynomial])
def test_verify_on_image_primes(cls):
    def oracle(p, point):
        t = point[0]
        return [(t + 1) % p, ((10**95 + 33) * t**2 + 5) % p]

    def run(**options):
        return cls.reconstruct_multiple(
            oracle,
            [x],
            method="balanced_zippel",
            verification_primes=2,
            **options,
            return_stats=True,
        )

    expected, separate = run(verify_on_image_primes=False)
    results, shared = run()
    assert all(isinstance(result, cls) for result in results)
    assert results == expected
    assert shared["primes"] == separate["primes"] - 2
    assert shared["probes"] == separate["probes"] - 6
    assert shared["output_stats"][0]["used_primes"] == shared["used_primes"][:3]
    assert len(set(shared["used_primes"])) == shared["primes"]


def test_bad_images_are_counted_per_output_after_verification():
    seen = []

    def numbers(prime):
        seen.append(prime)
        return [11 if len(seen) <= 2 else 7, 3]

    results, stats = Expression.reconstruct_numbers(
        numbers, verification_primes=2, max_primes=16, max_bad_primes=1, return_stats=True
    )
    assert results[0].kind == "bad_prime_limit"
    assert results[1] == E("3")
    assert stats["inconsistent_primes"] == seen[:2]
    assert stats["output_stats"][0]["inconsistent_primes"] == seen[:2]
    assert not stats["output_stats"][1]["inconsistent_primes"]

    with pytest.raises(ValueError, match="max_bad_primes"):
        Expression.reconstruct_number(lambda p: 1, max_bad_primes=-1)


@pytest.mark.parametrize("cls", [Polynomial, RationalPolynomial])
def test_recover_one_corrupt_image(cls):
    first = []

    def oracle(p, point):
        if not first:
            first.append(p)
        return (point[0] + (11 if p == first[0] else 7)) % p

    expected = cls.reconstruct(lambda p, point: (point[0] + 7) % p, [x])
    result, stats = cls.reconstruct(
        oracle, [x], max_primes=16, max_bad_primes=1, verification_primes=2, return_stats=True
    )
    assert result == expected
    assert stats["inconsistent_primes"] == first


@pytest.mark.parametrize("batch", [False, True])
def test_interrupt_within_first_phase(batch):
    from threading import Event

    stop = Event()
    reports = []

    def oracle(p, point):
        stop.set()
        return point[0]

    with pytest.raises(ReconstructionError) as exc:
        RationalPolynomial.reconstruct(
            BatchRecorder(oracle) if batch else oracle,
            [x],
            batch=batch,
            n_cores=2 if batch else 1,
            progress=reports.append,
            interrupt_check=stop.is_set,
        )
    assert exc.value.kind == "interrupted"
    assert exc.value.stats["probes"] >= 1
    assert not reports


def test_interrupt_predicate_errors_propagate():
    def stop():
        raise LookupError("cancel check failed")

    with pytest.raises(LookupError, match="cancel check failed"):
        Expression.reconstruct_number(lambda p: 1, n_cores=2, interrupt_check=stop)
    with pytest.raises(TypeError, match="interrupt_check"):
        Expression.reconstruct_number(lambda p: 1, interrupt_check=False)
