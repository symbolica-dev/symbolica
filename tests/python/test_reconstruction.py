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
        dict(initial_degree_bound=0),
        dict(initial_degree_bound=70000),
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
    with pytest.raises(ReconstructionError):
        RationalPolynomial.reconstruct(black_box, [x, y], max_probes=3)
    assert len(black_box.calls) == 3


def test_time_limit_raises_reconstruction_error():
    # A limit of zero has passed before the first black-box call.
    black_box = Recorder()
    for batch in (False, True):
        with pytest.raises(ReconstructionError, match="time limit"):
            RationalPolynomial.reconstruct(black_box, [x, y], max_time=0.0, batch=batch)
    assert black_box.calls == []


def test_not_a_polynomial_raises_reconstruction_error():
    with pytest.raises(ReconstructionError, match="not a polynomial"):
        Polynomial.reconstruct(Recorder(), [x, y])
    with pytest.raises(ReconstructionError, match="not a polynomial"):
        FiniteFieldPolynomial.reconstruct(Recorder(), [x, y], P61)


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
        isinstance(stats[key], int) for key in STATS_KEYS - {"selected_methods", "used_primes"}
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
    with pytest.raises(ReconstructionError, match="UnusablePrime"):
        FiniteFieldRationalPolynomial.reconstruct(wrap(black_box), [x, y], P61, batch=batch)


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
    # No call of the black box after the stop.
    assert progress.infos[-1]["probes"] == len(calls)

    def large(prime, point):
        return small_and_large(prime, point)[1]

    with pytest.raises(ReconstructionError, match="stopped"):
        RationalPolynomial.reconstruct(
            BatchRecorder(large) if batch else large,
            [x, y],
            batch=batch,
            progress=lambda info: True,
        )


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
