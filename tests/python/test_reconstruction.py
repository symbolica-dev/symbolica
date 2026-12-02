"""Run against a freshly built extension with pytest."""

import pytest

from symbolica import (
    E,
    FiniteFieldPolynomial,
    FiniteFieldRationalPolynomial,
    Polynomial,
    RationalPolynomial,
    ReconstructionError,
    S,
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
    assert all(isinstance(stats[key], int) for key in STATS_KEYS - {"selected_methods"})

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
