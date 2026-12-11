"""Python Padé reconstruction returns numerator, denominator, and surplus."""

import pytest

from symbolica import N, S


@pytest.mark.parametrize("modulus, extension", [
    (None, False), (17, False), (2, False),
    (None, True), (3, True), (2, True),
])
def test_polynomial_pade_preserves_field_and_variables(modulus, extension):
    x, y, a = S("pade_x", "pade_y", "pade_a")
    options = {"modulus": modulus, "vars": [y, x]}
    if extension:
        minimal = {None: a**2 - 2, 3: a**2 + 1, 2: a**2 + a + 1}[modulus]
        options["minimal_poly"] = minimal.to_polynomial()

    def polynomial(expr):
        return expr.to_polynomial(**options)

    # The coefficient of x**6 is outside the supplied precision.
    p = polynomial(sum(x**i for i in range(6)) + 3*x**6)
    for result, expected_surplus in [
        (p.rational_reconstruct_mod_pow(order=6), 4),
        (p.rational_approximant(deg_n=0, deg_d=1), 0),
    ]:
        n, d, surplus = result
        assert type(n) is type(d) is type(p)
        assert n == polynomial(N(1))
        assert d == polynomial(1 - x)
        assert n.get_variables() == d.get_variables() == p.get_variables()
        assert surplus == expected_surplus
    assert p.rational_reconstruct_mod_pow(0) is None
    assert polynomial(x).rational_approximant(0, 1) is None


@pytest.mark.parametrize("value", [0, 7])
def test_constant_polynomials_without_variables(value):
    p = N(value).to_polynomial()
    assert p.rational_reconstruct_mod_pow(0) is None
    for result in [p.rational_reconstruct_mod_pow(6), p.rational_approximant(2, 3)]:
        n, d, surplus = result
        assert n == p and d == 1 and surplus == 5
        assert n.get_variables() == d.get_variables() == []


def test_multivariate_input_is_rejected():
    x, y = S("pade_x", "pade_y")
    p = (x + y).to_polynomial()
    with pytest.raises(ValueError, match="univariate"):
        p.rational_reconstruct_mod_pow(5)
    with pytest.raises(ValueError, match="univariate"):
        p.rational_approximant(1, 1)


@pytest.mark.parametrize("shift", [-2, 0, 2])
def test_shifted_laurent_series(shift):
    x = S("pade_x")
    t = x - 3
    s = (t**shift / (1 - 2*t)).series(x, 3, 7)
    n, d, surplus = s.rational_reconstruct()
    assert (n - t**max(shift, 0)).expand() == 0
    assert (d - (1 - 2*t)*t**max(-shift, 0)).expand() == 0
    assert surplus == 8 - shift - 2


def test_symbolic_series_and_ramification():
    x, a, b = S("pade_x", "pade_a", "pade_b")
    n, d, surplus = ((1 + a*x) / (1 - b*x)).series(x, 0, 5).rational_reconstruct()
    assert (n - (1 + a*x)).expand() == 0 and (d - (1 - b*x)).expand() == 0
    assert surplus == 3
    with pytest.raises(ValueError, match="ramification"):
        x.sqrt().series(x, 0, 3).rational_reconstruct()
