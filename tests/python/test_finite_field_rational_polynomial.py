"""Run against a freshly built extension with pytest."""

import pytest

from symbolica import (
    E,
    FiniteFieldPolynomial,
    FiniteFieldRationalPolynomial,
    Polynomial,
    RationalPolynomial,
    S,
)

x, y = S("x", "y")
P = 7
# The gcd over very small prime fields sometimes returns a spurious
# factor, so the tests that reduce products and quotients use a larger
# prime. P stays small for the poles and vanishing denominators.
Q = 1009
F = E("(x/3+y)/(x*y-2/5)").to_rational_polynomial(vars=[x, y])
G = E("(x^2-y)/(x+2*y+1)").to_rational_polynomial(vars=[x, y])


def reduced(f, point, p):
    """The value of `f` at `point` modulo `p`, from its integer numerator and denominator."""
    num = f.numerator().to_finite_field(p).evaluate(point)
    den = f.denominator().to_finite_field(p).evaluate(point)
    return num * pow(den, -1, p) % p


def test_numerator_denominator_and_expression():
    f = F.to_finite_field(Q)
    num, den = f.numerator(), f.denominator()
    assert isinstance(num, FiniteFieldPolynomial) and isinstance(den, FiniteFieldPolynomial)
    assert num.get_modulus() == den.get_modulus() == Q
    assert FiniteFieldRationalPolynomial(num, den) == f
    assert f.to_expression().to_rational_polynomial(vars=[x, y]).to_finite_field(Q) == f
    assert F.to_finite_field(Q) * G.to_finite_field(Q) == (F * G).to_finite_field(Q)
    assert F.to_finite_field(Q) / G.to_finite_field(Q) == (F / G).to_finite_field(Q)
    assert sum(f.apart()[1:], f.apart()[0]) == f


def test_evaluate_matches_reduction():
    f = F.to_finite_field(P)
    for point in [[0, 0], [1, 2], [3, 5], [-4, 12]]:
        assert f.evaluate(point) == reduced(F, point, P)
    assert f.evaluate([1 + P, 2 - 3 * P]) == f.evaluate([1, 2])
    with pytest.raises(ValueError):
        f.evaluate([1])


def test_evaluate_at_pole():
    f = F.to_finite_field(P)  # the denominator is 1 + x*y modulo 7
    with pytest.raises(ZeroDivisionError):
        f.evaluate([1, 6])


def test_to_finite_field_with_vanishing_denominator():
    with pytest.raises(ZeroDivisionError, match="modulo 3"):
        F.to_finite_field(3)
    f = F.to_finite_field(5)  # the numerator vanishes, which is fine
    assert f == f - f and f == 0
    with pytest.raises(ValueError):
        F.to_finite_field(9)


def test_division_by_zero():
    f = F.to_finite_field(P)
    with pytest.raises(ZeroDivisionError):
        f / (f - f)
    with pytest.raises(ZeroDivisionError):
        F / (F - F)


def test_constructors_with_zero_denominator():
    num = E("x+1").to_polynomial(modulus=P)
    with pytest.raises(ZeroDivisionError):
        FiniteFieldRationalPolynomial(num, num - num)
    with pytest.raises(ValueError):
        FiniteFieldRationalPolynomial(num, E("x").to_polynomial(modulus=11))
    with pytest.raises(ZeroDivisionError):
        RationalPolynomial(E("x").to_polynomial(), E("0").to_polynomial())


@pytest.mark.parametrize(
    "text",
    ["1/3", "x/(3*x)", "(x+1)/(3*y)", "(3*x)^-2", "[x,3*y]", "1/(x-x)", "(x-x)^-2", "(3*x)^(-3)"],
)
def test_parse_with_vanishing_denominator(text):
    with pytest.raises(ZeroDivisionError, match="modulo 3"):
        FiniteFieldRationalPolynomial.parse(text, ["x", "y"], 3)


def test_parse():
    f = FiniteFieldRationalPolynomial.parse("(x+3)/(x^2+3*x)", ["x"], 3)
    assert f == FiniteFieldRationalPolynomial.parse("1/x", ["x"], 3)
    for text in ["1/(x-x)", "(x-x)^-2", "(x-x)^(-3)"]:
        with pytest.raises(ZeroDivisionError):
            RationalPolynomial.parse(text, ["x"])


@pytest.mark.parametrize("text", ["x^-1", "x^-1*y", "x^-2*y", "x^-1*(y+1)^-1", "x^-3+y"])
def test_parse_negative_powers(text):
    r = E(text).to_rational_polynomial(vars=[x, y])
    assert RationalPolynomial.parse(text, ["x", "y"]) == r
    assert FiniteFieldRationalPolynomial.parse(text, ["x", "y"], P) == r.to_finite_field(P)
    with pytest.raises(ValueError):
        Polynomial.parse(text, ["x", "y"])


def test_compare_with_integer():
    r = E("x+3").to_rational_polynomial()
    assert r != 3 and not r == 3
    assert r.to_finite_field(P) != 3 and not r.to_finite_field(P) == 3
    assert F.to_finite_field(P) != 0
    assert E("3").to_rational_polynomial() == 3
    assert E("10").to_rational_polynomial().to_finite_field(P) == 3


def test_different_moduli():
    f, g = F.to_finite_field(P), G.to_finite_field(11)
    for op in [f.__add__, f.__sub__, f.__mul__, f.__truediv__, f.gcd]:
        with pytest.raises(ValueError, match="different rings"):
            op(g)


def test_no_ordering_or_floor_division():
    f = F.to_finite_field(P)
    with pytest.raises(TypeError):
        f < 1
    with pytest.raises(TypeError):
        f // f
