"""Run against a freshly built extension with pytest."""

import pytest

from symbolica import E, S

x, a = S("x", "a")
FIELDS = [(2, 3), (5, 2), (7, 2)]


def polynomial(expression, p, degree):
    return E(expression).to_polynomial(modulus=p, power=(degree, a), vars=[x])


@pytest.mark.parametrize("p, degree", FIELDS)
def test_integers_are_multiples_of_one(p, degree):
    f = polynomial("x^2+3*x+1", p, degree)
    zero = f - f
    for n in range(-2 * p - 1, 2 * p + 2):
        constant = zero
        for _ in range(abs(n)):
            constant = constant + 1 if n > 0 else constant - 1
        assert constant == n
        assert (constant != n) is False
        assert f + n == n + f == f + constant
        assert f - n == f - constant == f + (-n)
        assert f * n == n * f == f * constant


@pytest.mark.parametrize("p, degree", FIELDS)
def test_evaluation_encodes_elements_as_integers(p, degree):
    size = p**degree
    identity = polynomial("x", p, degree)
    assert [identity.evaluate([n]) for n in range(size)] == list(range(size))
    # the Frobenius map permutes the field and its fixed points are the prime subfield
    frobenius = polynomial(f"x^{p}", p, degree)
    images = [frobenius.evaluate([n]) for n in range(size)]
    assert sorted(images) == list(range(size))
    assert [n for n in range(size) if images[n] == n] == list(range(p))
