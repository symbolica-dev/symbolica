"""One-shot Thiele interpolation from exact samples."""

import pytest

from symbolica import N, RationalPolynomial, S


def test_three_points_determine_linear_fraction():
    x = S("thiele_x")
    f = RationalPolynomial.interpolate(
        x, sample_points=[0, 1, 2], values=[1, N(3)/2, N(5)/3]
    )
    assert f == ((2*x + 1)/(x + 1)).to_rational_polynomial()


def test_rational_points_and_large_integers():
    x = S("thiele_x")
    points = [N(-1)/2, N(1)/3, N(2)/3, N(5)/4]
    a = 2**100 + 1
    f = RationalPolynomial.interpolate(x, points, [(a*t + 1)/(t + 1) for t in points])
    assert f == ((a*x + 1)/(x + 1)).to_rational_polynomial()


@pytest.mark.parametrize("value", [0, -7, 2**100])
def test_constant(value):
    x = S("thiele_x")
    for n in (1, 5):
        assert RationalPolynomial.interpolate(x, list(range(n)), [value]*n) == value


def test_parameter_values():
    x, y = S("thiele_x", "thiele_y")
    values = [y.to_polynomial(), ((y + 1)/2).to_rational_polynomial(), (y + 2)/3]
    f = RationalPolynomial.interpolate(x, [0, 1, 2], values)
    assert f == ((x + y)/(x + 1)).to_rational_polynomial()


def test_parameters_in_denominator_and_variable_order():
    x, a, b = S("thiele_var", "thiele_a", "thiele_b")
    points = [0, 1, 2, 3]
    values = [(t + a)/(t + b) for t in points]
    f = RationalPolynomial.interpolate(x, points, values)
    assert f == ((x + a)/(x + b)).to_rational_polynomial()


def test_singular_node_can_be_retried():
    x = S("thiele_x")
    # At x=1 the third update is singular until we incorporate x=2.
    f = RationalPolynomial.interpolate(x, [-1, 0, 1, 2], [1, 0, 1, 4])
    assert f == (x**2).to_rational_polynomial()


def test_late_disagreement_changes_candidate():
    x = S("thiele_x")
    # The first four samples alone verify a constant in the streaming API.
    values = [0, 0, 0, 0] + [t*(t-1)*(t-2)*(t-3) for t in range(4, 10)]
    f = RationalPolynomial.interpolate(x, list(range(10)), values)
    assert f == (x*(x-1)*(x-2)*(x-3)).to_rational_polynomial()


@pytest.mark.parametrize("points, values, message", [
    ([], [], "length"),
    ([0, 1], [1], "length"),
    ([1, N(2)/2], [1, 1], "distinct"),
    ([0, S("thiele_y")], [1, 2], "rational numbers"),
    ([0, 1], [1, 0.5], "rational polynomial"),
    ([0, 1], [1, S("thiele_x")], "independent"),
    ([0, 1], [1, S("thiele_x").sin()], "independent"),
    ([0, 1, 2], [0, 1, 1], "Thiele"),  # The candidate x/x has a pole at 0.
    ([-1, 0, 1], [1, 0, 1], "Thiele"),
])
def test_invalid_samples(points, values, message):
    with pytest.raises(ValueError, match=message):
        RationalPolynomial.interpolate(S("thiele_x"), points, values)
