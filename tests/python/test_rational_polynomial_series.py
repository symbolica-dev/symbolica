import pytest

from symbolica import Expression, N, S


@pytest.fixture(
    params=[
        Expression.to_rational_polynomial,
        Expression.to_factorized_rational_polynomial,
    ]
)
def convert(request):
    return request.param


def test_rational_series(convert):
    x, a = S("rp_series_x", "rp_series_a")
    expr = (1 + x**3) / (2 * x**2 * (2 * x - 1) ** 3 * (1 + x**2))
    p = convert(expr, [a, x])
    for center in [0, N(1) / 2]:
        s = p.series(x, center, 4)
        assert s.get_absolute_order() == (5, 1)
        assert s.to_expression() == expr.series(x, center, 4).to_expression()
    assert convert(N(0)).series(x, 0, 2)[0] == 0
    with pytest.raises(ValueError, match="positive"):
        p.series(x, 0, 0, depth_is_absolute=False)


def test_rational_series_parameters(convert):
    x, a = S("rp_series_x", "rp_series_a")
    p = convert(3 / (2 * (x - a) ** 3 * (a + 1)))
    s = p.series(x, a, 2, depth_is_absolute=False)
    assert s.get_absolute_order() == (-1, 1)
    assert (s[-3] - 3 / (2 * (a + 1))).together() == 0
    assert (p.series(x, 0, 1)[1] + 9 / (2 * (a + 1) * a**4)).together() == 0
    with pytest.raises(ValueError, match="depends on"):
        p.series(x, x.sin(), 2)
