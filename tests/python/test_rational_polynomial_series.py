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


def test_rescale_laurent_series(convert):
    d, eps, a = S("rp_d", "rp_eps", "rp_a")
    f = d / ((d - 4)**2 * (d - 2))
    s = convert(f).series(d, 4, 3).rescale(-2, variable=eps)
    expected = f.replace(d, 4 - 2*eps).series(eps, 0, 3)
    assert s.get_absolute_order() == (4, 1)
    assert s.to_expression() == expected.to_expression()
    assert convert(N(7)).series(d, 4, 0).rescale(-2)[0] == 7
    g = convert(d / (d - a))
    t = g.series(d, a, 2, depth_is_absolute=False).rescale(2*a)
    assert t.get_absolute_order() == (1, 1)
    assert t.to_expression() == 1 + 1/(2*d)
    with pytest.raises(ValueError, match="nonzero"):
        g.series(d, a, 2).rescale(0)
    with pytest.raises(ValueError, match="depends on"):
        g.series(d, 0, 2).rescale(d.sin())
    with pytest.raises(ValueError, match="depends on"):
        g.series(d, 0, 2).rescale(-2, variable=a)
    with pytest.raises(ValueError, match="output variable"):
        g.series(d, eps, 2).rescale(-2, variable=eps)


def test_rescale_expression_series():
    x, t = S("rescale_x", "rescale_t")
    s = x.exp().series(x, 2, 4)
    scaled = s.rescale(N(1) / 2, variable=t)
    assert scaled.to_expression() == (2 + t/2).exp().series(t, 0, 4).to_expression()
    assert scaled.get_absolute_order() == s.get_absolute_order()
    assert s.to_expression() == x.exp().series(x, 2, 4).to_expression()
    assert s.rescale(1, variable=t).to_expression() == (2 + t).exp().series(t, 0, 4).to_expression()
    with pytest.raises(ValueError, match="depends on"):
        s.rescale(t, variable=t)
    fractional = (1 + x.sqrt()).series(x, 0, 2)
    assert fractional.rescale(4).to_expression() == 1 + 2*x.sqrt()
    assert fractional.rescale(2).to_expression() == 1 + N(2).sqrt()*x.sqrt()
    assert fractional.rescale(1).to_expression() == fractional.to_expression()


def test_rescale_symbolic_fractional_powers():
    x, t, a = S("rescale_x", "rescale_t", "rescale_a")
    s = (1/x.sqrt() + 3 + x.sqrt()).series(x, 0, 3)
    scaled = s.rescale(a, variable=t)
    assert scaled.get_absolute_order() == s.get_absolute_order()
    assert scaled[N(-1)/2] == 1/a.sqrt()
    assert scaled[0] == 3
    assert scaled[N(1)/2] == a.sqrt()


def test_series_inverse_and_division():
    x, y = S("division_x", "division_y")
    s = (x * (2 - x)).series(x, 0, 4)
    assert s.inv().to_expression() == (1 / (x * (2 - x))).series(x, 0, 2).to_expression()
    assert (s / s).to_expression() == 1
    assert (s / s).get_absolute_order() == (4, 1)
    with pytest.raises(ValueError, match="nonzero"):
        (s - s).inv()
    with pytest.raises(ValueError, match="nonzero"):
        s / (s - s)
    with pytest.raises(ValueError, match="different"):
        s / y.series(y, 0, 2)
    with pytest.raises(ValueError, match="different"):
        s / x.series(x, 1, 2)


@pytest.mark.parametrize("modulus", [None, 17, 2])
@pytest.mark.parametrize("extension", [False, True])
def test_truncated_polynomial_division(modulus, extension):
    x, y, a = S("division_x", "division_y", "division_a")
    options = {"modulus": modulus, "vars": [y, x]}
    if extension:
        minimal = {None: a**2 - 2, 17: a**2 - 3, 2: a**2 + a + 1}[modulus]
        options["minimal_poly"] = minimal.to_polynomial()

    def poly(expr):
        return expr.to_polynomial(**options)

    d = poly(1 - x)
    q = d.inverse_mod_pow(order=5)
    assert type(q) is type(d)
    assert q.get_variables() == d.get_variables()
    assert q == poly(1 + x + x**2 + x**3 + x**4)
    assert poly(1 - x**2).div_mod_pow(d, order=4) == poly(1 + x)
    assert d.inverse_mod_pow(0) == 0
    assert d.div_mod_pow(poly(x), 2) is None
    assert poly(x).inverse_mod_pow(3) is None


def test_truncated_polynomial_constants_and_errors():
    x, y = S("division_x", "division_y")
    one = N(1).to_polynomial()
    assert N(2).to_polynomial().inverse_mod_pow(3) == (N(1)/2).to_polynomial()
    assert one.div_mod_pow((1 - x).to_polynomial(), 2) == (1 + x).to_polynomial()
    with pytest.raises(ValueError, match="univariate"):
        x.to_polynomial().div_mod_pow((1 + y).to_polynomial(), 2)
    with pytest.raises(ValueError, match="fields"):
        x.to_polynomial(modulus=7).div_mod_pow((1 + x).to_polynomial(modulus=11), 3)
    with pytest.raises(ValueError, match="65536"):
        one.inverse_mod_pow(65537)
