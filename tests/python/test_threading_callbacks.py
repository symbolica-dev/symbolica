"""Python callbacks must keep working when Symbolica releases the GIL.

Callbacks used to be cloned while the thread was detached from the
interpreter, which raised a PanicException ("Cannot clone pointer into
Python heap without the thread being attached").
"""

from threading_helpers import requires_license, run_isolated

from symbolica import E, S, T


def test_check_zero_with_decimal_complex_eval_symbol():
    x = S("threading_callbacks_x")
    f = S(
        "threading_callbacks_f",
        eval={"decimal_complex": lambda args: args[0]},
    )
    assert (f(x) - x).check_zero() is not False


def test_map_collect_with_python_key_map():
    x, y, z = S("threading_callbacks_x", "threading_callbacks_y", "threading_callbacks_z")
    e = x * y + x * z + x**2
    r = e.map(T().collect(x, key_map=T().map(lambda k: k + 1)))
    # map applies the transformer to every term separately
    assert r.expand() == (y * (x + 1) + z * (x + 1) + x**2 + 1).expand()


def test_transformer_call_with_python_key_and_coeff_map():
    x, y, z = S("threading_callbacks_x", "threading_callbacks_y", "threading_callbacks_z")
    e = x * y + x * z
    t = T().collect(
        x,
        key_map=T().map(lambda k: 2 * k),
        coeff_map=T().map(lambda c: c + 1),
    )
    assert t(e).expand() == (2 * x * (y + z + 1)).expand()


def test_map_with_python_replacement_and_restriction():
    x = S("threading_callbacks_x")
    x_ = S("threading_callbacks_x_")
    f = S("threading_callbacks_g")
    e = f(1) + f(2) + f(3)
    r = e.map(
        T().replace(
            f(x_),
            lambda m: m[x_] * 10,
            x_.req(lambda v: v != 2),
        )
    )
    assert r == E("10 + 30") + f(2)


@requires_license
def test_map_with_python_callback_on_worker_threads():
    # Isolated, as a regression would deadlock with the GIL held.
    output = run_isolated(
        """
        from symbolica import S, T

        x, f = S("threading_callbacks_x", "threading_callbacks_g")
        e = f(1) + f(2) + f(3)
        r = e.map(T().map(lambda t: t * x), n_cores=2)
        assert r.expand() == (e * x).expand()
        print("done")
        """,
        "map with a Python callback on worker threads hangs",
    )
    assert "done" in output


def test_collect_coeff_map_with_python_replacement_and_restrictions():
    # Expression.map runs without the GIL and collect clones its coefficient
    # map there, which clones the Python callbacks of the replacements.
    x, y = S("threading_callbacks_cx", "threading_callbacks_cy")
    x_, y_ = S("threading_callbacks_cx_", "threading_callbacks_cy_")
    f = S("threading_callbacks_cf")

    e = x * f(3) + y
    r = e.map(T().collect(x, coeff_map=T().replace(f(x_), lambda m: m[x_] * 10)))
    assert r == 30 * x + y

    r = e.map(T().collect(x, coeff_map=T().replace(f(x_), x_ * 2, x_.req(lambda v: v != 2))))
    assert r == 6 * x + y

    e = x * f(1, 2) + y
    cond = x_.req_cmp(y_, lambda a, b: a < b)
    r = e.map(T().collect(x, coeff_map=T().replace(f(x_, y_), x_ + y_, cond)))
    assert r == 3 * x + y
