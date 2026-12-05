"""Evaluators can be used from several Python threads."""

import copy
import shutil
import subprocess
import sys
import textwrap
import threading

import numpy as np
import pytest

from symbolica import E, Expression, S

N_THREADS = 8
N_CALLS = 20
N_ROWS = 2000


def run_threads(target):
    errors = []

    def worker(index):
        try:
            target(index)
        except BaseException as error:  # also catch PanicException
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(N_THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


def real_inputs(index):
    rng = np.random.default_rng(index)
    return rng.uniform(-1.0, 1.0, (N_ROWS, 2))


def real_expected(inputs):
    x, y = inputs[:, 0], inputs[:, 1]
    return np.stack([x * y + np.sin(x), x**2 - 3 * y], axis=1)


def test_shared_jit_evaluator_concurrent_evaluate():
    x, y = S("threading_ev_x", "threading_ev_y")
    ev = Expression.evaluator_multiple(
        [x * y + E("sin(threading_ev_x)"), x**2 - 3 * y], [x, y], jit_compile=True
    )
    # The first call compiles the evaluator.
    np.testing.assert_allclose(ev.evaluate(real_inputs(0)), real_expected(real_inputs(0)))

    def target(index):
        inputs = real_inputs(index)
        expected = real_expected(inputs)
        for _ in range(N_CALLS):
            np.testing.assert_allclose(ev.evaluate(inputs), expected)
            # A single row runs without releasing the GIL.
            np.testing.assert_allclose(ev.evaluate(inputs[:1]), expected[:1])

    run_threads(target)


def test_shared_jit_evaluator_concurrent_evaluate_complex():
    x, y = S("threading_evc_x", "threading_evc_y")
    ev = Expression.evaluator_multiple([x * y + 2, x - y], [x, y], jit_compile=True)

    def make_inputs(index):
        rng = np.random.default_rng(100 + index)
        return rng.uniform(-1.0, 1.0, (N_ROWS, 2)) + 1j * rng.uniform(-1.0, 1.0, (N_ROWS, 2))

    ev.evaluate_complex(make_inputs(0))

    def target(index):
        inputs = make_inputs(index)
        a, b = inputs[:, 0], inputs[:, 1]
        expected = np.stack([a * b + 2, a - b], axis=1)
        for _ in range(N_CALLS):
            np.testing.assert_allclose(ev.evaluate_complex(inputs), expected)

    run_threads(target)


def test_interpreted_evaluator_copy_per_thread():
    x, y = S("threading_evi_x", "threading_evi_y")
    ev = Expression.evaluator_multiple(
        [x * y + E("sin(threading_evi_x)"), x**2 - 3 * y], [x, y], jit_compile=False
    )

    def target(index):
        local = copy.copy(ev)
        inputs = real_inputs(index)
        expected = real_expected(inputs)
        for _ in range(N_CALLS):
            np.testing.assert_allclose(local.evaluate(inputs), expected)

    run_threads(target)


def test_shared_interpreted_evaluator_concurrent_evaluate():
    # A batch is evaluated on a copy, so that other threads do not find the
    # evaluator borrowed while the GIL is released.
    x, y = S("threading_evs_x", "threading_evs_y")
    ev = Expression.evaluator_multiple(
        [x * y + E("sin(threading_evs_x)"), x**2 - 3 * y], [x, y], jit_compile=False
    )
    np.testing.assert_allclose(ev.evaluate(real_inputs(0)), real_expected(real_inputs(0)))

    def target(index):
        inputs = real_inputs(index)
        expected = real_expected(inputs)
        for _ in range(N_CALLS):
            np.testing.assert_allclose(ev.evaluate(inputs), expected)
            np.testing.assert_allclose(ev.evaluate_complex(inputs.astype(complex)), expected)

    run_threads(target)


def test_jit_python_callback_with_threads():
    x = S("threading_cb_x")
    f = S("threading_cb_f", eval={"float": lambda args: 2.0 * args[0]})
    ev = (f(x) + x).evaluator([x], jit_compile=True)
    inputs = np.linspace(0.0, 1.0, 50).reshape(50, 1)

    def target(index):
        for _ in range(5):
            np.testing.assert_allclose(ev.evaluate(inputs), 3.0 * inputs)

    run_threads(target)


def test_jit_use_threads_with_python_callback_does_not_hang():
    # symjit's worker threads call the Python callback. This used to deadlock
    # because the caller held the GIL while waiting for the workers.
    source = textwrap.dedent("""
        import numpy as np
        from symbolica import S

        x = S("use_threads_x")
        f = S("use_threads_f", eval={"float": lambda args: 2.0 * args[0]})
        for options in ({"use_threads": "true"}, {}):
            ev = (f(x) + x).evaluator([x], jit_options=options)
            inputs = np.linspace(0.0, 1.0, 64).reshape(64, 1)
            np.testing.assert_allclose(ev.evaluate(inputs), 3.0 * inputs)
        print("done")
    """)
    try:
        result = subprocess.run(
            [sys.executable, "-c", source],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("evaluation with use_threads and a Python callback hangs")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "done" in result.stdout


@pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler available")
def test_compiled_evaluator_copy_per_thread(tmp_path):
    x, y = S("threading_cc_x", "threading_cc_y")
    ev = Expression.evaluator_multiple(
        [x * y + E("sin(threading_cc_x)"), x**2 - 3 * y], [x, y], jit_compile=False
    )
    compiled = ev.compile(
        "threading_cc",
        str(tmp_path / "threading_cc.cpp"),
        str(tmp_path / "threading_cc.so"),
        "real",
        native=False,
    )
    inputs = real_inputs(0)
    np.testing.assert_allclose(compiled.evaluate(inputs), real_expected(inputs))

    copied = copy.copy(compiled)
    assert type(copied) is type(compiled)
    assert copied is not compiled
    deep = copy.deepcopy(compiled)
    np.testing.assert_allclose(deep.evaluate(inputs), real_expected(inputs))

    def target(index):
        local = copy.copy(compiled)
        inputs = real_inputs(index)
        expected = real_expected(inputs)
        for _ in range(N_CALLS):
            np.testing.assert_allclose(local.evaluate(inputs), expected)

    run_threads(target)


@pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler available")
def test_shared_compiled_evaluator_concurrent_evaluate(tmp_path):
    # Threads that share a compiled evaluator wait for each other instead of
    # raising that it is already borrowed.
    x, y = S("threading_ccs_x", "threading_ccs_y")
    ev = Expression.evaluator_multiple(
        [x * y + E("sin(threading_ccs_x)"), x**2 - 3 * y], [x, y], jit_compile=False
    )
    compiled = ev.compile(
        "threading_ccs",
        str(tmp_path / "threading_ccs.cpp"),
        str(tmp_path / "threading_ccs.so"),
        "real",
        native=False,
    )

    def target(index):
        inputs = real_inputs(index)
        expected = real_expected(inputs)
        for _ in range(N_CALLS):
            np.testing.assert_allclose(compiled.evaluate(inputs), expected)

    run_threads(target)
