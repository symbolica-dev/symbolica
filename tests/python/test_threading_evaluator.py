"""Evaluators can be used from several Python threads."""

import copy
import os
import shutil
import subprocess
import threading
from decimal import Decimal, localcontext

import numpy as np
import pytest
from threading_helpers import (
    assert_runs_without_the_gil,
    busy_python_thread,
    requires_license,
    run_isolated,
    total_time,
)
from threading_helpers import run_threads as run_threads_n

from symbolica import E, Expression, S

N_THREADS = 8
N_CALLS = 20
N_ROWS = 2000


def run_threads(target):
    run_threads_n(target, N_THREADS)


def real_inputs(index):
    rng = np.random.default_rng(index)
    return rng.uniform(-1.0, 1.0, (N_ROWS, 2))


def real_expected(inputs):
    x, y = inputs[:, 0], inputs[:, 1]
    return np.stack([x * y + np.sin(x), x**2 - 3 * y], axis=1)


def max_pooled():
    # Every pool of an evaluator keeps at most one buffer per CPU that Symbolica
    # can use, which may be fewer than `os.cpu_count()`.
    return os.cpu_count() or 8


@requires_license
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


@requires_license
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


@requires_license
def test_shared_interpreted_evaluator_concurrent_evaluate():
    x, y = S("threading_evi_x", "threading_evi_y")
    ev = Expression.evaluator_multiple(
        [x * y + E("sin(threading_evi_x)"), x**2 - 3 * y], [x, y], jit_compile=False
    )

    def target(index):
        inputs = real_inputs(index)
        expected = real_expected(inputs)
        for _ in range(N_CALLS):
            np.testing.assert_allclose(ev.evaluate(inputs), expected)
            np.testing.assert_allclose(ev.evaluate(inputs[:1]), expected[:1])

    run_threads(target)
    assert 1 <= ev._pooled_scratch_count() <= max_pooled()


@requires_license
def test_shared_interpreted_evaluator_concurrent_evaluate_complex():
    x, y = S("threading_evic_x", "threading_evic_y")
    ev = Expression.evaluator_multiple([x * y + 2, x - y], [x, y], jit_compile=False)

    def target(index):
        rng = np.random.default_rng(200 + index)
        inputs = rng.uniform(-1.0, 1.0, (N_ROWS, 2)) + 1j * rng.uniform(-1.0, 1.0, (N_ROWS, 2))
        a, b = inputs[:, 0], inputs[:, 1]
        expected = np.stack([a * b + 2, a - b], axis=1)
        for _ in range(N_CALLS):
            np.testing.assert_allclose(ev.evaluate_complex(inputs), expected)

    run_threads(target)
    assert 1 <= ev._pooled_scratch_count() <= max_pooled()


@requires_license
def test_shared_evaluator_pool_is_bounded():
    x = S("threading_pool_x")
    ev = (x**2 + 1).evaluator([x], jit_compile=False)
    inputs = np.linspace(0.0, 1.0, 1000).reshape(1000, 1)
    n_threads = 4 * max_pooled()
    barrier = threading.Barrier(n_threads)

    def target(index):
        barrier.wait()
        for _ in range(3):
            np.testing.assert_allclose(ev.evaluate(inputs), inputs**2 + 1)

    run_threads_n(target, n_threads)
    assert 1 <= ev._pooled_scratch_count() <= max_pooled()

    # Sequential calls reuse the pooled buffers.
    count = ev._pooled_scratch_count()
    for _ in range(10):
        ev.evaluate(inputs)
    assert ev._pooled_scratch_count() == count


@requires_license
def test_shared_evaluator_with_prec_from_threads():
    x, y = S("threading_prec_x", "threading_prec_y")
    ev = (x**2 + y / 3).evaluator([x, y], jit_compile=False)

    def target(index):
        # Inputs with 100 digits, as the precision of the inputs is honored.
        with localcontext() as context:
            context.prec = 100
            # Not an integer, which would have a low precision.
            a = Decimal(index + 1) / Decimal(13)
            b = Decimal(index + 2) / Decimal(11)
            expected = a * a + b / 3
            expected_re = a * a - b * b + b / 3
            expected_im = 2 * a * b
        # The fixed 32- and 77-digit evaluators have separate pools from
        # the four most recently used arbitrary precisions.
        for digits in (20, 32, 50, 32 + index % 3, 77, 80):
            tolerance = Decimal(10) ** (3 - digits)
            for _ in range(5):
                (result,) = ev.evaluate_with_prec([a, b], digits)
                assert abs(Decimal(str(result)) - expected) <= tolerance
                (result,) = ev.evaluate_complex_with_prec([(a, b), (b, 0)], digits)
                re, im = result.to_decimal_tuple()
                assert abs(re - expected_re) <= tolerance
                assert abs(im - expected_im) <= tolerance

    run_threads(target)
    # Each fixed or cached precision has a real and a complex pool.
    max_pools = 2 * (2 + 4)
    assert 1 <= ev._pooled_scratch_count() <= max_pools * min(N_THREADS, max_pooled())


@requires_license
def test_interpreted_python_callback_with_threads():
    x = S("threading_icb_x")
    f = S("threading_icb_f", eval={"float": lambda args: 2.0 * args[0]})
    ev = (f(x) + x).evaluator([x], jit_compile=False)
    inputs = np.linspace(0.0, 1.0, 500).reshape(500, 1)

    def target(index):
        for _ in range(5):
            np.testing.assert_allclose(ev.evaluate(inputs), 3.0 * inputs)
            np.testing.assert_allclose(ev.evaluate(inputs[:1]), 3.0 * inputs[:1])

    run_threads(target)


@requires_license
def test_shared_evaluator_can_be_changed_between_uses():
    x = S("threading_change_x")
    ev = (x + 1).evaluator([x], jit_compile=False)
    inputs = np.linspace(0.0, 1.0, 100).reshape(100, 1)

    run_threads(lambda index: np.testing.assert_allclose(ev.evaluate(inputs), inputs + 1))
    assert ev.evaluate_with_prec([Decimal(2)], 32)[0] == 3
    assert ev.evaluate_with_prec([Decimal(2)], 77)[0] == 3
    assert ev.evaluate_complex_with_prec([(2, 1)], 77)[0] == 3 + 1j

    ev.merge((2 * x).evaluator([x], jit_compile=False))
    expected = np.concatenate([inputs + 1, 2 * inputs], axis=1)
    run_threads(lambda index: np.testing.assert_allclose(ev.evaluate(inputs), expected))
    assert [float(r) for r in ev.evaluate_with_prec([Decimal(2)], 32)] == [3.0, 4.0]
    assert [float(r) for r in ev.evaluate_with_prec([Decimal(2)], 50)] == [3.0, 4.0]

    assert ev.evaluate_with_prec([Decimal(2)], 77) == [3, 4]
    assert ev.evaluate_complex_with_prec([(2, 1)], 77) == [3 + 1j, 4 + 2j]

    copied = copy.copy(ev)
    assert copied.evaluate_with_prec([Decimal(3)], 77) == [4, 6]
    assert copied.evaluate_complex_with_prec([(3, 1)], 77) == [4 + 1j, 6 + 2j]
    np.testing.assert_allclose(copied.evaluate(inputs), expected)


@requires_license
def test_jit_python_callback_with_threads():
    # Isolated, as a regression would deadlock with the GIL held.
    output = run_isolated(
        """
        import threading

        import numpy as np
        from symbolica import S

        x = S("threading_cb_x")
        f = S("threading_cb_f", eval={"float": lambda args: 2.0 * args[0]})
        ev = (f(x) + x).evaluator([x], jit_compile=True)
        inputs = np.linspace(0.0, 1.0, 50).reshape(50, 1)
        errors = []

        def target():
            try:
                # The first calls compile the evaluator while it is shared.
                for _ in range(5):
                    np.testing.assert_allclose(ev.evaluate(inputs), 3.0 * inputs)
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=target) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == [], errors
        print("done")
        """,
        "evaluating with a Python callback from several threads hangs",
    )
    assert "done" in output


@requires_license
def test_jit_use_threads_with_python_callback_does_not_hang():
    # symjit's worker threads call the Python callback. This used to deadlock
    # because the caller held the GIL while waiting for the workers.
    output = run_isolated(
        """
        import numpy as np
        from symbolica import S

        x = S("use_threads_x")
        f = S("use_threads_f", eval={"float": lambda args: 2.0 * args[0]})
        g = S("use_threads_g", eval={"complex": lambda args: 2.0 * args[0]})
        for options in ({"use_threads": "true"}, {}):
            ev = (f(x) + x).evaluator([x], jit_options=options)
            inputs = np.linspace(0.0, 1.0, 64).reshape(64, 1)
            np.testing.assert_allclose(ev.evaluate(inputs), 3.0 * inputs)

            ev = (g(x) + x).evaluator([x], jit_options=options)
            inputs = inputs + 1j * inputs[::-1]
            np.testing.assert_allclose(ev.evaluate_complex(inputs), 3.0 * inputs)
        print("done")
        """,
        "evaluation with use_threads and a Python callback hangs",
    )
    assert "done" in output


def test_batch_evaluation_runs_without_the_gil():
    x, y = S("threading_evg_x", "threading_evg_y")
    exprs = [x * y + E("sin(threading_evg_x)"), x**2 - 3 * y]
    jit = Expression.evaluator_multiple(exprs, [x, y], jit_compile=True)
    interpreted = Expression.evaluator_multiple(exprs, [x, y], jit_compile=False)
    inputs = np.random.default_rng(0).uniform(-1.0, 1.0, (300000, 2))
    complex_inputs = inputs.astype(complex)
    jit.evaluate(inputs[:2])
    jit.evaluate_complex(complex_inputs[:2])
    assert_runs_without_the_gil(lambda: jit.evaluate(inputs))
    assert_runs_without_the_gil(lambda: jit.evaluate_complex(complex_inputs))
    assert_runs_without_the_gil(lambda: interpreted.evaluate(inputs))
    assert_runs_without_the_gil(lambda: interpreted.evaluate_complex(complex_inputs))


@pytest.mark.parametrize("jit", [False, True])
def test_callback_batch_is_fast_while_another_thread_is_busy(jit):
    # A batch that released the GIL had to take it back from the busy thread for
    # every call of the Python function, which made it about 1000 times slower.
    x, y = S(f"threading_busy_x_{jit}", f"threading_busy_y_{jit}")
    f = S(
        f"threading_busy_f_{jit}",
        eval={"float": lambda args: 2.0 * args[0], "complex": lambda args: 2.0 * args[0]},
    )
    ev = (f(x) * y + x).evaluator([x, y], jit_compile=jit)
    inputs = np.random.default_rng(0).uniform(-1.0, 1.0, (4000, 2))
    complex_inputs = inputs + 0.5j
    expected = 2 * inputs[:, :1] * inputs[:, 1:] + inputs[:, :1]
    complex_expected = 2 * complex_inputs[:, :1] * complex_inputs[:, 1:] + complex_inputs[:, :1]
    np.testing.assert_allclose(ev.evaluate(inputs), expected)
    np.testing.assert_allclose(ev.evaluate_complex(complex_inputs), complex_expected)

    with busy_python_thread():
        real_time = total_time(lambda: ev.evaluate(inputs))
        complex_time = total_time(lambda: ev.evaluate_complex(complex_inputs))
    assert real_time < 0.5, real_time
    assert complex_time < 0.5, complex_time


def has_xsimd():
    result = subprocess.run(
        ["g++", "-x", "c++", "-fsyntax-only", "-"],
        input="#include <xsimd/xsimd.hpp>\n",
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


@requires_license
@pytest.mark.skipif(shutil.which("g++") is None, reason="no C++ compiler available")
@pytest.mark.parametrize("number_type", ["real", "complex", "real_4x", "complex_4x"])
def test_shared_compiled_evaluator(tmp_path, number_type):
    if number_type.endswith("_4x") and not has_xsimd():
        pytest.skip("xsimd is not installed")
    x, y = S("threading_cc_x", "threading_cc_y")
    # The SIMD evaluators need native code and do not support sin.
    is_simd = number_type.endswith("_4x")
    sin_x = 0 if is_simd else E("sin(threading_cc_x)")
    ev = Expression.evaluator_multiple(
        [x * y + sin_x, x**2 - 3 * y], [x, y], jit_compile=False
    )
    compiled = ev.compile(
        f"threading_cc_{number_type}",
        str(tmp_path / f"threading_cc_{number_type}.cpp"),
        str(tmp_path / f"threading_cc_{number_type}.so"),
        number_type,
        native=is_simd,
    )
    is_complex = number_type.startswith("complex")

    def inputs_for(index):
        inputs = real_inputs(index)
        if is_complex:
            inputs = inputs + 0.5j * real_inputs(1000 + index)
        return inputs

    def expected_for(inputs):
        x, y = inputs[:, 0], inputs[:, 1]
        return np.stack([x * y + (0 if is_simd else np.sin(x)), x**2 - 3 * y], axis=1)

    inputs = inputs_for(0)
    np.testing.assert_allclose(compiled.evaluate(inputs), expected_for(inputs))

    copied = copy.copy(compiled)
    assert type(copied) is type(compiled)
    assert copied is not compiled
    deep = copy.deepcopy(compiled)
    np.testing.assert_allclose(deep.evaluate(inputs), expected_for(inputs))

    def target(index):
        inputs = inputs_for(index)
        expected = expected_for(inputs)
        for _ in range(N_CALLS):
            np.testing.assert_allclose(compiled.evaluate(inputs), expected)
            np.testing.assert_allclose(compiled.evaluate(inputs[:3]), expected[:3])

    run_threads(target)
    assert 1 <= compiled._pooled_scratch_count() <= max_pooled()


@requires_license
@pytest.mark.skipif(shutil.which("nvcc") is None, reason="no CUDA compiler available")
@pytest.mark.parametrize("number_type", ["cuda_real", "cuda_complex"])
def test_shared_cuda_evaluator(tmp_path, number_type):
    x, y = S("threading_cuda_x", "threading_cuda_y")
    ev = Expression.evaluator_multiple(
        [x * y + E("sin(threading_cuda_x)"), x**2 - 3 * y], [x, y], jit_compile=False
    )
    n = 256
    try:
        compiled = ev.compile(
            f"threading_{number_type}",
            str(tmp_path / f"threading_{number_type}.cu"),
            str(tmp_path / f"threading_{number_type}.so"),
            number_type,
            cuda_number_of_evaluations=n,
        )
        compiled.evaluate(np.zeros((n, 2), dtype=complex if "complex" in number_type else float))
    except ValueError as error:
        pytest.skip(f"CUDA is not usable: {error}")

    def target(index):
        inputs = np.random.default_rng(300 + index).uniform(-1.0, 1.0, (n, 2))
        if "complex" in number_type:
            inputs = inputs + 0.25j * inputs[::-1]
        x, y = inputs[:, 0], inputs[:, 1]
        expected = np.stack([x * y + np.sin(x), x**2 - 3 * y], axis=1)
        local = compiled if index % 2 == 0 else copy.copy(compiled)
        for _ in range(N_CALLS):
            np.testing.assert_allclose(local.evaluate(inputs), expected, rtol=1e-12)

    run_threads(target)
