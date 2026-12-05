"""Heavy calls release the GIL, so other Python threads can run meanwhile."""

import subprocess
import sys
import textwrap

import pytest


def run_isolated(source, failure):
    try:
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(source)],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(failure)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_condition_with_parallel_held_transformer_does_not_hang():
    # map_terms runs the Python callback on worker threads. This used to
    # deadlock because Condition.eval kept the GIL while it waited for them.
    output = run_isolated(
        """
        from symbolica import S, T

        x, y = S("detach_cond_x", "detach_cond_y")
        held = (x + y + 1).hold(T().map_terms(T().map(lambda e: e * 2), n_cores=2))
        assert bool(held.eq(2 * x + 2 * y + 2))
        assert held.eq(2 * x + 2 * y + 2).eval() is True
        assert held.ne(x).eval() is True
        print("done")
        """,
        "evaluating a Condition with a parallel held transformer hangs",
    )
    assert "done" in output
