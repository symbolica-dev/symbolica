"""Heavy calls release the GIL, so other Python threads can run meanwhile."""

import subprocess
import sys
import textwrap
import threading

import pytest

from symbolica import Graph, HalfEdge, S

N_THREADS = 4


def run_threads(target):
    results = [None] * N_THREADS
    errors = []

    def worker(index):
        try:
            results[index] = target(index)
        except BaseException as error:  # also catch PanicException
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(N_THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    return results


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


def test_graph_generation_can_be_interrupted():
    output = run_isolated(
        """
        import os
        import signal
        import threading
        import time

        from symbolica import S, Graph, HalfEdge

        g, q = HalfEdge(S("detach_graph_g")), HalfEdge(S("detach_graph_q"), True)
        threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT)).start()
        start = time.monotonic()
        graphs = Graph.generate(
            external_edges=[(1, g), (2, g)],
            vertex_signatures=[[g, g, g], [g, g, g, g], [q.flip(), q, g]],
            max_loops=8,
        )
        assert time.monotonic() - start < 30
        print("done", len(graphs))
        """,
        "graph generation cannot be interrupted",
    )
    assert "done" in output


def test_graph_generation_off_the_main_thread():
    g, q, gh = (
        HalfEdge(S("detach_graph_t_g")),
        HalfEdge(S("detach_graph_t_q"), True),
        HalfEdge(S("detach_graph_t_gh"), True),
    )

    def generate():
        return Graph.generate(
            external_edges=[(1, g), (2, g)],
            vertex_signatures=[[g, g, g], [g, g, g, g], [q.flip(), q, g], [gh.flip(), gh, g]],
            max_loops=3,
        )

    expected = generate()
    results = run_threads(lambda _: generate())
    assert all(r == expected for r in results)
    assert len(expected) == 465
