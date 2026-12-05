"""Heavy calls release the GIL, so other Python threads can run meanwhile."""

import pickle
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from symbolica import (
    Expression,
    Graph,
    HalfEdge,
    Integer,
    Matrix,
    Polynomial,
    S,
    TermStreamer,
    Transformer,
)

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


def test_concurrent_factor_gcd_expand():
    x, y = S("detach_x", "detach_y")
    a = (x + y + 1) ** 4 * (x - 2 * y) ** 3 * (x * y + 3)
    b = (x + y + 1) ** 2 * (x * y + 3) * (x + 5) ** 2
    expanded = a.expand()
    assert expanded != a
    factored = expanded.factor()
    assert factored.expand() == expanded
    p, q = expanded.to_polynomial(), b.expand().to_polynomial()
    gcd = p.gcd(q)
    assert gcd == ((x + y + 1) ** 2 * (x * y + 3)).expand().to_polynomial()
    factors = p.factor()
    together = (expanded / b).together()
    assert together == ((x + y + 1) ** 2 * (x - 2 * y) ** 3 / (x + 5) ** 2).together()
    n = (10**9 + 7) * (10**9 + 9) * 65537
    sums = [a + i for i in range(4)]

    def target(index):
        for _ in range(10):
            assert a.expand() == expanded
            assert expanded.factor() == factored
            assert p.gcd(q) == gcd
            assert p.factor() == factors
            assert Integer.factor(n) == [(65537, 1), (10**9 + 7, 1), (10**9 + 9, 1)]
            assert (expanded / b).together() == together
            assert Expression.sum(sums).expand() == (4 * a + 6).expand()

    run_threads(target)


def test_detached_methods_from_threads(tmp_path):
    x, y = S("detach_m_x", "detach_m_y")
    p = ((x + 1) ** 2 * (x - 3)).expand().to_polynomial()
    q = ((x + 1) * (x + 7)).expand().to_polynomial()
    r = ((x + y) / ((x + 1) * (x + 2))).to_rational_polynomial()
    m = Matrix.from_linear(2, 2, [x, 1, 2, y])
    b = Matrix.vec([1, x])
    e = ((x + y) ** 3 / (x**2 - y**2)).expand()

    def compute(index):
        path = tmp_path / f"stream_{index}.dat"
        stream = TermStreamer()
        stream.push(e)
        stream.normalize()
        stream.save(str(path))
        loaded = TermStreamer()
        loaded.load(str(path), lambda name: name)
        stream = stream.map_single_thread(Transformer().expand())
        # a small memory buffer makes pushes write to disk
        on_disk = TermStreamer(path=str(tmp_path), max_mem_bytes=64)
        for i in range(20):
            on_disk.push(e + i * x)
        assert not on_disk.fits_in_memory()

        reduced = Matrix.from_linear(2, 2, [x, 1, 2, y])
        rank = reduced.row_reduce(2)

        return [
            p.factor_square_free(),
            p.extended_gcd(q),
            p.resultant(q, x),
            Polynomial.groebner_basis([p, q]),
            r.apart(x),
            r.gcd(r),
            Integer.totient(10**12 + 39),
            Integer.solve_integer_relation([-32.0177, 3.1416, 2.7183], 1e-5, 100),
            m.inv(),
            m.det(),
            m.solve(b),
            m.solve_any(b),
            rank,
            e.cancel(),
            e.apart(x),
            e.together(),
            e.factor(),
            Expression.solve(x**2 - 4, [x]),
            Expression.load(e.save(), lambda name: name),
            pickle.loads(pickle.dumps(e)),
            stream.to_expression(),
            loaded.to_expression(),
            on_disk.to_expression(),
        ]

    expected = compute("main")
    results = run_threads(compute)
    for result in results:
        assert [str(item) for item in result] == [str(item) for item in expected]


@pytest.mark.skipif(
    not getattr(sys, "_is_gil_enabled", lambda: True)(),
    reason="concurrent use of one object raises on the free-threaded build",
)
def test_shared_mutable_objects_wait_with_the_gil(tmp_path):
    # With the GIL, threads that share an object run one after the other, as
    # these methods keep the GIL while the object is mutably borrowed.
    x, y = S("detach_shared_x", "detach_shared_y")
    e = ((x + y + 1) ** 6).expand()
    # a small memory buffer makes pushes sort and write to disk
    stream = TermStreamer(path=str(tmp_path), max_mem_bytes=64)
    m = Matrix.from_linear(2, 3, [x, 1, 2, y, 3, x + y])
    reduced = Matrix.from_linear(2, 3, [x, 1, 2, y, 3, x + y])
    reduced.row_reduce(3)

    def target(index):
        for _ in range(5):
            stream.push(e)
            stream.normalize()
            m.row_reduce(3)
            assert m == reduced

    run_threads(target)
    assert stream.to_expression() == (N_THREADS * 5 * e).expand()


def test_load_calls_conflict_function_without_the_gil(tmp_path):
    f, x = S("detach_conflict_f", "detach_conflict_x")
    path = tmp_path / "conflict.dat"
    f(x, 1).save(str(path))
    stream_path = tmp_path / "conflict_stream.dat"
    stream = TermStreamer()
    stream.push(f(x, 2))
    stream.save(str(stream_path))

    output = run_isolated(
        f"""
        from symbolica import Expression, S, TermStreamer

        S("detach_conflict_f", is_symmetric=True)
        renamed = []

        def rename(name):
            renamed.append(name)
            return name + "_new"

        print(Expression.load({str(path)!r}, rename))
        stream = TermStreamer()
        stream.load({str(stream_path)!r}, rename)
        print(stream.to_expression())
        print(renamed)
        """,
        "loading with a conflict function hangs",
    )
    assert "detach_conflict_f_new(detach_conflict_x,1)" in output
    assert "detach_conflict_f_new(detach_conflict_x,2)" in output


def test_other_threads_run_during_factorization():
    # The counter can only record a time between the start and the end of the
    # factorization if the factorization does not hold the GIL.
    n = (10**15 + 37) * (10**15 + 91)
    ticks = []
    done = threading.Event()

    def count():
        while not done.wait(0.001):
            ticks.append(time.perf_counter())

    counter = threading.Thread(target=count)
    counter.start()
    try:
        start = time.perf_counter()
        result = Integer.factor(n)
        end = time.perf_counter()
    finally:
        done.set()
        counter.join()
    assert result == [(10**15 + 37, 1), (10**15 + 91, 1)]
    # A thread switch right after start or right before end gives a tick or two.
    assert sum(start < t < end for t in ticks) > 5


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


def test_replace_with_parallel_held_transformer_does_not_hang():
    # The held right-hand sides run the Python callback on worker threads. This
    # used to deadlock because replace kept the GIL while it waited for them.
    output = run_isolated(
        """
        from symbolica import Replacement, S, T

        x, y, x_, f = S("detach_rep_x", "detach_rep_y", "detach_rep_x_", "detach_rep_f")
        held = x_.hold(T().map_terms(T().map(lambda e: e * 2), n_cores=2))
        e = f(x + y + 1)
        expected = 2 * x + 2 * y + 2
        assert e.replace(f(x_), held) == expected
        assert e.replace_multiple([Replacement(f(x_), held)]) == expected
        assert list(e.replace_iter(f(x_), held)) == [expected]

        # a restriction that returns a Condition with a parallel held transformer
        def doubles(m):
            return m.hold(T().map_terms(T().map(lambda e: e * 2), n_cores=2)).eq(expected)

        cond = x_.req(doubles)
        assert e.replace(f(x_), x_, cond) == x + y + 1
        assert len(list(e.match(f(x_), cond))) == 1
        print("done")
        """,
        "replacing with a parallel held transformer hangs",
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
