"""Heavy calls release the GIL, so other Python threads can run meanwhile."""

import pickle

from threading_helpers import (
    assert_runs_without_the_gil,
    busy_python_thread,
    requires_license,
    run_isolated,
    total_time,
)
from threading_helpers import run_threads as run_threads_n

from symbolica import (
    Expression,
    Graph,
    HalfEdge,
    Integer,
    Matrix,
    Polynomial,
    Replacement,
    S,
    TermStreamer,
    Transformer,
)

N_THREADS = 4


def run_threads(target):
    return run_threads_n(target, N_THREADS)


@requires_license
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


@requires_license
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


@requires_license
def test_shared_mutable_objects_wait(tmp_path):
    # Threads that share a term streamer or change a matrix in place wait for each
    # other, with or without the GIL, instead of raising that it is already borrowed.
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

    run_threads(target)
    assert m == reduced
    assert stream.to_expression() == (N_THREADS * 5 * e).expand()


@requires_license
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
    n = (10**15 + 37) * (10**15 + 91)
    assert Integer.factor(n) == [(10**15 + 37, 1), (10**15 + 91, 1)]
    assert_runs_without_the_gil(lambda: Integer.factor(n))


def test_heavy_calls_run_without_the_gil():
    x, y, z = S("detach_gil_x", "detach_gil_y", "detach_gil_z")
    e = ((x + y + z + 1) ** 12 * (x - y + 2) ** 10 * (x * y * z + 3) ** 4).expand()
    p = e.to_polynomial()
    q = ((x + y + z + 1) ** 12 * (x + z + 5) ** 12).expand().to_polynomial()
    m = Matrix.from_linear(
        7, 7, [x + (i * 7 + j * 3) % 11 * y + (i * i + j) % 5 * z for i in range(7) for j in range(7)]
    )
    assert_runs_without_the_gil(e.factor)
    assert_runs_without_the_gil(lambda: p.gcd(q))
    assert_runs_without_the_gil(m.inv)


@requires_license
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


@requires_license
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


def test_replace_with_python_callbacks_is_fast_while_another_thread_is_busy():
    # A replacement that released the GIL had to take it back from the busy thread
    # for every call of a Python callback, which made it about 1000 times slower.
    x, a_, f = S("detach_busy_x", "detach_busy_a_", "detach_busy_f")
    e = Expression.num(0)
    for i in range(1000):
        e += f(i) * x ** (i % 7)
    cond = a_.req(lambda m: True)
    expected = e.replace(f(a_), 2 * a_)

    calls = [
        lambda: e.replace(f(a_), 2 * a_, cond),
        lambda: e.replace(f(a_), lambda m: 2 * m[a_]),
        lambda: e.replace_multiple([Replacement(f(a_), 2 * a_, cond)]),
    ]
    for call in calls:
        assert call() == expected

    with busy_python_thread():
        times = [total_time(call) for call in calls]
    assert all(t < 0.5 for t in times), times


@requires_license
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


@requires_license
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
