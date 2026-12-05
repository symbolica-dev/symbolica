"""Threads that use the same TermStreamer or Matrix wait for each other.

Methods of these objects release the GIL while they hold the object. A second thread
that uses the same object must then wait for the first, as it did when the GIL
serialized the calls, instead of raising "Already borrowed".
"""

import copy
import subprocess
import sys
import textwrap
import threading

import pytest

from symbolica import Matrix, S, TermStreamer, Transformer

N_THREADS = 4


def run_threads(target, n_threads=N_THREADS):
    """Run `target(index)` on several threads that start at the same time."""
    results = [None] * n_threads
    errors = []
    barrier = threading.Barrier(n_threads)

    def worker(index):
        try:
            barrier.wait()
            results[index] = target(index)
        except BaseException as error:  # also catch PanicException
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    return results


def run_isolated(source, failure, timeout=120):
    """Run `source` in a new interpreter, so that a deadlock fails the test."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(source)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(failure)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def terms(index, x, y):
    # terms overlap between threads, so that normalizing fuses them
    return [(i % 7 + 1) * x ** (i % 11) * y ** (index % 3) for i in range(60)]


@pytest.mark.parametrize("max_mem_bytes", [None, 256])
def test_concurrent_push_and_normalize(tmp_path, max_mem_bytes):
    x, y = S("wait_push_x", "wait_push_y")

    def fill(stream, index):
        for i, term in enumerate(terms(index, x, y)):
            stream.push(term)
            if i % 20 == 19:
                stream.normalize()
                stream.get_num_terms()
                stream.fits_in_memory()

    expected = TermStreamer(path=str(tmp_path), max_mem_bytes=max_mem_bytes)
    for index in range(N_THREADS):
        fill(expected, index)

    shared = TermStreamer(path=str(tmp_path), max_mem_bytes=max_mem_bytes)
    run_threads(lambda index: fill(shared, index))

    if max_mem_bytes is not None:
        assert not shared.fits_in_memory()
    assert shared.to_expression() == expected.to_expression()
    assert shared.get_num_terms() == expected.get_num_terms()


def test_concurrent_map_save_and_push(tmp_path):
    x, y = S("wait_map_x", "wait_map_y")
    stream = TermStreamer(path=str(tmp_path), n_cores=2)
    for term in terms(0, x, y):
        stream.push(term)
    expected = stream.to_expression()

    def work(index):
        out = []
        for i in range(5):
            if index == 0:
                # change the stream without changing its terms
                stream.normalize()
                stream.__iadd__(TermStreamer())
            mapped = stream.map(Transformer().map(lambda t: t * 2))
            single = stream.map_single_thread(Transformer().expand())
            path = tmp_path / f"wait_{index}_{i}.dat"
            stream.save(str(path))
            loaded = TermStreamer()
            loaded.load(str(path))
            out.append((mapped.to_expression(), single.to_expression(), loaded.to_expression()))
        return out

    for result in run_threads(work):
        for mapped, single, loaded in result:
            assert mapped == (2 * expected).expand()
            assert single == expected
            assert loaded == expected
    assert stream.to_expression() == expected


def test_add_in_both_orders():
    x = S("wait_add_x")
    a = TermStreamer()
    b = TermStreamer()
    a.push(x)
    b.push(2 * x)

    def work(index):
        sums = []
        for _ in range(50):
            sums.append((a + b if index % 2 == 0 else b + a).to_expression())
        return sums

    for sums in run_threads(work):
        assert all(s == 3 * x for s in sums)


def test_add_and_iadd_with_itself():
    x, y = S("wait_self_x", "wait_self_y")
    a = TermStreamer()
    a.push(x)
    a.push(y)
    assert (a + a).to_expression() == 2 * x + 2 * y
    assert a.to_expression() == x + y

    a += a
    assert a.get_num_terms() == 4
    assert a.to_expression() == 2 * x + 2 * y


def test_concurrent_iadd_into_one_stream():
    x = S("wait_iadd_x")
    total = TermStreamer()

    def work(index):
        for i in range(20):
            part = TermStreamer()
            part.push(x**i)
            total.__iadd__(part)

    run_threads(work)
    assert total.to_expression() == (N_THREADS * sum(x**i for i in range(20))).expand()


def test_stream_used_from_its_own_callback_raises():
    output = run_isolated(
        """
        from symbolica import S, TermStreamer, Transformer

        x = S("wait_reentrant_x")
        for n_cores in [1, 4]:
            stream = TermStreamer(n_cores=n_cores)
            for i in range(10):
                stream.push(x**i)

            def callback(t):
                stream.get_num_terms()
                return t

            for mapper in [stream.map, stream.map_single_thread]:
                try:
                    mapper(Transformer().map(callback))
                except BaseException as error:  # PanicException
                    assert "own operations" in str(error), error
                else:
                    raise AssertionError("no error")

            # the stream is still usable
            stream.push(x**20)
            assert stream.get_num_terms() == 11
        print("ok")
        """,
        "using a term streamer from its own map callback hangs",
    )
    assert output.strip() == "ok"


def test_python_callback_while_another_thread_waits():
    # A thread waiting for the term streamer must not hold the GIL, as the Python
    # callbacks of the map that holds it need the GIL.
    output = run_isolated(
        """
        import threading
        import time
        from symbolica import S, TermStreamer, Transformer

        x = S("wait_callback_x")
        stream = TermStreamer(n_cores=4)
        for i in range(200):
            stream.push(x**i)

        started = threading.Event()

        def slow(t):
            started.set()
            time.sleep(0.001)
            return t * 2

        errors = []

        def other():
            try:
                started.wait()
                for _ in range(20):
                    stream.push(x)
                    stream.get_num_terms()
                    stream.normalize()
            except BaseException as error:
                errors.append(error)

        for _ in range(2):
            started.clear()
            thread = threading.Thread(target=other)
            thread.start()
            mapped = stream.map(Transformer().map(slow))
            mapped_single = stream.map_single_thread(Transformer().map(slow))
            thread.join()
            assert errors == [], errors
            assert mapped.get_num_terms() >= 200
            assert mapped_single.get_num_terms() >= 200
        print("ok")
        """,
        "a thread waiting for a term streamer deadlocks against a Python callback",
    )
    assert output.strip() == "ok"


def matrix_entries(x, y, n):
    # a Vandermonde matrix in x + i plus y on the diagonal, which is not singular
    return [(x + i) ** j + (y if i == j else 0) for i in range(n) for j in range(n)]


def test_concurrent_row_reduce():
    x, y = S("wait_rr_x", "wait_rr_y")
    n = 5
    expected = Matrix.from_linear(n, n, matrix_entries(x, y, n))
    expected_rank = expected.row_reduce(n)

    shared = Matrix.from_linear(n, n, matrix_entries(x, y, n))
    ranks = run_threads(lambda index: shared.row_reduce(n))

    assert expected_rank == n
    assert ranks == [expected_rank] * N_THREADS
    assert shared == expected


def test_reads_and_swaps_during_row_reduce():
    x, y = S("wait_rr_read_x", "wait_rr_read_y")
    n = 5
    m = Matrix.from_linear(n, n, matrix_entries(x, y, n))

    def work(index):
        for _ in range(10):
            if index == 0:
                m.row_reduce(n)
            elif index == 1:
                m.swap_rows(0, 1)
                m.swap_cols(0, 1)
            else:
                m.det()
                m.inv()
                m.solve(Matrix.vec([1] * n))
                m.map(lambda e: e * e)
                m.transpose()
                copy.copy(m)
                str(m)
                m[0, 0]
                m + m

    run_threads(work)
    assert m.nrows() == n


def test_matrix_changed_from_its_own_map_callback():
    output = run_isolated(
        """
        from symbolica import Matrix, S

        x = S("wait_mat_callback_x")
        m = Matrix.from_linear(2, 2, [x, 1, 2, x])

        def callback(e):
            m.swap_rows(0, 1)
            return e

        m.map(callback)
        m.map(lambda e: (m.row_reduce(2), e)[1])
        print("ok")
        """,
        "changing a matrix from its own map callback hangs",
    )
    assert output.strip() == "ok"


def test_add_while_callback_uses_the_other_stream():
    # A thread that adds two term streamers must not hold one while it waits for the
    # other, as the operation that holds the other may run a callback that uses the
    # first.
    output = run_isolated(
        """
        import threading
        import time
        from symbolica import S, TermStreamer, Transformer

        x = S("wait_pair_x")
        for add in ["iadd", "add"]:
            for low_dst in [True, False]:
                a, b = TermStreamer(n_cores=1), TermStreamer(n_cores=1)
                src, dst = (a, b) if (id(b) < id(a)) == low_dst else (b, a)
                for i in range(3):
                    src.push(x**i)

                started = threading.Event()
                errors = []

                def callback(t):
                    started.set()
                    time.sleep(0.1)
                    dst.push(t)
                    return t

                def mapper():
                    try:
                        src.map(Transformer().map(callback))
                    except BaseException as error:
                        errors.append(error)

                def adder():
                    try:
                        started.wait()
                        if add == "iadd":
                            dst.__iadd__(src)
                        else:
                            dst + src
                    except BaseException as error:
                        errors.append(error)

                threads = [threading.Thread(target=mapper), threading.Thread(target=adder)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                assert errors == [], errors
        print("ok")
        """,
        "adding term streamers deadlocks against a callback that uses one of them",
        timeout=60,
    )
    assert output.strip() == "ok"


def test_matrix_changed_from_its_own_print_callback():
    # Printing a matrix calls the print functions of symbols, which may change the
    # matrix in place, so printing must not hold the matrix.
    output = run_isolated(
        """
        from symbolica import Matrix, S

        calls = []

        def print_f(e, **kwargs):
            calls.append(1)
            m.swap_rows(0, 1)
            return None

        f = S("wait_print_f", print=print_f)
        x = S("wait_print_x")
        m = Matrix.from_linear(2, 2, [f(x), 1, 2, f(x)])

        class Pretty:
            def text(self, text):
                pass

        formatters = [
            str,
            repr,
            lambda m: m.format(),
            lambda m: m.format_plain(),
            lambda m: m.to_latex(),
            lambda m: m._repr_latex_(),
            lambda m: m._repr_html_(),
            lambda m: m._repr_pretty_(Pretty(), False),
            lambda m: str(m.formatted(mathml=False)),
            lambda m: m.formatted()._repr_mimebundle_(),
            lambda m: m._repr_mimebundle_(),
        ]
        for i, formatter in enumerate(formatters):
            calls.clear()
            formatter(m)
            assert calls, i
        print("ok")
        """,
        "changing a matrix from a print function of a symbol hangs",
        timeout=60,
    )
    assert output.strip() == "ok"
