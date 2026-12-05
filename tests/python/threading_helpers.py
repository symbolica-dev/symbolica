"""Helpers for the tests that call Symbolica from several threads."""

import contextlib
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from symbolica import is_licensed

# Without a license, Symbolica runs in a single thread of a single process per
# user, so it rejects other threads and processes started by the tests.
requires_license = pytest.mark.skipif(
    not is_licensed(),
    reason="unlicensed Symbolica rejects other threads and processes",
)

THREAD_TIMEOUT = 120


def run_threads(target, n_threads):
    """Run `target(index)` on `n_threads` threads and return the results."""
    results = [None] * n_threads
    errors = []

    def worker(index):
        try:
            results[index] = target(index)
        except BaseException as error:  # also catch PanicException
            errors.append(error)

    threads = [
        threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n_threads)
    ]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + THREAD_TIMEOUT
    for thread in threads:
        thread.join(max(deadline - time.monotonic(), 0))
    assert not any(thread.is_alive() for thread in threads), "a thread hangs"
    assert errors == []
    return results


def run_isolated(source, failure):
    """Run `source` in a new Python process, which fails the test if it hangs.

    Use it for calls that deadlock while holding the GIL when they regress, as
    such a deadlock would otherwise hang the whole test session.
    """
    try:
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(source)],
            capture_output=True,
            text=True,
            timeout=THREAD_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(failure)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def assert_runs_without_the_gil(call, min_seconds=0.2):
    """Repeat `call` for at least `min_seconds` and check that another Python thread
    keeps running during the calls, which it can only do if `call` releases the GIL.

    A call should take a few milliseconds at least."""
    ticks = []
    done = threading.Event()

    def count():
        # Event.wait has a coarse timeout on the free-threaded build, so sleep.
        while not done.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.0001)

    calls = []
    counter = threading.Thread(target=count)
    counter.start()
    try:
        total = 0.0
        while total < min_seconds:
            start = time.perf_counter()
            call()
            end = time.perf_counter()
            calls.append((start, end))
            total += end - start
    finally:
        done.set()
        counter.join()
    # The counter ticks every 0.1 ms or so while it can run. If the calls hold the
    # GIL, it only runs when Python switches threads around a call or when a call
    # runs Python code, which gives far fewer ticks.
    inside = sum(any(start < t < end for start, end in calls) for t in ticks)
    assert inside > 500 * total, f"{inside} ticks during {len(calls)} calls in {total:.3f} s"


@contextlib.contextmanager
def busy_python_thread():
    """Run a CPU-bound Python thread, which takes the GIL whenever another thread
    releases it, until the context exits."""
    stop = []

    def spin():
        n = 0
        while not stop:
            n += 1

    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    time.sleep(0.05)
    try:
        yield
    finally:
        stop.append(True)
        thread.join()


def total_time(call, repeat=5):
    """Return the time in seconds of `repeat` calls of `call`.

    Not the shortest time, as how long a thread waits for the GIL varies a lot."""
    start = time.perf_counter()
    for _ in range(repeat):
        call()
    return time.perf_counter() - start
