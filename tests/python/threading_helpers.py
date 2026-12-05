"""Helpers for the tests that call Symbolica from several threads."""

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

