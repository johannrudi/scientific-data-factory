"""Tests for the process-pool helper."""

import math
import os
import time
from collections.abc import Iterator
from contextlib import closing

import pytest

from scientific_data_factory.parallel import (
    CHUNKS_PER_PROCESS,
    IN_FLIGHT_PER_PROCESS,
    MAX_CHUNK_SIZE,
    auto_chunk_size,
    map_ordered,
    resolve_processes,
)

N_PROCESSES = 2
WINDOW = IN_FLIGHT_PER_PROCESS * N_PROCESSES


def sleep_and_report(task: tuple[int, float]) -> tuple[int, int]:
    """Sleep and return the task index and the process id.

    Args:
        task: Index and seconds to sleep.

    Returns:
        The index and ``os.getpid()``.
    """
    index, seconds = task
    time.sleep(seconds)
    return index, os.getpid()


def square(value: int) -> int:
    """Return the square of a number.

    Args:
        value: Number to square.

    Returns:
        The square.
    """
    return value * value


def fail_on_three(value: int) -> int:
    """Return the value, or raise for 3.

    Args:
        value: Number to return.

    Returns:
        The value.

    Raises:
        ValueError: If the value is 3.
    """
    if value == 3:
        raise ValueError("value three is bad")
    return value


class CountingTasks:
    """Iterator over ``range(n)`` that counts the tasks pulled from it."""

    def __init__(self, n: int) -> None:
        """Create the iterator.

        Args:
            n: Number of tasks.
        """
        self.n = n
        self.pulled = 0

    def __iter__(self) -> Iterator[int]:
        """Yield the tasks and count each one."""
        for i in range(self.n):
            self.pulled += 1
            yield i


def test_resolve_processes() -> None:
    """Check that 0 gives the number of usable CPUs, a positive value is unchanged, and a negative raises."""
    assert 1 <= resolve_processes(0) <= (os.cpu_count() or 1)
    assert resolve_processes(5) == 5
    with pytest.raises(ValueError, match="negative"):
        resolve_processes(-1)


def test_auto_chunk_size() -> None:
    """Check the chunk size bounds and at least CHUNKS_PER_PROCESS chunks per process."""
    assert auto_chunk_size(20000, 1, 256) == 1
    for n in (2, 4, 8, 16):
        for n_rows in (*range(CHUNKS_PER_PROCESS * n, 501), 2000, 20000):
            size = auto_chunk_size(n_rows, n, 256)
            assert 1 <= size <= min(256, MAX_CHUNK_SIZE)
            assert math.ceil(n_rows / size) >= CHUNKS_PER_PROCESS * n
    assert auto_chunk_size(20000, 4, 3) == 3


def test_map_ordered_serial_runs_in_process() -> None:
    """Check that one process runs the function in the current process, without pickling."""
    results = list(map_ordered(sleep_and_report, [(0, 0.0), (1, 0.0)], 1))
    assert results == [(0, os.getpid()), (1, os.getpid())]
    # pass a lambda, which does not pickle, to fail if the serial path uses a pool
    assert list(map_ordered(lambda x: x + 1, [1, 2], 1)) == [2, 3]


def test_map_ordered_keeps_order_across_processes() -> None:
    """Check that results keep the task order although a later task finishes first."""
    tasks = [(0, 3.0)] + [(i, 0.05) for i in range(1, 6)]
    results = list(map_ordered(sleep_and_report, tasks, N_PROCESSES))
    assert [index for index, _ in results] == list(range(6))
    pids = {pid for _, pid in results}
    assert len(pids) > 1
    assert os.getpid() not in pids


def test_map_ordered_bounds_tasks_in_flight() -> None:
    """Check that at most the window plus one tasks are pulled before the first result."""
    tasks = CountingTasks(50)
    with closing(map_ordered(square, tasks, N_PROCESSES)) as results:
        assert next(results) == 0
        # expect a full window plus the refill before the first yield
        assert tasks.pulled == WINDOW + 1
        assert tasks.pulled <= WINDOW + 1
        assert list(results) == [i * i for i in range(1, 50)]
    assert tasks.pulled == 50


def test_map_ordered_propagates_worker_exception() -> None:
    """Check that a worker ValueError re-raises in the parent with its message."""
    results = map_ordered(fail_on_three, range(6), N_PROCESSES)
    assert next(results) == 0
    with pytest.raises(ValueError, match="value three is bad"):
        list(results)


def test_map_ordered_closes_early() -> None:
    """Check that leaving the loop after the first result does not hang or pull more tasks."""
    tasks = CountingTasks(100)
    with closing(map_ordered(square, tasks, N_PROCESSES)) as results:
        for result in results:
            assert result == 0
            break
    assert tasks.pulled <= WINDOW + 1
