"""Run work in several processes with results in task order.

The module is generic and imports nothing of the package. Work goes to a pool of
spawned worker processes through ``map_ordered``; only the calling process
consumes the results, so it stays the only one that writes files.
"""

import multiprocessing
import os
from collections import deque
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import Future, ProcessPoolExecutor
from itertools import islice
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

MAX_CHUNK_SIZE = 16  # cap the chunk size
CHUNKS_PER_PROCESS = 4  # aim for this many chunks per process
IN_FLIGHT_PER_PROCESS = 2  # submit this many tasks per process


def resolve_processes(n_processes: int) -> int:
    """Return the number of processes for a requested count.

    Args:
        n_processes: Requested count; 0 stands for all usable CPUs.

    Returns:
        The number of usable CPUs (at least 1) for 0, else ``n_processes``.
        The count of usable CPUs is ``os.sched_getaffinity(0)`` where it exists,
        which respects ``taskset`` and cgroup limits, else ``os.cpu_count()``.

    Raises:
        ValueError: If ``n_processes`` is negative.
    """
    if n_processes < 0:
        raise ValueError(f"n_processes must not be negative, got {n_processes}")
    if n_processes > 0:
        return n_processes
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return os.cpu_count() or 1


def auto_chunk_size(n_rows: int, n_processes: int, block_rows: int) -> int:
    """Return the chunk size, the number of rows per chunk.

    Args:
        n_rows: Number of rows of the split.
        n_processes: Number of processes.
        block_rows: Number of rows per written block.

    Returns:
        1 for one process, else ``n_rows // (CHUNKS_PER_PROCESS * n_processes)``
        clamped to ``[1, min(block_rows, MAX_CHUNK_SIZE)]``. The floor gives at
        least ``CHUNKS_PER_PROCESS * n_processes`` chunks whenever ``n_rows`` is
        at least that large.
    """
    if n_processes <= 1:
        return 1
    size = n_rows // (CHUNKS_PER_PROCESS * n_processes)
    return max(1, min(size, block_rows, MAX_CHUNK_SIZE))


def map_ordered(
    func: Callable[[T], R], tasks: Iterable[T], n_processes_used: int
) -> Generator[R, None, None]:
    """Yield ``func(task)`` for every task, in the order of the tasks.

    With one process, ``func`` runs lazily in the calling process, with no pool
    and no pickling. With more, it runs in a ``ProcessPoolExecutor`` of spawned
    workers that keeps at most ``IN_FLIGHT_PER_PROCESS * n_processes_used``
    tasks submitted. After taking the oldest result, the generator submits the
    next task first and yields the result afterwards, so the pool stays busy
    while the consumer works and at most that window plus one tasks are pulled
    from ``tasks`` and not yet consumed. A ``finally`` shuts the pool down with
    ``cancel_futures=True``, so an exception in the consumer, an early ``break``,
    or ``GeneratorExit`` cancels queued tasks and leaves no orphans; tasks
    already running finish first.

    ``func`` must be a module-level function, and tasks and results must pickle.

    Args:
        func: Function applied to every task.
        tasks: Tasks, consumed lazily.
        n_processes_used: Number of processes, at least 1.

    Yields:
        The results in task order.

    Raises:
        Exception: Any exception of ``func``, re-raised at the position of its
            task.
    """
    if n_processes_used == 1:
        for task in tasks:
            yield func(task)
        return

    window = IN_FLIGHT_PER_PROCESS * n_processes_used
    iterator = iter(tasks)
    pending: deque[Future[R]] = deque()
    executor = ProcessPoolExecutor(
        n_processes_used, mp_context=multiprocessing.get_context("spawn")
    )
    try:
        pending.extend(executor.submit(func, task) for task in islice(iterator, window))
        while pending:
            result = pending.popleft().result()
            # refill before the yield, so the pool stays full
            pending.extend(executor.submit(func, task) for task in islice(iterator, 1))
            yield result
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
