# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Process pool for the work that runs in several processes.

The ``states`` stage and the emcee and reddemcee samplers use ``process_pool``.
The functions given to the pool must be module-level functions with picklable
arguments and results, because spawned workers import them afresh.
"""

import multiprocessing
from collections.abc import Generator
from contextlib import contextmanager
from multiprocessing.pool import Pool


@contextmanager
def process_pool(n_processes: int) -> Generator[Pool | None]:
    """Yield a spawned process pool, or ``None`` for a single process.

    The pool uses ``multiprocessing.get_context("spawn")``, so the work is
    pickled into fresh processes. It is terminated on exit, so an exception or
    Ctrl+C stops the workers at once. A worker killed from outside (for example
    by the out-of-memory killer) is replaced, but its task never returns, so a
    caller waiting on that result hangs.

    Args:
        n_processes: Number of processes.

    Yields:
        A pool of ``n_processes`` processes for ``n_processes > 1``, else ``None``.
    """
    if n_processes <= 1:
        yield None
        return
    with multiprocessing.get_context("spawn").Pool(n_processes) as pool:
        yield pool
