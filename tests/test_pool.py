# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the process pool helper."""

import multiprocessing
import os
import time

import pytest

from scientific_data_factory.pool import process_pool

MARKER = "imported"


def report(_: int) -> tuple[int, str]:
    """Return the process id and ``MARKER`` as the worker sees it.

    Args:
        _: Ignored task.

    Returns:
        ``os.getpid()`` and ``MARKER``.
    """
    return os.getpid(), MARKER


def sleep_long(_: int) -> None:
    """Sleep far longer than any test may take.

    Args:
        _: Ignored task.
    """
    time.sleep(60)


def test_single_process_yields_none() -> None:
    """Check that one process yields no pool."""
    with process_pool(1) as pool:
        assert pool is None


def test_workers_are_spawned(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that two processes run the work in fresh worker processes that import the module anew."""
    monkeypatch.setattr(f"{__name__}.MARKER", "changed in the parent")
    with process_pool(2) as pool:
        assert pool is not None
        results = pool.map(report, range(4))
    assert all(pid != os.getpid() for pid, _ in results)
    # a forked worker would see the changed value
    assert {marker for _, marker in results} == {"imported"}


def test_exit_terminates_workers() -> None:
    """Check that an exception inside the block stops running workers at once."""
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="leave"):
        with process_pool(2) as pool:
            assert pool is not None
            pool.map_async(sleep_long, range(2))
            raise RuntimeError("leave the block")
    assert time.monotonic() - start < 20
    assert multiprocessing.active_children() == []
