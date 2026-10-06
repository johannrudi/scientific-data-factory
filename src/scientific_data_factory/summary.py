"""Dataset summary computed block by block while an array is written."""

from collections.abc import Sequence
from typing import Any

import numpy as np


class SummaryAccumulator:
    """Accumulate mean, std, min, max, count_nan per column, block by block.

    Each block is cast to float64 and merged into the running state with
    Chan's formula, so no second pass over the data is needed. ``count_nan``
    counts every non-finite value (``NaN``, ``+inf``, ``-inf``); ``mean``,
    ``std``, ``min``, and ``max`` are over the finite values only. ``std`` is
    the population standard deviation (``ddof=0``), as ``numpy.std``.

    Attributes:
        n_columns: Number of columns, the length of the block axis that is not pooled.
        axis_pool: Block axes pooled into each column, e.g. ``(0,)`` for
            ``(rows, n_columns)`` blocks and ``(0, 2)`` for
            ``(rows, n_state_vars, Nt)`` blocks.
    """

    def __init__(self, n_columns: int, axis_pool: tuple[int, ...]) -> None:
        """Create an empty accumulator.

        Args:
            n_columns: Number of columns.
            axis_pool: Block axes pooled into each column.

        Raises:
            ValueError: If ``n_columns < 1``, ``axis_pool`` is empty or has
                duplicates, or it does not leave exactly one column axis.
        """
        if n_columns < 1:
            raise ValueError(f"n_columns must be at least 1, got {n_columns}")
        if not axis_pool:
            raise ValueError("axis_pool must not be empty")
        if len(set(axis_pool)) != len(axis_pool):
            raise ValueError(f"axis_pool has duplicates: {axis_pool}")
        ndim = len(axis_pool) + 1
        rest = sorted(set(range(ndim)) - set(axis_pool))
        if len(rest) != 1:
            raise ValueError(
                f"axis_pool {axis_pool} does not leave one column axis of {ndim}"
            )
        self.n_columns = n_columns
        self.axis_pool = axis_pool
        self._ndim = ndim
        self._column_axis = rest[0]
        self._count = np.zeros(n_columns, dtype=np.float64)
        self._mean = np.zeros(n_columns, dtype=np.float64)
        self._m2 = np.zeros(n_columns, dtype=np.float64)
        self._min = np.full(n_columns, np.inf, dtype=np.float64)
        self._max = np.full(n_columns, -np.inf, dtype=np.float64)
        self._count_nan = np.zeros(n_columns, dtype=np.int64)

    def update(self, block: np.ndarray) -> None:
        """Merge a block into the running summary.

        Args:
            block: Data with ``len(axis_pool) + 1`` axes; the axis not in
                ``axis_pool`` has length ``n_columns``. A block without rows
                changes nothing.

        Raises:
            ValueError: If the block has the wrong number of axes or the column
                axis has the wrong length.
        """
        if block.ndim != self._ndim:
            raise ValueError(f"block has {block.ndim} axes, expected {self._ndim}")
        axis = self._column_axis
        if block.shape[axis] != self.n_columns:
            raise ValueError(
                f"block has {block.shape[axis]} columns on axis {axis}, "
                f"expected {self.n_columns}"
            )
        # flatten the pooled axes into rows of columns
        x = np.moveaxis(np.asarray(block, dtype=np.float64), axis, -1)
        x = x.reshape(-1, self.n_columns)
        if x.shape[0] == 0:
            return
        finite = np.isfinite(x)
        self._count_nan += np.count_nonzero(~finite, axis=0)
        n_b = np.count_nonzero(finite, axis=0).astype(np.float64)
        has = n_b > 0
        total = np.sum(x, axis=0, where=finite)
        mean_b = np.divide(total, n_b, out=np.zeros_like(n_b), where=has)
        m2_b = np.sum((x - mean_b) ** 2, axis=0, where=finite)
        self._min = np.minimum(
            self._min, np.min(x, axis=0, where=finite, initial=np.inf)
        )
        self._max = np.maximum(
            self._max, np.max(x, axis=0, where=finite, initial=-np.inf)
        )
        # merge with chan's formula
        n_a = self._count
        n = n_a + n_b
        nonzero = n > 0
        delta = mean_b - self._mean
        self._mean = self._mean + np.divide(
            delta * n_b, n, out=np.zeros_like(n), where=nonzero
        )
        self._m2 = (
            self._m2
            + m2_b
            + np.divide(delta**2 * n_a * n_b, n, out=np.zeros_like(n), where=nonzero)
        )
        self._count = n

    def result(self, columns: Sequence[str]) -> dict[str, Any]:
        """Return the summary without changing the state.

        Args:
            columns: Column names, one per column.

        Returns:
            Dict with keys ``columns``, ``mean``, ``std``, ``min``, ``max``
            (lists of ``float``, ``None`` for a column without finite values)
            and ``count_nan`` (list of ``int``).

        Raises:
            ValueError: If ``len(columns) != n_columns``.
        """
        if len(columns) != self.n_columns:
            raise ValueError(
                f"got {len(columns)} column names, expected {self.n_columns}"
            )
        has = self._count > 0
        std = np.sqrt(
            np.divide(self._m2, self._count, out=np.zeros_like(self._m2), where=has)
        )

        def values(array: np.ndarray) -> list[float | None]:
            """Return Python floats, ``None`` for columns without finite values."""
            return [float(v) if h else None for v, h in zip(array, has, strict=True)]

        return {
            "columns": list(columns),
            "mean": values(self._mean),
            "std": values(std),
            "min": values(self._min),
            "max": values(self._max),
            "count_nan": [int(c) for c in self._count_nan],
        }
