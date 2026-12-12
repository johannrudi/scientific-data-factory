# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Dataset summary computed block by block while an array is written."""

import math
from typing import Any

import numpy as np

from scientific_data_factory.variable import VariableLayout


class SummaryAccumulator:
    """Accumulate mean, std, min, max, count_nan per variable, block by block.

    A block is a stack of flat vectors in the variable layout: its trailing axes hold
    ``flat_size`` entries, e.g. ``(rows, flat_size)`` for ``params``,
    ``(rows, n_state_vars, n_points)`` for ``states`` with one
    ``Variable(name, model.grid)`` per state, or ``(steps, chains, flat_size)``
    for a chain. Each variable is pooled over its elements and the leading axes.

    Each block is cast to float64 and merged into the running state with
    Chan's formula, so no second pass over the data is needed. ``count_nan``
    counts every non-finite value (``NaN``, ``+inf``, ``-inf``); ``mean``,
    ``std``, ``min``, and ``max`` are over the finite values only. ``std`` is
    the population standard deviation (``ddof=0``), as ``numpy.std``.

    Attributes:
        variable_layout: The variables, one summary entry each.
    """

    def __init__(self, variable_layout: VariableLayout) -> None:
        """Create an empty accumulator.

        Args:
            variable_layout: The variables, one summary entry each.
        """
        n = len(variable_layout.variables)
        self.variable_layout = variable_layout
        self._count = np.zeros(n, dtype=np.float64)
        self._mean = np.zeros(n, dtype=np.float64)
        self._m2 = np.zeros(n, dtype=np.float64)
        self._min = np.full(n, np.inf, dtype=np.float64)
        self._max = np.full(n, -np.inf, dtype=np.float64)
        self._count_nan = np.zeros(n, dtype=np.int64)

    def update(self, block: np.ndarray) -> None:
        """Merge a block into the running summary.

        Args:
            block: Flat vectors of the variable layout, shape ``(rows, ..., *trailing)``
                where the trailing axes hold ``flat_size`` entries. A block
                without rows changes nothing.

        Raises:
            ValueError: If no trailing axes after the first hold exactly
                ``flat_size`` entries.
        """
        flat_size = self.variable_layout.flat_size
        trailing = [math.prod(block.shape[k:]) for k in range(1, block.ndim)]
        if flat_size not in trailing:
            raise ValueError(
                f"block of shape {block.shape} has no trailing axes of "
                f"{flat_size} values"
            )
        x = np.asarray(block, dtype=np.float64).reshape(-1, flat_size)
        if x.shape[0] == 0:
            return
        # pool each variable over its elements
        for k, s in enumerate(self.variable_layout.slices.values()):
            self._merge(k, x[:, s].reshape(-1))

    def _merge(self, k: int, x: np.ndarray) -> None:
        """Merge values into the running state of one variable.

        Args:
            k: Index of the variable.
            x: Values, shape ``(n,)``.
        """
        finite = np.isfinite(x)
        self._count_nan[k] += np.count_nonzero(~finite)
        n_b = float(np.count_nonzero(finite))
        if n_b == 0:
            return
        mean_b = np.sum(x, where=finite) / n_b
        m2_b = np.sum((x - mean_b) ** 2, where=finite)
        self._min[k] = min(self._min[k], np.min(x, where=finite, initial=np.inf))
        self._max[k] = max(self._max[k], np.max(x, where=finite, initial=-np.inf))
        # merge with chan's formula
        n_a = self._count[k]
        n = n_a + n_b
        delta = mean_b - self._mean[k]
        self._mean[k] += delta * n_b / n
        self._m2[k] += m2_b + delta**2 * n_a * n_b / n
        self._count[k] = n

    def result(self) -> dict[str, Any]:
        """Return the summary without changing the state.

        Returns:
            Dict with keys ``mean``, ``std``, ``min``, ``max`` (lists of
            ``float``, ``None`` for a variable without finite values) and
            ``count_nan`` (list of ``int``), one entry per variable in layout
            order, aligned with the sidecar's top-level ``columns``.
        """
        has = self._count > 0
        std = np.sqrt(
            np.divide(self._m2, self._count, out=np.zeros_like(self._m2), where=has)
        )

        def values(array: np.ndarray) -> list[float | None]:
            """Return Python floats, ``None`` for variables without finite values."""
            return [float(v) if h else None for v, h in zip(array, has, strict=True)]

        return {
            "mean": values(self._mean),
            "std": values(std),
            "min": values(self._min),
            "max": values(self._max),
            "count_nan": [int(c) for c in self._count_nan],
        }
