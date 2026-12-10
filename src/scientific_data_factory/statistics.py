# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Interface of the summary statistics of the states."""

from abc import abstractmethod

import numpy as np

from scientific_data_factory.frozen import Frozen
from scientific_data_factory.grid import Grid


class Statistics(Frozen):
    """Summary statistics of the states of one row."""

    @property
    @abstractmethod
    def names(self) -> tuple[str, ...]:
        """Names of the statistics."""

    @property
    def n_stats(self) -> int:
        """Number of statistics."""
        return len(self.names)

    @abstractmethod
    def compute(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Map the states of one row to a statistics vector.

        Args:
            state: States of shape ``(n_state_vars, *grid.shape)``.
            grid: Grid of the states.

        Returns:
            Statistics of shape ``(n_stats,)``.
        """
