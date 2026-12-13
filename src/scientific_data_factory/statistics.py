# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Interface of the summary statistics of the states."""

from abc import abstractmethod

import numpy as np

from scientific_data_factory.components import Component
from scientific_data_factory.grid import Grid
from scientific_data_factory.variable import Variable


class Statistics(Component):
    """Summary statistics of the states of one row."""

    @property
    @abstractmethod
    def names(self) -> tuple[str, ...]:
        """Names of the statistics."""

    @property
    def variables(self) -> tuple[Variable, ...]:
        """One scalar variable per statistic, in the order of `names`."""
        return tuple(Variable(n) for n in self.names)

    @property
    def n_stats(self) -> int:
        """Number of statistics."""
        return len(self.names)

    @abstractmethod
    def summarize(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Map the states of one row to a statistics vector.

        Args:
            state: States of shape ``(n_state_vars, *grid.shape)``.
            grid: Grid of the states, the model's grid.

        Returns:
            Statistics of shape ``(n_stats,)``.
        """
