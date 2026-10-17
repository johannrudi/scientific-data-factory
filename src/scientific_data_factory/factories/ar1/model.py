# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Autoregressive AR(1) noise model."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from scientific_data_factory.grid import Grid
from scientific_data_factory.model import Model
from scientific_data_factory.variable import Variable


@dataclass(frozen=True)
class AR1(Model):
    """Auto-correlated noise from an AR(1) process, one series per variable.

    Attributes:
        nominal: Nominal values of the full parameter vector, in model order.
        n_vars: Number of independent state variables.
    """

    nominal: Mapping[str, float] = field(
        default_factory=lambda: {"rho": 0.7, "sigma": 0.07}
    )
    n_vars: int = 1
    cli_options: ClassVar[tuple[str, ...]] = ("n_vars",)
    stochastic: ClassVar[bool] = True

    def __post_init__(self) -> None:
        """Validate the options.

        Raises:
            ValueError: If ``n_vars < 1``.
        """
        if self.n_vars < 1:
            raise ValueError(f"n_vars must be at least 1, got {self.n_vars}")

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Scalar parameters ``rho`` and ``sigma``, in the order of ``nominal``."""
        return tuple(Variable(n) for n in self.nominal)

    @property
    def state_names(self) -> tuple[str, ...]:
        """Names of the state variables, ``("v0", "v1", ...)``."""
        return tuple(f"v{i}" for i in range(self.n_vars))

    @staticmethod
    def parameters_valid(param: np.ndarray) -> np.ndarray:
        """Check ``abs(rho) < 1`` and ``sigma > 0``.

        Args:
            param: Full parameter vectors ``(rho, sigma)``, shape ``(..., 2)``.

        Returns:
            Boolean array of shape ``param.shape[:-1]``.
        """
        return (np.abs(param[..., 0]) < 1.0) & (param[..., 1] > 0.0)

    def simulate(
        self, param: np.ndarray, grid: Grid, rng: np.random.Generator
    ) -> np.ndarray:
        """Creates auto-correlated identically distributed noise using an
        Autoregressive model (AR 1).

            noise_t = rho * noise_t-1 + eps

        where

            -1 < rho < +1
            noise_0 ~ N(0, sigma^2/dt^2)
            eps     ~ N(0, sigma^2/dt^2 * (1 - rho^2))

        Args:
            param: Full parameter vector ``[rho, sigma]``.
            grid: Grid with the axis ``timesteps`` of equidistant time points,
                shape ``(Nt,)``; ``dt`` is their spacing.
            rng: Random number generator of the noise.

        Returns:
            Trajectory of shape ``(n_vars, Nt)``.

        Raises:
            KeyError: If the grid has no axis ``timesteps``.
            ValueError: If there are fewer than two time points.
        """
        timesteps = grid.points("timesteps")
        if len(timesteps) < 2:
            raise ValueError(
                f"AR1 needs at least 2 time points to infer dt, got {len(timesteps)}"
            )
        dt = float(timesteps[1] - timesteps[0])
        Nt = len(timesteps)
        n_vars = self.n_vars
        correlation_factor, noise_std = param

        std_total = noise_std / dt
        std_iid = noise_std / dt * np.sqrt(1.0 - correlation_factor**2)
        noise_iid = rng.normal(0.0, std_iid, (n_vars, Nt))

        y = np.empty((n_vars, Nt))

        # calculate time steps
        y[:, 0] = rng.normal(0.0, std_total, n_vars)
        for i in range(1, Nt):
            y[:, i] = correlation_factor * y[:, i - 1] + noise_iid[:, i]

        return y
