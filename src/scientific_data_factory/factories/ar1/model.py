# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Autoregressive AR(1) noise model."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from scientific_data_factory.models import TimeModel
from scientific_data_factory.variables import Variable, VariableLayout


@dataclass(frozen=True)
class AR1(TimeModel):
    """Auto-correlated noise from an AR(1) process, one series per variable.

    Attributes:
        parameters: Scalar parameters `rho` and `sigma`, a class attribute.
        n_vars: Number of independent state variables.
    """

    parameters: ClassVar[tuple[Variable, ...]] = (Variable("rho"), Variable("sigma"))
    n_vars: int = 1
    setting_fields: ClassVar[tuple[str, ...]] = ("n_vars",)
    stochastic: ClassVar[bool] = True

    def __post_init__(self) -> None:
        """Validate the grid and the options.

        Raises:
            ValueError: If the grid is no time grid or `n_vars < 1`.
        """
        super().__post_init__()
        if self.n_vars < 1:
            raise ValueError(f"n_vars must be at least 1, got {self.n_vars}")

    @property
    def defaults(self) -> Mapping[str, float]:
        """Default values of `rho` and `sigma`."""
        return {"rho": 0.7, "sigma": 0.07}

    @property
    def states(self) -> tuple[Variable, ...]:
        """State variables `v0`, `v1`, ... on the model's grid, `n_vars` of them."""
        return tuple(Variable(f"v{i}", self.grid) for i in range(self.n_vars))

    @staticmethod
    def parameters_valid(model_params: np.ndarray) -> np.ndarray:
        """Check `abs(rho) < 1` and `sigma > 0`.

        Args:
            model_params: Full parameter vectors in the layout of `parameters`,
                shape `(..., 2)`.

        Returns:
            Boolean array of shape `model_params.shape[:-1]`.
        """
        values = VariableLayout(AR1.parameters).unflatten(model_params)
        return (np.abs(values["rho"]) < 1.0) & (values["sigma"] > 0.0)

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Creates auto-correlated identically distributed noise using an
        Autoregressive model (AR 1).

            noise_t = rho * noise_t-1 + eps

        where

            -1 < rho < +1
            noise_0 ~ N(0, sigma^2/dt^2)
            eps     ~ N(0, sigma^2/dt^2 * (1 - rho^2))

        Args:
            model_params: Full parameter vector `[rho, sigma]`.
            rng: Random number generator of the noise.

        Returns:
            Trajectory of shape `(n_vars, nt)` on the axis `timesteps`;
            `dt` is the spacing of its points.

        Raises:
            ValueError: If there are fewer than two time points.
        """
        timesteps = self.grid.points("timesteps")
        if len(timesteps) < 2:
            raise ValueError(
                f"AR1 needs at least 2 time points to infer dt, got {len(timesteps)}"
            )
        dt = float(timesteps[1] - timesteps[0])
        Nt = len(timesteps)
        n_vars = self.n_vars
        correlation_factor, noise_std = model_params

        std_total = noise_std / dt
        std_iid = noise_std / dt * np.sqrt(1.0 - correlation_factor**2)
        noise_iid = rng.normal(0.0, std_iid, (n_vars, Nt))

        y = np.empty((n_vars, Nt))

        # calculate time steps
        y[:, 0] = rng.normal(0.0, std_total, n_vars)
        for i in range(1, Nt):
            y[:, i] = correlation_factor * y[:, i - 1] + noise_iid[:, i]

        return y
