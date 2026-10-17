# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Lorenz-63 model."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from scientific_data_factory.grid import Grid
from scientific_data_factory.model import Model
from scientific_data_factory.ode import solve_ode
from scientific_data_factory.variable import Variable


@dataclass(frozen=True)
class Lorenz63(Model):
    """Lorenz-63 system with state ``(x, y, z)``.

    Attributes:
        nominal: Nominal values of the full parameter vector, in model order.
        initial_condition: Initial state ``(x, y, z)``.
        rtol: Relative tolerance of the ODE solver, default ``1e-6``.
        atol: Absolute tolerance of the ODE solver, default ``1e-9``. The
            defaults keep the solver error below a tenth of a 5 % noise level
            across the prior over the predictability horizon (checked for
            ``t < 5`` in the tolerance check of plan 2026.002 M2); see the
            factory README for longer horizons.
    """

    nominal: Mapping[str, float] = field(
        default_factory=lambda: {"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0}
    )
    initial_condition: tuple[float, ...] = (0.0, 1.0, 1.0)
    rtol: float = 1e-6
    atol: float = 1e-9

    def __post_init__(self) -> None:
        """Validate the solver tolerances.

        Raises:
            ValueError: If ``rtol`` or ``atol`` is not positive.
        """
        if not (self.rtol > 0 and self.atol > 0):
            raise ValueError(
                f"rtol and atol must be positive, got {self.rtol} and {self.atol}"
            )

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Scalar parameters ``sigma``, ``rho``, ``beta``, in the order of ``nominal``."""
        return tuple(Variable(n) for n in self.nominal)

    @property
    def state_names(self) -> tuple[str, ...]:
        """Names of the state variables, ``("x", "y", "z")``."""
        return ("x", "y", "z")

    @staticmethod
    def parameters_valid(param: np.ndarray) -> np.ndarray:
        """Check that all parameters are positive.

        Args:
            param: Full parameter vectors ``(sigma, rho, beta)``, shape ``(..., 3)``.

        Returns:
            Boolean array of shape ``param.shape[:-1]``.
        """
        return np.all(param > 0, axis=-1)

    def rhs(self, t: float, y: np.ndarray, param: np.ndarray) -> np.ndarray:
        """Computes the right-hand side of the ODE.

        d/dt x = sigma * (y - x)
        d/dt y = x * (rho - z) - y
        d/dt z = x*y - beta*z

        Args:
            t: Current time (unused).
            y: Current state vector ``[x, y, z]``.
            param: Full parameter vector ``[sigma, rho, beta]``.

        Returns:
            The time derivative ``[dx/dt, dy/dt, dz/dt]``.
        """
        del t  # unused
        x_dt = param[0] * (y[1] - y[0])
        y_dt = y[0] * (param[1] - y[2]) - y[1]
        z_dt = y[0] * y[1] - param[2] * y[2]
        return np.array([x_dt, y_dt, z_dt])

    def simulate(
        self, param: np.ndarray, grid: Grid, rng: np.random.Generator
    ) -> np.ndarray:
        """Solve the ODE for one full parameter vector.

        Args:
            param: Full parameter vector ``[sigma, rho, beta]``.
            grid: Grid with the axis ``timesteps``, shape ``(Nt,)``.
            rng: Random number generator (unused, the model is deterministic).

        Returns:
            Trajectory of shape ``(3, Nt)``.

        Raises:
            KeyError: If the grid has no axis ``timesteps``.
            SimulationError: If the solver fails.
        """
        del rng  # unused
        return solve_ode(
            rhs=lambda t, y: self.rhs(t, y, param),
            y0=np.array(self.initial_condition, dtype=np.float64),
            timesteps_eval=grid.points("timesteps"),
            method="BDF",
            rtol=self.rtol,
            atol=self.atol,
        )
