# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Lorenz-63 model."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from scientific_data_factory.models import TimeModel
from scientific_data_factory.ode import solve_ode
from scientific_data_factory.variables import Variable, VariableLayout


@dataclass(frozen=True)
class Lorenz63(TimeModel):
    """Lorenz-63 system with state `(x, y, z)`.

    Attributes:
        initial_condition: Initial state `(x, y, z)`.
        rtol: Relative tolerance of the ODE solver, default `1e-6`; a setting.
        atol: Absolute tolerance of the ODE solver, default `1e-9`; a setting. The
            defaults keep the solver error below a tenth of a 5 % noise level
            across the prior over the predictability horizon (checked for
            `t < 5` in the tolerance check of plan 2026.002 M2); see the
            factory README for longer horizons.
    """

    initial_condition: tuple[float, ...] = (0.0, 1.0, 1.0)
    rtol: float = 1e-6
    atol: float = 1e-9
    setting_fields: ClassVar[tuple[str, ...]] = ("rtol", "atol")

    def __post_init__(self) -> None:
        """Validate the grid and the solver tolerances.

        Raises:
            ValueError: If the grid is no time grid or `rtol` or `atol` is
                not positive.
        """
        super().__post_init__()
        if not (self.rtol > 0 and self.atol > 0):
            raise ValueError(
                f"rtol and atol must be positive, got {self.rtol} and {self.atol}"
            )

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Scalar parameters `sigma`, `rho`, `beta`."""
        return (Variable("sigma"), Variable("rho"), Variable("beta"))

    @property
    def defaults(self) -> Mapping[str, float]:
        """Default values of `sigma`, `rho`, `beta`."""
        return {"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0}

    @property
    def states(self) -> tuple[Variable, ...]:
        """State variables `x`, `y`, `z` on the model's grid."""
        return tuple(Variable(n, self.grid) for n in ("x", "y", "z"))

    @staticmethod
    def parameters_valid(model_params: np.ndarray) -> np.ndarray:
        """Check that all parameters are positive.

        Args:
            model_params: Full parameter vectors `(sigma, rho, beta)`, shape `(..., 3)`.

        Returns:
            Boolean array of shape `model_params.shape[:-1]`.
        """
        return np.all(model_params > 0, axis=-1)

    def unpack(self, model_params: np.ndarray) -> tuple[float, float, float]:
        """Split a full parameter vector into the parameters.

        Args:
            model_params: Full parameter vector in the layout of `parameters`.

        Returns:
            The scalars `sigma`, `rho`, `beta`.
        """
        values = VariableLayout(self.parameters).unflatten(model_params)
        return (
            float(values["sigma"]),
            float(values["rho"]),
            float(values["beta"]),
        )

    def rhs(
        self, t: float, y: np.ndarray, sigma: float, rho: float, beta: float
    ) -> np.ndarray:
        """Compute the right-hand side of the ODE.

        d/dt x = sigma * (y - x)
        d/dt y = x * (rho - z) - y
        d/dt z = x*y - beta*z

        Args:
            t: Current time (unused).
            y: Current state vector `[x, y, z]`.
            sigma: Prandtl number.
            rho: Rayleigh number.
            beta: Geometric factor.

        Returns:
            The time derivative `[dx/dt, dy/dt, dz/dt]`.
        """
        del t  # unused
        x_dt = sigma * (y[1] - y[0])
        y_dt = y[0] * (rho - y[2]) - y[1]
        z_dt = y[0] * y[1] - beta * y[2]
        return np.array([x_dt, y_dt, z_dt])

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Solve the ODE for one full parameter vector.

        Args:
            model_params: Full parameter vector `[sigma, rho, beta]`.
            rng: Random number generator (unused, the model is deterministic).

        Returns:
            Trajectory of shape `(3, nt)` on the axis `timesteps`.

        Raises:
            SimulationError: If the solver fails.
        """
        del rng  # unused

        # extract the parameters from the flat vector
        sigma, rho, beta = self.unpack(model_params)

        # solve the ODE on the time grid
        return solve_ode(
            rhs=self.rhs,
            args=(sigma, rho, beta),
            y0=np.array(self.initial_condition, dtype=np.float64),
            timesteps_eval=self.grid.points("timesteps"),
            method="BDF",
            rtol=self.rtol,
            atol=self.atol,
        )
