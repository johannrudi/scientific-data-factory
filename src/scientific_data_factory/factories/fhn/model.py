# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""FitzHugh-Nagumo neuron model."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from scientific_data_factory.model import TimeModel
from scientific_data_factory.ode import solve_ode
from scientific_data_factory.variable import Variable


@dataclass(frozen=True)
class FitzhughNagumo(TimeModel):
    """FitzHugh-Nagumo model with voltage ``x`` and recovery variable ``y``.

    Attributes:
        stimulus: External stimulus ``zeta``.
        initial_condition: Initial state ``(x, y)``.
        rtol: Relative tolerance of the ODE solver, default ``1e-6``.
        atol: Absolute tolerance of the ODE solver, default ``1e-9``. The
            defaults keep the solver error below a tenth of a 5 % noise level
            across the prior (tolerance check of plan 2026.002 M2).
    """

    stimulus: float = -0.4
    initial_condition: tuple[float, ...] = (0.0, 0.0)
    rtol: float = 1e-6
    atol: float = 1e-9

    def __post_init__(self) -> None:
        """Validate the grid and the solver tolerances.

        Raises:
            ValueError: If the grid is no time grid or ``rtol`` or ``atol`` is
                not positive.
        """
        super().__post_init__()
        if not (self.rtol > 0 and self.atol > 0):
            raise ValueError(
                f"rtol and atol must be positive, got {self.rtol} and {self.atol}"
            )

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Scalar parameters `alpha`, `beta`, `gamma`."""
        return (Variable("alpha"), Variable("beta"), Variable("gamma"))

    @property
    def defaults(self) -> Mapping[str, float]:
        """Default values of `alpha`, `beta`, `gamma`."""
        return {"alpha": 0.7, "beta": 0.8, "gamma": 3.0}

    @property
    def states(self) -> tuple[Variable, ...]:
        """State variables `x` and `y` on the model's grid."""
        return tuple(Variable(n, self.grid) for n in ("x", "y"))

    @staticmethod
    def parameters_valid(params: np.ndarray) -> np.ndarray:
        """Check the stability constraints of the equilibrium point.

        Args:
            params: Full parameter vectors `(alpha, beta, gamma)`, shape
                `(..., 3)`.

        Returns:
            Boolean array of shape `params.shape[:-1]`, true where
            `1 - 2/3*beta < alpha < 1`, `0 < beta < 1`, and `beta < gamma**2`.
        """
        alpha = params[..., 0]
        beta = params[..., 1]
        gamma = params[..., 2]
        return (
            (1.0 - 2.0 / 3.0 * beta < alpha)
            & (alpha < 1.0)
            & (0.0 < beta)
            & (beta < 1.0)
            & (beta < gamma**2)
        )

    def rhs(self, t: float, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Computes right-hand side of the FitzHugh-Nagumo equations.

        The system models neuron dynamics with voltage x and recovery variable y:
            dx/dt = gamma * (x - x^3/3 + y + zeta)
            dy/dt = -1/gamma * (x - alpha + beta*y)

        Model parameters (params = [alpha, beta, gamma]):
            alpha: excitation threshold
            beta: recovery rate
            gamma: time scale separation
            zeta: external stimulus (self.stimulus)

        Stability constraints for equilibrium point:
            1 - 2*beta/3 < alpha < 1
            0 < beta < 1
            beta < gamma^2

        Args:
            t: Current time (unused).
            y: Current state vector ``[x, y]``.
            params: Full parameter vector `[alpha, beta, gamma]`.

        Returns:
            The time derivative ``[dx/dt, dy/dt]``.
        """
        del t  # unused
        x_dt = params[2] * (y[0] - y[0] ** 3 / 3.0 + y[1] + self.stimulus)
        y_dt = -1.0 / params[2] * (y[0] - params[0] + params[1] * y[1])
        return np.array([x_dt, y_dt])

    def simulate(self, params: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Solve the ODE for one full parameter vector.

        Args:
            params: Full parameter vector `[alpha, beta, gamma]`.
            rng: Random number generator (unused, the model is deterministic).

        Returns:
            Trajectory of shape ``(2, nt)`` on the axis ``timesteps``.

        Raises:
            SimulationError: If the solver fails.
        """
        del rng  # unused
        return solve_ode(
            rhs=lambda t, y: self.rhs(t, y, params),
            y0=np.array(self.initial_condition, dtype=np.float64),
            timesteps_eval=self.grid.points("timesteps"),
            method="BDF",
            rtol=self.rtol,
            atol=self.atol,
        )
