# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""FitzHugh-Nagumo neuron model."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from scientific_data_factory.models import TimeModel
from scientific_data_factory.ode import solve_ode
from scientific_data_factory.variables import Variable, VariableLayout


@dataclass(frozen=True)
class FitzhughNagumo(TimeModel):
    """FitzHugh-Nagumo model with voltage `x` and recovery variable `y`.

    The parameters are the scalars `alpha`, `beta`, `gamma`, and the external
    stimulus `zeta`, in this order.

    Attributes:
        parameters: Scalar parameters `alpha`, `beta`, `gamma`, `stimulus`, a
            class attribute.
        initial_condition: Initial state `(x, y)`.
        rtol: Relative tolerance of the ODE solver, default `1e-6`; a setting.
        atol: Absolute tolerance of the ODE solver, default `1e-9`; a setting.
    """

    parameters: ClassVar[tuple[Variable, ...]] = (
        Variable("alpha"),
        Variable("beta"),
        Variable("gamma"),
        Variable("stimulus"),
    )
    initial_condition: tuple[float, ...] = (0.0, 0.0)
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
    def defaults(self) -> Mapping[str, float]:
        """Default values of `alpha`, `beta`, `gamma`, `stimulus`."""
        return {"alpha": 0.7, "beta": 0.8, "gamma": 3.0, "stimulus": -0.4}

    @property
    def states(self) -> tuple[Variable, ...]:
        """State variables `x` and `y` on the model's grid."""
        return tuple(Variable(n, self.grid) for n in ("x", "y"))

    @staticmethod
    def parameters_valid(model_params: np.ndarray) -> np.ndarray:
        """Check the stability constraints of the equilibrium point.

        Args:
            model_params: Full parameter vectors in the layout of `parameters`,
                shape `(..., 4)`; the stimulus is not checked.

        Returns:
            Boolean array of shape `model_params.shape[:-1]`, true where
            `1 - 2/3*beta < alpha < 1`, `0 < beta < 1`, and `beta < gamma**2`.
        """
        values = VariableLayout(FitzhughNagumo.parameters).unflatten(model_params)
        alpha, beta, gamma = values["alpha"], values["beta"], values["gamma"]
        return (
            (1.0 - 2.0 / 3.0 * beta < alpha)
            & (alpha < 1.0)
            & (0.0 < beta)
            & (beta < 1.0)
            & (beta < gamma**2)
        )

    def unpack(self, model_params: np.ndarray) -> tuple[float, float, float, float]:
        """Split a full parameter vector into the parameters.

        Args:
            model_params: Full parameter vector in the layout of `parameters`.

        Returns:
            The scalars `alpha`, `beta`, `gamma`, `stimulus`.
        """
        values = VariableLayout(self.parameters).unflatten(model_params)
        return (
            float(values["alpha"]),
            float(values["beta"]),
            float(values["gamma"]),
            float(values["stimulus"]),
        )

    def rhs(
        self,
        t: float,
        y: np.ndarray,
        alpha: float,
        beta: float,
        gamma: float,
        stimulus: float,
    ) -> np.ndarray:
        """Compute the right-hand side of the FitzHugh-Nagumo equations.

        The system models neuron dynamics with voltage x and recovery variable y:
            dx/dt = gamma * (x - x^3/3 + y + zeta)
            dy/dt = -1/gamma * (x - alpha + beta*y)

        Stability constraints for equilibrium point:
            1 - 2*beta/3 < alpha < 1
            0 < beta < 1
            beta < gamma^2

        Args:
            t: Current time (unused).
            y: Current state vector `[x, y]`.
            alpha: Excitation threshold.
            beta: Recovery rate.
            gamma: Time scale separation.
            stimulus: External stimulus `zeta`.

        Returns:
            The time derivative `[dx/dt, dy/dt]`.
        """
        del t  # unused
        x_dt = gamma * (y[0] - y[0] ** 3 / 3.0 + y[1] + stimulus)
        y_dt = -1.0 / gamma * (y[0] - alpha + beta * y[1])
        return np.array([x_dt, y_dt])

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Solve the ODE for one full parameter vector.

        Args:
            model_params: Full parameter vector `[alpha, beta, gamma, stimulus]`.
            rng: Random number generator (unused, the model is deterministic).

        Returns:
            Trajectory of shape `(2, nt)` on the axis `timesteps`.

        Raises:
            SimulationError: If the solver fails.
        """
        del rng  # unused

        # extract the parameters from the flat vector
        alpha, beta, gamma, stimulus = self.unpack(model_params)

        # solve the ODE on the time grid
        return solve_ode(
            rhs=self.rhs,
            args=(alpha, beta, gamma, stimulus),
            y0=np.array(self.initial_condition, dtype=np.float64),
            timesteps_eval=self.grid.points("timesteps"),
            method="BDF",
            rtol=self.rtol,
            atol=self.atol,
        )
