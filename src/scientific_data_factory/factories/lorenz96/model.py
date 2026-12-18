# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Lorenz-96 model."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from scientific_data_factory.grids import index_grid
from scientific_data_factory.models import TimeModel
from scientific_data_factory.ode import solve_ode
from scientific_data_factory.variables import Variable, VariableLayout

# Default initial state for 40 variables: a state on the attractor at
# forcing 8, computed by `examples/lorenz96_initial_state.ipynb` and stored,
# since a long chaotic integration differs between machines
# fmt: off
X_INIT_DEFAULT = (
    -4.694346, -0.040399, 4.630152, 12.599628, -1.085135,
    -0.957318, 3.430248, -0.163943, 1.279018, 8.587364,
    -0.834896, 0.227909, 4.702021, 8.414365, 1.855925,
    1.917944, -1.872327, -2.994656, 1.198828, 3.161776,
    2.725057, 5.280881, 5.369655, -2.810558, 2.380129,
    10.856706, 1.554636, -4.704577, 2.685709, 4.317202,
    4.30116, 7.138445, 2.038089, -2.519274, 5.152613,
    2.80108, 2.402632, 5.409541, 6.755655, -1.682157,
)
# fmt: on


@dataclass(frozen=True)
class Lorenz96(TimeModel):
    """Lorenz-96 system with `n_vars` variables `x0, x1, ...` on a periodic ring.

    The literature writes `K` (or `N`) for `n_vars` and calls the variables
    sites or sectors of a latitude circle. The parameters are the scalar
    `forcing` and the initial state `x_init` on the axis `sites`, the state
    where the integration starts.

    Attributes:
        n_vars: Number of variables, default 40; only 40 has a default initial
            state.
        t_spinup: Time of the spin-up before the first time point, default 10;
            a setting.
        rtol: Relative tolerance of the ODE solver, default `1e-6`; a setting.
        atol: Absolute tolerance of the ODE solver, default `1e-9`; a setting.
    """

    n_vars: int = 40
    t_spinup: float = 10.0
    rtol: float = 1e-6
    atol: float = 1e-9
    setting_fields: ClassVar[tuple[str, ...]] = ("t_spinup", "rtol", "atol")

    def __post_init__(self) -> None:
        """Validate the number of variables, the spin-up, and the tolerances.

        Raises:
            ValueError: If `n_vars < 4`, the grid is no time grid, the default
                initial state does not fit `n_vars`, `t_spinup` is negative,
                or `rtol` or `atol` is not positive.
        """
        # the right-hand side couples each variable to 3 neighbors
        if self.n_vars < 4:
            raise ValueError(f"n_vars must be at least 4, got {self.n_vars}")
        super().__post_init__()
        if not self.t_spinup >= 0:
            raise ValueError(f"t_spinup must be at least 0, got {self.t_spinup}")
        if not (self.rtol > 0 and self.atol > 0):
            raise ValueError(
                f"rtol and atol must be positive, got {self.rtol} and {self.atol}"
            )

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Scalar `forcing`, then the initial state `x_init` on the axis `sites`."""
        return (
            Variable("forcing"),
            Variable("x_init", index_grid("sites", self.n_vars)),
        )

    @property
    def defaults(self) -> Mapping[str, float | tuple[float, ...]]:
        """Default values: forcing 8 and the state `X_INIT_DEFAULT` on its attractor."""
        return {"forcing": 8.0, "x_init": X_INIT_DEFAULT}

    @property
    def states(self) -> tuple[Variable, ...]:
        """State variables `x0, ..., x{n_vars-1}` on the model's grid."""
        return tuple(Variable(f"x{k}", self.grid) for k in range(self.n_vars))

    def unpack(self, model_params: np.ndarray) -> tuple[float, np.ndarray]:
        """Split a full parameter vector into the parameters.

        Args:
            model_params: Full parameter vector in the layout of `parameters`.

        Returns:
            The scalar `forcing` and the initial state of shape `(n_vars,)`.
        """
        values = VariableLayout(self.parameters).unflatten(model_params)
        return float(values["forcing"]), np.array(values["x_init"], dtype=np.float64)

    def rhs(self, t: float, x: np.ndarray, forcing: float) -> np.ndarray:
        """Compute the right-hand side of the ODE, with periodic indices.

        d/dt x_k = (x_{k+1} - x_{k-2}) * x_{k-1} - x_k + forcing

        Args:
            t: Current time (unused).
            x: Current state vector, shape `(n_vars,)`.
            forcing: Constant forcing `F`.

        Returns:
            The time derivative, shape `(n_vars,)`.
        """
        del t  # unused
        return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + forcing

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Solve the ODE for one full parameter vector.

        Args:
            model_params: Full parameter vector `forcing`, then `x_init`.
            rng: Random number generator (unused, the model is deterministic).

        Returns:
            Trajectory of shape `(n_vars, nt)` on the axis `timesteps`.

        Raises:
            SimulationError: If the solver fails.
        """
        del rng  # unused

        # extract the parameters from the flat vector
        forcing, initial_state = self.unpack(model_params)

        # solve the ODE from the initial state, over the spin-up and the time
        # grid, with an explicit method, since the system is not stiff
        return solve_ode(
            rhs=self.rhs,
            args=(forcing,),
            y0=initial_state,
            timesteps_eval=self.grid.points("timesteps"),
            method="DOP853",
            t_spinup=self.t_spinup,
            rtol=self.rtol,
            atol=self.atol,
        )
