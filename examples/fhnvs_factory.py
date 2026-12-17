# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Example for a custom model and spec: FitzHugh-Nagumo ODE with a variable stimulus.

The spec connects three independent parts:

- prior: Gaussian log weights of a radial basis function (RBF) expansion
- maps: log weights -> weights -> modulation -> stimulus, deterministic
- model: FitzHugh-Nagumo with the stimulus as a parameter; it knows nothing of
  the prior or the RBFs

Run from the root directory:

    uv run python examples/fhnvs_factory.py all
"""

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from scientific_data_factory.cli import run
from scientific_data_factory.factories.fhn.statistics import SpikeStatistics
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import Grid, lattice_grid, time_grid, time_settings
from scientific_data_factory.models import TimeModel
from scientific_data_factory.ode import solve_ode
from scientific_data_factory.priors import GaussianPrior
from scientific_data_factory.variable_maps.elementwise import Affine, Exp
from scientific_data_factory.variable_maps.rbf import RBFExpansion
from scientific_data_factory.variables import Variable, VariableLayout

# --------------------------------------
# Grids
# --------------------------------------

# Grids in normalized time `tau` in [0, 1], which spans the model's time grid
# for any `nt` and `dt`:
#
# - RBF_WEIGHTS_STDDEV: standard deviation for log-normal distribution that generates
#   the weights of the RBF expansion
# - RBF_CENTERS: centers of the RBF expansion, one weight each
# - STIMULUS_GRID: points of the stimulus, the model parameter; 2^k + 1 points,
#   with 2^k the smallest power of 2 that is at least 10 points per center, fine
#   enough that linear interpolation between them is smooth
RBF_WEIGHTS_STDDEV = 0.2
RBF_N_CENTERS = 11
RBF_CENTERS = lattice_grid(("tau",), (0.0,), (1.0,), (RBF_N_CENTERS,))
STIMULUS_N_POINTS = (1 << (10 * RBF_N_CENTERS - 1).bit_length()) + 1
STIMULUS_GRID = lattice_grid(("tau",), (0.0,), (1.0,), (STIMULUS_N_POINTS,))

# Default time settings of the model's time grid
NT = 2000
DT = 0.2


# --------------------------------------
# Model
# --------------------------------------


@dataclass(frozen=True)
class FitzhughNagumoVariableStimulus(TimeModel):
    """FitzHugh-Nagumo model with voltage `x`, recovery variable `y`, and a variable stimulus.

    The parameters are the scalars `alpha`, `beta`, `gamma`, then the stimulus
    `zeta`, given at the points of `stimulus_grid` in normalized time and
    interpolated linearly in time.

    Attributes:
        stimulus_grid: Grid of the stimulus, one axis `tau` on `[0, 1]`.
        initial_condition: Initial state `(x, y)`.
        rtol: Relative tolerance of the ODE solver, default `1e-6`; a setting.
        atol: Absolute tolerance of the ODE solver, default `1e-9`; a setting.
    """

    stimulus_grid: Grid = field(default=STIMULUS_GRID)
    initial_condition: tuple[float, ...] = (0.0, 0.0)
    rtol: float = 1e-6
    atol: float = 1e-9
    setting_fields: ClassVar[tuple[str, ...]] = ("rtol", "atol")

    def __post_init__(self) -> None:
        """Validate the grids and the solver tolerances.

        Raises:
            ValueError: If the grid is no time grid or has fewer than 2 points,
                the stimulus grid is not one axis `tau` on `[0, 1]`, or `rtol`
                or `atol` is not positive.
        """
        super().__post_init__()
        if self.grid.n_points < 2:
            raise ValueError(
                f"the time grid needs at least 2 points to map onto [0, 1], "
                f"got {self.grid.n_points}"
            )
        tau = self.stimulus_grid.points("tau")
        if self.stimulus_grid.axis_names != ("tau",) or (tau[0], tau[-1]) != (0, 1):
            raise ValueError(
                f"the stimulus grid needs one axis tau on [0, 1], "
                f"got ({self.stimulus_grid.describe()})"
            )
        if not (self.rtol > 0 and self.atol > 0):
            raise ValueError(
                f"rtol and atol must be positive, got {self.rtol} and {self.atol}"
            )

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Scalars `alpha`, `beta`, `gamma`, then the stimulus `stimulus` on `stimulus_grid`."""
        return (
            Variable("alpha"),
            Variable("beta"),
            Variable("gamma"),
            Variable("stimulus", self.stimulus_grid),
        )

    @property
    def defaults(self) -> Mapping[str, float]:
        """Default values: the scalars of the `fhn` factory and a constant stimulus."""
        return {"alpha": 0.7, "beta": 0.8, "gamma": 3.0, "stimulus": -0.4}

    @property
    def states(self) -> tuple[Variable, ...]:
        """State variables `x` and `y` on the model's grid."""
        return tuple(Variable(n, self.grid) for n in ("x", "y"))

    @property
    def stimulus_times(self) -> np.ndarray:
        """Times of the stimulus points: `stimulus_grid` mapped onto the time grid."""
        settings = time_settings(self.grid)
        assert settings is not None, f"expected a time grid, got {self.grid}"
        nt, dt, t0 = settings
        return t0 + self.stimulus_grid.points("tau") * (nt - 1) * dt

    def unpack(
        self, model_params: np.ndarray
    ) -> tuple[float, float, float, np.ndarray]:
        """Split a full parameter vector into the parameters.

        Args:
            model_params: Full parameter vector in the layout of `parameters`.

        Returns:
            The scalars `alpha`, `beta`, `gamma` and the stimulus at the points
            of `stimulus_grid`.
        """
        values = VariableLayout(self.parameters).unflatten(model_params)
        return (
            float(values["alpha"]),
            float(values["beta"]),
            float(values["gamma"]),
            values["stimulus"],
        )

    def rhs(
        self,
        t: float,
        y: np.ndarray,
        alpha: float,
        beta: float,
        gamma: float,
        stimulus: np.ndarray,
        stimulus_times: np.ndarray,
    ) -> np.ndarray:
        """Compute the right-hand side of the FitzHugh-Nagumo equations.

        The stimulus `zeta(t)` varies in time:
            dx/dt = gamma * (x - x^3/3 + y + zeta(t))
            dy/dt = -1/gamma * (x - alpha + beta*y)

        Args:
            t: Current time.
            y: Current state vector `[x, y]`.
            alpha: Excitation threshold.
            beta: Recovery rate.
            gamma: Time scale separation.
            stimulus: Stimulus `zeta` at `stimulus_times`, interpolated
                linearly at `t`.
            stimulus_times: Times of the stimulus values.

        Returns:
            The time derivative `[dx/dt, dy/dt]`.
        """
        zeta = np.interp(t, stimulus_times, stimulus)
        x_dt = gamma * (y[0] - y[0] ** 3 / 3.0 + y[1] + zeta)
        y_dt = -1.0 / gamma * (y[0] - alpha + beta * y[1])
        return np.array([x_dt, y_dt])

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Solve the ODE for one full parameter vector.

        Args:
            model_params: Full parameter vector `alpha`, `beta`, `gamma`, then
                the stimulus at the points of `stimulus_grid`.
            rng: Random number generator (unused, the model is deterministic).

        Returns:
            Trajectory of shape `(2, nt)` on the axis `timesteps`.

        Raises:
            SimulationError: If the solver fails.
        """
        del rng  # unused

        # extract the parameters from the flat vector
        alpha, beta, gamma, stimulus = self.unpack(model_params)
        stimulus_times = self.stimulus_times

        # solve the ODE on the time grid
        return solve_ode(
            rhs=self.rhs,
            args=(alpha, beta, gamma, stimulus, stimulus_times),
            y0=np.array(self.initial_condition, dtype=np.float64),
            timesteps_eval=self.grid.points("timesteps"),
            method="BDF",
            rtol=self.rtol,
            atol=self.atol,
        )


# --------------------------------------
# Prior and maps
# --------------------------------------

# Prior of the log weights: standard deviation 0.2 puts 98 % of the weights in
# [0.63, 1.59] and the normalized field in about [0.76, 1.37]
PRIOR = GaussianPrior(
    parameters=(Variable("log_weights", RBF_CENTERS),),
    mean={"log_weights": 0.0},
    stddev={"log_weights": RBF_WEIGHTS_STDDEV},
)

# Maps from the prior to the model's stimulus:
#
# - Exp: positive, log-normal weights with median 1
# - RBFExpansion: kernel-weighted average of the weights at the points of the
#   stimulus; the length scale equals the center spacing, so neighboring
#   kernels overlap and the stimulus is smooth
# - Affine: the stimulus, -0.4 at unit weights, the constant stimulus of `fhn`
PRIOR_TO_MODEL_MAPS = (
    Exp(Variable("log_weights", RBF_CENTERS), "weights"),
    RBFExpansion(
        Variable("weights", RBF_CENTERS),
        Variable("modulation", STIMULUS_GRID),
        output_axes=STIMULUS_GRID.axis_names,
        kernel="gaussian",
        length_scale=1.0 / (RBF_N_CENTERS - 1),
        normalize=True,
    ),
    Affine(Variable("modulation", STIMULUS_GRID), "stimulus", scale=-0.4),
)


# --------------------------------------
# Spec
# --------------------------------------

SPEC = FactorySpec(
    name="fhnvs",
    prior=PRIOR,
    prior_to_model_maps=PRIOR_TO_MODEL_MAPS,
    model=FitzhughNagumoVariableStimulus(grid=time_grid(NT, DT)),
    statistics=SpikeStatistics(),
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
