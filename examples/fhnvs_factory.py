# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Example for a custom model and spec: Fitzhugh-Nagumo ODE with a variable stimulus.

Run from the root directory:

    uv run python examples/fhnvs_factory.py all
"""

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from scientific_data_factory.cli import run
from scientific_data_factory.factories.fhn.statistics import SpikeStatistics
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grid import Grid, lattice_grid, time_grid, time_settings
from scientific_data_factory.model import TimeModel
from scientific_data_factory.ode import solve_ode
from scientific_data_factory.prior import RBFFieldPrior
from scientific_data_factory.variable import Variable

# --------------------------------------
# Prior
# --------------------------------------

# Prior of the stimulus weights, with the centers in time normalized to [0, 1], so the
# stimulus spans the model's time grid for any `nt` and `dt`:
#
# - grid: N_CENTERS centers on [0, 1]; the axis is named `timesteps` so that
#   `RBFFieldPrior.field` finds it in the model's normalized time grid
# - length_scale: equal to the center spacing, so neighboring kernels overlap and the
#   stimulus is smooth
# - weight_distribution: lognormal weights are positive, so the stimulus keeps the sign
#   of `FitzhughNagumoVariableStimulus.stimulus_scale`
# - stddev: 0.2 in log space results in 98 % of the weights in [0.63, 1.59] and the
#   normalized field in about [0.76, 1.37]
N_CENTERS = 21

PRIOR = RBFFieldPrior(
    name="stimulus",
    grid=lattice_grid(("timesteps",), (0.0,), (1.0,), (N_CENTERS,)),
    kernel="gaussian",
    length_scale=1.0 / (N_CENTERS - 1),
    stddev=0.2,
    weight_distribution="lognormal",
)


# --------------------------------------
# Model
# --------------------------------------


@dataclass(frozen=True)
class FitzhughNagumoVariableStimulus(TimeModel):
    """FitzHugh-Nagumo model with voltage `x`, recovery variable `y`, and a variable stimulus.

    The stimulus `zeta(t)` is `stimulus_scale` times the kernel-weighted average
    of the weights of an RBF expansion; the weights are the model's parameters,
    and `alpha`, `beta`, `gamma` are fixed.

    Attributes:
        prior: RBF field prior of the stimulus weights, with lognormal weights
            and the centers in time normalized to `[0, 1]`.
        stimulus_scale: Negative factor of the stimulus, its value at unit
            weights.
        alpha: Excitation threshold.
        beta: Recovery rate.
        gamma: Time scale separation.
        initial_condition: Initial state `(x, y)`.
        rtol: Relative tolerance of the ODE solver, default `1e-6`.
        atol: Absolute tolerance of the ODE solver, default `1e-9`.
    """

    prior: RBFFieldPrior = PRIOR
    stimulus_scale: float = -0.4
    alpha: float = 0.7
    beta: float = 0.8
    gamma: float = 3.0
    initial_condition: tuple[float, ...] = (0.0, 0.0)
    rtol: float = 1e-6
    atol: float = 1e-9

    def __post_init__(self) -> None:
        """Validate the grid, the solver tolerances, and the stimulus scale.

        Raises:
            ValueError: If the grid is no time grid or has fewer than 2 points,
                `rtol` or `atol` is not positive, or `stimulus_scale` is not a
                finite negative number.
        """
        super().__post_init__()
        if self.grid.n_points < 2:
            raise ValueError(
                f"the time grid needs at least 2 points to map onto [0, 1], "
                f"got {self.grid.n_points}"
            )
        if not (self.rtol > 0 and self.atol > 0):
            raise ValueError(
                f"rtol and atol must be positive, got {self.rtol} and {self.atol}"
            )
        if not (np.isfinite(self.stimulus_scale) and self.stimulus_scale < 0):
            raise ValueError(
                f"stimulus_scale must be a finite negative number, got {self.stimulus_scale}"
            )

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Weights of the RBF expansion of the stimulus, one per center of the prior."""
        return (Variable(self.prior.name, self.prior.grid),)

    @property
    def defaults(self) -> Mapping[str, float]:
        """Default weights `1.0`, the median of the lognormal weights.

        Unit weights give the constant stimulus `stimulus_scale`.
        """
        return {self.prior.name: 1.0}

    @property
    def states(self) -> tuple[Variable, ...]:
        """State variables `x` and `y` on the model's grid."""
        return tuple(Variable(n, self.grid) for n in ("x", "y"))

    @cached_property
    def unit_grid(self) -> Grid:
        """Time grid of the model mapped onto `[0, 1]`, where the prior's centers lie, cached."""
        settings = time_settings(self.grid)
        assert settings is not None, f"expected a time grid, got {self.grid}"
        nt, _, _ = settings
        return time_grid(nt, 1.0 / (nt - 1))

    def rhs(
        self, t: float, y: np.ndarray, stimulus: np.ndarray, timesteps: np.ndarray
    ) -> np.ndarray:
        """Compute the right-hand side of the FitzHugh-Nagumo equations.

        The stimulus `zeta(t)` varies in time:
            dx/dt = gamma * (x - x^3/3 + y + zeta(t))
            dy/dt = -1/gamma * (x - alpha + beta*y)

        Args:
            t: Current time.
            y: Current state vector `[x, y]`.
            stimulus: Stimulus `zeta` at the points of `timesteps`, interpolated
                linearly at `t`.
            timesteps: Time points of the model's grid.

        Returns:
            The time derivative `[dx/dt, dy/dt]`.
        """
        stimulus_t = np.interp(t, timesteps, stimulus)
        x_dt = self.gamma * (y[0] - y[0] ** 3 / 3.0 + y[1] + stimulus_t)
        y_dt = -1.0 / self.gamma * (y[0] - self.alpha + self.beta * y[1])
        return np.array([x_dt, y_dt])

    def simulate(self, params: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Solve the ODE for one full parameter vector.

        The stimulus is `stimulus_scale` times the kernel-weighted average of
        the weights, `sum_j w_j phi_j(s) / sum_j phi_j(s)` at the normalized
        time `s` in `[0, 1]`.

        Args:
            params: Full parameter vector, the weights `w` of the RBF expansion
                of the stimulus, shape `(prior.n_total,)`.
            rng: Random number generator (unused, the model is deterministic).

        Returns:
            Trajectory of shape `(2, nt)` on the axis `timesteps`.

        Raises:
            SimulationError: If the solver fails.
        """
        del rng  # unused

        # evaluate the RBF expansion of the weights on the normalized time grid
        field = self.prior.field(params, self.unit_grid)

        # evaluate the sum of the kernels, the RBF expansion of unit weights
        kernel_sum = self.prior.field(np.ones_like(params), self.unit_grid)

        # scale the kernel-weighted average of the weights to the stimulus
        stimulus = self.stimulus_scale * field / kernel_sum

        # solve the ODE on the time grid, with the stimulus at its points
        timesteps = self.grid.points("timesteps")
        return solve_ode(
            rhs=lambda t, y: self.rhs(t, y, stimulus, timesteps),
            y0=np.array(self.initial_condition, dtype=np.float64),
            timesteps_eval=timesteps,
            method="BDF",
            rtol=self.rtol,
            atol=self.atol,
        )


# --------------------------------------
# Spec
# --------------------------------------

SPEC = FactorySpec(
    name="fhnvs",
    prior=PRIOR,
    model=FitzhughNagumoVariableStimulus(grid=time_grid(2000, 0.2)),
    statistics=SpikeStatistics(),
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
