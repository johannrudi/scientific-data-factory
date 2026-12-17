# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Example for a custom likelihood: a model that returns its log-likelihood as a state.

The spec connects three independent parts:

- prior: Gaussian on the parameters `a` and `b`
- model: the log-likelihood of a banana-shaped density, a deterministic
  function of `a` and `b`, as the one scalar state `loglik`
- likelihood: reads the state `loglik`; it has no data, so the `mcmc` command
  needs no observation and the `manufacture` command does not apply

Run from the root directory:

    uv run python examples/mcmc_custom_likelihood.py mcmc --config examples/mcmc_custom_likelihood.toml
"""

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from scientific_data_factory.cli import run
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import Grid
from scientific_data_factory.likelihoods import Likelihood
from scientific_data_factory.models import Model
from scientific_data_factory.priors import GaussianPrior
from scientific_data_factory.variables import Variable

# --------------------------------------
# Model
# --------------------------------------


@dataclass(frozen=True)
class BananaLogLikelihood(Model):
    """Log-likelihood of a banana-shaped density in the parameters `a` and `b`.

    The state `loglik` is `-(b - curvature * a^2)^2 / (2 * width^2)`, so the
    likelihood is largest along the parabola `b = curvature * a^2`.

    Attributes:
        curvature: Curvature of the parabola; a setting.
        width: Standard deviation across the parabola; a setting.
    """

    curvature: float = 1.0
    width: float = 0.2
    setting_fields: ClassVar[tuple[str, ...]] = ("curvature", "width")

    def __post_init__(self) -> None:
        """Validate the grid and the width.

        Raises:
            ValueError: If the grid has axes or `width` is not positive.
        """
        super().__post_init__()
        if self.grid.axes:
            raise ValueError(
                f"the grid must have no axes, got ({self.grid.describe()}); pass Grid()"
            )
        if not self.width > 0:
            raise ValueError(f"width must be positive, got {self.width}")

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Scalars `a` and `b`."""
        return (Variable("a"), Variable("b"))

    @property
    def defaults(self) -> Mapping[str, float]:
        """Default values: the vertex of the parabola."""
        return {"a": 0.0, "b": 0.0}

    @property
    def states(self) -> tuple[Variable, ...]:
        """The scalar state `loglik`."""
        return (Variable("loglik", self.grid),)

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return the log-likelihood at one parameter vector.

        Args:
            model_params: Parameters `(a, b)`.
            rng: Random number generator (unused).

        Returns:
            The log-likelihood, shape `(1,)`.
        """
        del rng  # unused
        a, b = model_params
        residual = (b - self.curvature * a**2) / self.width
        return np.array([-0.5 * residual**2])


# --------------------------------------
# Likelihood
# --------------------------------------


@dataclass(frozen=True)
class StateLogLikelihood(Likelihood):
    """Likelihood whose log-likelihood is one scalar state of the model.

    Attributes:
        state_name: Name of the state that holds the log-likelihood.
    """

    state_name: str = "loglik"

    def check_model_output(self, model: Model) -> None:
        """Check that the model has the state and that it is a scalar.

        Args:
            model: Model of the spec.

        Raises:
            ValueError: If the model has no such state or its grid has axes.
        """
        names = [v.name for v in model.states]
        if self.state_name not in names:
            raise ValueError(
                f"state {self.state_name!r} is not a state of the model; "
                f"choose from {names}"
            )
        if model.grid.axes:
            raise ValueError(
                f"state {self.state_name!r} must be a scalar, but the model's "
                f"grid has axes ({model.grid.describe()})"
            )

    def log_likelihood(self, state: np.ndarray, model: Model) -> float:
        """Return the state that holds the log-likelihood.

        Args:
            state: Model output of shape `(n_state_vars,)`.
            model: Model whose `states` label `state`.

        Returns:
            The log-likelihood.
        """
        index = [v.name for v in model.states].index(self.state_name)
        return float(state[index])


# --------------------------------------
# Spec
# --------------------------------------

SPEC = FactorySpec(
    name="banana",
    prior=GaussianPrior(
        parameters=(Variable("a"), Variable("b")),
        mean={"a": 0.0, "b": 0.0},
        stddev={"a": 1.0, "b": 2.0},
    ),
    model=BananaLogLikelihood(grid=Grid()),
    likelihood=StateLogLikelihood(),
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
