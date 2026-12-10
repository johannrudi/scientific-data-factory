# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Shared helpers for the tests that are not fixtures."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grid import Axis, Grid, RectilinearGrid, TimeGrid
from scientific_data_factory.model import Model
from scientific_data_factory.prior import GaussianPrior, Prior
from scientific_data_factory.seeding import POSTERIOR_STAGE, rng_for
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.subsets import DatasetSlice
from scientific_data_factory.variable import Variable, VariableLayout


@dataclass(frozen=True)
class GaussianTarget:
    """Analytic 2-D Gaussian posterior with a wide box prior, for the samplers.

    Module-level and frozen, so it pickles into process pools.

    Attributes:
        mean: Mean per coordinate.
        sd: Standard deviation per coordinate.
        corr: Correlation of the two coordinates.
        width: Half-width of the prior box in standard deviations.
    """

    mean: tuple[float, ...] = (1.0, -2.0)
    sd: tuple[float, ...] = (0.5, 2.0)
    corr: float = 0.8
    width: float = 10.0

    @property
    def n_params(self) -> int:
        """Number of parameters, 2."""
        return 2

    @property
    def cov(self) -> np.ndarray:
        """Covariance matrix of the Gaussian, shape ``(2, 2)``."""
        sd0, sd1 = self.sd
        off = self.corr * sd0 * sd1
        return np.array([[sd0**2, off], [off, sd1**2]])

    def log_prior(self, theta: np.ndarray) -> float:
        """Return the log density of the box prior up to a constant.

        Args:
            theta: Parameter vector of shape ``(2,)``.

        Returns:
            ``0.0`` inside the closed box ``mean ± width * sd``, ``-inf`` outside.
        """
        theta = np.asarray(theta, dtype=np.float64)
        mean = np.asarray(self.mean)
        half = self.width * np.asarray(self.sd)
        inside = np.all((theta >= mean - half) & (theta <= mean + half))
        return 0.0 if inside else -np.inf

    def log_likelihood(self, theta: np.ndarray) -> float:
        """Return the exact bivariate Gaussian log density, constant included.

        Args:
            theta: Parameter vector of shape ``(2,)``.

        Returns:
            The log density at ``theta``.
        """
        z = np.asarray(theta, dtype=np.float64) - np.asarray(self.mean)
        cov = self.cov
        _, logdet = np.linalg.slogdet(cov)
        quad = float(z @ np.linalg.solve(cov, z))
        return -0.5 * quad - np.log(2.0 * np.pi) - 0.5 * float(logdet)

    def __call__(self, theta: np.ndarray) -> float:
        """Return the log posterior, as ``LogPosterior.__call__``.

        Args:
            theta: Parameter vector of shape ``(2,)``.

        Returns:
            ``log_prior + log_likelihood``, ``-inf`` outside the box.
        """
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(theta)

    def initial_points(self, n: int, seed: int) -> np.ndarray:
        """Draw starting points uniformly from the box ``mean ± 3 * sd``.

        Args:
            n: Number of points.
            seed: Seed of ``rng_for(seed, "initial_points", POSTERIOR_STAGE)``.

        Returns:
            Float64 points of shape ``(n, 2)``.

        Raises:
            ValueError: If ``n < 1``.
        """
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        rng = rng_for(seed, "initial_points", POSTERIOR_STAGE)
        mean = np.asarray(self.mean)
        half = 3.0 * np.asarray(self.sd)
        return rng.uniform(mean - half, mean + half, size=(n, 2)).astype(np.float64)


# toy grid with two irregular axes of 4 and 5 points
TOY_GRID = RectilinearGrid(
    (Axis("q", (0.0, 0.5, 2.0, 3.0)), Axis("x", (-1.0, 0.1, 0.25, 0.7, 4.0)))
)
TOY_PARAMETERS = (Variable("a"), Variable("w", (2, 3)))


@dataclass(frozen=True)
class ToyModel(Model):
    """Deterministic model ``u = a * q + sum(w * c) * x**2`` on the axes q and x.

    ``c`` holds the weights ``1, 2, ..., 6`` in the shape of ``w``, so every
    element of ``w`` changes the output. The model has no solver tolerances.
    Module-level and frozen, so it pickles into process pools.
    """

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the scalar ``a`` and the array ``w`` of shape ``(2, 3)``."""
        return TOY_PARAMETERS

    @property
    def nominal(self) -> dict[str, float]:
        """Return the fill value per parameter."""
        return {"a": 1.0, "w": 0.0}

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return the state names."""
        return ("u",)

    def simulate(
        self, param: np.ndarray, grid: Grid, rng: np.random.Generator
    ) -> np.ndarray:
        """Return the field of shape ``(1, len(q), len(x))``.

        Args:
            param: Full parameter vector in the flat layout of ``parameters``.
            grid: Grid with the axes ``q`` and ``x``.
            rng: Random number generator (unused).

        Returns:
            The field ``u``, shape ``(1, *grid.shape)``.
        """
        del rng  # unused
        values = VariableLayout(self.parameters).unflatten(np.asarray(param))
        weight = float(np.sum(values["w"] * np.arange(1.0, 7.0).reshape(2, 3)))
        q = grid.points("q")[:, np.newaxis]
        x = grid.points("x")[np.newaxis, :]
        return (float(values["a"]) * q + weight * x**2)[np.newaxis]


@dataclass(frozen=True)
class ToyStatistics(Statistics):
    """Mean of ``u`` and its slope along ``q`` at the first ``x``.

    The slope ``(u[-1, 0] - u[0, 0]) / (q[-1] - q[0])`` equals ``a`` of
    ``ToyModel``, and indexing by ``q`` and ``x`` fails on flattened states.
    Module-level and frozen, so it pickles into process pools.
    """

    @property
    def names(self) -> tuple[str, ...]:
        """Return the statistic names."""
        return ("mean_u", "slope_q")

    def compute(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Return the mean of ``u`` and its slope along ``q`` at the first ``x``.

        Args:
            state: States of shape ``(1, len(q), len(x))``.
            grid: Grid with the axes ``q`` and ``x``.

        Returns:
            The statistics, shape ``(2,)``.

        Raises:
            ValueError: If ``state`` does not have the shape ``(1, *grid.shape)``.
        """
        if state.shape != (1, *grid.shape):
            raise ValueError(
                f"state has shape {state.shape}, expected {(1, *grid.shape)}"
            )
        q = grid.points("q")
        u = state[0]
        return np.array([u.mean(), (u[-1, 0] - u[0, 0]) / (q[-1] - q[0])])


TOY_SPEC = FactorySpec(
    name="toy",
    prior=GaussianPrior(TOY_PARAMETERS, mean=(1.0, 0.0), stddev=(0.2, 1.0)),
    model=ToyModel(),
    grid=TOY_GRID,
    statistics=ToyStatistics(),
    splits={"test": 4, "train": 6},
)

# tiny fhn MCMC run: 10 observed points, 4 emcee walkers, 20 steps
TINY_MCMC_CONFIG = """\
[observation]
theta_true = { alpha = 0.7, beta = 0.8 }
state_names = ["x"]
stride = 10
noise = "ar1"
noise_level = 0.05
rho = 0.7
seed = 0

[simulation]
Nt = 200
dt = 0.2

[sampler]
name = "emcee"
n_steps = 20
seed = 1
n_walkers = 4
move = "de"
"""


def fail_if_called(*args: Any, **kwargs: Any) -> NoReturn:
    """Fail if called, so a test shows that a step was not reached.

    Args:
        *args: Ignored.
        **kwargs: Ignored.

    Raises:
        AssertionError: Always.
    """
    raise AssertionError("must not be called")


def write_mcmc_config(
    directory: Path, text: str = TINY_MCMC_CONFIG, name: str = "tiny.toml"
) -> Path:
    """Write an MCMC config file.

    Args:
        directory: Directory of the file.
        text: Content of the file.
        name: File name.

    Returns:
        The path of the file.
    """
    path = directory / name
    path.write_text(text)
    return path


def dataset_slice(
    prior: Prior,
    params: np.ndarray | list[list[float]],
    subset: str = "train",
    n_state_vars: int = 1,
    n_timesteps: int = 1,
) -> DatasetSlice:
    """Build a dataset slice with the given parameter rows and zero states.

    Args:
        prior: Prior of the slice.
        params: Parameters of shape ``(n, n_params)``, one row per sample.
        subset: Subset name.
        n_state_vars: Number of state variables of the zero states.
        n_timesteps: Number of time points of the zero states.

    Returns:
        Slice with one replica, states of shape
        ``(n, 1, n_state_vars, n_timesteps)``, the time grid ``0, 1, ...``, and
        no statistics.
    """
    params = np.asarray(params, dtype=np.float64)
    n = len(params)
    return DatasetSlice(
        subset=subset,
        n_replicas=1,
        params=params,
        states=np.zeros((n, 1, n_state_vars, n_timesteps)),
        stats=None,
        grid=TimeGrid(Nt=n_timesteps, dt=1.0),
        prior=prior,
    )


def time_grid(spec: FactorySpec) -> TimeGrid:
    """Return the grid of a spec as a time grid.

    Args:
        spec: Factory spec on a time grid.

    Returns:
        ``spec.grid``.

    Raises:
        TypeError: If the spec has another grid.
    """
    if not isinstance(spec.grid, TimeGrid):
        raise TypeError(f"factory {spec.name!r} has no time grid: {spec.grid}")
    return spec.grid
