# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Shared helpers for the tests that are not fixtures."""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import Axis, Grid, time_grid, uniform_axis
from scientific_data_factory.likelihoods import (
    AdditiveNoiseLikelihood,
    observation_axis_path,
)
from scientific_data_factory.manufacture import manufacture_observation
from scientific_data_factory.models import Model
from scientific_data_factory.priors import GaussianPrior, Prior
from scientific_data_factory.seeding import POSTERIOR_STAGE, rng_for
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.subsets import DatasetSlice
from scientific_data_factory.variables import Variable, VariableLayout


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
    def n_prior_params(self) -> int:
        """Number of prior params, 2."""
        return 2

    @property
    def cov(self) -> np.ndarray:
        """Covariance matrix of the Gaussian, shape `(2, 2)`."""
        sd0, sd1 = self.sd
        off = self.corr * sd0 * sd1
        return np.array([[sd0**2, off], [off, sd1**2]])

    def log_prior(self, prior_params: np.ndarray) -> float:
        """Return the log density of the box prior up to a constant.

        Args:
            prior_params: Sampled params of shape `(2,)`.

        Returns:
            `0.0` inside the closed box `mean ± width * sd`, `-inf` outside.
        """
        prior_params = np.asarray(prior_params, dtype=np.float64)
        mean = np.asarray(self.mean)
        half = self.width * np.asarray(self.sd)
        inside = np.all((prior_params >= mean - half) & (prior_params <= mean + half))
        return 0.0 if inside else -np.inf

    def log_likelihood(self, prior_params: np.ndarray) -> float:
        """Return the exact bivariate Gaussian log density, constant included.

        Args:
            prior_params: Sampled params of shape `(2,)`.

        Returns:
            The log density at `prior_params`.
        """
        z = np.asarray(prior_params, dtype=np.float64) - np.asarray(self.mean)
        cov = self.cov
        _, logdet = np.linalg.slogdet(cov)
        quad = float(z @ np.linalg.solve(cov, z))
        return -0.5 * quad - np.log(2.0 * np.pi) - 0.5 * float(logdet)

    def __call__(self, prior_params: np.ndarray) -> float:
        """Return the log posterior, as `LogPosterior.__call__`.

        Args:
            prior_params: Sampled params of shape `(2,)`.

        Returns:
            `log_prior + log_likelihood`, `-inf` outside the box.
        """
        lp = self.log_prior(prior_params)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(prior_params)

    def initial_points(self, n: int, seed: int) -> np.ndarray:
        """Draw starting points uniformly from the box `mean ± 3 * sd`.

        Args:
            n: Number of points.
            seed: Seed of `rng_for(seed, "initial_points", POSTERIOR_STAGE)`.

        Returns:
            Float64 points of shape `(n, 2)`.

        Raises:
            ValueError: If `n < 1`.
        """
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        rng = rng_for(seed, "initial_points", POSTERIOR_STAGE)
        mean = np.asarray(self.mean)
        half = 3.0 * np.asarray(self.sd)
        return rng.uniform(mean - half, mean + half, size=(n, 2)).astype(np.float64)


def shaped(name: str, *shape: int) -> Variable:
    """Return a variable on a grid of index axes `i0, i1, ...`.

    Args:
        name: Variable name.
        *shape: Number of points per axis, each at least 1.

    Returns:
        `Variable(name, grid)` with `grid.shape == shape`; equal shapes give
        equal grids.
    """
    axes = tuple(uniform_axis(f"i{k}", 0.0, 1.0, n) for k, n in enumerate(shape))
    return Variable(name, Grid(axes))


def column_shape(column: dict[str, Any]) -> tuple[int, ...]:
    """Return the shape of a sidecar column from the record of its grid.

    Args:
        column: Column entry `{"name", "grid"}` of a sidecar.

    Returns:
        `n` of each uniform axis, else the number of its points.
    """
    return tuple(
        axis["n"] if "n" in axis else len(axis["points"])
        for axis in column["grid"]["axes"]
    )


# toy grid with two irregular axes of 4 and 5 points
TOY_GRID = Grid(
    (Axis("q", (0.0, 0.5, 2.0, 3.0)), Axis("x", (-1.0, 0.1, 0.25, 0.7, 4.0)))
)
TOY_PARAMETERS = (Variable("a"), shaped("w", 2, 3))


@dataclass(frozen=True)
class ToyModel(Model):
    """Deterministic model `u = a * q + sum(w * c) * x**2` on the axes q and x.

    `c` holds the weights `1, 2, ..., 6` in the shape of `w`, so every
    element of `w` changes the output. The model has no solver tolerances.
    Module-level and frozen, so it pickles into process pools.
    """

    grid: Grid = field(default=TOY_GRID, kw_only=True)

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the scalar `a` and the array `w` of shape `(2, 3)`."""
        return TOY_PARAMETERS

    @property
    def defaults(self) -> dict[str, float]:
        """Return the default per parameter."""
        return {"a": 1.0, "w": 0.0}

    @property
    def states(self) -> tuple[Variable, ...]:
        """Return the state `u` on the model's grid."""
        return (Variable("u", self.grid),)

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return the field of shape `(1, len(q), len(x))`.

        Args:
            model_params: Full parameter vector in the flat layout of `parameters`.
            rng: Random number generator (unused).

        Returns:
            The field `u`, shape `(1, *grid.shape)`.
        """
        del rng  # unused
        values = VariableLayout(self.parameters).unflatten(np.asarray(model_params))
        weight = float(np.sum(values["w"] * np.arange(1.0, 7.0).reshape(2, 3)))
        q = self.grid.points("q")[:, np.newaxis]
        x = self.grid.points("x")[np.newaxis, :]
        return (float(values["a"]) * q + weight * x**2)[np.newaxis]


@dataclass(frozen=True)
class ToyStatistics(Statistics):
    """Mean of `u` and its slope along `q` at the first `x`.

    The slope `(u[-1, 0] - u[0, 0]) / (q[-1] - q[0])` equals `a` of
    `ToyModel`, and indexing by `q` and `x` fails on flattened states.
    Module-level and frozen, so it pickles into process pools.
    """

    @property
    def names(self) -> tuple[str, ...]:
        """Return the statistic names."""
        return ("mean_u", "slope_q")

    def summarize(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Return the mean of `u` and its slope along `q` at the first `x`.

        Args:
            state: States of shape `(1, len(q), len(x))`.
            grid: Grid with the axes `q` and `x`.

        Returns:
            The statistics, shape `(2,)`.

        Raises:
            ValueError: If `state` does not have the shape `(1, *grid.shape)`.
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
    prior=GaussianPrior(
        TOY_PARAMETERS, mean={"a": 1.0, "w": 0.0}, stddev={"a": 0.2, "w": 1.0}
    ),
    model=ToyModel(),
    statistics=ToyStatistics(),
    splits={"test": 4, "train": 6},
)

# Tiny fhn manufacture and MCMC run: 20 observed points of the fhn likelihood,
# 4 emcee walkers, 20 steps; `write_mcmc_config` fills in OBSERVATION_FILE
OBSERVATION_FILE = "{observation_file}"
TINY_MCMC_CONFIG = f"""\
[spec]
nt = 200
dt = 0.2
observation_file = "{OBSERVATION_FILE}"

[manufacture]
true_prior_params = {{ alpha = 0.7, beta = 0.8 }}
noise_level = 0.05
seed = 0

[mcmc]
n_steps = 20
seed = 1

[mcmc.sampler]
name = "emcee"
n_walkers = 4
move = "de"
"""


def with_nt(spec: FactorySpec, nt: int) -> FactorySpec:
    """Return a spec whose model runs on `nt` time points.

    Args:
        spec: Factory spec of a time model.
        nt: Number of time points.

    Returns:
        The spec with `model.with_settings({"nt": nt})`.
    """
    return dataclasses.replace(spec, model=spec.model.with_settings({"nt": nt}))


def with_observation(
    spec: FactorySpec,
    directory: Path,
    true_prior_params: np.ndarray,
    noise_level: float = 0.05,
    seed: int = 0,
) -> FactorySpec:
    """Manufacture and save an observation, and return the spec that reads it.

    Args:
        spec: Factory spec with an `AdditiveNoiseLikelihood`.
        directory: Directory of `observation.npy` and its axis files.
        true_prior_params: True prior params of the observation.
        noise_level: Noise std relative to the std of each clean variable.
        seed: Seed of the noise.

    Returns:
        The spec with `observation_file` in `directory` and the likelihood's
        `sigma` set to the manufactured one.
    """
    path = directory / "observation.npy"
    spec = spec.with_settings({"observation_file": str(path)})
    obs = manufacture_observation(
        spec, np.asarray(true_prior_params), noise_level, seed
    )
    np.save(path, obs.data[None])
    for axis in obs.grid.axis_names:
        np.save(observation_axis_path(path, axis), obs.grid.points(axis))
    likelihood = spec.likelihood
    assert isinstance(likelihood, AdditiveNoiseLikelihood), (
        f"expected an AdditiveNoiseLikelihood, got {likelihood}"
    )
    sigma = dict(zip(likelihood.operator.state_names, obs.sigma.tolist(), strict=True))
    return dataclasses.replace(
        spec, likelihood=dataclasses.replace(likelihood, sigma=sigma)
    )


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
    directory: Path,
    text: str = TINY_MCMC_CONFIG,
    name: str = "tiny.toml",
    observation: str = "fhn_observation.npy",
) -> Path:
    """Write a manufacture and MCMC config file.

    Args:
        directory: Directory of the file.
        text: Content of the file; `OBSERVATION_FILE` becomes
            `<directory>/<observation>`.
        name: File name.
        observation: File name of the observation.

    Returns:
        The path of the file.
    """
    path = directory / name
    path.write_text(text.replace(OBSERVATION_FILE, str(directory / observation)))
    return path


def dataset_slice(
    prior: Prior,
    prior_params: np.ndarray | list[list[float]],
    subset: str = "train",
    n_state_vars: int = 1,
    n_timesteps: int = 1,
) -> DatasetSlice:
    """Build a dataset slice with the given prior params rows and zero states.

    Args:
        prior: Prior of the slice.
        prior_params: Prior params of shape `(n, n_params)`, one row per sample.
        subset: Subset name.
        n_state_vars: Number of state variables of the zero states.
        n_timesteps: Number of time points of the zero states.

    Returns:
        Slice with one replica, states of shape
        `(n, 1, n_state_vars, n_timesteps)`, the time grid `0, 1, ...`, and
        no statistics.
    """
    prior_params = np.asarray(prior_params, dtype=np.float64)
    n = len(prior_params)
    return DatasetSlice(
        subset=subset,
        n_replicas=1,
        prior_params=prior_params,
        states=np.zeros((n, 1, n_state_vars, n_timesteps)),
        stats=None,
        grid=time_grid(n_timesteps, 1.0),
        prior=prior,
    )
