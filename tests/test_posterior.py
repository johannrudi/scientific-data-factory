# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the log posterior of a spec: prior, likelihood, and initial points."""

import dataclasses
import multiprocessing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from helpers import TOY_SPEC, with_nt, with_observation
from scientific_data_factory.factories.fhn.factory import SPEC as FHN_SPEC
from scientific_data_factory.factories.fhn.model import FitzhughNagumo
from scientific_data_factory.factories.lorenz63.factory import SPEC as LORENZ_SPEC
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.likelihoods import (
    AdditiveNoiseLikelihood,
    ObservationOperator,
)
from scientific_data_factory.noise import GaussianNoise
from scientific_data_factory.ode import SimulationError
from scientific_data_factory.posterior import LogPosterior
from scientific_data_factory.priors import TruncatedGaussianPrior
from scientific_data_factory.seeding import POSTERIOR_STAGE, rng_for

TRUE_SAMPLED_PARAMS = np.array([0.5, 0.3])
LORENZ_TRUE_SAMPLED_PARAMS = np.array([10.0, 28.0, 8.0 / 3.0])

# fhn on 200 points, the voltage observed at stride 5 with Gaussian noise
SPEC = dataclasses.replace(
    with_nt(FHN_SPEC, 200),
    likelihood=AdditiveNoiseLikelihood(
        operator=ObservationOperator(("x",), (("timesteps", 5),)),
        noise=GaussianNoise(),
        sigma={"x": 1.0},
        observation_file="observation.npy",
    ),
)

# lorenz63 on 40 points, x observed at every point with Gaussian noise
LORENZ = dataclasses.replace(
    with_nt(LORENZ_SPEC, 40),
    likelihood=AdditiveNoiseLikelihood(
        operator=ObservationOperator(("x",)),
        noise=GaussianNoise(),
        sigma={"x": 1.0},
        observation_file="observation.npy",
    ),
)


@dataclass(frozen=True)
class FailingModel(FitzhughNagumo):
    """FHN model whose solver always fails."""

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Raise SimulationError for every parameter vector."""
        raise SimulationError("stub solver failure")


@dataclass(frozen=True)
class UncalledModel(FitzhughNagumo):
    """FHN model that must never be solved."""

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Raise AssertionError, since the caller must not evaluate the model."""
        raise AssertionError("the model was evaluated")


@pytest.fixture(scope="module")
def observed_spec(tmp_path_factory: pytest.TempPathFactory) -> FactorySpec:
    """Return SPEC reading an observation at TRUE_SAMPLED_PARAMS."""
    return with_observation(SPEC, tmp_path_factory.mktemp("fhn"), TRUE_SAMPLED_PARAMS)


@pytest.fixture(scope="module")
def log_post(observed_spec: FactorySpec) -> LogPosterior:
    """Return the FHN log posterior of the module observation."""
    return LogPosterior(observed_spec)


@pytest.fixture(scope="module")
def lorenz_post(tmp_path_factory: pytest.TempPathFactory) -> LogPosterior:
    """Return the short lorenz63 log posterior of an x observation at LORENZ_TRUE_SAMPLED_PARAMS."""
    spec = with_observation(
        LORENZ, tmp_path_factory.mktemp("lorenz63"), LORENZ_TRUE_SAMPLED_PARAMS
    )
    return LogPosterior(spec)


def test_log_posterior_peaks_near_true_prior_params(log_post: LogPosterior) -> None:
    """Check that the maximum on a 5x5 grid around true_prior_params is within one grid step."""
    prior = SPEC.prior
    assert isinstance(prior, TruncatedGaussianPrior)
    step = 0.02
    offsets = step * np.arange(-2, 3)
    lo, hi = prior.variable_layout.broadcast(prior.bounds)
    assert np.all(lo < TRUE_SAMPLED_PARAMS + offsets[0])
    assert np.all(TRUE_SAMPLED_PARAMS + offsets[-1] < hi)
    values = np.array(
        [
            [log_post(TRUE_SAMPLED_PARAMS + np.array([da, db])) for db in offsets]
            for da in offsets
        ]
    )
    assert np.all(np.isfinite(values))
    i, j = np.unravel_index(np.argmax(values), values.shape)
    assert abs(int(i) - 2) <= 1 and abs(int(j) - 2) <= 1
    # require a discriminating grid, not a flat posterior
    assert values.max() - values.min() > 10.0


def test_log_posterior_is_prior_plus_likelihood(log_post: LogPosterior) -> None:
    """Check that the log posterior is the sum of its parts."""
    point = TRUE_SAMPLED_PARAMS + 0.01
    total = log_post.log_prior(point) + log_post.log_likelihood(point)
    assert log_post(point) == total


def test_minus_inf_outside_support(
    log_post: LogPosterior, lorenz_post: LogPosterior
) -> None:
    """Check that points outside the box or rejected by accept give -inf."""
    outside_fhn = np.array([1.5, 0.4])
    assert log_post.log_prior(outside_fhn) == -np.inf
    assert log_post(outside_fhn) == -np.inf

    prior = LORENZ.prior
    assert isinstance(prior, TruncatedGaussianPrior)
    negative = np.array([-1.0, 28.0, 8.0 / 3.0])
    zero = np.array([0.0, 28.0, 8.0 / 3.0])
    # the negative entry is outside the box, the zero entry only fails accept
    assert prior.log_density(negative) == -np.inf
    assert np.isfinite(prior.log_density(zero))
    for point in (negative, zero):
        assert lorenz_post.log_prior(point) == -np.inf
        assert lorenz_post(point) == -np.inf
    assert np.isfinite(lorenz_post(LORENZ_TRUE_SAMPLED_PARAMS))


def test_simulation_error_gives_minus_inf(observed_spec: FactorySpec) -> None:
    """Check that a SimulationError gives -inf and a -inf prior skips the model."""
    grid = SPEC.model.grid
    failing = LogPosterior(
        dataclasses.replace(observed_spec, model=FailingModel(grid=grid))
    )
    assert np.isfinite(failing.log_prior(TRUE_SAMPLED_PARAMS))
    assert failing.log_likelihood(TRUE_SAMPLED_PARAMS) == -np.inf
    assert failing(TRUE_SAMPLED_PARAMS) == -np.inf
    # the stub raises AssertionError if the model is evaluated
    uncalled = LogPosterior(
        dataclasses.replace(observed_spec, model=UncalledModel(grid=grid))
    )
    assert uncalled(np.array([1.5, 0.4])) == -np.inf


def test_pickles_into_pool(log_post: LogPosterior) -> None:
    """Check that a process pool gives exactly the serial log posterior values."""
    points = [
        TRUE_SAMPLED_PARAMS,
        *log_post.initial_points(3, seed=1),
        np.array([1.5, 0.4]),
    ]
    serial = [log_post(p) for p in points]
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        parallel = pool.map(log_post, points)
    assert parallel == serial


def test_missing_observation_raises_on_first_use(tmp_path: Path) -> None:
    """Check that the log posterior builds without the file and its first value raises."""
    spec = SPEC.with_settings({"observation_file": str(tmp_path / "none.npy")})
    log_post = LogPosterior(spec)
    with pytest.raises(FileNotFoundError):
        log_post(TRUE_SAMPLED_PARAMS)


def test_requires_a_likelihood() -> None:
    """Check that a spec without a likelihood raises naming the factory."""
    with pytest.raises(ValueError, match="factory 'toy' has no likelihood"):
        LogPosterior(TOY_SPEC)


def test_initial_points_in_support(lorenz_post: LogPosterior) -> None:
    """Check that initial points lie in the box and pass accept for lorenz63."""
    points = lorenz_post.initial_points(500, seed=2)
    assert points.shape == (500, 3) and points.dtype == np.float64
    prior = LORENZ.prior
    assert isinstance(prior, TruncatedGaussianPrior)
    lo, hi = prior.variable_layout.broadcast(prior.bounds)
    assert np.all((lo <= points) & (points <= hi))
    assert np.all(points > 0)
    assert all(np.isfinite(lorenz_post.log_prior(p)) for p in points)


def test_initial_points_are_reproducible(log_post: LogPosterior) -> None:
    """Check that initial points are seeded and differ from the observation stream."""
    a = log_post.initial_points(8, seed=1)
    b = log_post.initial_points(8, seed=1)
    c = log_post.initial_points(8, seed=2)
    assert a.shape == (8, 2)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    # the same draw from the observation noise stream gives other points
    from_observation_stream = SPEC.prior.sample(
        8, rng_for(1, "observation", POSTERIOR_STAGE), "initial_points"
    )
    assert not np.array_equal(a, from_observation_stream)
