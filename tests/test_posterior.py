# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the observation operator, manufactured observations, and the log posterior."""

import dataclasses
import multiprocessing
from dataclasses import dataclass

import numpy as np
import pytest

from helpers import TOY_GRID, TOY_SPEC, ToyModel, shaped, with_nt
from scientific_data_factory.factories.ar1.factory import SPEC as AR1_SPEC
from scientific_data_factory.factories.fhn.factory import SG_SPEC as FHNSG_SPEC
from scientific_data_factory.factories.fhn.factory import SPEC as FHN_SPEC
from scientific_data_factory.factories.fhn.model import FitzhughNagumo
from scientific_data_factory.factories.lorenz63.factory import SPEC as LORENZ_SPEC
from scientific_data_factory.grids import time_grid
from scientific_data_factory.noise import AR1Noise, GaussianNoise
from scientific_data_factory.ode import SimulationError
from scientific_data_factory.posterior import (
    LogPosterior,
    Observation,
    ObservationOperator,
    manufacture_observation,
)
from scientific_data_factory.priors import TruncatedGaussianPrior
from scientific_data_factory.seeding import POSTERIOR_STAGE, rng_for
from scientific_data_factory.variables import Variable

SPEC = with_nt(FHN_SPEC, 200)
LORENZ = with_nt(LORENZ_SPEC, 40)
TRUE_SAMPLED_PARAMS = np.array([0.5, 0.3])
LORENZ_TRUE_SAMPLED_PARAMS = np.array([10.0, 28.0, 8.0 / 3.0])
OPERATOR = ObservationOperator(("x",), (("timesteps", 5),))
NOISE = GaussianNoise(0.05)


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
def observation() -> Observation:
    """Return the FHN observation of the voltage at stride 5 with Gaussian noise."""
    return manufacture_observation(SPEC, OPERATOR, NOISE, TRUE_SAMPLED_PARAMS, seed=0)


@pytest.fixture(scope="module")
def log_post(observation: Observation) -> LogPosterior:
    """Return the FHN log posterior of the module observation."""
    return LogPosterior(SPEC, OPERATOR, NOISE, observation)


@pytest.fixture(scope="module")
def lorenz_post() -> LogPosterior:
    """Return the short lorenz63 log posterior of an x observation at LORENZ_TRUE_SAMPLED_PARAMS."""
    operator = ObservationOperator(("x",))
    obs = manufacture_observation(
        LORENZ, operator, NOISE, LORENZ_TRUE_SAMPLED_PARAMS, seed=0
    )
    return LogPosterior(LORENZ, operator, NOISE, obs)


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


def test_simulation_error_gives_minus_inf(observation: Observation) -> None:
    """Check that a SimulationError gives -inf and a -inf prior skips the model."""
    spec = dataclasses.replace(SPEC, model=FailingModel(grid=SPEC.model.grid))
    failing = LogPosterior(spec, OPERATOR, NOISE, observation)
    assert np.isfinite(failing.log_prior(TRUE_SAMPLED_PARAMS))
    assert failing.log_likelihood(TRUE_SAMPLED_PARAMS) == -np.inf
    assert failing(TRUE_SAMPLED_PARAMS) == -np.inf
    # the stub raises AssertionError if the model is evaluated
    uncalled = LogPosterior(
        dataclasses.replace(SPEC, model=UncalledModel(grid=SPEC.model.grid)),
        OPERATOR,
        NOISE,
        observation,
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


def test_observation_is_reproducible(observation: Observation) -> None:
    """Check that the same seed gives identical data and another seed different data."""
    same = manufacture_observation(SPEC, OPERATOR, NOISE, TRUE_SAMPLED_PARAMS, seed=0)
    other = manufacture_observation(SPEC, OPERATOR, NOISE, TRUE_SAMPLED_PARAMS, seed=1)
    np.testing.assert_array_equal(same.data, observation.data)
    np.testing.assert_array_equal(same.sigma, observation.sigma)
    assert not np.array_equal(other.data, observation.data)


def test_observation_records_settings() -> None:
    """Check that the observation records its settings and they reproduce the data."""
    operator = ObservationOperator(("x", "y"), (("timesteps", 4),))
    noise = AR1Noise(noise_level=0.1, rho=0.5)
    obs = manufacture_observation(
        SPEC, operator, noise, TRUE_SAMPLED_PARAMS, seed=3, rtol=1e-7, atol=1e-9
    )
    np.testing.assert_array_equal(obs.true_prior_params, TRUE_SAMPLED_PARAMS)
    assert obs.true_prior_params.dtype == np.float64
    assert obs.operator == operator
    assert obs.noise == noise
    rtol, atol = obs.rtol, obs.atol
    assert (obs.seed, rtol, atol) == (3, 1e-7, 1e-9)
    assert rtol is not None and atol is not None
    assert obs.data.dtype == np.float64 and obs.sigma.dtype == np.float64
    assert obs.data.shape == (2, 50) and obs.sigma.shape == (2,)
    observed = obs.grid.points("timesteps")
    assert observed.tobytes() == SPEC.model.grid.points("timesteps")[::4].tobytes()
    again = manufacture_observation(
        SPEC,
        obs.operator,
        obs.noise,
        obs.true_prior_params,
        seed=obs.seed,
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_array_equal(again.data, obs.data)
    np.testing.assert_array_equal(again.sigma, obs.sigma)


def test_log_posterior_rejects_other_operator_or_noise(
    observation: Observation,
) -> None:
    """Check that another stride or noise level than the observation's raises ValueError."""
    with pytest.raises(ValueError, match="observation_operator"):
        LogPosterior(
            SPEC, ObservationOperator(("x",), (("timesteps", 4),)), NOISE, observation
        )
    with pytest.raises(ValueError, match="noise"):
        LogPosterior(SPEC, OPERATOR, GaussianNoise(0.1), observation)
    with pytest.raises(ValueError, match="noise"):
        LogPosterior(SPEC, OPERATOR, AR1Noise(0.05), observation)


def test_observation_operator_selects_and_strides() -> None:
    """Check that the operator selects the named rows in order and strides the grid."""
    operator = ObservationOperator(("y", "x"), (("timesteps", 3),))
    model = FitzhughNagumo(grid=time_grid(10, 0.2))
    state = np.arange(20.0).reshape(2, 10)
    observed, grid = operator.observe(model, state)
    assert grid == operator.check(model)
    np.testing.assert_allclose(grid.points("timesteps"), [0.0, 0.6, 1.2, 1.8])
    np.testing.assert_array_equal(observed, state[[1, 0], ::3])
    for bad in ((), ("x", "x")):
        with pytest.raises(ValueError, match="state_names"):
            ObservationOperator(bad)
    with pytest.raises(ValueError, match="stride of axis 'timesteps'"):
        ObservationOperator(("x",), (("timesteps", 0),))
    with pytest.raises(ValueError, match="lists an axis twice"):
        ObservationOperator(("x",), (("timesteps", 2), ("timesteps", 3)))


def test_observation_operator_strides_per_axis() -> None:
    """Check axis strides on two axes, the flattened rows, and an unknown axis."""
    operator = ObservationOperator(("u",), (("x", 2),))
    state = np.arange(20.0).reshape(1, 4, 5)
    observed, grid = operator.observe(ToyModel(), state)
    assert grid.shape == (4, 3)
    assert grid.points("q").tobytes() == TOY_GRID.points("q").tobytes()
    assert grid.points("x").tobytes() == TOY_GRID.points("x")[::2].tobytes()
    np.testing.assert_array_equal(observed, state[:, :, ::2].reshape(1, 12))
    with pytest.raises(ValueError, match=r"unknown axes \['t'\]"):
        ObservationOperator(("u",), (("t", 2),)).check(ToyModel())


def test_observation_on_grid_without_tolerances() -> None:
    """Check an observation of a model without rtol and atol on a two-axis grid."""
    operator = ObservationOperator(("u",), (("x", 2),))
    prior_params = np.array([1.1, 0.5, -0.2, 0.3, 0.0, 0.1, -0.4])
    obs = manufacture_observation(TOY_SPEC, operator, NOISE, prior_params, seed=0)
    assert obs.rtol is None and obs.atol is None
    assert obs.grid == TOY_GRID.subgrid({"x": 2})
    assert obs.data.shape == (1, 12)
    clean = ToyModel().simulate(prior_params, np.random.default_rng())[:, :, ::2]
    np.testing.assert_array_equal(obs.sigma, NOISE.sigma(clean.reshape(1, 12)))
    log_post = LogPosterior(TOY_SPEC, operator, NOISE, obs)
    assert log_post.n_prior_params == 7
    assert log_post.parameters == (Variable("a"), shaped("w", 2, 3))
    assert np.isfinite(log_post(prior_params))
    # AR(1) noise needs a grid with one axis
    with pytest.raises(ValueError, match="one axis"):
        manufacture_observation(TOY_SPEC, operator, AR1Noise(), prior_params, seed=0)


def test_unknown_state_name_raises() -> None:
    """Check that an unknown state name raises naming it and the known names."""
    operator = ObservationOperator(("x", "v"))
    model = FitzhughNagumo(grid=time_grid(5, 0.2))
    with pytest.raises(ValueError, match=r"\['v'\].*\['x', 'y'\]"):
        operator.observe(model, np.zeros((2, 5)))


@pytest.mark.parametrize(
    ("operator", "match"),
    [
        (
            ObservationOperator(("x",), (("timesteps", 10),)),
            "leaves 1 observed point, need at least 2",
        ),
        (ObservationOperator(("v",)), r"unknown state names \['v'\]"),
    ],
)
def test_operator_errors_raise_before_any_solve(
    operator: ObservationOperator, match: str
) -> None:
    """Check that a stride leaving one point or an unknown name raises before any solve."""
    # the failing model raises SimulationError if it is ever solved
    spec = dataclasses.replace(SPEC, model=FailingModel(grid=time_grid(10, 0.2)))
    with pytest.raises(ValueError, match=match):
        manufacture_observation(spec, operator, NOISE, TRUE_SAMPLED_PARAMS, seed=0)


def test_rejects_loaded_prior_and_stochastic_model(observation: Observation) -> None:
    """Check that the fhnsg and ar1 specs raise TypeError."""
    with pytest.raises(TypeError, match="log_density"):
        manufacture_observation(
            FHNSG_SPEC, OPERATOR, NOISE, TRUE_SAMPLED_PARAMS, seed=0
        )
    with pytest.raises(TypeError, match="log_density"):
        LogPosterior(FHNSG_SPEC, OPERATOR, NOISE, observation)
    ar1_operator = ObservationOperator(("v0",))
    with pytest.raises(TypeError, match="stochastic"):
        manufacture_observation(
            AR1_SPEC, ar1_operator, NOISE, np.array([0.7, 0.07]), seed=0
        )
    with pytest.raises(TypeError, match="stochastic"):
        LogPosterior(AR1_SPEC, OPERATOR, NOISE, observation)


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
