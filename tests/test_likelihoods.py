# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the observation operator, the additive noise likelihood, and the likelihood checks of a spec."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from helpers import TOY_GRID, TOY_SPEC, ToyModel, with_nt, with_observation
from scientific_data_factory.factories.ar1.factory import SPEC as AR1_SPEC
from scientific_data_factory.factories.fhn.factory import SG_SPEC as FHNSG_SPEC
from scientific_data_factory.factories.fhn.factory import SPEC as FHN_SPEC
from scientific_data_factory.factories.fhn.model import FitzhughNagumo
from scientific_data_factory.grids import time_grid
from scientific_data_factory.likelihoods import (
    AdditiveNoiseLikelihood,
    ObservationOperator,
    observation_axis_path,
)
from scientific_data_factory.noise import AR1Noise, GaussianNoise

SPEC = with_nt(FHN_SPEC, 200)
TRUE_SAMPLED_PARAMS = np.array([0.5, 0.3])
LIKELIHOOD = AdditiveNoiseLikelihood(
    operator=ObservationOperator(("x",), (("timesteps", 10),)),
    noise=AR1Noise(rho=0.7),
    sigma={"x": 0.1},
    observation_file="observation.npy",
)


def test_observation_operator_selects_and_strides() -> None:
    """Check that the operator selects the named rows in order and strides the grid."""
    operator = ObservationOperator(("y", "x"), (("timesteps", 3),))
    model = FitzhughNagumo(grid=time_grid(10, 0.2))
    state = np.arange(20.0).reshape(2, 10)
    grid = operator.observed_grid(model)
    np.testing.assert_allclose(grid.points("timesteps"), [0.0, 0.6, 1.2, 1.8])
    np.testing.assert_array_equal(operator.observe(model, state), state[[1, 0], ::3])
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
    grid = operator.observed_grid(ToyModel())
    assert grid.shape == (4, 3)
    assert grid.points("q").tobytes() == TOY_GRID.points("q").tobytes()
    assert grid.points("x").tobytes() == TOY_GRID.points("x")[::2].tobytes()
    observed = operator.observe(ToyModel(), state)
    np.testing.assert_array_equal(observed, state[:, :, ::2].reshape(1, 12))
    with pytest.raises(ValueError, match=r"unknown axes \['t'\]"):
        ObservationOperator(("u",), (("t", 2),)).observed_grid(ToyModel())


@pytest.mark.parametrize(
    ("operator", "match"),
    [
        (
            ObservationOperator(("x",), (("timesteps", 10),)),
            "leaves 1 observed point, need at least 2",
        ),
        (ObservationOperator(("v",)), r"unknown state names \['v'\].*\['x', 'y'\]"),
    ],
)
def test_observed_grid_rejects(operator: ObservationOperator, match: str) -> None:
    """Check that a stride leaving one point or an unknown name is rejected."""
    with pytest.raises(ValueError, match=match):
        operator.observed_grid(FitzhughNagumo(grid=time_grid(10, 0.2)))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"sigma": {"y": 0.1}}, r"one value per observed state \['x'\]"),
        ({"sigma": {"x": 0.0}}, "positive and finite"),
        ({"sigma": {"x": float("inf")}}, "positive and finite"),
        ({"observation_file": "observation.txt"}, r"\.npy path"),
        ({"observation_file": ""}, r"\.npy path"),
    ],
)
def test_additive_noise_likelihood_rejects(
    changes: dict[str, object], match: str
) -> None:
    """Check that sigma keys or values and a non-npy observation file are rejected."""
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(LIKELIHOOD, **changes)


def test_observation_file_is_the_only_setting() -> None:
    """Check that the likelihood's setting is its observation file, and the spec exposes it."""
    assert list(LIKELIHOOD.settings()) == ["observation_file"]
    assert LIKELIHOOD.settings()["observation_file"].default == "observation.npy"
    other = SPEC.with_settings({"observation_file": "other.npy"})
    assert isinstance(other.likelihood, AdditiveNoiseLikelihood)
    assert other.likelihood.observation_path == Path("other.npy")
    assert "observation_file" in SPEC.settings()


def test_data_files_are_the_observation_and_its_axes() -> None:
    """Check the observation file and the axis files next to it."""
    likelihood = dataclasses.replace(LIKELIHOOD, observation_file="d/obs.npy")
    assert likelihood.data_files(SPEC.model) == (
        Path("d/obs.npy"),
        Path("d/obs_timesteps.npy"),
    )
    assert observation_axis_path(Path("d/obs.npy"), "x") == Path("d/obs_x.npy")


def test_log_likelihood_reads_the_observation(tmp_path: Path) -> None:
    """Check that the log-likelihood is the noise model's on the observed output."""
    spec = with_observation(SPEC, tmp_path, TRUE_SAMPLED_PARAMS)
    likelihood = spec.likelihood
    assert isinstance(likelihood, AdditiveNoiseLikelihood)
    likelihood.check_data(spec.model)
    state = spec.model.simulate(
        spec.map_to_model_params(TRUE_SAMPLED_PARAMS), np.random.default_rng(0)
    )
    observed = np.load(tmp_path / "observation.npy")[0]
    expected = likelihood.noise.log_likelihood(
        likelihood.operator.observe(spec.model, state),
        observed,
        likelihood.sigma_array,
    )
    assert likelihood.log_likelihood(state, spec.model) == expected
    assert likelihood.observation.dtype == np.float64


def test_check_data_rejects_mismatched_files(tmp_path: Path) -> None:
    """Check that a missing file, a wrong shape, or other axis points are rejected."""
    spec = with_observation(SPEC, tmp_path, TRUE_SAMPLED_PARAMS)
    likelihood = spec.likelihood
    assert isinstance(likelihood, AdditiveNoiseLikelihood)

    # another grid of the same model: another nt, then another dt
    longer = with_nt(spec, 300)
    assert longer.likelihood is not None
    with pytest.raises(ValueError, match="has 20 points, the observed grid"):
        longer.likelihood.check_data(longer.model)
    finer = spec.with_settings({"dt": 0.1})
    assert finer.likelihood is not None
    with pytest.raises(ValueError, match="axis file .* differs from the points"):
        finer.likelihood.check_data(finer.model)

    # a wrong shape of the observation, and a missing file
    np.save(tmp_path / "flat.npy", np.zeros((20,)))
    flat = spec.with_settings({"observation_file": str(tmp_path / "flat.npy")})
    assert flat.likelihood is not None
    with pytest.raises(ValueError, match=r"has shape \(20,\), expected \(1, 1, "):
        flat.likelihood.check_data(flat.model)
    missing = spec.with_settings({"observation_file": str(tmp_path / "none.npy")})
    assert missing.likelihood is not None
    with pytest.raises(FileNotFoundError):
        missing.likelihood.check_data(missing.model)


def test_spec_checks_the_model_output() -> None:
    """Check that the spec rejects a likelihood its model output does not fit."""
    with pytest.raises(ValueError, match=r"factory 'fhn': likelihood: unknown state"):
        dataclasses.replace(
            SPEC,
            likelihood=dataclasses.replace(
                LIKELIHOOD,
                operator=ObservationOperator(("v",)),
                sigma={"v": 0.1},
            ),
        )
    # AR(1) noise needs a grid of one axis
    two_axes = AdditiveNoiseLikelihood(
        operator=ObservationOperator(("u",), (("x", 2),)),
        noise=AR1Noise(),
        sigma={"u": 0.1},
        observation_file="observation.npy",
    )
    with pytest.raises(ValueError, match="factory 'toy': likelihood: .*one axis"):
        dataclasses.replace(TOY_SPEC, likelihood=two_axes)
    gaussian = dataclasses.replace(two_axes, noise=GaussianNoise())
    assert dataclasses.replace(TOY_SPEC, likelihood=gaussian).likelihood == gaussian


def test_spec_rejects_loaded_prior_and_stochastic_model() -> None:
    """Check that a likelihood needs a prior density and a deterministic model."""
    assert FHNSG_SPEC.likelihood is None
    with pytest.raises(TypeError, match="log_density"):
        dataclasses.replace(FHNSG_SPEC, likelihood=LIKELIHOOD)
    ar1_likelihood = dataclasses.replace(
        LIKELIHOOD, operator=ObservationOperator(("v0",)), sigma={"v0": 0.1}
    )
    with pytest.raises(TypeError, match="stochastic"):
        dataclasses.replace(AR1_SPEC, likelihood=ar1_likelihood)
