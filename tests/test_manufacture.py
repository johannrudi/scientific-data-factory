# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for manufactured observations and the files of the manufacture command."""

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from helpers import (
    TINY_MCMC_CONFIG,
    TOY_GRID,
    TOY_SPEC,
    ToyModel,
    with_nt,
    write_mcmc_config,
)
from scientific_data_factory.config import load_config
from scientific_data_factory.factories.fhn.factory import SPEC as FHN_SPEC
from scientific_data_factory.factories.fhn.model import FitzhughNagumo
from scientific_data_factory.factory import axis_view
from scientific_data_factory.io import sha256_file
from scientific_data_factory.likelihoods import (
    AdditiveNoiseLikelihood,
    Likelihood,
    ObservationOperator,
)
from scientific_data_factory.manufacture import (
    execute_manufacture,
    manufacture_observation,
    manufacture_paths,
    prepare_manufacture,
    print_manufacture_config,
    relative_sigma,
)
from scientific_data_factory.models import Model
from scientific_data_factory.noise import GaussianNoise
from scientific_data_factory.seeding import POSTERIOR_STAGE
from scientific_data_factory.sidecar import read_sidecar, sidecar_path
from scientific_data_factory.variables import Variable

SPEC = with_nt(FHN_SPEC, 200)
TRUE_SAMPLED_PARAMS = np.array([0.5, 0.3])
NT_OBS = 20  # nt = 200 with the stride 10 of the fhn likelihood

# toy spec on two axes: u observed at every second x, 12 points
TOY_LIKELIHOOD = AdditiveNoiseLikelihood(
    operator=ObservationOperator(("u",), (("x", 2),)),
    noise=GaussianNoise(),
    sigma={"u": 0.1},
    observation_file="toy_observation.npy",
)
TOY = dataclasses.replace(TOY_SPEC, likelihood=TOY_LIKELIHOOD)
TOY_PRIOR_PARAMS = np.array([1.1, 0.5, -0.2, 0.3, 0.0, 0.1, -0.4])


@dataclass(frozen=True)
class UncalledModel(FitzhughNagumo):
    """FHN model that must never be solved."""

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Raise AssertionError, since the caller must not evaluate the model."""
        raise AssertionError("the model was evaluated")


@dataclass(frozen=True)
class ConstantLikelihood(Likelihood):
    """Likelihood of the same value everywhere, which manufacture cannot fill."""

    def check_model_output(self, model: Model) -> None:
        """Accept every model."""

    def log_likelihood(self, state: np.ndarray, model: Model) -> float:
        """Return 0."""
        return 0.0


def test_observation_is_reproducible() -> None:
    """Check that the same seed gives identical data and another seed different data."""
    a = manufacture_observation(SPEC, TRUE_SAMPLED_PARAMS, 0.05, seed=0)
    b = manufacture_observation(SPEC, TRUE_SAMPLED_PARAMS, 0.05, seed=0)
    c = manufacture_observation(SPEC, TRUE_SAMPLED_PARAMS, 0.05, seed=1)
    np.testing.assert_array_equal(a.data, b.data)
    np.testing.assert_array_equal(a.sigma, b.sigma)
    assert not np.array_equal(a.data, c.data)


def test_observation_has_relative_sigma_on_the_observed_grid() -> None:
    """Check the data shape and grid, and that sigma is the level times the std of the clean output."""
    obs = manufacture_observation(SPEC, TRUE_SAMPLED_PARAMS, 0.05, seed=0)
    assert obs.data.dtype == np.float64 and obs.sigma.dtype == np.float64
    assert obs.data.shape == (1, NT_OBS) and obs.sigma.shape == (1,)
    observed = obs.grid.points("timesteps")
    assert observed.tobytes() == SPEC.model.grid.points("timesteps")[::10].tobytes()
    state = SPEC.model.simulate(
        SPEC.map_to_model_params(TRUE_SAMPLED_PARAMS), np.random.default_rng(0)
    )
    clean = state[:1, ::10]
    np.testing.assert_array_equal(obs.sigma, 0.05 * clean.std(axis=1))


def test_relative_sigma_rejects_a_constant_variable() -> None:
    """Check that sigma is float64 and a constant variable raises."""
    clean = np.array([[0.0, 1.0, 2.0, 3.0], [1.0, -1.0, 1.0, -1.0]], dtype=np.float32)
    sigma = relative_sigma(clean, 0.1)
    assert sigma.dtype == np.float64
    np.testing.assert_allclose(sigma, 0.1 * clean.astype(np.float64).std(axis=1))
    with pytest.raises(ValueError, match=r"observed variables \[1\] are constant"):
        relative_sigma(np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]]), 0.1)


def test_tolerances_are_the_model_settings() -> None:
    """Check that the model's rtol and atol settings change the manufactured data."""
    tight = SPEC.with_settings({"rtol": 1e-10, "atol": 1e-12})
    a = manufacture_observation(SPEC, TRUE_SAMPLED_PARAMS, 0.05, seed=0)
    b = manufacture_observation(tight, TRUE_SAMPLED_PARAMS, 0.05, seed=0)
    assert not np.array_equal(a.data, b.data)
    np.testing.assert_allclose(a.data, b.data, atol=1e-3)


def test_observation_on_a_grid_of_two_axes() -> None:
    """Check an observation of a model without tolerances on a two-axis grid."""
    obs = manufacture_observation(TOY, TOY_PRIOR_PARAMS, 0.05, seed=0)
    assert obs.grid == TOY_GRID.subgrid({"x": 2})
    assert obs.data.shape == (1, 12)
    clean = ToyModel().simulate(TOY_PRIOR_PARAMS, np.random.default_rng())[:, :, ::2]
    np.testing.assert_array_equal(obs.sigma, relative_sigma(clean.reshape(1, 12), 0.05))


def test_outside_support_raises_before_any_solve() -> None:
    """Check that true prior params outside the support raise without solving."""
    spec = dataclasses.replace(SPEC, model=UncalledModel(grid=SPEC.model.grid))
    with pytest.raises(ValueError, match="outside the support of the prior"):
        manufacture_observation(spec, np.array([1.5, 0.4]), 0.05, seed=0)


def test_requires_an_additive_noise_likelihood() -> None:
    """Check that no likelihood and another likelihood type are rejected."""
    with pytest.raises(ValueError, match="factory 'toy' has no likelihood"):
        manufacture_observation(TOY_SPEC, TOY_PRIOR_PARAMS, 0.05, seed=0)
    other = dataclasses.replace(SPEC, likelihood=ConstantLikelihood())
    with pytest.raises(TypeError, match="needs an AdditiveNoiseLikelihood"):
        manufacture_observation(other, TRUE_SAMPLED_PARAMS, 0.05, seed=0)


def test_manufacture_writes_observation_and_axis_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check the files, their sidecars, and the spec of the manufacture command."""
    text = TINY_MCMC_CONFIG.replace(
        "seed = 0\n", "seed = 0\n\n[manufacture.spec]\nrtol = 1e-8\n"
    )
    config_path = write_mcmc_config(tmp_path, text)
    run = prepare_manufacture(FHN_SPEC, load_config(config_path, FHN_SPEC))
    assert run.spec.model.settings()["rtol"].default == 1e-8
    assert run.spec == FHN_SPEC.with_settings(
        {
            "nt": 200,
            "dt": 0.2,
            "observation_file": str(tmp_path / "fhn_observation.npy"),
            "rtol": 1e-8,
        }
    )
    paths = manufacture_paths(run.spec)
    assert paths == {
        "observation": tmp_path / "fhn_observation.npy",
        "timesteps": tmp_path / "fhn_observation_timesteps.npy",
    }
    print_manufacture_config(run, paths, dry_run=True)
    out = capsys.readouterr().out
    assert "true_prior_params: alpha=0.7, beta=0.8" in out
    assert f"sigma: x={run.observation.sigma[0]:.6g}" in out
    assert "dry run: nothing written" in out
    assert not any(p.exists() for p in paths.values())

    # write the files and check them
    assert execute_manufacture(run) == paths
    data = np.load(paths["observation"])
    assert data.shape == (1, 1, NT_OBS) and data.dtype == np.float64
    np.testing.assert_array_equal(data[0], run.observation.data)
    points = np.load(paths["timesteps"])
    assert points.tobytes() == run.observation.grid.points("timesteps").tobytes()
    sidecar = read_sidecar(paths["observation"])
    assert sidecar["spec_view"] == run.spec.posterior_view().record()
    assert sidecar["artifact"]["columns"] == [
        Variable("x", run.observation.grid).record()
    ]
    assert sidecar["activity"]["stage"] == "manufacture"
    assert sidecar["activity"]["seed"] == {
        "observation": 0,
        "stage": POSTERIOR_STAGE,
        "keys": ["observation"],
    }
    assert sidecar["activity"]["inputs"] == []
    assert sidecar["manufacture"] == {
        "config": {
            "file": str(config_path),
            "sha256": sha256_file(config_path),
            "toml": json.loads(json.dumps(run.config.content)),
        },
        "true_prior_params": {"alpha": 0.7, "beta": 0.8},
        "noise_level": 0.05,
        "sigma": {"x": float(run.observation.sigma[0])},
    }
    axis = read_sidecar(paths["timesteps"])
    assert axis["spec_view"] == axis_view(run.observation.grid).record()
    assert axis["artifact"]["columns"] == []

    # the likelihood of the mcmc spec reads the files
    mcmc_spec = FHN_SPEC.with_settings(load_config(config_path, FHN_SPEC).spec_settings)
    assert mcmc_spec.likelihood is not None
    mcmc_spec.likelihood.check_data(mcmc_spec.model)


def test_manufacture_refuses_to_overwrite(tmp_path: Path) -> None:
    """Check that an existing file raises FileExistsError naming it, and writes nothing."""
    config_path = write_mcmc_config(tmp_path)
    run = prepare_manufacture(FHN_SPEC, load_config(config_path, FHN_SPEC))
    paths = manufacture_paths(run.spec)
    sidecar_path(paths["timesteps"]).write_text("{}")
    with pytest.raises(FileExistsError) as excinfo:
        execute_manufacture(run)
    assert str(sidecar_path(paths["timesteps"])) in str(excinfo.value)
    assert not paths["observation"].exists()


def test_manufacture_records_true_prior_params_files(tmp_path: Path) -> None:
    """Check that a toy run records the `.npy` file of a parameter as an input."""
    w = TOY_PRIOR_PARAMS[1:].reshape(2, 3)
    np.save(tmp_path / "w.npy", w)
    text = (
        "[spec]\n"
        f'observation_file = "{tmp_path / "toy_observation.npy"}"\n\n'
        "[manufacture]\n"
        'true_prior_params = { a = 1.1, w = { file = "w.npy" } }\n'
        "noise_level = 0.05\n"
        "seed = 0\n"
    )
    config_path = write_mcmc_config(tmp_path, text, "toy.toml")
    run = prepare_manufacture(TOY, load_config(config_path, TOY))
    paths = execute_manufacture(run)
    assert list(paths) == ["observation", "q", "x"]
    observed = TOY_GRID.subgrid({"x": 2})
    for axis in ("q", "x"):
        assert np.load(paths[axis]).tobytes() == observed.points(axis).tobytes()
    assert np.load(paths["observation"]).shape == (1, 1, 12)
    sidecar = read_sidecar(paths["observation"])
    entry = {"file": str(tmp_path / "w.npy"), "sha256": sha256_file(tmp_path / "w.npy")}
    assert sidecar["manufacture"]["true_prior_params"] == {"a": 1.1, "w": entry}
    assert sidecar["activity"]["inputs"] == [
        {"file": str((tmp_path / "w.npy").resolve()), "sha256": entry["sha256"]}
    ]
