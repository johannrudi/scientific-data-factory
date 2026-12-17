# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the MCMC runs: preparation, the written arrays, and their sidecars."""

import dataclasses
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest

from helpers import (
    TINY_MCMC_CONFIG,
    TOY_SPEC,
    column_shape,
    fail_if_called,
    with_nt,
    with_observation,
    write_mcmc_config,
)
from scientific_data_factory import mcmc
from scientific_data_factory.config import ConfigFile, load_config
from scientific_data_factory.factories.fhn.factory import SPEC as FHN_SPEC
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import time_grid
from scientific_data_factory.io import sha256_file
from scientific_data_factory.likelihoods import (
    AdditiveNoiseLikelihood,
    ObservationOperator,
)
from scientific_data_factory.manufacture import execute_manufacture, prepare_manufacture
from scientific_data_factory.mcmc import (
    McmcRun,
    execute_mcmc,
    mcmc_paths,
    prepare_mcmc,
    print_mcmc_config,
)
from scientific_data_factory.naming import MCMC_DATATYPES
from scientific_data_factory.noise import GaussianNoise
from scientific_data_factory.samplers.base import (
    EmceeConfig,
    SamplerResult,
    acceptance_fraction,
)
from scientific_data_factory.seeding import POSTERIOR_STAGE
from scientific_data_factory.sidecar import read_sidecar, sidecar_path

N_STEPS = 20
N_WALKERS = 4


class TinyRun(NamedTuple):
    """A real tiny run shared by the tests of the written files."""

    config_path: Path
    save_dir: Path
    paths: dict[str, Path]


def fake_sampler(
    info: dict[str, Any] | None = None,
    frozen_chain: int | None = None,
    minus_inf: tuple[int, int] | None = None,
    on_call: Callable[[], None] | None = None,
) -> Callable[..., SamplerResult]:
    """Return a stand-in for `run_sampler` with a random result of the tiny layout.

    `minus_inf` is `(chain, n)`: the first `n` log posterior entries of
    that chain become `-inf`. `on_call` runs first when the stand-in is
    called.
    """

    def run(*args: Any, **kwargs: Any) -> SamplerResult:
        """Return the random result."""
        if on_call is not None:
            on_call()
        rng = np.random.default_rng(0)
        chain = 0.5 + 0.1 * rng.normal(size=(N_STEPS, N_WALKERS, 2))
        if frozen_chain is not None:
            chain[:, frozen_chain, :] = chain[0, frozen_chain, :]
        log_posterior = rng.normal(size=(N_STEPS, N_WALKERS))
        if minus_inf is not None:
            log_posterior[: minus_inf[1], minus_inf[0]] = -np.inf
        return SamplerResult(
            chain=chain,
            log_posterior=log_posterior,
            acceptance=acceptance_fraction(chain),
            info={"package": "fake"} if info is None else info,
        )

    return run


def manufactured(directory: Path, text: str = TINY_MCMC_CONFIG) -> Path:
    """Write a config for `fhn`, manufacture its observation, and return the config path."""
    config_path = write_mcmc_config(directory, text)
    config = load_config(config_path, FHN_SPEC)
    execute_manufacture(prepare_manufacture(FHN_SPEC, config))
    return config_path


def prepared(config_path: Path) -> McmcRun:
    """Load a config file for `fhn` and prepare its run."""
    return prepare_mcmc(FHN_SPEC, load_config(config_path, FHN_SPEC))


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory: pytest.TempPathFactory) -> TinyRun:
    """Manufacture and run the tiny `fhn` config once with emcee and write its files."""
    directory = tmp_path_factory.mktemp("tiny")
    config_path = manufactured(directory)
    save_dir = directory / "out"
    paths = execute_mcmc(prepared(config_path), "tiny", save_dir, progress=False)
    return TinyRun(config_path, save_dir, paths)


def test_prepare_reads_and_checks_the_data(tmp_path: Path) -> None:
    """Check the inputs of a prepared run and the settings of its spec."""
    config_path = manufactured(tmp_path)
    run = prepared(config_path)
    observation = tmp_path / "fhn_observation.npy"
    timesteps = tmp_path / "fhn_observation_timesteps.npy"
    assert run.inputs == (
        {"file": str(observation.resolve()), "sha256": sha256_file(observation)},
        {"file": str(timesteps.resolve()), "sha256": sha256_file(timesteps)},
    )
    assert run.spec.model.grid == time_grid(200, 0.2)
    assert run.spec == FHN_SPEC.with_settings(
        {"nt": 200, "dt": 0.2, "observation_file": str(observation)}
    )
    likelihood = run.log_posterior.likelihood
    assert isinstance(likelihood, AdditiveNoiseLikelihood)
    np.testing.assert_array_equal(likelihood.observation, np.load(observation)[0])


def test_manufacture_settings_do_not_apply_to_mcmc(tmp_path: Path) -> None:
    """Check that `[manufacture.spec]` changes the manufacture spec only."""
    text = TINY_MCMC_CONFIG.replace(
        "seed = 0\n", "seed = 0\n\n[manufacture.spec]\nrtol = 1e-8\n"
    )
    run = prepared(manufactured(tmp_path, text))
    assert run.spec.model.settings()["rtol"].default == 1e-6


@pytest.mark.parametrize(
    ("spec", "change", "missing_package", "error", "fragment"),
    [
        (TOY_SPEC, "no-settings", None, ValueError, "factory 'toy' has no likelihood"),
        (FHN_SPEC, "no-file", None, FileNotFoundError, "fhn_observation.npy"),
        (FHN_SPEC, "nt", None, ValueError, "has 20 points, the observed grid"),
        (FHN_SPEC, "no-mcmc", None, ValueError, "mcmc: missing config block"),
        (FHN_SPEC, None, "emcee", ImportError, "uv sync --extra mcmc"),
    ],
    ids=["no-likelihood", "no-file", "other-grid", "no-mcmc-block", "no-pkg"],
)
def test_prepare_raises_usage_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: FactorySpec,
    change: str | None,
    missing_package: str | None,
    error: type[Exception],
    fragment: str,
) -> None:
    """Check that prepare_mcmc raises each usage error before any sampling."""
    monkeypatch.setattr(mcmc, "run_sampler", fail_if_called)
    config_path = (
        write_mcmc_config(tmp_path) if change == "no-file" else manufactured(tmp_path)
    )
    config = load_config(config_path, FHN_SPEC)
    if change == "nt":
        config = dataclasses.replace(
            config, spec_settings={**config.spec_settings, "nt": 300}
        )
    if change == "no-mcmc":
        config = dataclasses.replace(config, mcmc=None)
    if change == "no-settings":
        config = dataclasses.replace(config, spec_settings={})
    if missing_package is not None:
        monkeypatch.setitem(sys.modules, missing_package, None)
    with pytest.raises(error) as excinfo:
        prepare_mcmc(spec, config)
    assert fragment in str(excinfo.value)


def test_run_writes_two_arrays_with_sidecars(tiny_run: TinyRun) -> None:
    """Check the shapes, dtypes, columns, and provenance of the two files."""
    paths = tiny_run.paths
    assert list(paths) == list(MCMC_DATATYPES)
    expected = {
        "logpost": (
            (N_STEPS, N_WALKERS),
            np.float32,
            [f"chain{i}" for i in range(N_WALKERS)],
        ),
        "chain": ((N_STEPS, N_WALKERS, 2), np.float32, ["alpha", "beta"]),
    }
    config_path = tiny_run.config_path
    observation = config_path.parent / "fhn_observation.npy"
    spec = FHN_SPEC.with_settings(
        {"nt": 200, "dt": 0.2, "observation_file": str(observation)}
    )
    for datatype, (shape, dtype, columns) in expected.items():
        array = np.load(paths[datatype])
        assert array.shape == shape
        assert array.dtype == dtype
        sidecar = read_sidecar(paths[datatype])
        artifact = sidecar["artifact"]
        assert [c["name"] for c in artifact["columns"]] == columns
        assert all(column_shape(c) == () for c in artifact["columns"])
        activity = sidecar["activity"]
        assert activity["stage"] == "mcmc"
        assert [entry["file"] for entry in activity["inputs"]] == [
            str(observation.resolve()),
            str(observation.with_name("fhn_observation_timesteps.npy").resolve()),
        ]
        assert activity["inputs"][0]["sha256"] == sha256_file(observation)
        assert activity["seed"] == {
            "sampler": 1,
            "stage": POSTERIOR_STAGE,
            "keys": ["initial_points", "sampler"],
        }
        view = spec.posterior_view()
        assert sidecar["spec_view"] == view.record()
        assert sidecar["spec_view_sha256"] == view.sha256()
        assert sidecar["mcmc"] == {
            "config": {
                "file": str(config_path),
                "sha256": sha256_file(config_path),
                "toml": tomllib.loads(config_path.read_text()),
            },
            "run_name": "tiny",
            "sampler": {"name": "emcee", "n_walkers": 4, "move": "de"},
            "n_steps": N_STEPS,
        }
        assert "git_commit" in activity["software"]
        assert artifact["sha256"] == sha256_file(paths[datatype])
        assert len(artifact["summary"]["count_nan"]) == len(columns)
    summary = read_sidecar(paths["chain"])["artifact"]["summary"]
    assert summary["diagnostics"]["discard"] == N_STEPS // 2
    assert len(summary["diagnostics"]["split_rhat"]) == 2
    assert len(summary["acceptance"]) == N_WALKERS
    assert summary["info"]["package"] == "emcee"
    logpost = np.load(paths["logpost"])
    count_nan = read_sidecar(paths["logpost"])["artifact"]["summary"]["count_nan"]
    assert len(count_nan) == N_WALKERS
    assert sum(count_nan) == int(np.sum(~np.isfinite(logpost)))


@pytest.mark.parametrize(
    ("name", "keys", "expected"),
    [
        ("emcee", 'n_walkers = 4\nmove = "de"', {"n_walkers": 4, "move": "de"}),
        (
            "reddemcee",
            "n_walkers = 4\nn_temps = 2",
            {"n_walkers": 4, "n_temps": 2, "steps_per_sweep": 1},
        ),
        (
            "pints",
            "n_chains = 4",
            {"method": "HaarioBardenetACMC", "n_chains": 4},
        ),
    ],
)
def test_sidecar_records_sampler_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    keys: str,
    expected: dict[str, Any],
) -> None:
    """Check that every sidecar records the sampler's package name and keys."""
    monkeypatch.setattr(mcmc, "run_sampler", fake_sampler())
    text = TINY_MCMC_CONFIG.replace('name = "emcee"', f'name = "{name}"')
    text = text.replace('n_walkers = 4\nmove = "de"', keys)
    paths = execute_mcmc(prepared(manufactured(tmp_path, text)), "tiny", tmp_path)
    for path in paths.values():
        assert read_sidecar(path)["mcmc"]["sampler"] == {"name": name, **expected}


def test_run_is_reproducible(tiny_run: TinyRun) -> None:
    """Check that another run name with the same config gives identical arrays."""
    paths = execute_mcmc(
        prepared(tiny_run.config_path), "again", tiny_run.save_dir, progress=False
    )
    for datatype in paths:
        assert sha256_file(paths[datatype]) == sha256_file(tiny_run.paths[datatype])


def test_run_refuses_to_overwrite(
    tiny_run: TinyRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that an existing run raises FileExistsError naming every file."""
    monkeypatch.setattr(mcmc, "run_sampler", fail_if_called)
    with pytest.raises(FileExistsError) as excinfo:
        execute_mcmc(prepared(tiny_run.config_path), "tiny", tiny_run.save_dir)
    message = str(excinfo.value)
    for path in tiny_run.paths.values():
        assert str(path) in message
        assert str(sidecar_path(path)) in message
    assert "--run-name" in message


def test_dry_run_writes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that preparing and printing a dry run writes nothing."""
    monkeypatch.setattr(mcmc, "run_sampler", fail_if_called)
    run = prepared(manufactured(tmp_path))
    save_dir = tmp_path / "out"
    paths = mcmc_paths(run.spec, "tiny", save_dir)
    print_mcmc_config(run, paths, dry_run=True)
    out = capsys.readouterr().out
    for path in paths.values():
        assert f"output: {path}" in out
    assert f"input: {(tmp_path / 'fhn_observation.npy').resolve()}" in out
    assert "likelihood: AdditiveNoiseLikelihood" in out
    assert "dry run: nothing written" in out
    assert not save_dir.exists()


def test_invalid_sidecar_content_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a NaN in the sampler's info raises ValueError before any file."""
    monkeypatch.setattr(mcmc, "run_sampler", fake_sampler(info={"x": float("nan")}))
    save_dir = tmp_path / "out"
    with pytest.raises(ValueError, match="nothing written"):
        execute_mcmc(prepared(manufactured(tmp_path)), "tiny", save_dir)
    directory = save_dir / "fhn"
    assert not directory.exists() or not any(directory.iterdir())


def test_run_with_frozen_walker_writes_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that one constant chain is written, counted, and warned about.

    Chain 1 also has 3 log posterior entries of `-inf`, which the `logpost`
    sidecar counts in that chain's column only. The stand-in sampler rewrites
    the config file, so the sidecars show that it was read before sampling.
    """
    config_path = manufactured(tmp_path)
    original_sha256 = sha256_file(config_path)
    original = tomllib.loads(config_path.read_text())

    def rewrite_config() -> None:
        """Replace the config file's content during sampling."""
        config_path.write_text("# rewritten during sampling\n")

    sampler = fake_sampler(frozen_chain=0, minus_inf=(1, 3), on_call=rewrite_config)
    monkeypatch.setattr(mcmc, "run_sampler", sampler)
    paths = execute_mcmc(prepared(config_path), "tiny", tmp_path / "out")
    for path in paths.values():
        assert path.is_file()
        assert sidecar_path(path).is_file()
    summary = read_sidecar(paths["chain"])["artifact"]["summary"]
    assert summary["diagnostics"]["n_frozen_chains"] == 1
    assert summary["acceptance"][0] == 0.0
    logpost = read_sidecar(paths["logpost"])["artifact"]["summary"]
    assert logpost["count_nan"] == [0, 3, 0, 0]
    assert config_path.read_text() == "# rewritten during sampling\n"
    for path in paths.values():
        recorded = read_sidecar(path)["mcmc"]["config"]
        assert recorded["sha256"] == original_sha256
        assert recorded["toml"] == original
    assert "warning: 1 chains did not move" in capsys.readouterr().err


# toy spec on two axes: u observed at every second x, 7 sampled values
TOY = dataclasses.replace(
    TOY_SPEC,
    likelihood=AdditiveNoiseLikelihood(
        operator=ObservationOperator(("u",), (("x", 2),)),
        noise=GaussianNoise(),
        sigma={"u": 0.1},
        observation_file="observation.npy",
    ),
)
TOY_PRIOR_PARAMS = np.array([1.1, 0.5, -0.2, 0.3, 0.0, 0.1, -0.4])


def test_toy_run_on_two_axes_writes_array_prior_params(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check a toy run built in code: shapes, columns, and the printout of an array parameter."""
    spec = with_observation(TOY, tmp_path, TOY_PRIOR_PARAMS)
    config = ConfigFile(
        mcmc=mcmc.McmcConfig(sampler=EmceeConfig(n_walkers=14), n_steps=20, seed=1)
    )
    run = prepare_mcmc(spec, config)
    assert [Path(e["file"]).name for e in run.inputs] == [
        "observation.npy",
        "observation_q.npy",
        "observation_x.npy",
    ]
    paths = execute_mcmc(run, "toy", tmp_path / "out", progress=False)
    assert np.load(paths["chain"]).shape == (20, 14, 7)
    sidecar = read_sidecar(paths["chain"])
    artifact = sidecar["artifact"]
    assert artifact["columns"] == [v.record() for v in TOY_SPEC.prior.parameters]
    assert len(artifact["summary"]["diagnostics"]["split_rhat"]) == 7
    assert sidecar["mcmc"]["config"] == {"file": None, "sha256": None, "toml": {}}
    out = capsys.readouterr().out
    assert "  a: split R-hat" in out
    assert "  w (shape (2, 3)): max split R-hat" in out


def test_chain_does_not_depend_on_n_processes(tmp_path: Path) -> None:
    """Check that two processes write the chain of one process."""
    run = prepared(manufactured(tmp_path))
    one = execute_mcmc(run, "one", tmp_path / "out", progress=False)
    two = execute_mcmc(run, "two", tmp_path / "out", n_processes=2, progress=False)
    np.testing.assert_array_equal(np.load(one["chain"]), np.load(two["chain"]))
    assert with_nt(FHN_SPEC, 200).model.grid == run.spec.model.grid
