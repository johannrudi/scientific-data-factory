# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the MCMC run config, its checks, and the run of ``mcmc.py``."""

import dataclasses
import re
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
    write_mcmc_config,
)
from scientific_data_factory import mcmc
from scientific_data_factory.factories.ar1.factory import SPEC as AR1_SPEC
from scientific_data_factory.factories.fhn.factory import SG_SPEC
from scientific_data_factory.factories.fhn.factory import SPEC as FHN_SPEC
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grid import time_grid
from scientific_data_factory.io import sha256_file
from scientific_data_factory.mcmc import (
    McmcConfig,
    McmcRun,
    TrueSampledParamsFile,
    execute_mcmc,
    load_mcmc_config,
    mcmc_paths,
    prepare_mcmc,
    print_mcmc_config,
)
from scientific_data_factory.naming import MCMC_DATATYPES
from scientific_data_factory.noise import AR1Noise
from scientific_data_factory.posterior import ObservationOperator
from scientific_data_factory.provenance import stage_spec_sha256
from scientific_data_factory.samplers.base import (
    EmceeConfig,
    SamplerResult,
    acceptance_fraction,
)
from scientific_data_factory.seeding import POSTERIOR_STAGE
from scientific_data_factory.sidecar import read_sidecar, sidecar_path
from scientific_data_factory.variable import Variable

N_STEPS = 20
N_WALKERS = 4
NT_OBS = 20  # nt = 200 with stride 10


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
    """Return a stand-in for ``run_sampler`` with a random result of the tiny layout.

    ``minus_inf`` is ``(chain, n)``: the first ``n`` log posterior entries of
    that chain become ``-inf``. ``on_call`` runs first when the stand-in is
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


def prepared(config_path: Path) -> McmcRun:
    """Load a config file for ``fhn`` and prepare its run."""
    return prepare_mcmc(FHN_SPEC, load_mcmc_config(config_path, FHN_SPEC))


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory: pytest.TempPathFactory) -> TinyRun:
    """Run the tiny ``fhn`` config once with emcee and write its files."""
    directory = tmp_path_factory.mktemp("tiny")
    config_path = write_mcmc_config(directory)
    save_dir = directory / "out"
    paths = execute_mcmc(
        prepared(config_path),
        "tiny",
        save_dir,
        config_path=config_path,
        progress=False,
    )
    return TinyRun(config_path, save_dir, paths)


def test_load_config_orders_true_sampled_params_by_prior_names(tmp_path: Path) -> None:
    """Check that true_sampled_params follows the prior names, not the order in the file."""
    text = TINY_MCMC_CONFIG.replace(
        "{ alpha = 0.7, beta = 0.8 }", "{ beta = 0.8, alpha = 0.7 }"
    )
    config = load_mcmc_config(write_mcmc_config(tmp_path, text), FHN_SPEC)
    assert config == McmcConfig(
        observation_operator=ObservationOperator(("x",), (("timesteps", 10),)),
        noise=AR1Noise(0.05, 0.7),
        true_sampled_params=(0.7, 0.8),
        observation_seed=0,
        sampler=EmceeConfig(n_walkers=4, move="de"),
        n_steps=20,
        sampler_seed=1,
        n_processes=1,
        simulation={"nt": 200, "dt": 0.2},
    )


REDDEMCEE_SWEEP = [
    ('name = "emcee"', 'name = "reddemcee"'),
    ('move = "de"', "n_temps = 2\nsteps_per_sweep = 3"),
]


@pytest.mark.parametrize(
    ("replacements", "key", "fragment"),
    [
        ([("seed = 0\n", "seed = 0\nextra = 1\n")], "observation.extra", "unknown"),
        (
            [("seed = 0\n", "seed = -1\n")],
            "observation.seed",
            "must be non-negative, got -1",
        ),
        ([("seed = 1\n", "seed = -1\n")], "sampler.seed", "must be non-negative"),
        ([("stride = 10\n", "")], "observation.stride", "missing key"),
        (
            [('noise = "ar1"', 'noise = "gaussian"')],
            "observation.rho",
            'not allowed for noise "gaussian"',
        ),
        ([('move = "de"', 'move = "de"\nn_temps = 4')], "sampler.n_temps", "reddemcee"),
        (
            [("beta = 0.8", "gamma = 0.8")],
            "observation.true_sampled_params",
            "missing ['beta'], extra ['gamma']",
        ),
        ([("stride = 10", 'stride = "10"')], "observation.stride", "the string '10'"),
        (
            [("stride = 10", "stride = { t = 10 }")],
            "observation.stride",
            "unknown axes ['t']; the grid has the axes ['timesteps']",
        ),
        (
            [("stride = 10", "stride = { timesteps = 1.0 }")],
            "observation.stride.timesteps",
            "expected an integer, got the float 1.0",
        ),
        (
            [("alpha = 0.7", "alpha = nan")],
            "observation.true_sampled_params.alpha",
            "values must be finite",
        ),
        (
            [("alpha = 0.7", "alpha = 1")],
            "observation.true_sampled_params.alpha",
            "expected a float, got the integer 1; write 1.0",
        ),
        (
            [("n_steps = 20", "n_steps = true")],
            "sampler.n_steps",
            "expected an integer, got the boolean true",
        ),
        (
            [("n_walkers = 4", "n_walkers = 3")],
            "sampler",
            (
                "2 * 2 = 4, for emcee; got 3 (the prior's flat layout has 2 values: "
                "alpha, beta)"
            ),
        ),
        (REDDEMCEE_SWEEP, "sampler", "not a multiple of steps_per_sweep 3"),
    ],
    ids=[
        "unknown-key",
        "negative-observation-seed",
        "negative-sampler-seed",
        "missing-key",
        "rho-with-gaussian",
        "n-temps-with-emcee",
        "true-sampled-params-names",
        "wrong-type",
        "stride-unknown-axis",
        "stride-table-float",
        "true-sampled-params-nan",
        "int-for-float",
        "bool-for-int",
        "too-few-walkers",
        "steps-per-sweep",
    ],
)
def test_load_config_rejects_bad_keys(
    tmp_path: Path, replacements: list[tuple[str, str]], key: str, fragment: str
) -> None:
    """Check that a bad config raises ValueError naming the file and dotted key."""
    text = TINY_MCMC_CONFIG
    for old, new in replacements:
        assert old in text
        text = text.replace(old, new)
    path = write_mcmc_config(tmp_path, text)
    with pytest.raises(ValueError) as excinfo:
        load_mcmc_config(path, FHN_SPEC)
    message = str(excinfo.value)
    assert message.startswith(f"{path}: {key}: ")
    assert fragment in message
    # only an error caused by the number of values names the prior's layout
    assert ("flat layout" in message) == ("n_walkers" in message)


@pytest.mark.parametrize(
    ("spec", "changes", "missing_package", "error", "fragment"),
    [
        (AR1_SPEC, {}, None, TypeError, "stochastic"),
        (SG_SPEC, {}, None, TypeError, "log_density"),
        (
            FHN_SPEC,
            {"observation_operator": ObservationOperator(("q",), (("timesteps", 10),))},
            None,
            ValueError,
            "unknown state names",
        ),
        (
            FHN_SPEC,
            {
                "observation_operator": ObservationOperator(
                    ("x",), (("timesteps", 200),)
                )
            },
            None,
            ValueError,
            "need at least 2",
        ),
        (
            FHN_SPEC,
            {"true_sampled_params": (5.0, 0.8)},
            None,
            ValueError,
            "outside the support",
        ),
        (FHN_SPEC, {}, "emcee", ImportError, "uv sync --extra mcmc"),
    ],
    ids=["ar1", "fhnsg", "unknown-state", "one-point", "outside-support", "no-pkg"],
)
def test_prepare_raises_usage_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: FactorySpec,
    changes: dict[str, Any],
    missing_package: str | None,
    error: type[Exception],
    fragment: str,
) -> None:
    """Check that prepare_mcmc raises each usage error before any sampling."""
    monkeypatch.setattr(mcmc, "run_sampler", fail_if_called)
    config = load_mcmc_config(write_mcmc_config(tmp_path), FHN_SPEC)
    config = dataclasses.replace(config, **changes)
    if missing_package is not None:
        monkeypatch.setitem(sys.modules, missing_package, None)
    with pytest.raises(error) as excinfo:
        prepare_mcmc(spec, config)
    assert fragment in str(excinfo.value)


def test_run_writes_four_arrays_with_sidecars(tiny_run: TinyRun) -> None:
    """Check the shapes, dtypes, columns, and provenance of the four files."""
    paths = tiny_run.paths
    assert list(paths) == ["timesteps", *MCMC_DATATYPES]
    expected = {
        "timesteps": ((NT_OBS,), np.float64, []),
        "observation": ((1, 1, NT_OBS), np.float64, ["x"]),
        "logpost": (
            (N_STEPS, N_WALKERS),
            np.float32,
            [f"chain{i}" for i in range(N_WALKERS)],
        ),
        "chain": ((N_STEPS, N_WALKERS, 2), np.float32, ["alpha", "beta"]),
    }
    config_sha256 = sha256_file(tiny_run.config_path)
    for datatype, (shape, dtype, columns) in expected.items():
        array = np.load(paths[datatype])
        assert array.shape == shape
        assert array.dtype == dtype
        sidecar = read_sidecar(paths[datatype])
        shape = (NT_OBS,) if datatype == "observation" else ()
        assert [c["name"] for c in sidecar["columns"]] == columns
        assert all(column_shape(c) == shape for c in sidecar["columns"])
        assert sidecar["activity"]["stage"] == "mcmc"
        assert sidecar["activity"]["inputs"] == []
        assert sidecar["activity"]["seed"] == {
            "observation": 0,
            "sampler": 1,
            "stage": POSTERIOR_STAGE,
            "keys": ["observation", "initial_points", "sampler"],
        }
        spec = with_nt(FHN_SPEC, 200)
        assert sidecar["spec_sha256"] == stage_spec_sha256(spec, "states")
        assert sidecar["config"]["config_sha256"] == config_sha256
        assert sidecar["config"]["spec_hash_stage"] == "states"
        assert sidecar["config"]["components"] == {
            "prior": spec.prior.record(),
            "model": spec.model.record(),
        }
        assert sidecar["sha256"] == sha256_file(paths[datatype])
        if datatype == "timesteps":
            assert sidecar["summary"] is None
        else:
            assert len(sidecar["summary"]["count_nan"]) == len(columns)
    observation = read_sidecar(paths["observation"])
    assert "reproducible" in observation["config"]
    assert observation["config"]["observation"]["true_sampled_params"] == {
        "alpha": 0.7,
        "beta": 0.8,
    }
    summary = read_sidecar(paths["chain"])["summary"]
    assert summary["diagnostics"]["discard"] == N_STEPS // 2
    assert len(summary["diagnostics"]["split_rhat"]) == 2
    assert len(summary["acceptance"]) == N_WALKERS
    assert summary["info"]["package"] == "emcee"
    logpost = np.load(paths["logpost"])
    count_nan = read_sidecar(paths["logpost"])["summary"]["count_nan"]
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
    config_path = write_mcmc_config(tmp_path, text)
    paths = execute_mcmc(
        prepared(config_path), "tiny", tmp_path / "out", config_path=config_path
    )
    for path in paths.values():
        assert read_sidecar(path)["config"]["sampler"] == {"name": name, **expected}


def test_run_is_reproducible(tiny_run: TinyRun) -> None:
    """Check that another run name with the same config gives identical arrays."""
    paths = execute_mcmc(
        prepared(tiny_run.config_path),
        "again",
        tiny_run.save_dir,
        config_path=tiny_run.config_path,
        progress=False,
    )
    for datatype in paths:
        assert sha256_file(paths[datatype]) == sha256_file(tiny_run.paths[datatype])


def test_observation_file_reloads_bit_for_bit(tiny_run: TinyRun) -> None:
    """Check that the stored observation and time points equal the prepared ones."""
    observation = prepared(tiny_run.config_path).observation
    stored = np.load(tiny_run.paths["observation"])
    timesteps = np.load(tiny_run.paths["timesteps"])
    np.testing.assert_array_equal(stored[0], observation.data)
    assert timesteps.tobytes() == observation.grid.points("timesteps").tobytes()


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
    run = prepared(write_mcmc_config(tmp_path))
    save_dir = tmp_path / "out"
    paths = mcmc_paths(run.spec, "tiny", save_dir)
    print_mcmc_config(run, paths, dry_run=True)
    out = capsys.readouterr().out
    for path in paths.values():
        assert f"output: {path}" in out
    assert "dry run: nothing written" in out
    assert "true_sampled_params: alpha=0.7, beta=0.8" in out
    assert not save_dir.exists()


def test_invalid_sidecar_content_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a NaN in the sampler's info raises ValueError before any file."""
    monkeypatch.setattr(mcmc, "run_sampler", fake_sampler(info={"x": float("nan")}))
    config_path = write_mcmc_config(tmp_path)
    save_dir = tmp_path / "out"
    with pytest.raises(ValueError, match="nothing written"):
        execute_mcmc(prepared(config_path), "tiny", save_dir, config_path=config_path)
    directory = save_dir / "fhn"
    assert not directory.exists() or not any(directory.iterdir())


def test_simulation_settings_apply_to_the_model(tmp_path: Path) -> None:
    """Check that the config's settings make the model of the run and its hash."""
    run = prepared(write_mcmc_config(tmp_path))
    assert run.spec.model.grid == time_grid(200, 0.2)
    assert run.spec.model.grid != FHN_SPEC.model.grid
    assert run.spec == with_nt(FHN_SPEC, 200)
    params = stage_spec_sha256(FHN_SPEC, "params")
    assert stage_spec_sha256(run.spec, "params") == params
    assert stage_spec_sha256(run.spec, "states") != stage_spec_sha256(
        FHN_SPEC, "states"
    )


@pytest.mark.parametrize(
    ("table", "fragment"),
    [
        ("Nt = 10", "simulation.Nt: unknown key"),
        ("nt = 10.0", "simulation.nt: expected an integer"),
        ("dt = 1", "simulation.dt: expected a float"),
        ("nt = 0", "simulation: nt must be at least 1"),
    ],
)
def test_load_config_rejects_simulation(
    tmp_path: Path, table: str, fragment: str
) -> None:
    """Check that the [simulation] table takes only the model's typed settings."""
    text = TINY_MCMC_CONFIG.replace("nt = 200\ndt = 0.2", table)
    with pytest.raises(ValueError, match=re.escape(fragment)):
        load_mcmc_config(write_mcmc_config(tmp_path, text), FHN_SPEC)


def test_run_with_frozen_walker_writes_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that one constant chain is written, counted, and warned about.

    Chain 1 also has 3 log posterior entries of ``-inf``, which the ``logpost``
    sidecar counts in that chain's column only. The stand-in sampler rewrites
    the config file, so the sidecars show that it was read before sampling.
    """
    config_path = write_mcmc_config(tmp_path)
    original_sha256 = sha256_file(config_path)

    def rewrite_config() -> None:
        """Replace the config file's content during sampling."""
        config_path.write_text("# rewritten during sampling\n")

    sampler = fake_sampler(frozen_chain=0, minus_inf=(1, 3), on_call=rewrite_config)
    monkeypatch.setattr(mcmc, "run_sampler", sampler)
    paths = execute_mcmc(
        prepared(config_path), "tiny", tmp_path / "out", config_path=config_path
    )
    for path in paths.values():
        assert path.is_file()
        assert sidecar_path(path).is_file()
    sidecar = read_sidecar(paths["chain"])
    assert sidecar["summary"]["diagnostics"]["n_frozen_chains"] == 1
    assert sidecar["summary"]["acceptance"][0] == 0.0
    assert read_sidecar(paths["logpost"])["summary"]["count_nan"] == [0, 3, 0, 0]
    assert config_path.read_text() == "# rewritten during sampling\n"
    for path in paths.values():
        recorded = read_sidecar(path)["config"]
        assert recorded["config_sha256"] == original_sha256
        assert recorded["toml"] == tomllib.loads(TINY_MCMC_CONFIG)
    assert "warning: 1 chains did not move" in capsys.readouterr().err


def test_stride_table_equals_integer(tmp_path: Path) -> None:
    """Check that ``stride = { timesteps = 10 }`` gives the config of ``stride = 10``."""
    text = TINY_MCMC_CONFIG.replace("stride = 10", "stride = { timesteps = 10 }")
    table = load_mcmc_config(write_mcmc_config(tmp_path, text, "table.toml"), FHN_SPEC)
    integer = load_mcmc_config(write_mcmc_config(tmp_path), FHN_SPEC)
    assert table == integer


# toy MCMC run on two axes: 12 observed points, 7 sampled values, 14 walkers
TOY_MCMC_CONFIG = """\
[observation]
true_sampled_params = { a = 1.1, w = [[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]] }
state_names = ["u"]
stride = { x = 2 }
noise = "gaussian"
noise_level = 0.05
seed = 0

[sampler]
name = "emcee"
n_steps = 20
seed = 1
n_walkers = 14
move = "de"
"""
TOY_W = np.array([[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]])
TOY_FILE_CONFIG = TOY_MCMC_CONFIG.replace(
    "w = [[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]]", 'w = { file = "w.npy" }'
)


def test_load_toy_config_true_sampled_params_inline_and_file(tmp_path: Path) -> None:
    """Check an inline array and a ``.npy`` file give the same flat true_sampled_params."""
    np.save(tmp_path / "w.npy", TOY_W)
    inline = load_mcmc_config(
        write_mcmc_config(tmp_path, TOY_MCMC_CONFIG, "inline.toml"), TOY_SPEC
    )
    from_file = load_mcmc_config(
        write_mcmc_config(tmp_path, TOY_FILE_CONFIG, "file.toml"), TOY_SPEC
    )
    expected = (1.1, *TOY_W.ravel().tolist())
    assert inline.true_sampled_params == from_file.true_sampled_params == expected
    assert inline.observation_operator.strides == (("x", 2),)
    assert inline.simulation == {}
    assert inline.true_sampled_params_files == {}
    assert from_file.true_sampled_params_files == {
        "w": TrueSampledParamsFile(tmp_path / "w.npy", sha256_file(tmp_path / "w.npy"))
    }


@pytest.mark.parametrize(
    ("replacements", "key", "fragment"),
    [
        (
            [("[0.0, 0.1, -0.4]", "[0.0, 0.1]")],
            "observation.true_sampled_params.w[1]",
            "expected an array of 3 entries, got 2",
        ),
        (
            [("[0.0, 0.1, -0.4]", "[0.0, 1, -0.4]")],
            "observation.true_sampled_params.w[1][1]",
            "expected a float, got the integer 1",
        ),
        (
            [("a = 1.1", "a = [1.1]")],
            "observation.true_sampled_params.a",
            "expected a float, got an array",
        ),
        (
            [("[[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]]", '{ file = "missing.npy" }')],
            "observation.true_sampled_params.w.file",
            "cannot read",
        ),
        (
            [("[[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]]", '{ file = "wT.npy" }')],
            "observation.true_sampled_params.w.file",
            "has shape (3, 2), expected (2, 3) of variable 'w'",
        ),
        (
            [("[[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]]", '{ file = "w.npy", x = 1 }')],
            "observation.true_sampled_params.w.x",
            "unknown key",
        ),
        (
            [("stride = { x = 2 }", "stride = 2")],
            "observation.stride",
            "an integer applies only to a grid with one axis",
        ),
        (
            [("[sampler]", "[simulation]\nnt = 10\n\n[sampler]")],
            "simulation.nt",
            "unknown key",
        ),
    ],
    ids=[
        "short-row",
        "int-in-array",
        "array-for-scalar",
        "missing-file",
        "file-shape",
        "file-extra-key",
        "integer-stride",
        "simulation",
    ],
)
def test_load_toy_config_rejects(
    tmp_path: Path, replacements: list[tuple[str, str]], key: str, fragment: str
) -> None:
    """Check that a bad toy config raises ValueError naming the file and dotted key."""
    np.save(tmp_path / "w.npy", TOY_W)
    np.save(tmp_path / "wT.npy", TOY_W.T)
    text = TOY_MCMC_CONFIG
    for old, new in replacements:
        assert old in text
        text = text.replace(old, new)
    path = write_mcmc_config(tmp_path, text, "toy.toml")
    with pytest.raises(ValueError) as excinfo:
        load_mcmc_config(path, TOY_SPEC)
    message = str(excinfo.value)
    assert message.startswith(f"{path}: {key}: ")
    assert fragment in message


def test_toy_run_writes_axis_files_and_array_sampled_params(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check a toy run: observed axis files, shapes, columns, and true_sampled_params.w by file."""
    np.save(tmp_path / "w.npy", TOY_W)
    config_path = write_mcmc_config(tmp_path, TOY_FILE_CONFIG, "toy.toml")
    run = prepare_mcmc(TOY_SPEC, load_mcmc_config(config_path, TOY_SPEC))
    paths = execute_mcmc(
        run, "toy", tmp_path / "out", config_path=config_path, progress=False
    )
    assert list(paths) == ["q", "x", *MCMC_DATATYPES]
    observed = TOY_SPEC.model.grid.subgrid({"x": 2})
    for axis in ("q", "x"):
        points = np.load(paths[axis])
        assert points.tobytes() == observed.points(axis).tobytes()
        assert read_sidecar(paths[axis])["columns"] == []
    assert np.load(paths["observation"]).shape == (1, 1, 12)
    assert read_sidecar(paths["observation"])["columns"] == [
        Variable("u", observed).record()
    ]
    assert np.load(paths["chain"]).shape == (20, 14, 7)
    sidecar = read_sidecar(paths["chain"])
    assert sidecar["columns"] == [v.record() for v in TOY_SPEC.prior.parameters]
    assert len(sidecar["summary"]["diagnostics"]["split_rhat"]) == 7
    recorded = sidecar["config"]["observation"]
    assert recorded["strides"] == {"x": 2}
    assert recorded["rtol"] is None and recorded["atol"] is None
    assert recorded["true_sampled_params"] == {
        "a": 1.1,
        "w": {
            "file": str(tmp_path / "w.npy"),
            "sha256": sha256_file(tmp_path / "w.npy"),
        },
    }
    out = capsys.readouterr().out
    assert "  a: split R-hat" in out
    assert "  w (shape (2, 3)): max split R-hat" in out


def test_print_toy_config_shows_array_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that the printout shows scalars by value and arrays by shape."""
    config_path = write_mcmc_config(tmp_path, TOY_MCMC_CONFIG, "toy.toml")
    run = prepare_mcmc(TOY_SPEC, load_mcmc_config(config_path, TOY_SPEC))
    print_mcmc_config(run, mcmc_paths(run.spec, "toy", tmp_path), dry_run=True)
    out = capsys.readouterr().out
    assert "true_sampled_params: a=1.1, w: shape (2, 3)" in out
    assert "observation: state_names=['u'], strides={'x': 2}" in out
    assert "observed_grid: q: 4 points in [0, 3], x: 3 points in [-1, 4]" in out
