# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the command line interface, using the toy factories."""

import dataclasses
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from helpers import TINY_MCMC_CONFIG, TOY_SPEC, fail_if_called, write_mcmc_config
from scientific_data_factory import cli, factories, mcmc, provenance
from scientific_data_factory.factories import FACTORIES
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.finalize import manifest_path
from scientific_data_factory.naming import MCMC_DATATYPES
from scientific_data_factory.sidecar import ProvenanceError
from scientific_data_factory.stages import (
    ExecOptions,
    axis_paths,
    prior_params_path,
    states_path,
    stats_path,
)

pytestmark = pytest.mark.usefixtures("toy_registry")

# Options of the path functions; only the file names are compared
NAME_OPTIONS = ExecOptions(Path("."))


def names(directory: Path) -> set[str]:
    """Return the file names in a directory."""
    return {p.name for p in directory.iterdir()}


def split_names(spec: FactorySpec, split: str) -> dict[str, str]:
    """Return the file names of the per-split arrays of a spec.

    Args:
        spec: Factory spec with the run's settings.
        split: Split name.

    Returns:
        The file name per datatype.
    """
    return {
        "prior_params": prior_params_path(spec, split, NAME_OPTIONS).name,
        "states": states_path(spec, split, NAME_OPTIONS).name,
        "stats": stats_path(spec, split, NAME_OPTIONS).name,
    }


def axis_names(spec: FactorySpec) -> list[str]:
    """Return the file names of the axes of the model's grid.

    Args:
        spec: Factory spec.

    Returns:
        The file names in the grid's axis order.
    """
    return [p.name for p in axis_paths(spec, spec.model.grid, NAME_OPTIONS).values()]


def manifest_name(spec: FactorySpec) -> str:
    """Return the file name of the manifest of a spec."""
    return manifest_path(spec, NAME_OPTIONS).name


def test_dry_run_writes_nothing_and_prints_paths(
    toy_spec: FactorySpec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that --dry-run prints every path and writes nothing."""
    save_dir = tmp_path / "out"
    assert cli.main(["toy", "all", "--dry-run", "--save-dir", str(save_dir)]) == 0
    assert not save_dir.exists()
    out = capsys.readouterr().out
    expected = [
        *split_names(toy_spec, "test").values(),
        *split_names(toy_spec, "train").values(),
        *axis_names(toy_spec),
        manifest_name(toy_spec),
    ]
    assert re.fullmatch(r"toy_manifest_[0-9a-f]{8}\.json", manifest_name(toy_spec))
    for name in expected:
        assert f"output: {save_dir / 'toy' / name}" in out
    params = split_names(toy_spec, "test")["prior_params"]
    assert f"input: {save_dir / 'toy' / params}" in out
    assert out.count("dry run: nothing written") == 7


def test_model_option_names_states_and_reuses_params(
    toy_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that --n-vars 3 writes other states and reuses the params."""
    save = ["--split", "test", "--save-dir", str(tmp_path)]
    assert cli.main(["toy", "params", *save]) == 0
    assert cli.main(["toy", "states", "--n-vars", "3", *save]) == 0
    three = toy_spec.with_settings({"n_vars": 3})
    files = {name for name in names(tmp_path / "toy") if name.endswith(".npy")}
    assert files == {
        split_names(toy_spec, "test")["prior_params"],
        split_names(three, "test")["states"],
        *axis_names(toy_spec),
    }
    assert (
        split_names(three, "test")["prior_params"]
        == (split_names(toy_spec, "test")["prior_params"])
    )
    states = np.load(tmp_path / "toy" / split_names(three, "test")["states"])
    assert states.shape == (4, 3, 20)


def test_help_shows_spec_defaults(
    toy_spec: FactorySpec,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that --help shows the defaults of the spec."""
    monkeypatch.setenv("COLUMNS", "200")
    model = toy_spec.model.with_settings({"nt": 33, "dt": 0.25})
    spec = dataclasses.replace(toy_spec, seed=7, n_replicas=2, model=model)
    with pytest.raises(SystemExit) as exc:
        cli.run(spec, ["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "usage: data-factory toy" in out
    assert "number of time points" in out
    for flag, default in [
        ("--nt", "33"),
        ("--dt", "0.25"),
        ("--seed", "7"),
        ("--n-replicas", "2"),
        ("--splits", "test=4,train=6"),
        ("--dtype", "float32"),
        ("--n-vars", "1"),
        ("--save-dir", "generated_data"),
    ]:
        # find the first default after the option, possibly on the next line
        match = re.search(
            rf"^\s+{flag}\b.*?\(default: ([^)]*)\)", out, re.MULTILINE | re.DOTALL
        )
        assert match is not None
        assert match.group(1) == default
    assert "--n-samples" not in out
    assert "(default: None)" not in out


def test_load_params(
    loaded_spec: FactorySpec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that toyloaded runs with --load-params and needs --split for it."""
    rows = np.array([[1.0, 0.5], [2.0, 0.25], [3.0, 0.125]])
    np.save(tmp_path / "rows.npy", rows, allow_pickle=False)
    save_dir = tmp_path / "out"
    argv = ["toyloaded", "all", "--split", "test", "--save-dir", str(save_dir)]
    assert cli.main([*argv, "--load-params", str(tmp_path / "rows.npy")]) == 0
    assert f"input: {tmp_path / 'rows.npy'}" in capsys.readouterr().out
    directory = save_dir / "toyloaded"
    files = split_names(loaded_spec, "test")
    np.testing.assert_array_equal(np.load(directory / files["prior_params"]), rows)
    assert np.load(directory / files["stats"]).shape == (3, 2)
    with pytest.raises(FileNotFoundError, match="missing.npy"):
        cli.main(argv)
    with pytest.raises(SystemExit) as exc:
        cli.main(["toyloaded", "all", "--load-params", str(tmp_path / "rows.npy")])
    assert exc.value.code == 2
    assert "--load-params needs --split" in capsys.readouterr().err


def test_replicas_in_names_and_rejected_for_deterministic(
    toy_spec: FactorySpec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check _R2 names for toy and the error naming the deterministic model."""
    assert (
        cli.main(["toy", "all", "--n-replicas", "2", "--save-dir", str(tmp_path)]) == 0
    )
    files = names(tmp_path / "toy")
    spec = toy_spec.with_settings({"n_replicas": 2})
    for split, n in [("test", 4), ("train", 6)]:
        expected = split_names(spec, split)
        assert set(expected.values()) <= files
        assert all(
            name.startswith(f"toy_{split}_N{n}_R2_") for name in expected.values()
        )
        params = np.load(tmp_path / "toy" / expected["prior_params"])
        assert params.shape == (2 * n, 2)
    assert set(axis_names(toy_spec)) <= files
    with pytest.raises(SystemExit) as exc:
        cli.main(["det", "states", "--split", "test", "--n-replicas", "2"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "DeterministicToyModel is not stochastic" in err


def test_listings_exit_zero(capsys: pytest.CaptureFixture[str]) -> None:
    """Check that the bare command lists factories and a factory lists stages."""
    assert cli.main([]) == 0
    assert capsys.readouterr().out.split() == ["toy", "det", "toyloaded"]
    assert cli.main(["det"]) == 0
    assert capsys.readouterr().out.split() == list(cli.COMMANDS)
    assert cli.main(["--help"]) == 0
    assert "toyloaded" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["toy", "params"], "--split is required"),
        (
            ["toy", "params", "--split", "check"],
            "split 'check' is not in the splits ['test', 'train']; see --splits",
        ),
        (["toy", "params", "--n-samples", "2"], "unrecognized arguments"),
        (["toy", "all", "--splits", "train"], "invalid splits 'train'"),
        (["toy", "all", "--splits", "Bad_Split=2"], "Bad_Split"),
        (["toy", "all", "--dtype", "float16"], "dtype 'float16' is not one of"),
        (
            ["toy", "finalize", "--splits", "check=2"],
            "the splits are ['check']",
        ),
        (["toy", "params", "--split", "test", "--nt", "0"], "nt must be at least 1"),
        (
            ["toy", "states", "--split", "test", "--n-processes", "0"],
            "n_processes must be at least 1, got 0",
        ),
        (
            ["toy", "params", "--split", "test", "--n-processes", "2"],
            "--n-processes above 1 applies only to the 'states' stage",
        ),
        (
            ["toy", "stats", "--split", "test", "--n-processes", "2"],
            "--n-processes above 1 applies only to the 'states' stage",
        ),
        (
            ["toy", "finalize", "--n-processes", "2"],
            "--n-processes above 1 applies only to the 'states' stage",
        ),
    ],
)
def test_user_errors_exit_2(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that user errors exit with status 2 and a message."""
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_model_without_time_grid_has_no_time_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a model on two axes has no --nt and --dt, and the dry run prints it."""
    spec = TOY_SPEC
    grid = spec.model.grid
    save = ["--save-dir", str(tmp_path)]
    for flag in ("--nt", "--dt"):
        with pytest.raises(SystemExit) as exc:
            cli.run(spec, ["states", "--split", "test", flag, "5", *save])
        assert exc.value.code == 2
        assert f"unrecognized arguments: {flag}" in capsys.readouterr().err
    assert cli.run(spec, ["all", "--dry-run", *save]) == 0
    out = capsys.readouterr().out
    assert "grid: q: 4 points in [0, 3], x: 5 points in [-1, 4]" in out
    q, x = (p.name for p in axis_paths(spec, grid, NAME_OPTIONS).values())
    assert re.fullmatch(r"toy_q_[0-9a-f]{8}\.npy", q)
    for name in (q, x, manifest_name(spec)):
        assert f"output: {tmp_path / 'toy' / name}" in out


def test_splits_option_and_finalize_skip(
    toy_spec: FactorySpec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that --splits replaces the splits and all skips finalize without train."""
    save = ["--save-dir", str(tmp_path)]
    assert cli.main(["toy", "all", "--splits", "check=3", *save]) == 0
    out = capsys.readouterr().out
    assert "finalize skipped: the splits ['check'] have no 'train' split" in out
    spec = toy_spec.with_settings({"splits": "check=3"})
    files = names(tmp_path / "toy")
    assert set(split_names(spec, "check").values()) <= files
    assert not any("_manifest_" in name for name in files)
    assert np.load(tmp_path / "toy" / split_names(spec, "check")["states"]).shape == (
        3,
        1,
        20,
    )
    # selecting one of the splits changes no file name
    assert (
        cli.main(
            ["toy", "params", "--split", "train", "--splits", "train=2,test=1", *save]
        )
        == 0
    )
    spec = toy_spec.with_settings({"splits": "train=2,test=1"})
    assert split_names(spec, "train")["prior_params"] in names(tmp_path / "toy")


def test_n_processes_flag(
    toy_spec: FactorySpec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that --n-processes 2 writes the same states bytes as the default run, and a dry run prints n_processes: 2."""
    serial = tmp_path / "serial"
    parallel = tmp_path / "parallel"
    name = f"toy/{split_names(toy_spec, 'test')['states']}"
    base = ["toy", "all", "--split", "test"]
    assert cli.main([*base, "--save-dir", str(serial)]) == 0
    argv = [*base, "--n-processes", "2", "--save-dir", str(parallel)]
    assert cli.main(argv) == 0
    assert (serial / name).read_bytes() == (parallel / name).read_bytes()
    capsys.readouterr()
    assert cli.main([*argv, "--dry-run"]) == 0
    assert "n_processes: 2" in capsys.readouterr().out


def test_unknown_factory(capsys: pytest.CaptureFixture[str]) -> None:
    """Check that an unknown factory returns status 2 and names the known ones."""
    assert cli.main(["nope"]) == 2
    assert "unknown factory nope; known factories: toy, det, toyloaded" in (
        capsys.readouterr().err
    )


DIRTY_STATE = {
    "git_commit": "0" * 40,
    "git_dirty": True,
    "git_diff_sha256": "f" * 64,
    "git_untracked": [],
}
DIRTY_WARNING = "warning: uncommitted changes in tracked files"


def fake_git_state(directory: Path) -> dict[str, Any]:
    """Return a dirty git state without running git."""
    del directory  # unused
    return dict(DIRTY_STATE)


@pytest.fixture
def dirty_tree(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Fake a dirty git tree, remove the allow variable, and drop the terminal.

    The git state is faked instead of running git on a dirty repository.
    """
    monkeypatch.setattr(provenance, "git_state", fake_git_state)
    monkeypatch.delenv("DATA_FACTORY_ALLOW_DIRTY", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    return monkeypatch


@pytest.mark.parametrize(
    ("extra_argv", "env_value", "runs"),
    [
        ([], None, False),
        ([], "0", False),
        ([], "true", False),
        ([], "1", True),
        (["--allow-dirty"], None, True),
    ],
)
def test_dirty_all(
    dirty_tree: pytest.MonkeyPatch,
    toy_spec: FactorySpec,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra_argv: list[str],
    env_value: str | None,
    runs: bool,
) -> None:
    """Check that all on a dirty tree runs only with the flag or the variable 1."""
    if env_value is not None:
        dirty_tree.setenv("DATA_FACTORY_ALLOW_DIRTY", env_value)
    save_dir = tmp_path / "out"
    argv = ["toy", "all", *extra_argv, "--save-dir", str(save_dir)]
    if runs:
        assert cli.main(argv) == 0
        path = save_dir / "toy" / manifest_name(toy_spec)
        software = json.loads(path.read_text())["activity"]["software"]
        assert software["git_dirty"] is True
        assert software["git_diff_sha256"] == "f" * 64
    else:
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert "--allow-dirty" in str(exc.value)
        assert "DATA_FACTORY_ALLOW_DIRTY=1" in str(exc.value)
        assert not save_dir.exists()
    assert DIRTY_WARNING in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.patch"))


def test_dirty_single_stages_only_warn(
    dirty_tree: pytest.MonkeyPatch,
    toy_spec: FactorySpec,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that single stages on a dirty tree run and warn without asking."""
    save = ["--save-dir", str(tmp_path)]
    for split in ("test", "train"):
        for stage in ("params", "states", "stats"):
            assert cli.main(["toy", stage, "--split", split, *save]) == 0
            assert DIRTY_WARNING in capsys.readouterr().err
    assert cli.main(["toy", "finalize", *save]) == 0
    assert DIRTY_WARNING in capsys.readouterr().err
    assert (tmp_path / "toy" / manifest_name(toy_spec)).is_file()
    assert not list(tmp_path.rglob("*.patch"))


@pytest.mark.parametrize(
    "argv",
    [
        ["states", "--split", "test"],
        ["stats", "--split", "test"],
        ["finalize"],
    ],
)
def test_load_params_rejected_outside_params(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that --load-params with states, stats, or finalize exits with 2."""
    with pytest.raises(SystemExit) as exc:
        cli.main(["toyloaded", *argv, "--load-params", "x.npy"])
    assert exc.value.code == 2
    assert "--load-params applies to the 'params' stage" in capsys.readouterr().err


def test_load_params_accepted_with_params(
    loaded_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that the params stage accepts --load-params."""
    rows = np.array([[1.0, 0.5], [2.0, 0.25], [3.0, 0.125]])
    np.save(tmp_path / "rows.npy", rows, allow_pickle=False)
    argv = ["toyloaded", "params", "--split", "test", "--save-dir", str(tmp_path)]
    assert cli.main([*argv, "--load-params", str(tmp_path / "rows.npy")]) == 0
    name = split_names(loaded_spec, "test")["prior_params"]
    np.testing.assert_array_equal(np.load(tmp_path / "toyloaded" / name), rows)


def test_finalize_rejects_split(capsys: pytest.CaptureFixture[str]) -> None:
    """Check that finalize with --split exits with 2."""
    with pytest.raises(SystemExit) as exc:
        cli.main(["toy", "finalize", "--split", "test"])
    assert exc.value.code == 2
    assert "omit --split" in capsys.readouterr().err


def test_manifest_lists_the_params_of_loaded_files(
    loaded_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that the manifest lists the params files, whose sidecars name the loaded files."""
    save = ["--save-dir", str(tmp_path / "out")]
    for split in ("test", "train"):
        rows = np.array([[1.0, 0.5], [2.0, 0.25], [3.0, 0.125]])
        loaded = tmp_path / f"{split}.npy"
        np.save(loaded, rows, allow_pickle=False)
        split_argv = ["--split", split, *save]
        argv = ["toyloaded", "params", *split_argv, "--load-params", str(loaded)]
        assert cli.main(argv) == 0
        assert cli.main(["toyloaded", "states", *split_argv]) == 0
        assert cli.main(["toyloaded", "stats", *split_argv]) == 0
    assert cli.main(["toyloaded", "finalize", *save]) == 0
    directory = tmp_path / "out" / "toyloaded"
    manifest = json.loads((directory / manifest_name(loaded_spec)).read_text())
    for split in ("test", "train"):
        name = split_names(loaded_spec, split)["prior_params"]
        sidecar = json.loads((directory / name).with_suffix(".json").read_text())
        (entry,) = sidecar["activity"]["inputs"]
        assert entry["file"] == str((tmp_path / f"{split}.npy").resolve())
        assert manifest["artifacts"][split]["prior_params"] == {
            "file": name,
            "sha256": sidecar["artifact"]["sha256"],
        }


def test_finalize_rejects_changed_sidecar_seed(
    toy_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that an edited seed in a states sidecar makes finalize raise."""
    assert cli.main(["toy", "all", "--save-dir", str(tmp_path)]) == 0
    name = split_names(toy_spec, "train")["states"]
    path = (tmp_path / "toy" / name).with_suffix(".json")
    sidecar = json.loads(path.read_text())
    sidecar["spec_view"]["fields"]["seed"] += 1
    path.write_text(json.dumps(sidecar, indent=2) + "\n")
    with pytest.raises(ProvenanceError, match=r"fields\.seed"):
        cli.main(["toy", "finalize", "--save-dir", str(tmp_path)])


# --------------------------------------
# manufacture and mcmc commands
# --------------------------------------


@pytest.fixture
def mcmc_registry(
    toy_registry: dict[str, FactorySpec], monkeypatch: pytest.MonkeyPatch
) -> dict[str, FactorySpec]:
    """Add the real fhn, fhnsg, and ar1 factories to the toy registry."""
    registry = {
        **toy_registry,
        "fhn": FACTORIES["fhn"],
        "fhnsg": FACTORIES["fhnsg"],
        "ar1": FACTORIES["ar1"],
    }
    monkeypatch.setattr(factories, "FACTORIES", registry)
    monkeypatch.setenv("DATA_FACTORY_ALLOW_DIRTY", "1")
    return registry


def mcmc_argv(factory: str, config: Path, save_dir: Path, *extra: str) -> list[str]:
    """Return the argv of the mcmc command."""
    return [
        factory,
        "mcmc",
        "--config",
        str(config),
        "--save-dir",
        str(save_dir),
        *extra,
    ]


def manufacture_argv(factory: str, config: Path, *extra: str) -> list[str]:
    """Return the argv of the manufacture command."""
    return [factory, "manufacture", "--config", str(config), *extra]


def manufactured_config(directory: Path, name: str = "tiny.toml") -> Path:
    """Write the tiny config and manufacture its observation through the CLI."""
    config = write_mcmc_config(directory, name=name)
    assert cli.main(manufacture_argv("fhn", config)) == 0
    return config


def expect_exit_2(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """Run the command, check exit status 2, and return stderr."""
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    return capsys.readouterr().err


def test_factory_lists_commands(capsys: pytest.CaptureFixture[str]) -> None:
    """Check that a factory lists the stages, manufacture, and mcmc."""
    assert cli.main(["det"]) == 0
    listed = capsys.readouterr().out.split()
    assert listed == [*cli.STAGES, "manufacture", "mcmc"]


def test_manufacture_then_mcmc_end_to_end(mcmc_registry: Any, tmp_path: Path) -> None:
    """Check that the tiny config manufactures, then samples, through cli.main."""
    config = manufactured_config(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {
        "tiny.toml",
        *(
            f"fhn_observation{s}.{e}"
            for s in ("", "_timesteps")
            for e in ("npy", "json")
        ),
    }
    save_dir = tmp_path / "out"
    argv = mcmc_argv("fhn", config, save_dir, "--run-name", "e2e")
    assert cli.main([*argv, "--n-processes", "2"]) == 0
    names = {p.name for p in (save_dir / "fhn").iterdir()}
    assert names == {
        f"fhn_mcmc_e2e_{datatype}.{ext}"
        for datatype in MCMC_DATATYPES
        for ext in ("npy", "json")
    }


def test_mcmc_without_observation_exits_2(
    mcmc_registry: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a missing observation exits with status 2 and names manufacture."""
    config = write_mcmc_config(tmp_path)
    err = expect_exit_2(mcmc_argv("fhn", config, tmp_path / "out"), capsys)
    assert "fhn_observation.npy" in err
    assert "manufacture command" in err


def test_n_processes_below_one_exits_2(
    mcmc_registry: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that `--n-processes 0` exits with status 2."""
    config = write_mcmc_config(tmp_path)
    argv = mcmc_argv("fhn", config, tmp_path / "out", "--n-processes", "0")
    err = expect_exit_2(argv, capsys)
    assert "--n-processes must be at least 1, got 0" in err


def test_mcmc_default_run_name_from_config_stem(
    mcmc_registry: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that the run name defaults to the config file's stem."""
    config = manufactured_config(tmp_path, name="stemname.toml")
    save_dir = tmp_path / "out"
    assert cli.main(mcmc_argv("fhn", config, save_dir, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert f"output: {save_dir / 'fhn' / 'fhn_mcmc_stemname_chain.npy'}" in out


def test_mcmc_invalid_run_name_exits_2(
    mcmc_registry: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that an invalid run name or config stem exits with status 2."""
    config = write_mcmc_config(tmp_path)
    err = expect_exit_2(
        mcmc_argv("fhn", config, tmp_path, "--run-name", "Bad_Name"), capsys
    )
    assert "invalid run name 'Bad_Name'" in err
    assert "pass --run-name" not in err
    stem_config = write_mcmc_config(tmp_path, name="my_run.toml")
    err = expect_exit_2(mcmc_argv("fhn", stem_config, tmp_path), capsys)
    assert "invalid run name 'my_run'" in err
    assert "pass --run-name" in err


# the tiny config without [spec], which ar1 and fhnsg do not have
NO_SPEC_CONFIG = TINY_MCMC_CONFIG[TINY_MCMC_CONFIG.index("[manufacture]") :]


@pytest.mark.parametrize("command", ["manufacture", "mcmc"])
@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    ("factory", "true_prior_params"),
    [("ar1", "{ rho = 0.7, sigma = 0.07 }"), ("fhnsg", "{ alpha = 0.7, beta = 0.8 }")],
)
def test_commands_reject_specs_without_likelihood(
    mcmc_registry: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    factory: str,
    true_prior_params: str,
    dry_run: bool,
    command: str,
) -> None:
    """Check that ar1 and fhnsg exit with status 2, also with --dry-run."""
    monkeypatch.setattr(mcmc, "run_sampler", fail_if_called)
    text = NO_SPEC_CONFIG.replace("{ alpha = 0.7, beta = 0.8 }", true_prior_params)
    config = write_mcmc_config(tmp_path, text)
    extra = ["--dry-run"] if dry_run else []
    argv = (
        mcmc_argv(factory, config, tmp_path / "out", *extra)
        if command == "mcmc"
        else manufacture_argv(factory, config, *extra)
    )
    err = expect_exit_2(argv, capsys)
    assert f"factory {factory!r} has no likelihood" in err
    assert {p.name for p in tmp_path.iterdir()} == {"tiny.toml"}


def test_config_error_exits_2(
    mcmc_registry: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a config error, a missing block, or a missing file exits with status 2."""
    text = TINY_MCMC_CONFIG.replace("alpha = 0.7", "alpha = 1")
    config = write_mcmc_config(tmp_path, text)
    for argv in (
        manufacture_argv("fhn", config),
        mcmc_argv("fhn", config, tmp_path / "out"),
    ):
        err = expect_exit_2(argv, capsys)
        assert "manufacture.true_prior_params.alpha: expected a float" in err
        assert "write 1.0" in err
    no_manufacture = write_mcmc_config(
        tmp_path, TINY_MCMC_CONFIG.replace("[manufacture]", "[other]"), "other.toml"
    )
    err = expect_exit_2(manufacture_argv("fhn", no_manufacture), capsys)
    assert "other: unknown key" in err
    spec_only = write_mcmc_config(
        tmp_path, TINY_MCMC_CONFIG.split("[manufacture]")[0], "spec.toml"
    )
    err = expect_exit_2(manufacture_argv("fhn", spec_only), capsys)
    assert "manufacture: missing config block" in err
    err = expect_exit_2(mcmc_argv("fhn", spec_only, tmp_path / "out"), capsys)
    assert "mcmc: missing config block" in err
    missing = tmp_path / "missing.toml"
    err = expect_exit_2(mcmc_argv("fhn", missing, tmp_path / "out"), capsys)
    assert f"cannot read config file {missing}" in err


def test_usage_error_comes_before_dirty_tree_check(
    mcmc_registry: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that true_prior_params outside the support exits 2 before the dirty-tree check."""
    monkeypatch.setattr(cli, "confirm_clean_tree", fail_if_called)
    text = TINY_MCMC_CONFIG.replace("alpha = 0.7", "alpha = 5.0")
    config = write_mcmc_config(tmp_path, text)
    err = expect_exit_2(manufacture_argv("fhn", config), capsys)
    assert "outside the support" in err


def test_dry_runs_write_nothing(
    mcmc_registry: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that --dry-run prints the paths, writes nothing, and samples nothing."""
    monkeypatch.setattr(cli, "confirm_clean_tree", fail_if_called)
    config = write_mcmc_config(tmp_path)
    assert cli.main(manufacture_argv("fhn", config, "--dry-run")) == 0
    out = capsys.readouterr().out
    assert f"output: {tmp_path / 'fhn_observation.npy'}" in out
    assert f"output: {tmp_path / 'fhn_observation_timesteps.npy'}" in out
    assert "dry run: nothing written" in out
    assert {p.name for p in tmp_path.iterdir()} == {"tiny.toml"}

    # sample nothing after a real manufacture
    monkeypatch.undo()
    monkeypatch.setenv("DATA_FACTORY_ALLOW_DIRTY", "1")
    assert cli.main(manufacture_argv("fhn", config)) == 0
    monkeypatch.setattr(mcmc, "run_sampler", fail_if_called)
    monkeypatch.setattr(cli, "confirm_clean_tree", fail_if_called)
    save_dir = tmp_path / "out"
    capsys.readouterr()
    assert cli.main(mcmc_argv("fhn", config, save_dir, "--dry-run")) == 0
    out = capsys.readouterr().out
    for datatype in MCMC_DATATYPES:
        assert f"fhn_mcmc_tiny_{datatype}.npy" in out
    assert "dry run: nothing written" in out
    assert not save_dir.exists()


def test_runtime_error_is_not_exit_2(
    mcmc_registry: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that existing files raise FileExistsError instead of exiting 2."""
    config = manufactured_config(tmp_path)
    with pytest.raises(FileExistsError, match="fhn_observation.npy"):
        cli.main(manufacture_argv("fhn", config))
    monkeypatch.setattr(mcmc, "run_sampler", fail_if_called)
    save_dir = tmp_path / "out"
    existing = save_dir / "fhn" / "fhn_mcmc_tiny_chain.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("{}")
    with pytest.raises(FileExistsError, match="fhn_mcmc_tiny_chain.json"):
        cli.main(mcmc_argv("fhn", config, save_dir))
