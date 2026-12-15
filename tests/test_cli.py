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
from scientific_data_factory.naming import MCMC_DATATYPES
from scientific_data_factory.sidecar import ProvenanceError

pytestmark = pytest.mark.usefixtures("toy_registry")


def names(directory: Path) -> set[str]:
    """Return the file names in a directory."""
    return {p.name for p in directory.iterdir()}


def test_dry_run_writes_nothing_and_prints_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that --dry-run prints every path and writes nothing."""
    save_dir = tmp_path / "out"
    assert cli.main(["toy", "all", "--dry-run", "--save-dir", str(save_dir)]) == 0
    assert not save_dir.exists()
    out = capsys.readouterr().out
    expected = [
        "toy_test_N4_prior_params.npy",
        "toy_test_N4_states_nvars1_nt20_dt0.5_g4b28ba67.npy",
        "toy_timesteps_g4b28ba67.npy",
        "toy_test_N4_stats_nvars1_nt20_dt0.5_g4b28ba67.npy",
        "toy_train_N6_prior_params.npy",
        "toy_train_N6_states_nvars1_nt20_dt0.5_g4b28ba67.npy",
        "toy_train_N6_stats_nvars1_nt20_dt0.5_g4b28ba67.npy",
        "toy_record_nvars1_nt20_dt0.5_g4b28ba67.json",
    ]
    for name in expected:
        assert f"output: {save_dir / 'toy' / name}" in out
    assert f"input: {save_dir / 'toy' / 'toy_test_N4_prior_params.npy'}" in out
    assert out.count("dry run: nothing written") == 7


def test_model_option_tags_states_and_reuses_params(tmp_path: Path) -> None:
    """Check that --n-vars 3 writes tagged states and reuses the untagged params."""
    save = ["--split", "test", "--save-dir", str(tmp_path)]
    assert cli.main(["toy", "params", *save]) == 0
    assert cli.main(["toy", "states", "--n-vars", "3", *save]) == 0
    files = {name for name in names(tmp_path / "toy") if name.endswith(".npy")}
    assert files == {
        "toy_test_N4_prior_params.npy",
        "toy_test_N4_states_nvars3_nt20_dt0.5_g4b28ba67.npy",
        "toy_timesteps_g4b28ba67.npy",
    }
    states = np.load(
        tmp_path / "toy" / "toy_test_N4_states_nvars3_nt20_dt0.5_g4b28ba67.npy"
    )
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
        ("--n-vars", "1"),
        ("--save-dir", "generated_data"),
    ]:
        # find the first default after the option, possibly on the next line
        match = re.search(
            rf"^\s+{flag}\b.*?\(default: ([^)]*)\)", out, re.MULTILINE | re.DOTALL
        )
        assert match is not None
        assert match.group(1) == default
    assert "test=4, train=6" in out
    assert "(default: None)" not in out


def test_load_params(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Check that toyloaded runs with --load-params and needs --split for it."""
    rows = np.array([[1.0, 0.5], [2.0, 0.25], [3.0, 0.125]])
    np.save(tmp_path / "rows.npy", rows, allow_pickle=False)
    save_dir = tmp_path / "out"
    argv = ["toyloaded", "all", "--split", "test", "--save-dir", str(save_dir)]
    assert cli.main([*argv, "--load-params", str(tmp_path / "rows.npy")]) == 0
    assert f"input: {tmp_path / 'rows.npy'}" in capsys.readouterr().out
    directory = save_dir / "toyloaded"
    np.testing.assert_array_equal(
        np.load(directory / "toyloaded_test_N3_prior_params.npy"), rows
    )
    assert np.load(
        directory / "toyloaded_test_N3_stats_nvars1_nt20_dt0.5_g4b28ba67.npy"
    ).shape == (3, 2)
    with pytest.raises(FileNotFoundError, match="missing.npy"):
        cli.main(argv)
    with pytest.raises(SystemExit) as exc:
        cli.main(["toyloaded", "all", "--load-params", str(tmp_path / "rows.npy")])
    assert exc.value.code == 2
    assert "--load-params needs --split" in capsys.readouterr().err


def test_replicas_in_names_and_rejected_for_deterministic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check _R2 names for toy and the error naming the deterministic model."""
    assert (
        cli.main(["toy", "all", "--n-replicas", "2", "--save-dir", str(tmp_path)]) == 0
    )
    files = names(tmp_path / "toy")
    for split, n in [("test", 4), ("train", 6)]:
        stem = f"toy_{split}_N{n}_R2"
        assert {
            f"{stem}_prior_params.npy",
            f"{stem}_states_nvars1_nt20_dt0.5_g4b28ba67.npy",
            f"{stem}_stats_nvars1_nt20_dt0.5_g4b28ba67.npy",
        } <= files
        params = np.load(tmp_path / "toy" / f"{stem}_prior_params.npy")
        assert params.shape == (2 * n, 2)
    assert "toy_timesteps_g4b28ba67.npy" in files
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
        (["toy", "params", "--split", "check"], "give --n-samples"),
        (["toy", "params", "--split", "Bad_Split", "--n-samples", "2"], "split"),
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
    (tag,) = grid.tag()
    assert f"toy_q_{tag}.npy" in out
    assert f"toy_x_{tag}.npy" in out
    assert f"toy_record_{tag}.json" in out


def test_n_processes_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Check that --n-processes 2 writes the same states bytes as the default run, and a dry run prints n_processes: 2."""
    serial = tmp_path / "serial"
    parallel = tmp_path / "parallel"
    name = "toy/toy_test_N4_states_nvars1_nt20_dt0.5_g4b28ba67.npy"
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
RECORD = "toy_record_nvars1_nt20_dt0.5_g4b28ba67.json"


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
        record = json.loads((save_dir / "toy" / RECORD).read_text())
        assert record["software"]["git_dirty"] is True
        assert record["software"]["git_diff_sha256"] == "f" * 64
    else:
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert "--allow-dirty" in str(exc.value)
        assert "DATA_FACTORY_ALLOW_DIRTY=1" in str(exc.value)
        assert not save_dir.exists()
    assert DIRTY_WARNING in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.patch"))


def test_dirty_single_stages_only_warn(
    dirty_tree: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that single stages on a dirty tree run and warn without asking."""
    save = ["--save-dir", str(tmp_path)]
    for split in ("test", "train"):
        for stage in ("params", "states", "stats"):
            assert cli.main(["toy", stage, "--split", split, *save]) == 0
            assert DIRTY_WARNING in capsys.readouterr().err
    assert cli.main(["toy", "finalize", *save]) == 0
    assert DIRTY_WARNING in capsys.readouterr().err
    assert (tmp_path / "toy" / RECORD).is_file()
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


def test_load_params_accepted_with_params(tmp_path: Path) -> None:
    """Check that the params stage accepts --load-params."""
    rows = np.array([[1.0, 0.5], [2.0, 0.25], [3.0, 0.125]])
    np.save(tmp_path / "rows.npy", rows, allow_pickle=False)
    argv = ["toyloaded", "params", "--split", "test", "--save-dir", str(tmp_path)]
    assert cli.main([*argv, "--load-params", str(tmp_path / "rows.npy")]) == 0
    np.testing.assert_array_equal(
        np.load(tmp_path / "toyloaded" / "toyloaded_test_N3_prior_params.npy"), rows
    )


def test_finalize_rejects_split(capsys: pytest.CaptureFixture[str]) -> None:
    """Check that finalize with --split exits with 2."""
    with pytest.raises(SystemExit) as exc:
        cli.main(["toy", "finalize", "--split", "test"])
    assert exc.value.code == 2
    assert "omit --split" in capsys.readouterr().err


def test_record_copies_loaded_param_file(tmp_path: Path) -> None:
    """Check that the record copies the loaded_param_file of the params sidecars."""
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
    record = json.loads(
        (directory / "toyloaded_record_nvars1_nt20_dt0.5_g4b28ba67.json").read_text()
    )
    for split in ("test", "train"):
        sidecar = json.loads(
            (directory / f"toyloaded_{split}_N3_prior_params.json").read_text()
        )
        entry = sidecar["config"]["loaded_param_file"]
        assert entry["file"] == str((tmp_path / f"{split}.npy").resolve())
        assert record["artifacts"][split]["loaded_param_file"] == entry


def test_finalize_rejects_changed_sidecar_seed(tmp_path: Path) -> None:
    """Check that an edited seed in a states sidecar makes finalize raise."""
    assert cli.main(["toy", "all", "--save-dir", str(tmp_path)]) == 0
    path = tmp_path / "toy" / "toy_train_N6_states_nvars1_nt20_dt0.5_g4b28ba67.json"
    sidecar = json.loads(path.read_text())
    sidecar["config"]["seed"] += 1
    path.write_text(json.dumps(sidecar, indent=2) + "\n")
    with pytest.raises(ProvenanceError, match="config.seed"):
        cli.main(["toy", "finalize", "--save-dir", str(tmp_path)])


# --------------------------------------
# mcmc command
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


def expect_exit_2(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """Run the command, check exit status 2, and return stderr."""
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    return capsys.readouterr().err


def test_factory_lists_mcmc(capsys: pytest.CaptureFixture[str]) -> None:
    """Check that a factory lists the stages and mcmc."""
    assert cli.main(["det"]) == 0
    listed = capsys.readouterr().out.split()
    assert listed == [*cli.STAGES, "mcmc"]


def test_mcmc_command_end_to_end(mcmc_registry: Any, tmp_path: Path) -> None:
    """Check that the tiny config runs through cli.main and writes eight files."""
    config = write_mcmc_config(tmp_path)
    save_dir = tmp_path / "out"
    argv = mcmc_argv("fhn", config, save_dir, "--run-name", "e2e")
    assert cli.main(argv) == 0
    names = {p.name for p in (save_dir / "fhn").iterdir()}
    assert names == {
        f"fhn_mcmc_e2e_{datatype}.{ext}"
        for datatype in ("timesteps", *MCMC_DATATYPES)
        for ext in ("npy", "json")
    }


def test_mcmc_default_run_name_from_config_stem(
    mcmc_registry: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that the run name defaults to the config file's stem."""
    config = write_mcmc_config(tmp_path, name="stemname.toml")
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


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize(
    ("factory", "true_prior_params", "fragment"),
    [
        ("ar1", "{ rho = 0.7, sigma = 0.07 }", "stochastic"),
        ("fhnsg", "{ alpha = 0.7, beta = 0.8 }", "log_density"),
    ],
)
def test_mcmc_rejects_ar1_and_fhnsg(
    mcmc_registry: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    factory: str,
    true_prior_params: str,
    fragment: str,
    dry_run: bool,
) -> None:
    """Check that ar1 and fhnsg exit with status 2, also with --dry-run."""
    monkeypatch.setattr(mcmc, "run_sampler", fail_if_called)
    text = TINY_MCMC_CONFIG.replace("{ alpha = 0.7, beta = 0.8 }", true_prior_params)
    config = write_mcmc_config(tmp_path, text)
    extra = ["--dry-run"] if dry_run else []
    err = expect_exit_2(mcmc_argv(factory, config, tmp_path / "out", *extra), capsys)
    assert fragment in err
    assert not (tmp_path / "out").exists()


def test_mcmc_config_error_exits_2(
    mcmc_registry: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a config error or a missing config file exits with status 2."""
    text = TINY_MCMC_CONFIG.replace("alpha = 0.7", "alpha = 1")
    config = write_mcmc_config(tmp_path, text)
    err = expect_exit_2(mcmc_argv("fhn", config, tmp_path / "out"), capsys)
    assert "observation.true_prior_params.alpha: expected a float" in err
    assert "write 1.0" in err
    missing = tmp_path / "missing.toml"
    err = expect_exit_2(mcmc_argv("fhn", missing, tmp_path / "out"), capsys)
    assert f"cannot read config file {missing}" in err


def test_mcmc_usage_error_comes_before_dirty_tree_check(
    mcmc_registry: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that true_prior_params outside the support exits 2 before the dirty-tree check."""
    monkeypatch.setattr(cli, "confirm_clean_tree", fail_if_called)
    text = TINY_MCMC_CONFIG.replace("alpha = 0.7", "alpha = 5.0")
    config = write_mcmc_config(tmp_path, text)
    err = expect_exit_2(mcmc_argv("fhn", config, tmp_path / "out"), capsys)
    assert "outside the support" in err


def test_mcmc_dry_run_validates_and_writes_nothing(
    mcmc_registry: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that --dry-run prints the paths, samples nothing, and writes nothing."""
    monkeypatch.setattr(mcmc, "run_sampler", fail_if_called)
    monkeypatch.setattr(cli, "confirm_clean_tree", fail_if_called)
    config = write_mcmc_config(tmp_path)
    save_dir = tmp_path / "out"
    assert cli.main(mcmc_argv("fhn", config, save_dir, "--dry-run")) == 0
    out = capsys.readouterr().out
    for datatype in ("timesteps", *MCMC_DATATYPES):
        assert f"fhn_mcmc_tiny_{datatype}.npy" in out
    assert "dry run: nothing written" in out
    assert not save_dir.exists()


def test_mcmc_runtime_error_is_not_exit_2(
    mcmc_registry: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that an existing run raises FileExistsError instead of exiting 2."""
    monkeypatch.setattr(mcmc, "run_sampler", fail_if_called)
    config = write_mcmc_config(tmp_path)
    save_dir = tmp_path / "out"
    existing = save_dir / "fhn" / "fhn_mcmc_tiny_chain.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("{}")
    with pytest.raises(FileExistsError, match="fhn_mcmc_tiny_chain.json"):
        cli.main(mcmc_argv("fhn", config, save_dir))
