"""Tests for the command line interface, using the toy factories."""

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest

from scientific_data_factory import cli
from scientific_data_factory.spec import FactorySpec, TimeGrid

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
        "toy_test_N4_params.npy",
        "toy_test_N4_states_nvars1_Nt20_dt0.5.npy",
        "toy_timesteps_Nt20_dt0.5.npy",
        "toy_test_N4_stats_nvars1_Nt20_dt0.5.npy",
        "toy_train_N6_params.npy",
        "toy_train_N6_states_nvars1_Nt20_dt0.5.npy",
        "toy_train_N6_stats_nvars1_Nt20_dt0.5.npy",
    ]
    for name in expected:
        assert f"output: {save_dir / 'toy' / name}" in out
    assert f"input: {save_dir / 'toy' / 'toy_test_N4_params.npy'}" in out
    assert out.count("dry run: nothing written") == 6


def test_model_option_tags_states_and_reuses_params(tmp_path: Path) -> None:
    """Check that --n-vars 3 writes tagged states and reuses the untagged params."""
    save = ["--split", "test", "--save-dir", str(tmp_path)]
    assert cli.main(["toy", "params", *save]) == 0
    assert cli.main(["toy", "states", "--n-vars", "3", *save]) == 0
    files = {name for name in names(tmp_path / "toy") if name.endswith(".npy")}
    assert files == {
        "toy_test_N4_params.npy",
        "toy_test_N4_states_nvars3_Nt20_dt0.5.npy",
        "toy_timesteps_Nt20_dt0.5.npy",
    }
    states = np.load(tmp_path / "toy" / "toy_test_N4_states_nvars3_Nt20_dt0.5.npy")
    assert states.shape == (4, 3, 20)


def test_help_shows_spec_defaults(
    toy_spec: FactorySpec,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that --help shows the defaults of the spec."""
    monkeypatch.setenv("COLUMNS", "200")
    spec = dataclasses.replace(
        toy_spec, seed=7, n_replicas=2, time_grid=TimeGrid(Nt=33, dt=0.25)
    )
    with pytest.raises(SystemExit) as exc:
        cli.run(spec, ["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "usage: data-factory toy" in out
    for flag, default in [
        ("--Nt", "33"),
        ("--dt", "0.25"),
        ("--seed", "7"),
        ("--n-replicas", "2"),
        ("--n-vars", "1"),
        ("--save-dir", "generated_data"),
    ]:
        # find the first default after the option, possibly on the next line
        match = re.search(rf"^\s+{flag}\b.*?\(default: ([^)]*)\)", out, re.M | re.S)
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
        np.load(directory / "toyloaded_test_N3_params.npy"), rows
    )
    assert np.load(
        directory / "toyloaded_test_N3_stats_nvars1_Nt20_dt0.5.npy"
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
            f"{stem}_params.npy",
            f"{stem}_states_nvars1_Nt20_dt0.5.npy",
            f"{stem}_stats_nvars1_Nt20_dt0.5.npy",
        } <= files
        params = np.load(tmp_path / "toy" / f"{stem}_params.npy")
        assert params.shape == (2 * n, 2)
    assert "toy_timesteps_Nt20_dt0.5.npy" in files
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
    assert capsys.readouterr().out.split() == list(cli.STAGES)
    assert cli.main(["--help"]) == 0
    assert "toyloaded" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["toy", "params"], "--split is required"),
        (["toy", "params", "--split", "check"], "give --n-samples"),
        (["toy", "params", "--split", "Bad_Split", "--n-samples", "2"], "split"),
        (["toy", "params", "--split", "test", "--Nt", "0"], "Nt"),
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


def test_unknown_factory(capsys: pytest.CaptureFixture[str]) -> None:
    """Check that an unknown factory returns status 2 and names the known ones."""
    assert cli.main(["nope"]) == 2
    assert "unknown factory nope; known factories: toy, det, toyloaded" in (
        capsys.readouterr().err
    )
