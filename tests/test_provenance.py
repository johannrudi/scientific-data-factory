# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the spec hash and the git state."""

import dataclasses
import functools
import json
import os
import subprocess
import sys
import types
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scientific_data_factory import cli, provenance
from scientific_data_factory.factories import FACTORIES
from scientific_data_factory.factories.ar1.model import AR1
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import Grid
from scientific_data_factory.priors import GaussianPrior, TruncatedGaussianPrior
from scientific_data_factory.provenance import (
    RUN_DEFAULT_FIELDS,
    STAGE_SPEC_FIELDS,
    confirm_clean_tree,
    git_state,
    spec_to_dict,
    stage_records,
    stage_spec_hashes,
    stage_spec_sha256,
    stage_tag,
)
from scientific_data_factory.sidecar import ProvenanceError, read_sidecar
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.subsets import DatasetSlice, IndexSet
from scientific_data_factory.variables import Variable


def module_level_accept(param: np.ndarray) -> np.ndarray:
    """Accept every row."""
    return np.ones(len(param), dtype=bool)


def main_copy() -> types.FunctionType:
    """Return a copy of `module_level_accept` that claims to live in `__main__`.

    Returns:
        The copied function with `__module__ == "__main__"`.
    """
    f = module_level_accept
    copy = types.FunctionType(f.__code__, f.__globals__, name=f.__name__)
    copy.__module__ = "__main__"
    copy.__qualname__ = f.__qualname__
    return copy


def nested() -> types.FunctionType:
    """Return a nested function.

    Returns:
        A function whose qualified name contains `<locals>`.
    """

    def inner(param: np.ndarray) -> np.ndarray:
        """Accept every row."""
        return np.ones(len(param), dtype=bool)

    return inner


class Holder:
    """Class with an instance method."""

    def accept(self, param: np.ndarray) -> np.ndarray:
        """Accept every row."""
        return np.ones(len(param), dtype=bool)


@dataclasses.dataclass(frozen=True)
class ExtraStats(Statistics):
    """Statistics with numpy and mapping fields, to test the conversion."""

    scale: Any = None
    weights: Any = None
    table: Any = None
    tags: Any = None

    @property
    def names(self) -> tuple[str, ...]:
        """Return the statistic name."""
        return ("s",)

    def summarize(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Return one zero."""
        return np.zeros(1)


def with_prior_mean(mean: dict[str, float]) -> FactorySpec:
    """Return the fhn spec with a different prior mean.

    Args:
        mean: New prior mean by variable name.

    Returns:
        The changed spec.
    """
    spec = FACTORIES["fhn"]
    prior = spec.prior
    assert isinstance(prior, TruncatedGaussianPrior)
    return dataclasses.replace(spec, prior=dataclasses.replace(prior, mean=mean))


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_spec_to_dict_is_json(name: str) -> None:
    """Check that every registry spec converts to strict JSON with types."""
    data = spec_to_dict(FACTORIES[name])
    json.dumps(data, allow_nan=False)
    assert data["type"] == "scientific_data_factory.factory:FactorySpec"
    assert "grid" not in data
    for key in ("prior", "model"):
        assert "type" in data[key]
    if FACTORIES[name].statistics is not None:
        assert "type" in data["statistics"]


def test_fhn_types_and_fhnsg_param_files() -> None:
    """Check recorded classes, the model's grid, and fhnsg's skipped files."""
    fhn = spec_to_dict(FACTORIES["fhn"])
    assert fhn["prior"]["type"] == (
        "scientific_data_factory.priors:TruncatedGaussianPrior"
    )
    assert fhn["prior"]["bounds"] == {"alpha": [-0.2, 1.0], "beta": [-0.4, 1.2]}
    assert fhn["model"]["grid"] == {
        "axes": [{"name": "timesteps", "start": 0.0, "step": 0.2, "n": 2000}]
    }
    assert fhn["statistics"]["type"].endswith(":SpikeStatistics")
    # the files are inputs of the params stage, recorded with their sha256
    fhnsg = spec_to_dict(FACTORIES["fhnsg"])
    assert "param_files" not in fhnsg["prior"]


def test_numpy_values_and_mapping_keys() -> None:
    """Check numpy scalars, arrays, int keys, and an unsupported type."""
    stats = ExtraStats(
        scale=np.float64(0.5),
        weights=np.array([1.0, 2.0], dtype=np.float32),
        table={1: np.int64(3)},
    )
    data = spec_to_dict(dataclasses.replace(FACTORIES["fhn"], statistics=stats))
    assert data["statistics"]["scale"] == 0.5
    assert type(data["statistics"]["scale"]) is float
    assert data["statistics"]["weights"] == [1.0, 2.0]
    assert data["statistics"]["table"] == {"1": 3}
    bad = dataclasses.replace(FACTORIES["fhn"], statistics=ExtraStats(tags={"a"}))
    with pytest.raises(TypeError, match=r"field 'statistics.tags'.*set"):
        spec_to_dict(bad)


def test_equal_fields_different_class_differ() -> None:
    """Check that two classes with equal fields give different hashes."""
    spec = FACTORIES["fhn"]
    mean = {"alpha": 0.4, "beta": 0.4}
    stddev = {"alpha": 0.3, "beta": 0.4}
    gaussian = GaussianPrior((Variable("alpha"), Variable("beta")), mean, stddev)
    other = dataclasses.replace(spec, prior=gaussian)

    @dataclasses.dataclass(frozen=True)
    class Twin(GaussianPrior):
        """Gaussian prior with a different class."""

    twin = dataclasses.replace(spec, prior=Twin(gaussian.parameters, mean, stddev))
    assert stage_spec_hashes(twin) != stage_spec_hashes(other)
    for stage in STAGE_SPEC_FIELDS:
        assert stage_spec_sha256(twin, stage) != stage_spec_sha256(other, stage)


def test_stable_callables_are_named() -> None:
    """Check that a static method and a function are recorded as module:qualname."""
    spec = dataclasses.replace(FACTORIES["ar1"], accept=AR1.parameters_valid)
    assert spec_to_dict(spec)["accept"] == (
        "scientific_data_factory.factories.ar1.model:AR1.parameters_valid"
    )
    spec = dataclasses.replace(FACTORIES["ar1"], accept=module_level_accept)
    assert spec_to_dict(spec)["accept"] == f"{__name__}:module_level_accept"


@pytest.mark.parametrize(
    "accept",
    [
        lambda p: np.ones(len(p), dtype=bool),
        nested(),
        Holder().accept,
        main_copy(),
        functools.partial(module_level_accept),
    ],
    ids=["lambda", "nested", "bound", "main", "partial"],
)
def test_unstable_callables_raise(accept: Callable[[np.ndarray], np.ndarray]) -> None:
    """Check that callables without a stable name raise naming the field."""
    spec = dataclasses.replace(FACTORIES["ar1"], accept=accept)
    with pytest.raises(TypeError, match="field 'accept'"):
        spec_to_dict(spec)


def test_hash_stable_and_sensitive() -> None:
    """Check that the stage hashes are stable and change with a prior value."""
    spec = FACTORIES["fhn"]
    hashes = stage_spec_hashes(spec)
    assert list(hashes) == ["params", "states", "stats", "finalize"]
    assert hashes == stage_spec_hashes(spec)
    assert all(len(h) == 64 for h in hashes.values())
    assert len(set(hashes.values())) == 4
    changed = stage_spec_hashes(with_prior_mean({"alpha": 0.41, "beta": 0.4}))
    assert all(changed[stage] != hashes[stage] for stage in hashes)
    with pytest.raises(ValueError, match="unknown stage 'all'"):
        stage_spec_sha256(spec, "all")


def test_non_finite_value_raises() -> None:
    """Check that a NaN in the spec raises naming the field path."""
    with pytest.raises(ValueError, match=r"field 'prior.mean\[alpha\]'"):
        spec_to_dict(with_prior_mean({"alpha": float("nan"), "beta": 0.4}))


def test_sidecar_spec_hash_follows_settings(tmp_path: Path) -> None:
    """Check that the hash is of the spec with the settings, not with the replicas."""
    common = ["--split", "check", "--n-samples", "2", "--nt", "10"]
    spec = FACTORIES["ar1"]
    for extra, settings in (
        ([], {"nt": 10}),
        (["--n-vars", "3"], {"nt": 10, "n_vars": 3}),
        (["--n-replicas", "2"], {"nt": 10}),
    ):
        save_dir = tmp_path / ("_".join(extra) or "default")
        argv = [*common, *extra, "--save-dir", str(save_dir)]
        assert cli.main(["ar1", "params", *argv]) == 0
        assert cli.main(["ar1", "states", *argv]) == 0
        (states,) = (save_dir / "ar1").glob("*_states_*.npy")
        model = spec.model.with_settings(settings)
        expected = stage_spec_sha256(dataclasses.replace(spec, model=model), "states")
        assert read_sidecar(states)["spec_sha256"] == expected


def test_stage_tags_and_records_come_from_the_members() -> None:
    """Check the tags and records gathered from the members of each stage."""
    fhn = FACTORIES["fhn"]
    assert stage_tag(fhn, "params") == ()
    assert stage_tag(fhn, "states") == ("nt2000", "dt0.2", "g8d4e389d")
    assert stage_tag(fhn, "stats") == stage_tag(fhn, "states")
    maps = ["prior", "prior_to_model_maps"]
    assert list(stage_records(fhn, "params")) == maps
    assert list(stage_records(fhn, "states")) == [*maps, "model"]
    assert list(stage_records(fhn, "stats")) == [*maps, "model", "statistics"]
    assert stage_records(fhn, "params")["prior_to_model_maps"] == []
    with pytest.raises(ValueError, match="unknown stage 'all'"):
        stage_tag(fhn, "all")


def test_stage_fields_cover_the_spec() -> None:
    """Check that every spec field is hashed by finalize or is a run default."""
    finalize = STAGE_SPEC_FIELDS["finalize"]
    for f in dataclasses.fields(FactorySpec):
        assert (f.name in finalize) != (f.name in RUN_DEFAULT_FIELDS), f.name
    for previous, current in pairwise(STAGE_SPEC_FIELDS.values()):
        assert current[: len(previous)] == previous


def test_run_defaults_leave_hashes_unchanged(toy_spec: FactorySpec) -> None:
    """Check that seed, splits, and replicas change no stage hash, the grid does."""
    hashes = stage_spec_hashes(toy_spec)
    for changes in ({"seed": 7}, {"splits": {"train": 3}}, {"n_replicas": 2}):
        assert stage_spec_hashes(dataclasses.replace(toy_spec, **changes)) == hashes
    model = toy_spec.model.with_settings({"nt": 5})
    changed = stage_spec_hashes(dataclasses.replace(toy_spec, model=model))
    assert changed["params"] == hashes["params"]
    assert changed["states"] != hashes["states"]


def select_first(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Select the first sample of every slice."""
    del data, rng  # unused
    return {"first": IndexSet(samples=np.array([0]))}


def select_last(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Select the last sample of every slice."""
    del rng  # unused
    return {"last": IndexSet(samples=np.array([data.prior_params.shape[0] - 1]))}


def toy_record(save_dir: Path, spec: FactorySpec) -> dict[str, Any]:
    """Run finalize of a toy spec on existing data and return its record.

    Args:
        save_dir: Save directory with the data of `toy all`.
        spec: Spec passed to `cli.run`.

    Returns:
        The record.
    """
    assert cli.run(spec, ["finalize", "--save-dir", str(save_dir)]) == 0
    (path,) = (save_dir / "toy").glob("toy_record_nvars1_nt20_dt0.5_g*.json")
    return json.loads(path.read_text())


def test_finalize_fields_change_only_finalize_hash(
    toy_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that finalize reruns on the old data after a finalize-only change."""
    spec = dataclasses.replace(toy_spec, index_selector=select_first)
    assert cli.run(spec, ["all", "--save-dir", str(tmp_path)]) == 0
    base = toy_record(tmp_path, spec)
    hashes = stage_spec_hashes(spec)
    for changes in (
        {"validation_fraction": 0.5},
        {"scaling": {"prior_params": "none"}},
        {"index_selector": select_last},
    ):
        changed = dataclasses.replace(spec, **changes)
        new_hashes = stage_spec_hashes(changed)
        for stage in ("params", "states", "stats"):
            assert new_hashes[stage] == hashes[stage]
        assert new_hashes["finalize"] != hashes["finalize"]
        record = toy_record(tmp_path, changed)
        assert record["spec_sha256"] == new_hashes["finalize"]
        assert (record["subsets"], record["scales"], record["index_sets"]) != (
            base["subsets"],
            base["scales"],
            base["index_sets"],
        )
    record = toy_record(tmp_path, dataclasses.replace(spec, validation_fraction=0.5))
    assert record["subsets"]["validation"]["samples"] == [3, 6]
    record = toy_record(tmp_path, dataclasses.replace(spec, index_selector=select_last))
    assert list(record["index_sets"]["train"]) == ["last"]


@dataclasses.dataclass(frozen=True)
class OtherToyStats(Statistics):
    """Toy statistics of another class, with the same number of values."""

    @property
    def names(self) -> tuple[str, ...]:
        """Return the statistic names."""
        return ("mean", "std")

    def summarize(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Return the mean and the standard deviation of all entries."""
        return np.array([state.mean(), state.std()])


def test_changed_statistics_reject_old_stats(
    toy_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that new statistics keep the earlier hashes and reject old stats."""
    assert cli.run(toy_spec, ["all", "--save-dir", str(tmp_path)]) == 0
    changed = dataclasses.replace(toy_spec, statistics=OtherToyStats())
    hashes = stage_spec_hashes(toy_spec)
    new_hashes = stage_spec_hashes(changed)
    assert new_hashes["params"] == hashes["params"]
    assert new_hashes["states"] == hashes["states"]
    assert new_hashes["stats"] != hashes["stats"]
    with pytest.raises(ProvenanceError, match="spec_sha256"):
        cli.run(changed, ["finalize", "--save-dir", str(tmp_path)])


def git(repo: Path, *args: str) -> None:
    """Run a git command in a repository.

    Args:
        repo: Repository directory.
        *args: Git arguments.
    """
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)


def init_repo(repo: Path) -> Path:
    """Create a git repository with one committed file `a.txt`.

    Args:
        repo: Directory to create.

    Returns:
        The repository directory.
    """
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "commit.gpgsign", "false")
    (repo / "a.txt").write_text("a\n")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-m", "init")
    return repo


def test_git_state_clean_untracked_dirty(tmp_path: Path) -> None:
    """Check the git fields of a clean, an untracked, and a dirty state."""
    repo = init_repo(tmp_path / "repo")
    clean = git_state(repo)
    assert isinstance(clean["git_commit"], str) and len(clean["git_commit"]) == 40
    assert clean["git_dirty"] is False
    assert clean["git_diff_sha256"] is None
    assert clean["git_untracked"] == []
    (repo / "new file.txt").write_text("n\n")
    untracked = git_state(repo)
    assert untracked["git_untracked"] == ["new file.txt"]
    assert untracked["git_dirty"] is False
    assert untracked["git_diff_sha256"] is None
    (repo / "a.txt").write_text("b\n")
    dirty = git_state(repo)
    assert dirty["git_dirty"] is True
    assert len(dirty["git_diff_sha256"]) == 64
    assert dirty["git_commit"] == clean["git_commit"]
    assert dirty["git_untracked"] == ["new file.txt"]


def test_non_utf8_untracked_name(tmp_path: Path) -> None:
    """Check that a non-UTF-8 untracked file name is listed escaped, not raised."""
    repo = init_repo(tmp_path / "repo")
    try:
        # create a file whose name is not valid utf-8
        fd = os.open(os.path.join(os.fsencode(repo), b"bad\xff.txt"), os.O_CREAT)
        os.close(fd)
    except (OSError, ValueError):
        pytest.skip("filesystem does not accept non-UTF-8 file names")
    state = git_state(repo)
    assert state["git_untracked"] == ["bad\\xff.txt"]
    assert state["git_dirty"] is False


def test_no_repo_gives_none(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Check that a directory outside a repository gives null git fields."""
    directory = tmp_path / "norepo"
    directory.mkdir()
    state = git_state(directory)
    assert state == {
        "git_commit": None,
        "git_dirty": None,
        "git_diff_sha256": None,
        "git_untracked": None,
    }
    assert "warning: git state unavailable" in capsys.readouterr().err


def test_confirm_clean_tree_asks_for_mcmc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that mcmc on a dirty tree without a terminal aborts."""
    dirty = {
        "git_commit": "0" * 40,
        "git_dirty": True,
        "git_diff_sha256": "f" * 64,
        "git_untracked": [],
    }
    monkeypatch.setattr(provenance, "git_state", lambda directory: dict(dirty))
    monkeypatch.delenv("DATA_FACTORY_ALLOW_DIRTY", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit, match="--allow-dirty"):
        confirm_clean_tree("mcmc", allow_dirty=False)
