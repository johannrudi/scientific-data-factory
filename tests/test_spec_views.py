# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the record of a spec, its views, their hashes, and their tags."""

import dataclasses
import functools
import json
import types
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scientific_data_factory import cli
from scientific_data_factory.factories import FACTORIES
from scientific_data_factory.factories.ar1.model import AR1
from scientific_data_factory.factory import (
    POSTERIOR_FIELDS,
    POSTERIOR_SCOPE,
    STAGE_FIELDS,
    FactorySpec,
    axis_view,
    format_splits,
    parse_splits,
)
from scientific_data_factory.finalize import manifest_path
from scientific_data_factory.grids import Grid, time_grid
from scientific_data_factory.priors import GaussianPrior, TruncatedGaussianPrior
from scientific_data_factory.sidecar import ProvenanceError, read_sidecar
from scientific_data_factory.stages import ExecOptions, states_path
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.subsets import DatasetSlice, IndexSet
from scientific_data_factory.variables import Variable

PER_SPLIT_STAGES = ("params", "states", "stats")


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


def view_hashes(spec: FactorySpec, split: str = "train") -> dict[str, str]:
    """Return the view hash of every stage, per split for the per-split stages.

    Args:
        spec: Factory spec.
        split: Split of the per-split views.

    Returns:
        The sha256 per stage.
    """
    hashes = {stage: spec.view(stage, split).sha256() for stage in PER_SPLIT_STAGES}
    hashes["finalize"] = spec.view("finalize", None).sha256()
    return hashes


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_spec_record_is_json(name: str) -> None:
    """Check that every registry spec records as strict JSON with member types."""
    data = FACTORIES[name].record()
    json.dumps(data, allow_nan=False)
    assert "type" not in data
    assert list(data) == [f.name for f in dataclasses.fields(FactorySpec)]
    for key in ("prior", "model"):
        assert "type" in data[key]
    if FACTORIES[name].statistics is not None:
        assert "type" in data["statistics"]


def test_fhn_record_and_fhnsg_param_files() -> None:
    """Check recorded classes, the model's grid, and fhnsg's skipped files."""
    fhn = FACTORIES["fhn"].record()
    assert fhn["prior"]["type"] == (
        "scientific_data_factory.priors:TruncatedGaussianPrior"
    )
    assert fhn["prior"]["bounds"] == {"alpha": [-0.2, 1.0], "beta": [-0.4, 1.2]}
    assert fhn["model"]["grid"] == {
        "axes": [{"name": "timesteps", "start": 0.0, "step": 0.2, "n": 2000}]
    }
    assert fhn["statistics"]["type"].endswith(":SpikeStatistics")
    assert (fhn["seed"], fhn["n_replicas"], fhn["dtype"]) == (0, 1, "float32")
    # the files are inputs of the params stage, recorded with their sha256
    assert "param_files" not in FACTORIES["fhnsg"].record()["prior"]


def test_numpy_values_and_mapping_keys() -> None:
    """Check numpy scalars, arrays, int keys, and an unsupported type."""
    stats = ExtraStats(
        scale=np.float64(0.5),
        weights=np.array([1.0, 2.0], dtype=np.float32),
        table={1: np.int64(3)},
    )
    data = dataclasses.replace(FACTORIES["fhn"], statistics=stats).record()
    assert data["statistics"]["scale"] == 0.5
    assert type(data["statistics"]["scale"]) is float
    assert data["statistics"]["weights"] == [1.0, 2.0]
    assert data["statistics"]["table"] == {"1": 3}
    bad = dataclasses.replace(FACTORIES["fhn"], statistics=ExtraStats(tags={"a"}))
    with pytest.raises(TypeError, match=r"field 'statistics.tags'.*set"):
        bad.record()


def test_equal_fields_different_class_differ() -> None:
    """Check that two classes with equal fields give different views."""
    spec = FACTORIES["fhn"]
    mean = {"alpha": 0.4, "beta": 0.4}
    stddev = {"alpha": 0.3, "beta": 0.4}
    gaussian = GaussianPrior((Variable("alpha"), Variable("beta")), mean, stddev)
    other = dataclasses.replace(spec, prior=gaussian)

    @dataclasses.dataclass(frozen=True)
    class Twin(GaussianPrior):
        """Gaussian prior with a different class."""

    twin = dataclasses.replace(spec, prior=Twin(gaussian.parameters, mean, stddev))
    twin_hashes, other_hashes = view_hashes(twin), view_hashes(other)
    assert all(twin_hashes[stage] != other_hashes[stage] for stage in STAGE_FIELDS)


def test_stable_callables_are_named() -> None:
    """Check that a static method and a function are recorded as module:qualname."""
    spec = dataclasses.replace(FACTORIES["ar1"], accept=AR1.parameters_valid)
    assert spec.record()["accept"] == (
        "scientific_data_factory.factories.ar1.model:AR1.parameters_valid"
    )
    spec = dataclasses.replace(FACTORIES["ar1"], accept=module_level_accept)
    assert spec.record()["accept"] == f"{__name__}:module_level_accept"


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
        spec.record()


def test_view_hash_stable_and_sensitive() -> None:
    """Check that the view hashes are stable, distinct, and follow a prior value."""
    spec = FACTORIES["fhn"]
    hashes = view_hashes(spec)
    assert list(hashes) == ["params", "states", "stats", "finalize"]
    assert hashes == view_hashes(spec)
    assert all(len(h) == 64 for h in hashes.values())
    assert len(set(hashes.values())) == 4
    changed = view_hashes(with_prior_mean({"alpha": 0.41, "beta": 0.4}))
    assert all(changed[stage] != hashes[stage] for stage in hashes)


def test_non_finite_value_raises() -> None:
    """Check that a NaN in the spec raises naming the field path."""
    with pytest.raises(ValueError, match=r"field 'prior.mean\[alpha\]'"):
        with_prior_mean({"alpha": float("nan"), "beta": 0.4}).view("params", None)


def test_view_fields_and_tags() -> None:
    """Check the fields, the projection of the splits, and the tags of the views."""
    fhn = FACTORIES["fhn"]
    params = fhn.view("params", "train")
    assert (params.scope, params.split) == ("params", "train")
    assert list(params.fields) == [*STAGE_FIELDS["params"], "n_samples"]
    assert params.fields["n_samples"] == fhn.splits["train"]
    assert params.tag() == ("train", f"N{fhn.splits['train']}")
    assert params.record() == {
        "scope": "params",
        "split": "train",
        "fields": dict(params.fields),
    }
    replicas = FACTORIES["ar1"].with_settings({"n_replicas": 3})
    assert replicas.view("states", "test").tag()[-1] == "R3"
    finalize = fhn.view("finalize", None)
    assert finalize.tag() == ()
    assert finalize.fields == {
        k: v for k, v in fhn.record().items() if k in STAGE_FIELDS["finalize"]
    }
    posterior = fhn.posterior_view()
    assert (posterior.scope, posterior.split) == (POSTERIOR_SCOPE, None)
    assert list(posterior.fields) == list(POSTERIOR_FIELDS)
    assert posterior.fields["likelihood"] == fhn.record()["likelihood"]
    grid = time_grid(5, 0.5)
    assert axis_view(grid).record() == {
        "scope": None,
        "split": None,
        "fields": {"grid": grid.record()},
    }
    assert axis_view(grid).tag() == ()


@pytest.mark.parametrize(
    ("stage", "split", "match"),
    [
        ("all", None, "unknown stage 'all'"),
        ("finalize", "train", "covers every split"),
        ("params", "check", "split 'check' is not in the splits"),
    ],
)
def test_view_rejects(stage: str, split: str | None, match: str) -> None:
    """Check that an unknown stage or split, and a split of finalize, are rejected."""
    with pytest.raises(ValueError, match=match):
        FACTORIES["fhn"].view(stage, split)


def test_stage_and_posterior_fields_cover_the_spec() -> None:
    """Check that finalize and the posterior fields hold every spec field, and the stages are cumulative."""
    names = {f.name for f in dataclasses.fields(FactorySpec)}
    assert set(STAGE_FIELDS["finalize"]) | set(POSTERIOR_FIELDS) == names
    assert len(set(POSTERIOR_FIELDS)) == len(POSTERIOR_FIELDS)
    for previous, current in pairwise(STAGE_FIELDS.values()):
        assert current[: len(previous)] == previous


def test_likelihood_changes_only_the_posterior_view() -> None:
    """Check that a likelihood setting changes the posterior view and no stage view."""
    fhn = FACTORIES["fhn"]
    other = fhn.with_settings({"observation_file": "other.npy"})
    for stage in ("params", "states", "stats"):
        assert other.view(stage, "train").sha256() == fhn.view(stage, "train").sha256()
    assert other.view("finalize", None).sha256() == fhn.view("finalize", None).sha256()
    assert other.posterior_view().sha256() != fhn.posterior_view().sha256()


def test_split_views_follow_their_own_split(toy_spec: FactorySpec) -> None:
    """Check that a split's views ignore other splits and follow the run values."""
    hashes = view_hashes(toy_spec)
    other_test = toy_spec.with_settings({"splits": "test=9,train=6"})
    assert view_hashes(other_test) | {"finalize": ""} == hashes | {"finalize": ""}
    assert view_hashes(other_test)["finalize"] != hashes["finalize"]
    for values in ({"seed": 7}, {"splits": "train=3"}, {"dtype": "float64"}):
        changed = view_hashes(toy_spec.with_settings(values))
        assert all(changed[stage] != hashes[stage] for stage in hashes), values
    nt = view_hashes(toy_spec.with_settings({"nt": 5}))
    assert nt["params"] == hashes["params"]
    assert nt["states"] != hashes["states"]


def test_splits_setting_parses_and_formats() -> None:
    """Check the text of the splits setting and its rejections."""
    assert parse_splits("train=200, test=50") == {"train": 200, "test": 50}
    assert format_splits({"test": 2000, "train": 20000}) == "test=2000,train=20000"
    for text in ("train", "train=x", "=3", "train=2,train=3"):
        with pytest.raises(ValueError, match="invalid splits"):
            parse_splits(text)


def test_sidecar_view_follows_settings(tmp_path: Path) -> None:
    """Check that the sidecar holds the view of the spec with the settings."""
    common = ["--split", "check", "--splits", "check=2", "--nt", "10"]
    spec = FACTORIES["ar1"]
    for extra, settings in (
        ([], {}),
        (["--n-vars", "3"], {"n_vars": 3}),
        (["--n-replicas", "2"], {"n_replicas": 2}),
    ):
        save_dir = tmp_path / ("_".join(extra) or "default")
        argv = [*common, *extra, "--save-dir", str(save_dir)]
        assert cli.main(["ar1", "params", *argv]) == 0
        assert cli.main(["ar1", "states", *argv]) == 0
        run_spec = spec.with_settings({"splits": "check=2", "nt": 10, **settings})
        view = run_spec.view("states", "check")
        path = states_path(run_spec, "check", ExecOptions(save_dir=save_dir))
        sidecar = read_sidecar(path)
        assert sidecar["spec_view"] == view.record()
        assert sidecar["spec_view_sha256"] == view.sha256()
        assert path.name.endswith(f"_states_{view.sha256()[:8]}.npy")


def select_first(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Select the first sample of every slice."""
    del data, rng  # unused
    return {"first": IndexSet(samples=np.array([0]))}


def select_last(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Select the last sample of every slice."""
    del rng  # unused
    return {"last": IndexSet(samples=np.array([data.prior_params.shape[0] - 1]))}


def toy_manifest(save_dir: Path, spec: FactorySpec) -> dict[str, Any]:
    """Run finalize of a toy spec on existing data and return its manifest.

    Args:
        save_dir: Save directory with the data of `toy all`.
        spec: Spec passed to `cli.run`.

    Returns:
        The manifest.
    """
    assert cli.run(spec, ["finalize", "--save-dir", str(save_dir)]) == 0
    path = manifest_path(spec, ExecOptions(save_dir=save_dir))
    return json.loads(path.read_text())


def test_finalize_fields_change_only_finalize_view(
    toy_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that finalize reruns on the old data after a finalize-only change."""
    spec = dataclasses.replace(toy_spec, index_selector=select_first)
    assert cli.run(spec, ["all", "--save-dir", str(tmp_path)]) == 0
    base = toy_manifest(tmp_path, spec)
    hashes = view_hashes(spec)
    for changes in (
        {"validation_fraction": 0.5},
        {"scaling": {"prior_params": "none"}},
        {"index_selector": select_last},
    ):
        changed = dataclasses.replace(spec, **changes)
        new_hashes = view_hashes(changed)
        for stage in PER_SPLIT_STAGES:
            assert new_hashes[stage] == hashes[stage]
        assert new_hashes["finalize"] != hashes["finalize"]
        manifest = toy_manifest(tmp_path, changed)
        assert manifest["spec_view_sha256"] == new_hashes["finalize"]
        assert (manifest["subsets"], manifest["scales"], manifest["index_sets"]) != (
            base["subsets"],
            base["scales"],
            base["index_sets"],
        )
    manifest = toy_manifest(
        tmp_path, dataclasses.replace(spec, validation_fraction=0.5)
    )
    assert manifest["subsets"]["validation"]["samples"] == [3, 6]
    manifest = toy_manifest(
        tmp_path, dataclasses.replace(spec, index_selector=select_last)
    )
    assert list(manifest["index_sets"]["train"]) == ["last"]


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


def test_changed_statistics_keep_earlier_views(
    toy_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that new statistics keep the earlier views and need new stats files."""
    assert cli.run(toy_spec, ["all", "--save-dir", str(tmp_path)]) == 0
    changed = dataclasses.replace(toy_spec, statistics=OtherToyStats())
    hashes, new_hashes = view_hashes(toy_spec), view_hashes(changed)
    assert new_hashes["params"] == hashes["params"]
    assert new_hashes["states"] == hashes["states"]
    assert new_hashes["stats"] != hashes["stats"]
    with pytest.raises(ProvenanceError, match="array file not found: .*_stats_"):
        cli.run(changed, ["finalize", "--save-dir", str(tmp_path)])
