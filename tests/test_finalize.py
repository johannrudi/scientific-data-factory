# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the manifest written by `finalize`, including the index sets."""

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scientific_data_factory import cli
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.finalize import generate_manifest, manifest_path
from scientific_data_factory.sidecar import read_sidecar
from scientific_data_factory.stages import (
    ExecOptions,
    axis_paths,
    prior_params_path,
    states_path,
)
from scientific_data_factory.subsets import DatasetSlice, IndexSet

# collect the stats of every dataset slice seen by record_stats
SEEN_STATS: list[np.ndarray | None] = []

# collect the dataset slices seen by pick_second
SEEN_SLICES: list[DatasetSlice] = []


def record_stats(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Record the stats of the slice and select nothing."""
    del rng  # unused
    SEEN_STATS.append(data.stats)
    return {}


def out_of_range(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Select the sample just past the end of the slice."""
    del rng  # unused
    return {"bad": IndexSet(samples=np.array([data.prior_params.shape[0]]))}


def bare_first(data: DatasetSlice, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Select the first sample as a bare array."""
    del data, rng  # unused
    return {"first": np.array([0])}


def pick_second(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Record the slice and select its second sample, if it has one."""
    del rng  # unused
    SEEN_SLICES.append(data)
    if data.prior_params.shape[0] < 2:
        return {}
    return {"second": IndexSet(samples=np.array([1]))}


def load_manifest(spec: FactorySpec, save_dir: Path) -> dict[str, Any]:
    """Return the manifest of a spec in a save directory.

    Args:
        spec: Factory spec with the run's settings.
        save_dir: Root directory of the generated files.

    Returns:
        The manifest.
    """
    return json.loads(manifest_path(spec, ExecOptions(save_dir)).read_text())


def test_finalize_without_statistics(det_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that a factory without statistics has no stats in its manifest."""
    assert "stats" in det_spec.scaling
    spec = dataclasses.replace(det_spec, index_selector=record_stats)
    SEEN_STATS.clear()
    assert cli.run(spec, ["all", "--save-dir", str(tmp_path)]) == 0
    directory = tmp_path / "det"
    assert not list(directory.glob("*stats*"))
    manifest = load_manifest(spec, tmp_path)
    assert list(manifest) == [
        "kind",
        "schema_version",
        "activity",
        "spec_view",
        "spec_view_sha256",
        "artifacts",
        "subsets",
        "scales",
        "index_sets",
    ]
    assert (manifest["kind"], manifest["schema_version"]) == (
        "scientific-data-factory/manifest",
        1,
    )
    assert manifest["spec_view"] == spec.view("finalize", None).record()
    assert manifest["spec_view_sha256"] == spec.view("finalize", None).sha256()
    assert list(manifest["artifacts"]) == ["test", "train", "axes"]
    (timesteps,) = axis_paths(spec, spec.model.grid, ExecOptions(tmp_path)).values()
    assert manifest["artifacts"]["axes"] == [
        {
            "axis": "timesteps",
            "file": timesteps.name,
            "sha256": read_sidecar(timesteps)["artifact"]["sha256"],
        }
    ]
    for split in ("test", "train"):
        assert list(manifest["artifacts"][split]) == ["prior_params", "states"]
    assert "stats" not in manifest["scales"]
    assert list(manifest["scales"]) == ["reference_subset", "prior_params", "states"]
    assert list(manifest["index_sets"]) == ["train", "validation", "test"]
    assert SEEN_STATS == [None, None, None]


def test_out_of_range_samples_raise(toy_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that a selector returning a sample outside the slice raises."""
    spec = dataclasses.replace(toy_spec, index_selector=out_of_range)
    with pytest.raises(ValueError, match="subset 'train', index set 'bad'.*outside"):
        cli.run(spec, ["all", "--save-dir", str(tmp_path)])


def test_bare_array_is_wrapped(toy_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that a bare array becomes an index set without info."""
    spec = dataclasses.replace(toy_spec, index_selector=bare_first)
    assert cli.run(spec, ["all", "--save-dir", str(tmp_path)]) == 0
    index_sets = load_manifest(spec, tmp_path)["index_sets"]
    assert index_sets["train"]["first"] == {
        "relative_samples": [0],
        "samples": [0],
        "rows": [0],
        "info": {},
    }
    # the validation subset starts at sample 5 of the train split
    assert index_sets["validation"]["first"]["samples"] == [5]
    assert index_sets["validation"]["first"]["rows"] == [5]
    assert index_sets["test"]["first"]["rows"] == [0]


def test_replicas_give_sample_level_slices(
    toy_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check sample-level slices and rows of all replicas with R=3."""
    spec = dataclasses.replace(toy_spec, index_selector=pick_second)
    SEEN_SLICES.clear()
    argv = ["all", "--n-replicas", "3", "--save-dir", str(tmp_path)]
    assert cli.run(spec, argv) == 0
    spec = spec.with_settings({"n_replicas": 3})
    options = ExecOptions(tmp_path)
    manifest = load_manifest(spec, tmp_path)
    assert manifest["spec_view"]["fields"]["n_replicas"] == 3
    train = SEEN_SLICES[0]
    assert train.subset == "train"
    assert train.n_replicas == 3
    assert train.prior_params.shape == (5, 2)
    assert train.states.shape == (5, 3, 1, 20)
    assert train.stats is not None and train.stats.shape == (5, 3, 2)
    params = np.load(prior_params_path(spec, "train", options))
    np.testing.assert_array_equal(train.prior_params, params[:15:3])
    states = np.load(states_path(spec, "train", options))
    np.testing.assert_array_equal(train.states[1, 2], states[5])
    j = 1
    assert manifest["index_sets"]["train"]["second"]["relative_samples"] == [j]
    assert manifest["index_sets"]["train"]["second"]["rows"] == [
        3 * j,
        3 * j + 1,
        3 * j + 2,
    ]
    assert manifest["index_sets"]["validation"] == {}
    assert manifest["subsets"]["validation"] == {
        "split": "train",
        "samples": [5, 6],
        "rows": [15, 18],
    }


def test_manifest_needs_a_train_split(toy_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that the manifest of splits without train raises naming the splits."""
    spec = toy_spec.with_settings({"splits": "check=2"})
    with pytest.raises(ValueError, match=r"'train' split.*\['check'\]"):
        generate_manifest(spec, ExecOptions(tmp_path))
