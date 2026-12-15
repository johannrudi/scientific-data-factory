# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the record written by `finalize`, including the index sets."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from scientific_data_factory import cli
from scientific_data_factory.factory import FactorySpec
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


def test_finalize_without_statistics(det_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that a factory without statistics has no stats in its record."""
    assert "stats" in det_spec.scaling
    spec = dataclasses.replace(det_spec, index_selector=record_stats)
    SEEN_STATS.clear()
    assert cli.run(spec, ["all", "--save-dir", str(tmp_path)]) == 0
    directory = tmp_path / "det"
    assert not list(directory.glob("*stats*"))
    record = json.loads(
        (directory / "det_record_nt20_dt0.5_g4b28ba67.json").read_text()
    )
    assert list(record["artifacts"]) == ["test", "train", "axes"]
    assert list(record["artifacts"]["axes"]) == ["det_timesteps_g4b28ba67.npy"]
    assert record["config"]["components"] == {
        "prior": spec.prior.record(),
        "prior_to_model_maps": [],
        "model": spec.model.record(),
    }
    for split in ("test", "train"):
        assert list(record["artifacts"][split]) == ["params", "states"]
    assert "stats" not in record["scales"]
    assert list(record["scales"]) == ["reference_subset", "prior_params", "states"]
    assert list(record["index_sets"]) == ["train", "validation", "test"]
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
    path = tmp_path / "toy" / "toy_record_nvars1_nt20_dt0.5_g4b28ba67.json"
    index_sets = json.loads(path.read_text())["index_sets"]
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
    directory = tmp_path / "toy"
    record = json.loads(
        (directory / "toy_record_R3_nvars1_nt20_dt0.5_g4b28ba67.json").read_text()
    )
    assert record["spec"]["n_replicas"] == 3
    train = SEEN_SLICES[0]
    assert train.subset == "train"
    assert train.n_replicas == 3
    assert train.prior_params.shape == (5, 2)
    assert train.states.shape == (5, 3, 1, 20)
    assert train.stats is not None and train.stats.shape == (5, 3, 2)
    params = np.load(directory / "toy_train_N6_R3_prior_params.npy")
    np.testing.assert_array_equal(train.prior_params, params[:15:3])
    states = np.load(
        directory / "toy_train_N6_R3_states_nvars1_nt20_dt0.5_g4b28ba67.npy"
    )
    np.testing.assert_array_equal(train.states[1, 2], states[5])
    j = 1
    assert record["index_sets"]["train"]["second"]["relative_samples"] == [j]
    assert record["index_sets"]["train"]["second"]["rows"] == [
        3 * j,
        3 * j + 1,
        3 * j + 2,
    ]
    assert record["index_sets"]["validation"] == {}
    assert record["subsets"]["validation"] == {
        "split": "train",
        "samples": [5, 6],
        "rows": [15, 18],
    }
