"""Tests for the subsets and their scales."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from scientific_data_factory import cli
from scientific_data_factory.spec import FactorySpec
from scientific_data_factory.subsets import (
    DatasetSlice,
    IndexSet,
    Subset,
    compute_scale,
    make_subsets,
)

# stats of every dataset slice seen by record_stats
SEEN_STATS: list[np.ndarray | None] = []


def record_stats(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Record the stats of the slice and select nothing."""
    del rng  # unused
    SEEN_STATS.append(data.stats)
    return {}


def test_subsets_without_replicas() -> None:
    """Check that N=10 and fraction 0.2 give rows [0, 8) and [8, 10)."""
    subsets = make_subsets({"test": 4, "train": 10}, 1, 0.2)
    assert list(subsets) == ["train", "validation", "test"]
    assert subsets["train"] == Subset("train", "train", (0, 8), (0, 8))
    assert subsets["validation"] == Subset("validation", "train", (8, 10), (8, 10))
    assert subsets["test"] == Subset("test", "test", (0, 4), (0, 4))


def test_subsets_with_replicas() -> None:
    """Check that N=10, R=3, fraction 0.2 give rows [0, 24) and [24, 30)."""
    subsets = make_subsets({"train": 10}, 3, 0.2)
    assert subsets["train"].samples == (0, 8)
    assert subsets["train"].rows == (0, 24)
    assert subsets["validation"].samples == (8, 10)
    assert subsets["validation"].rows == (24, 30)


def test_empty_validation_and_missing_train() -> None:
    """Check an empty validation subset and the error without a train split."""
    subsets = make_subsets({"train": 3}, 1, 0.2)
    assert subsets["validation"].samples == (3, 3)
    with pytest.raises(ValueError, match="train"):
        make_subsets({"test": 3}, 1, 0.2)


def test_standardize_over_training_rows() -> None:
    """Check standardize over the given rows, read in blocks."""
    array = np.arange(20, dtype=np.float32).reshape(10, 2)
    scale = compute_scale(array, (0, 8), (0,), ["a", "b"], "standardize", block_rows=3)
    train = array[:8].astype(np.float64)
    assert scale["method"] == "standardize"
    assert scale["columns"] == ["a", "b"]
    assert scale["add"] == pytest.approx(list(-train.mean(axis=0)))
    assert scale["mult"] == pytest.approx(list(1 / train.std(axis=0)))
    assert scale["constant"] == [False, False]
    assert all(type(v) is float for v in scale["add"] + scale["mult"])


def test_constant_and_nan_columns() -> None:
    """Check mult 1 and constant true for a constant and an all-NaN column."""
    array = np.zeros((6, 3), dtype=np.float32)
    array[:, 0] = 5.0
    array[:, 1] = np.nan
    array[:, 2] = [1, 2, 3, np.nan, 4, 5]
    scale = compute_scale(array, (0, 6), (0,), ["c", "n", "x"], "standardize")
    assert scale["add"][:2] == [-5.0, 0.0]
    assert scale["mult"][:2] == [1.0, 1.0]
    assert scale["constant"] == [True, True, False]
    assert scale["add"][2] == pytest.approx(-3.0)
    assert type(scale["constant"][0]) is bool


def test_pooled_axes_of_states() -> None:
    """Check that states pool rows and time into one column per variable."""
    rng = np.random.default_rng(0)
    states = rng.normal(size=(5, 2, 7)).astype(np.float32)
    scale = compute_scale(states, (1, 5), (0, 2), ["x", "y"], "standardize")
    pooled = np.moveaxis(states[1:5].astype(np.float64), 1, -1).reshape(-1, 2)
    assert scale["add"] == pytest.approx(list(-pooled.mean(axis=0)))
    assert scale["mult"] == pytest.approx(list(1 / pooled.std(axis=0)))


def test_scaling_none_and_unknown() -> None:
    """Check that none gives identity scales and an unknown method raises."""
    array = np.arange(6, dtype=np.float32).reshape(3, 2)
    scale = compute_scale(array, (0, 3), (0,), ["a", "b"], "none")
    assert scale == {
        "method": "none",
        "columns": ["a", "b"],
        "add": [0.0, 0.0],
        "mult": [1.0, 1.0],
        "constant": [False, False],
    }
    with pytest.raises(ValueError, match="minmax"):
        compute_scale(array, (0, 3), (0,), ["a", "b"], "minmax")


def test_finalize_without_statistics(det_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that a factory without statistics has no stats in its record."""
    assert "stats" in det_spec.scaling
    spec = dataclasses.replace(det_spec, index_selector=record_stats)
    SEEN_STATS.clear()
    assert cli.run(spec, ["all", "--save-dir", str(tmp_path)]) == 0
    directory = tmp_path / "det"
    assert not list(directory.glob("*stats*"))
    record = json.loads((directory / "det_record_Nt20_dt0.5.json").read_text())
    assert list(record["artifacts"]) == ["test", "train", "timesteps"]
    for split in ("test", "train"):
        assert list(record["artifacts"][split]) == ["params", "states"]
    assert "stats" not in record["scales"]
    assert list(record["scales"]) == ["reference_subset", "params", "states"]
    assert list(record["index_sets"]) == ["train", "validation", "test"]
    assert SEEN_STATS == [None, None, None]
