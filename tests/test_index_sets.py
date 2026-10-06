"""Tests for the nearest-parameter index sets."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from scientific_data_factory.prior import (
    GaussianPrior,
    LoadedParams,
    TruncatedGaussianPrior,
)
from scientific_data_factory.subsets import (
    DatasetSlice,
    DuplicateSelectionError,
    nearest_param_index_set,
    nearest_param_indices,
    prior_stddev,
)

FILES = {"train": Path("x.npy")}


@dataclass(frozen=True)
class NoScalePrior:
    """Prior without a stddev attribute."""

    names: tuple[str, ...] = ("a", "b")

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Return zeros."""
        return np.zeros((n_samples, 2))


def test_nearest_in_stddev_units() -> None:
    """Check that scaled distances pick another row than raw distances."""
    params = np.array([[1.0, 0.0], [0.0, 0.5]])
    targets = np.array([[0.0, 0.0]])
    raw_idx, _ = nearest_param_indices(params, targets, np.ones(2))
    idx, dist = nearest_param_indices(params, targets, np.array([10.0, 0.1]))
    assert raw_idx.tolist() == [1]
    assert idx.tolist() == [0]
    assert idx.dtype == np.intp
    assert dist.dtype == np.float64
    assert dist.tolist() == pytest.approx([0.1])


def test_duplicate_target_raises() -> None:
    """Check that two targets selecting the same sample raise."""
    params = np.array([[0.0, 0.0], [5.0, 5.0]])
    targets = np.array([[0.1, 0.0], [0.0, 0.1]])
    with pytest.raises(DuplicateSelectionError, match="same sample 0") as exc:
        nearest_param_indices(params, targets, np.ones(2))
    assert isinstance(exc.value, ValueError)


def test_bad_shapes_raise() -> None:
    """Check that empty params and mismatching shapes raise."""
    with pytest.raises(ValueError, match="params"):
        nearest_param_indices(np.zeros((0, 2)), np.zeros((1, 2)), np.ones(2))
    with pytest.raises(ValueError, match="targets"):
        nearest_param_indices(np.zeros((3, 2)), np.zeros((1, 3)), np.ones(2))
    with pytest.raises(ValueError, match="prior_stddev"):
        nearest_param_indices(np.zeros((3, 2)), np.zeros((1, 2)), np.ones(3))


def test_index_set_info() -> None:
    """Check the info of the wrapped index set."""
    prior = LoadedParams(("a", "b"), FILES, stddev=(1.0, 1.0))
    data = DatasetSlice(
        subset="test",
        n_replicas=1,
        params=np.array([[0.0, 0.0], [3.0, 4.0]]),
        states=np.zeros((2, 1, 1, 3)),
        stats=None,
        timesteps=np.arange(3.0),
        prior=prior,
    )
    index_set = nearest_param_index_set(data, np.array([[3.0, 3.0]]))
    assert index_set.samples.tolist() == [1]
    assert index_set.info == {
        "targets": [[3.0, 3.0]],
        "selected_param": [[3.0, 4.0]],
        "distance": [1.0],
    }


@pytest.mark.parametrize(
    ("prior", "name"),
    [
        (LoadedParams(("a", "b"), FILES), "LoadedParams"),
        (NoScalePrior(), "NoScalePrior"),
    ],
    ids=["loaded-without-stddev", "no-attribute"],
)
def test_prior_stddev_raises(prior: LoadedParams | NoScalePrior, name: str) -> None:
    """Check that a prior without a stddev raises naming its class."""
    with pytest.raises(ValueError, match=name):
        prior_stddev(prior)


@pytest.mark.parametrize(
    "prior",
    [
        GaussianPrior(("a", "b"), (0.0, 0.0), (0.3, 0.4)),
        TruncatedGaussianPrior(("a", "b"), (0.0, 0.0), (0.3, 0.4), ((-1, 1), (-1, 1))),
        LoadedParams(("a", "b"), FILES, stddev=(0.3, 0.4)),
    ],
    ids=["gaussian", "truncated", "loaded"],
)
def test_prior_stddev(prior: GaussianPrior | LoadedParams) -> None:
    """Check that prior_stddev returns the stddev of the priors that have one."""
    result = prior_stddev(prior)
    assert result.dtype == np.float64
    assert result.tolist() == [0.3, 0.4]


@pytest.mark.parametrize("stddev", [(0.3,), (0.3, 0.0), (0.3, -1.0)])
def test_loaded_params_rejects_bad_stddev(stddev: tuple[float, ...]) -> None:
    """Check that a stddev of wrong length or a value <= 0 raises."""
    with pytest.raises(ValueError, match="stddev"):
        LoadedParams(("a", "b"), FILES, stddev=stddev)
