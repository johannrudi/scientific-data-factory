"""Tests for the nearest-parameter index sets."""

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from scientific_data_factory import cli
from scientific_data_factory.factories.fhn.factory import SG_SPEC, SPEC
from scientific_data_factory.factories.fhn.selectors import PLACEHOLDER, select_indices
from scientific_data_factory.prior import (
    GaussianPrior,
    LoadedParams,
    TruncatedGaussianPrior,
)
from scientific_data_factory.spec import FactorySpec
from scientific_data_factory.subsets import (
    DatasetSlice,
    DuplicateSelectionError,
    IndexSet,
    get_prior_stddev,
    nearest_param_index_set,
    nearest_param_indices,
)

FILES = {"train": Path("x.npy")}

# dataset slices seen by pick_second
SEEN_SLICES: list[DatasetSlice] = []


def out_of_range(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Select the sample just past the end of the slice."""
    del rng  # unused
    return {"bad": IndexSet(samples=np.array([data.params.shape[0]]))}


def bare_first(data: DatasetSlice, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Select the first sample as a bare array."""
    del data, rng  # unused
    return {"first": np.array([0])}


def pick_second(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Record the slice and select its second sample, if it has one."""
    del rng  # unused
    SEEN_SLICES.append(data)
    if data.params.shape[0] < 2:
        return {}
    return {"second": IndexSet(samples=np.array([1]))}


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
def test_get_prior_stddev_raises(prior: LoadedParams | NoScalePrior, name: str) -> None:
    """Check that a prior without a stddev raises naming its class."""
    with pytest.raises(ValueError, match=name):
        get_prior_stddev(prior)


@pytest.mark.parametrize(
    "prior",
    [
        GaussianPrior(("a", "b"), (0.0, 0.0), (0.3, 0.4)),
        TruncatedGaussianPrior(("a", "b"), (0.0, 0.0), (0.3, 0.4), ((-1, 1), (-1, 1))),
        LoadedParams(("a", "b"), FILES, stddev=(0.3, 0.4)),
    ],
    ids=["gaussian", "truncated", "loaded"],
)
def test_get_prior_stddev(prior: GaussianPrior | LoadedParams) -> None:
    """Check that get_prior_stddev returns the stddev of priors that have one."""
    result = get_prior_stddev(prior)
    assert result.dtype == np.float64
    assert result.tolist() == [0.3, 0.4]


@pytest.mark.parametrize("stddev", [(0.3,), (0.3, 0.0), (0.3, -1.0)])
def test_loaded_params_rejects_bad_stddev(stddev: tuple[float, ...]) -> None:
    """Check that a stddev of wrong length or a value <= 0 raises."""
    with pytest.raises(ValueError, match="stddev"):
        LoadedParams(("a", "b"), FILES, stddev=stddev)


def test_out_of_range_samples_raise(toy_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that a selector returning a sample outside the slice raises."""
    spec = dataclasses.replace(toy_spec, index_selector=out_of_range)
    with pytest.raises(ValueError, match="subset 'train', index set 'bad'.*outside"):
        cli.run(spec, ["all", "--save-dir", str(tmp_path)])


def test_bare_array_is_wrapped(toy_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that a bare array becomes an index set without info."""
    spec = dataclasses.replace(toy_spec, index_selector=bare_first)
    assert cli.run(spec, ["all", "--save-dir", str(tmp_path)]) == 0
    path = tmp_path / "toy" / "toy_record_nvars1_Nt20_dt0.5.json"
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
        (directory / "toy_record_R3_nvars1_Nt20_dt0.5.json").read_text()
    )
    assert record["spec"]["n_replicas"] == 3
    train = SEEN_SLICES[0]
    assert train.subset == "train"
    assert train.n_replicas == 3
    assert train.params.shape == (5, 2)
    assert train.states.shape == (5, 3, 1, 20)
    assert train.stats is not None and train.stats.shape == (5, 3, 2)
    params = np.load(directory / "toy_train_N6_R3_params.npy")
    np.testing.assert_array_equal(train.params, params[:15:3])
    states = np.load(directory / "toy_train_N6_R3_states_nvars1_Nt20_dt0.5.npy")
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


def fhn_slice(subset: str, params: list[list[float]]) -> DatasetSlice:
    """Return a hand-built FHN dataset slice with the given parameter rows."""
    n = len(params)
    return DatasetSlice(
        subset=subset,
        n_replicas=1,
        params=np.array(params),
        states=np.zeros((n, 1, 2, 3)),
        stats=None,
        timesteps=np.arange(3.0),
        prior=SPEC.prior,
    )


def test_fhn_selector_wired_into_both_specs() -> None:
    """Check that fhn and fhnsg use the FHN selector."""
    assert SPEC.index_selector is select_indices
    assert SG_SPEC.index_selector is select_indices


def test_fhn_selector_picks_nearest_samples() -> None:
    """Check one representative set with the two targets and distinct samples."""
    data = fhn_slice("validation", [[0.0, 0.0], [0.31, 0.2], [0.69, 0.8]])
    result = select_indices(data, np.random.default_rng(0))
    assert list(result) == ["representative"]
    index_set = result["representative"]
    assert index_set.samples.tolist() == [2, 1]
    assert index_set.info["targets"] == [list(t) for t in PLACEHOLDER.values()]


def test_fhn_selector_warns_on_one_sample(capsys: pytest.CaptureFixture[str]) -> None:
    """Check that a one-sample slice warns and gets no representative set."""
    data = fhn_slice("validation", [[0.5, 0.5]])
    assert select_indices(data, np.random.default_rng(0)) == {}
    err = capsys.readouterr().err
    assert "warning: subset validation:" in err
    assert "no representative index set" in err


def test_fhn_selector_skips_unknown_subset() -> None:
    """Check that a subset without targets gets no index sets."""
    data = fhn_slice("extra", [[0.3, 0.2], [0.7, 0.8]])
    assert select_indices(data, np.random.default_rng(0)) == {}
