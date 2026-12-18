# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the subsets, scales, nearest-parameter index sets, and shell points."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

from helpers import dataset_slice, shaped
from scientific_data_factory.grids import time_grid
from scientific_data_factory.priors import (
    GaussianFieldPrior,
    GaussianPrior,
    LoadedPriorParams,
    Prior,
    TruncatedGaussianPrior,
)
from scientific_data_factory.subsets import (
    DatasetSlice,
    DuplicateSelectionError,
    RepresentativeShellSelector,
    ShellTargets,
    Subset,
    compute_scale,
    get_prior_stddev,
    make_subsets,
    nearest_param_index_set,
    nearest_param_indices,
    representative_gaussian_quantile_shell_points,
)
from scientific_data_factory.variables import Variable, VariableLayout

FILES = {"train": Path("x.npy")}
AB = VariableLayout((Variable("a"), Variable("b")))


@dataclass(frozen=True)
class NoScalePrior(Prior):
    """Prior without a stddev attribute."""

    parameters: tuple[Variable, ...] = (Variable("a"), Variable("b"))

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Return zeros."""
        return np.zeros((n_samples, 2))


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
    scale = compute_scale(array, (0, 8), AB, "standardize", block_rows=3)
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
    variable_layout = VariableLayout(tuple(Variable(n) for n in ("c", "n", "x")))
    scale = compute_scale(array, (0, 6), variable_layout, "standardize")
    assert scale["add"][:2] == [-5.0, 0.0]
    assert scale["mult"][:2] == [1.0, 1.0]
    assert scale["constant"] == [True, True, False]
    assert scale["add"][2] == pytest.approx(-3.0)
    assert type(scale["constant"][0]) is bool


def test_pooled_axes_of_states() -> None:
    """Check that states pool rows and time into one column per variable."""
    rng = np.random.default_rng(0)
    states = rng.normal(size=(5, 2, 7)).astype(np.float32)
    variable_layout = VariableLayout((shaped("x", 7), shaped("y", 7)))
    scale = compute_scale(states, (1, 5), variable_layout, "standardize")
    assert scale["columns"] == ["x", "y"]
    pooled = np.moveaxis(states[1:5].astype(np.float64), 1, -1).reshape(-1, 2)
    assert scale["add"] == pytest.approx(list(-pooled.mean(axis=0)))
    assert scale["mult"] == pytest.approx(list(1 / pooled.std(axis=0)))


def test_scaling_none_and_unknown() -> None:
    """Check that none gives identity scales and an unknown method raises."""
    array = np.arange(6, dtype=np.float32).reshape(3, 2)
    scale = compute_scale(array, (0, 3), AB, "none")
    assert scale == {
        "method": "none",
        "columns": ["a", "b"],
        "add": [0.0, 0.0],
        "mult": [1.0, 1.0],
        "constant": [False, False],
    }
    with pytest.raises(ValueError, match="minmax"):
        compute_scale(array, (0, 3), AB, "minmax")


@pytest.mark.parametrize(
    ("prior", "name"),
    [
        (LoadedPriorParams(AB.variables, FILES), "LoadedPriorParams"),
        (NoScalePrior(), "NoScalePrior"),
    ],
    ids=["loaded-without-stddev", "no-attribute"],
)
def test_get_prior_stddev_raises(prior: Prior, name: str) -> None:
    """Check that a prior without a stddev raises naming its class."""
    with pytest.raises(ValueError, match=name):
        get_prior_stddev(prior)


@pytest.mark.parametrize(
    "prior",
    [
        GaussianPrior(AB.variables, {"a": 0.0, "b": 0.0}, {"a": 0.3, "b": 0.4}),
        TruncatedGaussianPrior(
            AB.variables,
            {"a": 0.0, "b": 0.0},
            {"a": 0.3, "b": 0.4},
            {"a": (-1, 1), "b": (-1, 1)},
        ),
        LoadedPriorParams(AB.variables, FILES, stddev={"a": 0.3, "b": 0.4}),
    ],
    ids=["gaussian", "truncated", "loaded"],
)
def test_get_prior_stddev(
    prior: GaussianPrior | TruncatedGaussianPrior | LoadedPriorParams,
) -> None:
    """Check that get_prior_stddev returns the stddev of priors that have one."""
    result = get_prior_stddev(prior)
    assert result.dtype == np.float64
    assert result.tolist() == [0.3, 0.4]


A_W = (Variable("a"), shaped("w", 2))


@pytest.mark.parametrize(
    "prior",
    [
        GaussianPrior(A_W, {"a": 0.0, "w": 0.0}, {"a": 0.3, "w": 2.0}),
        LoadedPriorParams(A_W, FILES, stddev={"a": 0.3, "w": 2.0}),
    ],
    ids=["gaussian", "loaded"],
)
def test_get_prior_stddev_repeats_per_element(
    prior: GaussianPrior | LoadedPriorParams,
) -> None:
    """Check that an array variable's stddev is repeated over its elements."""
    assert get_prior_stddev(prior).tolist() == [0.3, 2.0, 2.0]


def test_get_prior_stddev_rejects_field_prior() -> None:
    """Check that the scalar stddev of a field prior raises naming its class."""
    with pytest.raises(TypeError, match="GaussianFieldPrior"):
        get_prior_stddev(GaussianFieldPrior("f", time_grid(3, 1.0)))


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
    prior = LoadedPriorParams(AB.variables, FILES, stddev={"a": 1.0, "b": 1.0})
    data = dataset_slice(prior, [[0.0, 0.0], [3.0, 4.0]], "test")
    index_set = nearest_param_index_set(data, np.array([[3.0, 3.0]]))
    assert index_set.samples.tolist() == [1]
    assert index_set.info == {
        "targets": [[3.0, 3.0]],
        "selected_param": [[3.0, 4.0]],
        "distance": [1.0],
    }


def make_slice(prior: Prior) -> DatasetSlice:
    """Return a dataset slice with the given prior and one zero parameter row."""
    return dataset_slice(prior, np.zeros((1, prior.variable_layout.flat_size)))


def gaussian_slice(mean: np.ndarray, std: np.ndarray) -> DatasetSlice:
    """Return a minimal dataset slice with a Gaussian prior of the given moments."""
    mean_list = np.asarray(mean, dtype=np.float64).tolist()
    std_list = np.asarray(std, dtype=np.float64).tolist()
    names = [f"p{j}" for j in range(len(mean_list))]
    variables = tuple(Variable(n) for n in names)
    return make_slice(
        GaussianPrior(
            variables, dict(zip(names, mean_list)), dict(zip(names, std_list))
        )
    )


def shell_directions(
    points: np.ndarray, mean: np.ndarray, std: np.ndarray, n_shell: int, k: int
) -> np.ndarray:
    """Return the std-scaled offsets of the points of shell `k`."""
    start = 1 + k * n_shell
    return (points[start : start + n_shell] - mean) / std


def rotate_pairs(directions: np.ndarray, angle: float) -> np.ndarray:
    """Rotate each disjoint coordinate pair (0, 1), (2, 3), ... by an angle."""
    rotated = directions.copy()
    for j in range(0, directions.shape[1] - 1, 2):
        x, y = directions[:, j], directions[:, j + 1]
        rotated[:, j] = np.cos(angle) * x - np.sin(angle) * y
        rotated[:, j + 1] = np.sin(angle) * x + np.cos(angle) * y
    return rotated


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 5, 6])
def test_shell_points_shape_and_radii(dim: int) -> None:
    """Check the shape, the mean row, and the chi2 radius of every shell."""
    rng = np.random.default_rng(dim)
    mean = rng.normal(size=dim)
    std = rng.uniform(0.5, 2.0, size=dim)
    quantiles = [0.2, 0.5, 0.9]
    n_shell = 2 if dim == 1 else 7
    points = representative_gaussian_quantile_shell_points(
        gaussian_slice(mean, std), quantiles, n_shell, offset=0.3
    )
    assert points.shape == (1 + 3 * n_shell, dim)
    assert np.array_equal(points[0], mean)
    for k, q in enumerate(quantiles):
        radius = np.linalg.norm(shell_directions(points, mean, std, n_shell, k), axis=1)
        assert radius == pytest.approx(np.sqrt(chi2.ppf(q, df=dim)))


def test_shell_points_dim1() -> None:
    """Check the points of d = 1 and the error for more than two points."""
    mean = np.array([1.0])
    data = gaussian_slice(mean, np.array([2.0]))
    one = representative_gaussian_quantile_shell_points(data, [0.5], 1)
    assert one.shape == (2, 1)
    two = representative_gaussian_quantile_shell_points(data, [0.5], 2)
    assert two[1, 0] + two[2, 0] == pytest.approx(2 * mean[0])
    assert two[1, 0] != two[2, 0]
    with pytest.raises(ValueError, match="n_shell"):
        representative_gaussian_quantile_shell_points(data, [0.5], 3)


def test_shell_points_dim2_equispaced() -> None:
    """Check that the first shell of d = 2 has equispaced angles."""
    n_shell = 8
    points = representative_gaussian_quantile_shell_points(
        gaussian_slice(np.zeros(2), np.ones(2)), [0.5], n_shell
    )
    angles = np.arctan2(points[1:, 1], points[1:, 0])
    expected = 2 * np.pi * (np.arange(n_shell) + 0.5) / n_shell
    assert np.cos(angles - expected) == pytest.approx(1.0)


def test_shell_points_dim3_matches_fibonacci_lattice() -> None:
    """Check d = 3 against the closed-form lattice with a per-shell azimuth."""
    n_shell, offset, shell_rotation = 11, 0.4, np.pi / 9
    mean, std = np.array([1.0, -2.0, 0.5]), np.array([0.5, 1.5, 2.0])
    quantiles = [0.3, 0.8]
    points = representative_gaussian_quantile_shell_points(
        gaussian_slice(mean, std), quantiles, n_shell, offset=offset
    )
    i = np.arange(n_shell) + 0.5
    phi = np.arccos(1 - 2 * i / n_shell)
    for k, q in enumerate(quantiles):
        theta = np.pi * (1 + 5**0.5) * i + offset + k * shell_rotation
        lattice = np.stack(
            [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)],
            axis=1,
        )
        expected = mean + np.sqrt(chi2.ppf(q, df=3)) * lattice * std
        start = 1 + k * n_shell
        assert points[start : start + n_shell] == pytest.approx(expected)


@pytest.mark.parametrize("dim", [4, 5, 6, 8])
def test_shell_points_high_dim_are_spread_out(dim: int) -> None:
    """Check that directions have near-zero mean and covariance of I / d."""
    n_shell = 2000
    points = representative_gaussian_quantile_shell_points(
        gaussian_slice(np.zeros(dim), np.ones(dim)),
        [0.5],
        n_shell,
        shell_rotation=0.0,
    )
    directions = points[1:] / np.linalg.norm(points[1:], axis=1, keepdims=True)
    assert np.linalg.norm(directions.mean(axis=0)) < 0.05
    covariance = directions.T @ directions / n_shell
    assert covariance == pytest.approx(np.eye(dim) / dim, abs=0.03)
    assert len(np.unique(np.round(directions, 9), axis=0)) == n_shell


@pytest.mark.parametrize("dim", [2, 3, 4, 5, 7])
def test_shell_points_rotation_per_shell(dim: int) -> None:
    """Check that shell k is the base lattice rotated by offset + k * step."""
    n_shell, offset, step = 9, 0.25, 0.7
    mean, std = np.zeros(dim), np.full(dim, 1.5)
    quantiles = [0.3, 0.6, 0.9]
    data = gaussian_slice(mean, std)
    points = representative_gaussian_quantile_shell_points(
        data, quantiles, n_shell, shell_rotation=step
    )
    shifted = representative_gaussian_quantile_shell_points(
        data, quantiles, n_shell, offset=offset, shell_rotation=step
    )
    for k, q in enumerate(quantiles):
        radius = np.sqrt(chi2.ppf(q, df=dim))
        base = shell_directions(points, mean, std, n_shell, 0) / np.sqrt(
            chi2.ppf(quantiles[0], df=dim)
        )
        current = shell_directions(points, mean, std, n_shell, k) / radius
        assert current == pytest.approx(rotate_pairs(base, k * step))
        moved = shell_directions(shifted, mean, std, n_shell, k) / radius
        assert moved == pytest.approx(rotate_pairs(base, offset + k * step))


def test_shell_points_zero_rotation_keeps_directions() -> None:
    """Check that shell_rotation=0 gives the same directions in every shell."""
    dim, n_shell = 5, 6
    points = representative_gaussian_quantile_shell_points(
        gaussian_slice(np.zeros(dim), np.ones(dim)),
        [0.3, 0.9],
        n_shell,
        shell_rotation=0.0,
    )
    first = shell_directions(points, np.zeros(dim), np.ones(dim), n_shell, 0)
    second = shell_directions(points, np.zeros(dim), np.ones(dim), n_shell, 1)
    unit_first = first / np.linalg.norm(first, axis=1, keepdims=True)
    unit_second = second / np.linalg.norm(second, axis=1, keepdims=True)
    assert unit_first == pytest.approx(unit_second)


@pytest.mark.parametrize(
    ("mean", "std", "quantiles", "n_shell"),
    [
        (np.zeros(0), np.ones(0), [0.5], 3),
        (np.array([0.0, np.nan]), np.ones(2), [0.5], 3),
        (np.zeros(3), np.array([1.0, np.inf, 1.0]), [0.5], 3),
        (np.zeros(3), np.ones(3), [], 3),
        (np.zeros(3), np.ones(3), [0.5, 1.0], 3),
        (np.zeros(3), np.ones(3), [0.5], 0),
    ],
)
def test_shell_points_invalid_inputs(
    mean: np.ndarray, std: np.ndarray, quantiles: list[float], n_shell: int
) -> None:
    """Check that infeasible inputs raise ValueError."""
    with pytest.raises(ValueError):
        representative_gaussian_quantile_shell_points(
            gaussian_slice(mean, std), quantiles, n_shell
        )


def test_shell_points_accept_truncated_gaussian_prior() -> None:
    """Check that a truncated Gaussian prior gives the same points as a Gaussian."""
    variables = (Variable("a"), Variable("b"), Variable("c"))
    mean = {"a": 1.0, "b": 2.0, "c": 3.0}
    std = {"a": 0.5, "b": 1.0, "c": 1.5}
    bounds = {"a": (0.0, 2.0), "b": (0.0, 4.0), "c": (0.0, 6.0)}
    truncated = make_slice(TruncatedGaussianPrior(variables, mean, std, bounds))
    plain = make_slice(GaussianPrior(variables, mean, std))
    assert representative_gaussian_quantile_shell_points(
        truncated, [0.5], 4
    ) == pytest.approx(representative_gaussian_quantile_shell_points(plain, [0.5], 4))


def test_shell_points_repeat_array_variable() -> None:
    """Check that an array variable gives one dimension per element."""
    array = make_slice(GaussianPrior(A_W, {"a": 1.0, "w": 2.0}, {"a": 0.5, "w": 1.5}))
    scalars = gaussian_slice(np.array([1.0, 2.0, 2.0]), np.array([0.5, 1.5, 1.5]))
    points = representative_gaussian_quantile_shell_points(array, [0.5], 4)
    assert points.shape == (5, 3)
    np.testing.assert_array_equal(points[0], [1.0, 2.0, 2.0])
    np.testing.assert_array_equal(
        points, representative_gaussian_quantile_shell_points(scalars, [0.5], 4)
    )


def test_shell_points_reject_non_gaussian_prior() -> None:
    """Check that a prior other than the two Gaussians raises TypeError."""
    data = make_slice(LoadedPriorParams(AB.variables, {}, stddev={"a": 1.0, "b": 1.0}))
    with pytest.raises(TypeError, match="LoadedPriorParams"):
        representative_gaussian_quantile_shell_points(data, [0.5], 3)


SHELL_PRIOR = GaussianPrior(
    (Variable("a"), Variable("b"), Variable("c")),
    {"a": 1.0, "b": 2.0, "c": 3.0},
    {"a": 0.5, "b": 1.0, "c": 1.5},
)
SHELL_SELECTOR = RepresentativeShellSelector(
    targets={
        "train": ShellTargets((0.25, 0.75), 5),
        "test": ShellTargets((0.5,), 3, offset=0.1),
    }
)


def shell_targets(subset: str) -> np.ndarray:
    """Return the shell points of `SHELL_SELECTOR` for a subset."""
    shells = SHELL_SELECTOR.targets[subset]
    return representative_gaussian_quantile_shell_points(
        make_slice(SHELL_PRIOR), shells.quantiles, shells.n_shell, offset=shells.offset
    )


@pytest.mark.parametrize("subset", ["train", "test"])
def test_shell_selector_picks_rows_at_the_targets(subset: str) -> None:
    """Check that shuffled target rows among distractors are found exactly."""
    targets = shell_targets(subset)
    rng = np.random.default_rng(1)
    # place far-away distractors and the shuffled targets in one slice
    mean = SHELL_PRIOR.variable_layout.broadcast(SHELL_PRIOR.mean)
    std = SHELL_PRIOR.variable_layout.broadcast(SHELL_PRIOR.stddev)
    distractors = mean + rng.uniform(5.0, 6.0, size=(20, 3)) * std
    rows = np.concatenate([distractors, targets[rng.permutation(len(targets))]])
    perm = rng.permutation(len(rows))
    params = rows[perm]

    result = SHELL_SELECTOR(
        dataset_slice(SHELL_PRIOR, params, subset), np.random.default_rng(0)
    )

    assert list(result) == ["representative"]
    index_set = result["representative"]
    assert len(set(index_set.samples.tolist())) == len(targets)
    assert params[index_set.samples] == pytest.approx(targets)
    assert np.array(index_set.info["targets"]) == pytest.approx(targets)
    assert index_set.info["distance"] == pytest.approx([0.0] * len(targets))
    assert np.all(perm[index_set.samples] >= len(distractors))


def test_shell_selector_ignores_rng() -> None:
    """Check that the selection does not depend on the random number generator."""
    params = SHELL_PRIOR.sample(500, np.random.default_rng(2), "test")
    data = dataset_slice(SHELL_PRIOR, params, "test")
    first = SHELL_SELECTOR(data, np.random.default_rng(0))["representative"]
    second = SHELL_SELECTOR(data, np.random.default_rng(99))["representative"]
    assert first.samples.tolist() == second.samples.tolist()


def test_shell_selector_warns_on_duplicate_selection(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a slice too small for distinct samples warns and selects nothing."""
    data = dataset_slice(SHELL_PRIOR, [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    assert SHELL_SELECTOR(data, np.random.default_rng(0)) == {}
    err = capsys.readouterr().err
    assert "warning: subset train:" in err
    assert "select the same sample" in err
    assert "no representative index set" in err


def test_shell_selector_skips_unknown_subset() -> None:
    """Check that a subset without targets gets no index sets."""
    data = dataset_slice(SHELL_PRIOR, [[1.0, 2.0, 3.0]], "extra")
    assert SHELL_SELECTOR(data, np.random.default_rng(0)) == {}


def test_shell_selector_rejects_non_gaussian_prior() -> None:
    """Check that a prior other than the two Gaussians raises TypeError."""
    prior = LoadedPriorParams(AB.variables, {}, stddev={"a": 1.0, "b": 1.0})
    with pytest.raises(TypeError, match="LoadedPriorParams"):
        SHELL_SELECTOR(dataset_slice(prior, [[0.0, 0.0]]), np.random.default_rng(0))


def test_shell_selector_records_its_targets() -> None:
    """Check that the record holds the targets, so they enter the spec hash."""
    record = SHELL_SELECTOR.record()
    assert (
        record["type"] == "scientific_data_factory.subsets:RepresentativeShellSelector"
    )
    assert record["targets"]["test"] == {
        "type": "scientific_data_factory.subsets:ShellTargets",
        "quantiles": [0.5],
        "n_shell": 3,
        "offset": 0.1,
    }
