# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Subsets of the generated splits, their scales, index sets, and shell points."""

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from scipy.stats import chi2, norm

from scientific_data_factory.components import Component
from scientific_data_factory.grids import Grid
from scientific_data_factory.priors import GaussianPrior, Prior, TruncatedGaussianPrior
from scientific_data_factory.summary import SummaryAccumulator
from scientific_data_factory.variables import VariableLayout

SCALING_METHODS = ("standardize", "none")


class DuplicateSelectionError(ValueError):
    """Two targets select the same sample."""


@dataclass(frozen=True)
class Subset:
    """Contiguous range of samples of one split.

    Attributes:
        name: Subset name, e.g. `"train"`, `"validation"`, `"test"`.
        split: Split the subset is taken from.
        samples: Distinct samples `[start, stop)`.
        rows: Rows `[start * R, stop * R)` of the split's files.
    """

    name: str
    split: str
    samples: tuple[int, int]
    rows: tuple[int, int]


@dataclass(frozen=True)
class DatasetSlice:
    """Data of one subset, with one parameter row per sample.

    Attributes:
        subset: Subset name.
        n_replicas: Replicas per sample, `R`.
        prior_params: Prior params of shape `(n, flat_size)`, one row per
            sample, in the layout of `prior.parameters`.
        states: States of shape `(n, R, n_state_vars, *grid.shape)`, a
            memory-mapped view.
        stats: Statistics of shape `(n, R, n_stats)`, or `None` without
            statistics.
        grid: Grid of the states.
        prior: Prior of the factory.
    """

    subset: str
    n_replicas: int
    prior_params: np.ndarray
    states: np.ndarray
    stats: np.ndarray | None
    grid: Grid
    prior: Prior


@dataclass(frozen=True)
class IndexSet:
    """Selected samples of a dataset slice.

    Attributes:
        samples: Sample indices relative to the slice.
        info: Description of the selection.
    """

    samples: np.ndarray
    info: Mapping[str, Any] = field(default_factory=dict)


class IndexSelector(Protocol):
    """Function selecting named index sets from a dataset slice."""

    def __call__(
        self, data: DatasetSlice, rng: np.random.Generator
    ) -> Mapping[str, IndexSet | np.ndarray]:
        """Return named index sets of the slice.

        Args:
            data: Dataset slice.
            rng: Random number generator.

        Returns:
            Index set or bare sample indices per name.
        """
        ...


def make_subsets(
    splits: Mapping[str, int], n_replicas: int, validation_fraction: float
) -> dict[str, Subset]:
    """Build the subsets of the splits.

    `train` and `validation` come from the `train` split, with
    `n_val = int(N * validation_fraction)` samples at its end; every other
    split is one subset with all its samples.

    Args:
        splits: Number of distinct samples per split.
        n_replicas: Replicas per sample, `R`.
        validation_fraction: Fraction of the `train` split used for validation.

    Returns:
        Subsets in the order `train`, `validation`, then the other splits
        in `splits` order; `validation` may be empty.

    Raises:
        ValueError: If `"train"` is not in `splits`.
    """
    if "train" not in splits:
        raise ValueError(f"splits {list(splits)} have no 'train' split")

    def subset(name: str, split: str, start: int, stop: int) -> Subset:
        """Return a subset with its sample and row ranges."""
        return Subset(
            name, split, (start, stop), (start * n_replicas, stop * n_replicas)
        )

    n = splits["train"]
    n_val = int(n * validation_fraction)
    result = {
        "train": subset("train", "train", 0, n - n_val),
        "validation": subset("validation", "train", n - n_val, n),
    }
    for split, size in splits.items():
        if split != "train":
            result[split] = subset(split, split, 0, size)
    return result


def compute_scale(
    array: np.ndarray,
    rows: tuple[int, int],
    variable_layout: VariableLayout,
    method: str,
    block_rows: int = 256,
) -> dict[str, Any]:
    """Compute per-variable scales `x_scaled = (x + add) * mult` over rows.

    Args:
        array: Array to scale, e.g. a memory map; its rows are flat vectors of
            the variable layout, as in `SummaryAccumulator`.
        rows: Rows `[start, stop)` the scales are computed over.
        variable_layout: The variables, one scale each, pooled over their
            elements.
        method: `"standardize"` (`add = -mean`, `mult = 1 / std`) or
            `"none"` (`add = 0`, `mult = 1`, the array is not read).
        block_rows: Number of rows read per block.

    Returns:
        Dict with `method`, `columns` (the variable names), `add`,
        `mult`, and `constant` (lists of Python floats and bools); a
        variable with `std == 0` or without finite values gets `mult = 1`
        and `constant = True`.

    Raises:
        ValueError: If the method is unknown or `block_rows < 1`.
    """
    n = len(variable_layout.variables)
    if method == "none":
        add: list[float] = [0.0] * n
        mult: list[float] = [1.0] * n
        constant: list[bool] = [False] * n
    elif method != "standardize":
        raise ValueError(f"unknown scaling method {method!r}, known: {SCALING_METHODS}")
    else:
        if block_rows < 1:
            raise ValueError(f"block_rows must be at least 1, got {block_rows}")
        acc = SummaryAccumulator(variable_layout)
        start, stop = rows
        for begin in range(start, stop, block_rows):
            acc.update(np.asarray(array[begin : min(begin + block_rows, stop)]))
        summary = acc.result()
        # a variable without finite values has mean and std None
        stats = list(zip(summary["mean"], summary["std"], strict=True))
        constant = [mean is None or std == 0 for mean, std in stats]
        add = [0.0 if mean is None else -mean for mean, _ in stats]
        mult = [
            1.0 if const else 1.0 / std
            for (_, std), const in zip(stats, constant, strict=True)
        ]
    return {
        "method": method,
        "columns": list(variable_layout.names),
        "add": add,
        "mult": mult,
        "constant": constant,
    }


def get_prior_stddev(prior: Prior) -> np.ndarray:
    """Return the per-element scale of a prior for nearest-parameter distances.

    Args:
        prior: Prior with a `stddev` attribute, one value by variable name.

    Returns:
        Float64 array of shape `(flat_size,)`, each variable's `stddev`
        repeated over its elements.

    Raises:
        ValueError: If the prior has no `stddev` or it is `None`; the
            message names the prior class.
        TypeError: If `stddev` is not a mapping by variable name, as the
            scalar of a field prior; the message names the prior class.
    """
    stddev = getattr(prior, "stddev", None)
    if stddev is None:
        raise ValueError(f"prior {type(prior).__name__} has no stddev")
    if not isinstance(stddev, Mapping):
        raise TypeError(
            f"prior {type(prior).__name__} has no stddev by variable name, "
            f"got {stddev!r}"
        )
    return np.asarray(prior.variable_layout.broadcast(stddev), dtype=np.float64)


def nearest_param_indices(
    prior_params: np.ndarray, targets: np.ndarray, prior_stddev: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return per target the nearest sample and its distance in prior stddevs.

    Args:
        prior_params: Prior params of shape `(n, n_params)`.
        targets: Targets of shape `(n_targets, n_params)`.
        prior_stddev: Scale per parameter, shape `(n_params,)`.

    Returns:
        Indices (`np.intp`, first on ties) and Euclidean distances of
        `(prior_params - target) / prior_stddev` (float64), one per target.

    Raises:
        ValueError: If `prior_params` has no rows or the shapes do not match.
        DuplicateSelectionError: If two targets select the same sample.
    """
    prior_params = np.asarray(prior_params, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    scale = np.asarray(prior_stddev, dtype=np.float64)
    if prior_params.ndim != 2 or prior_params.shape[0] == 0:
        raise ValueError(
            f"prior_params must have shape (n, n_params) with n > 0, "
            f"got {prior_params.shape}"
        )
    n_params = prior_params.shape[1]
    if targets.ndim != 2 or targets.shape[1] != n_params:
        raise ValueError(
            f"targets have shape {targets.shape}, expected (n_targets, {n_params})"
        )
    if scale.shape != (n_params,):
        raise ValueError(
            f"prior_stddev has shape {scale.shape}, expected ({n_params},)"
        )
    # compute the scaled distance of every sample to every target
    diff = (prior_params[np.newaxis, :, :] - targets[:, np.newaxis, :]) / scale
    dist = np.sqrt(np.sum(diff**2, axis=2))
    idx = np.argmin(dist, axis=1)
    distance = dist.min(axis=1)
    seen: dict[int, int] = {}
    for t, i in enumerate(idx.tolist()):
        if i in seen:
            raise DuplicateSelectionError(
                f"targets {seen[i]} {targets[seen[i]].tolist()} and {t} "
                f"{targets[t].tolist()} select the same sample {i}"
            )
        seen[i] = t
    return idx, distance


def nearest_param_index_set(data: DatasetSlice, targets: np.ndarray) -> IndexSet:
    """Wrap nearest_param_indices; info holds targets, selected_param, distance.

    Args:
        data: Dataset slice; its prior must have a `stddev`.
        targets: Targets of shape `(n_targets, n_params)`.

    Returns:
        The selected samples with `targets`, `selected_param`, and
        `distance` in `info`.

    Raises:
        ValueError: As `prior_stddev` and `nearest_param_indices`.
    """
    targets = np.asarray(targets, dtype=np.float64)
    idx, dist = nearest_param_indices(
        data.prior_params, targets, get_prior_stddev(data.prior)
    )
    return IndexSet(
        samples=idx,
        info={
            "targets": targets.tolist(),
            "selected_param": data.prior_params[idx].tolist(),
            "distance": dist.tolist(),
        },
    )


# --------------------------------------
# Points on Shells of Gaussians
# --------------------------------------


def _sphere_points(n: int, dim: int) -> np.ndarray:
    """Create near-uniform directions on the unit sphere in `dim` dimensions.

    The construction depends on the dimension:

    - `dim == 1`: the two points `+1` and `-1`.
    - `dim == 2`: equispaced angles on the circle.
    - `dim == 3`: Fibonacci lattice.
    - `dim >= 4`: Kronecker (Roberts R_d) low-discrepancy sequence in the unit
      cube, mapped to Gaussians with the inverse normal CDF and normalized.

    Args:
        n: Number of points, at least 1.
        dim: Dimension of the space, at least 1.

    Returns:
        Float64 array of shape `(n, dim)` with unit-norm rows.

    Raises:
        ValueError: If `n < 1`, `dim < 1`, or `dim == 1` and `n > 2`.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n!r}")
    if dim < 1:
        raise ValueError(f"dim must be at least 1, got {dim!r}")

    if dim == 1:
        if n > 2:
            raise ValueError(f"dim 1 has only 2 distinct points, got n={n!r}")
        return np.array([[1.0], [-1.0]])[:n]

    i = np.arange(n) + 0.5
    if dim == 2:
        # place equispaced angles on the circle
        theta = 2 * np.pi * i / n
        return np.stack([np.cos(theta), np.sin(theta)], axis=1)
    if dim == 3:
        # place a fibonacci lattice on the sphere
        phi = np.arccos(1 - 2 * i / n)
        theta = np.pi * (1 + 5**0.5) * i
        return np.stack(
            [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)],
            axis=1,
        )

    # solve x**(dim + 1) = x + 1 for the positive root by fixed-point iteration
    root = 2.0
    for _ in range(64):
        root = (1.0 + root) ** (1.0 / (dim + 1))
    alpha = root ** -np.arange(1, dim + 1, dtype=np.float64)

    # build the kronecker sequence inside the open unit cube
    cube = (0.5 + np.arange(1, n + 1)[:, np.newaxis] * alpha) % 1.0
    cube = np.clip(cube, 1e-12, 1 - 1e-12)

    # map to gaussians and normalize to unit length
    gauss = norm.ppf(cube)
    return gauss / np.linalg.norm(gauss, axis=1, keepdims=True)


def _rotate_coordinate_pairs(points: np.ndarray, angle: float) -> np.ndarray:
    """Rotate points by an angle in each disjoint coordinate pair.

    The pairs are (0, 1), (2, 3), and so on. A last unpaired coordinate, and
    every coordinate for `dim == 1`, stays unchanged.

    Args:
        points: Points of shape `(n, dim)`.
        angle: Rotation angle in radians.

    Returns:
        Rotated copy of `points`, same shape.
    """
    rotated = points.copy()
    cos, sin = np.cos(angle), np.sin(angle)
    for j in range(0, points.shape[1] - 1, 2):
        x, y = points[:, j], points[:, j + 1]
        rotated[:, j] = cos * x - sin * y
        rotated[:, j + 1] = sin * x + cos * y
    return rotated


def representative_gaussian_quantile_shell_points(
    data: DatasetSlice,
    quantiles: Sequence[float] | np.ndarray,
    n_shell: int,
    offset: float = 0.0,
    shell_rotation: float = np.pi / 9,
) -> np.ndarray:
    """Create representative points for a Gaussian distribution along quantiles.

    Use the mean and generate points on shells of the Gaussian, one shell per
    quantile. The mean and standard deviations come from the prior of `data`,
    each variable's value repeated over its elements, and the dimension `d`
    is `flat_size`. Shell `k` has
    directions rotated by `offset + k * shell_rotation` in each disjoint
    coordinate pair, so shells do not line up.

    Args:
        data: Dataset slice; its prior must be a `GaussianPrior` or a
            `TruncatedGaussianPrior`.
        quantiles: Probability mass inside each shell, non-empty, values in (0, 1).
        n_shell: Number of points per shell, at least 1, and at most 2 if
            `d == 1`.
        offset: Rotation angle in radians added to every shell.
        shell_rotation: Rotation angle in radians added per shell index.

    Returns:
        Array of shape `(1 + len(quantiles) * n_shell, d)`: the mean, then the
        points of each shell in the order of quantiles.

    Raises:
        TypeError: If the prior is not a `GaussianPrior` or a
            `TruncatedGaussianPrior`.
        ValueError: If the prior is empty or has a non-finite mean or std, or
            if quantiles or n_shell are not feasible.
    """
    # require a gaussian prior to read its mean and std
    prior = data.prior
    if not isinstance(prior, (GaussianPrior, TruncatedGaussianPrior)):
        raise TypeError(
            f"prior must be a GaussianPrior or TruncatedGaussianPrior, got "
            f"{type(prior).__name__}"
        )

    mean = np.asarray(prior.variable_layout.broadcast(prior.mean), dtype=np.float64)
    std = np.asarray(prior.variable_layout.broadcast(prior.stddev), dtype=np.float64)
    quantiles = np.asarray(quantiles, dtype=np.float64)

    # check invariants guaranteed by the Gaussian priors
    dim = mean.size
    assert mean.ndim == 1, mean.shape
    assert std.shape == (dim,), (std.shape, dim)
    assert np.all(std > 0), std

    # validate the values the priors do not check and the arguments
    if dim < 1 or not np.all(np.isfinite(mean)):
        raise ValueError(f"mean must be finite with shape (d,), d >= 1, got {mean}")
    if not np.all(np.isfinite(std)):
        raise ValueError(f"std must be finite, got {std}")
    if quantiles.ndim != 1 or quantiles.size == 0:
        raise ValueError(f"quantiles must be a non-empty 1D sequence, got {quantiles}")
    if not np.all((0 < quantiles) & (quantiles < 1)):
        raise ValueError(f"quantiles must be in (0, 1), got {quantiles}")
    if n_shell < 1:
        raise ValueError(f"n_shell at least 1, got {n_shell!r}")
    if dim == 1 and n_shell > 2:
        raise ValueError(f"n_shell at most 2 for d = 1, got {n_shell!r}")

    # shell distances in units of std: the squared radius is chi2 with d dof
    distances = np.sqrt(chi2.ppf(quantiles, df=dim))
    directions = _sphere_points(n_shell, dim)

    points = np.empty((1 + len(distances) * n_shell, dim))
    points[0] = mean
    for k, radius in enumerate(distances):
        # rotate the lattice per shell
        rotated = _rotate_coordinate_pairs(directions, offset + k * shell_rotation)
        start = 1 + k * n_shell
        points[start : start + n_shell] = mean + radius * rotated * std
    return points


# --------------------------------------
# Representative Shell Selector
# --------------------------------------


@dataclass(frozen=True)
class ShellTargets:
    """Targets of one subset: the prior mean and points on shells of the Gaussian.

    Attributes:
        quantiles: Probability mass inside each shell, values in (0, 1).
        n_shell: Number of points per shell; at most 2 for a prior of one element.
        offset: Rotation angle in radians added to every shell.
    """

    quantiles: tuple[float, ...]
    n_shell: int
    offset: float = 0.0


@dataclass(frozen=True)
class RepresentativeShellSelector(Component):
    """Index selector of the samples nearest to points on shells of a Gaussian prior.

    A subset with targets gets one index set, `representative`: per target of
    `representative_gaussian_quantile_shell_points`, the nearest sample by
    `nearest_param_index_set`. A subset without targets (e.g. an extra split)
    gets no index sets. If two targets select the same sample, a warning is
    printed and the subset gets no `representative` set.

    Attributes:
        targets: Shell targets by subset name.
    """

    targets: Mapping[str, ShellTargets]

    def __call__(
        self, data: DatasetSlice, rng: np.random.Generator
    ) -> dict[str, IndexSet]:
        """Pick, per subset, the sample nearest to each target.

        Args:
            data: Dataset slice of one subset.
            rng: Random number generator; unused.

        Returns:
            `{"representative": index set}`, or `{}` for a subset without
            targets or with a duplicate selection.

        Raises:
            TypeError: If the prior in `data` is not a `GaussianPrior` or a
                `TruncatedGaussianPrior`.
        """
        del rng  # unused
        if data.subset not in self.targets:
            return {}

        # compute the target points on shells of the gaussian prior
        shells = self.targets[data.subset]
        points = representative_gaussian_quantile_shell_points(
            data, shells.quantiles, shells.n_shell, offset=shells.offset
        )

        # select the samples nearest to the targets
        try:
            return {"representative": nearest_param_index_set(data, points)}
        except DuplicateSelectionError as exc:
            print(
                f"warning: subset {data.subset}: {exc}; no representative index set",
                file=sys.stderr,
            )
            return {}
