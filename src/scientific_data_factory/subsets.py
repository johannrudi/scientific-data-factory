"""Subsets of the generated splits, their scales, and index sets of samples."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from scientific_data_factory.prior import Prior
from scientific_data_factory.summary import SummaryAccumulator

SCALING_METHODS = ("standardize", "none")


class DuplicateSelectionError(ValueError):
    """Two targets select the same sample."""


@dataclass(frozen=True)
class Subset:
    """Contiguous range of samples of one split.

    Attributes:
        name: Subset name, e.g. ``"train"``, ``"validation"``, ``"test"``.
        split: Split the subset is taken from.
        samples: Distinct samples ``[start, stop)``.
        rows: Rows ``[start * R, stop * R)`` of the split's files.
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
        n_replicas: Replicas per sample, ``R``.
        params: Parameters of shape ``(n, n_params)``, one row per sample.
        states: States of shape ``(n, R, n_state_vars, Nt)``, a memory-mapped
            view.
        stats: Statistics of shape ``(n, R, n_stats)``, or ``None`` without
            statistics.
        timesteps: Time points of shape ``(Nt,)``.
        prior: Prior of the factory.
    """

    subset: str
    n_replicas: int
    params: np.ndarray
    states: np.ndarray
    stats: np.ndarray | None
    timesteps: np.ndarray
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

    ``train`` and ``validation`` come from the ``train`` split, with
    ``n_val = int(N * validation_fraction)`` samples at its end; every other
    split is one subset with all its samples.

    Args:
        splits: Number of distinct samples per split.
        n_replicas: Replicas per sample, ``R``.
        validation_fraction: Fraction of the ``train`` split used for validation.

    Returns:
        Subsets in the order ``train``, ``validation``, then the other splits
        in ``splits`` order; ``validation`` may be empty.

    Raises:
        ValueError: If ``"train"`` is not in ``splits``.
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
    axis_pool: tuple[int, ...],
    columns: Sequence[str],
    method: str,
    block_rows: int = 256,
) -> dict[str, Any]:
    """Compute per-column scales ``x_scaled = (x + add) * mult`` over rows.

    Args:
        array: Array to scale, e.g. a memory map.
        rows: Rows ``[start, stop)`` the scales are computed over.
        axis_pool: Axes pooled into each column, as in ``SummaryAccumulator``.
        columns: Column names.
        method: ``"standardize"`` (``add = -mean``, ``mult = 1 / std``) or
            ``"none"`` (``add = 0``, ``mult = 1``, the array is not read).
        block_rows: Number of rows read per block.

    Returns:
        Dict with ``method``, ``columns``, ``add``, ``mult``, and ``constant``
        (lists of Python floats and bools); a column with ``std == 0`` or
        without finite values gets ``mult = 1`` and ``constant = True``.

    Raises:
        ValueError: If the method is unknown or ``block_rows < 1``.
    """
    n = len(columns)
    if method == "none":
        add: list[float] = [0.0] * n
        mult: list[float] = [1.0] * n
        constant: list[bool] = [False] * n
    elif method != "standardize":
        raise ValueError(f"unknown scaling method {method!r}, known: {SCALING_METHODS}")
    else:
        if block_rows < 1:
            raise ValueError(f"block_rows must be at least 1, got {block_rows}")
        acc = SummaryAccumulator(n, axis_pool)
        start, stop = rows
        for begin in range(start, stop, block_rows):
            acc.update(np.asarray(array[begin : min(begin + block_rows, stop)]))
        summary = acc.result(columns)
        # a column without finite values has mean and std None
        stats = list(zip(summary["mean"], summary["std"], strict=True))
        constant = [mean is None or std == 0 for mean, std in stats]
        add = [0.0 if mean is None else -mean for mean, _ in stats]
        mult = [
            1.0 if const else 1.0 / std
            for (_, std), const in zip(stats, constant, strict=True)
        ]
    return {
        "method": method,
        "columns": list(columns),
        "add": add,
        "mult": mult,
        "constant": constant,
    }


def prior_stddev(prior: Prior) -> np.ndarray:
    """Return the per-parameter scale of a prior for nearest-parameter distances.

    Args:
        prior: Prior with a ``stddev`` attribute.

    Returns:
        Float64 array of shape ``(n_params,)``.

    Raises:
        ValueError: If the prior has no ``stddev`` or it is ``None``; the
            message names the prior class.
    """
    stddev = getattr(prior, "stddev", None)
    if stddev is None:
        raise ValueError(
            f"prior {type(prior).__name__} has no stddev; nearest-parameter "
            "distances need one"
        )
    return np.asarray(stddev, dtype=np.float64)


def nearest_param_indices(
    params: np.ndarray, targets: np.ndarray, prior_stddev: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return per target the nearest sample and its distance in prior stddevs.

    Args:
        params: Parameters of shape ``(n, n_params)``.
        targets: Targets of shape ``(n_targets, n_params)``.
        prior_stddev: Scale per parameter, shape ``(n_params,)``.

    Returns:
        Indices (``np.intp``, first on ties) and Euclidean distances of
        ``(params - target) / prior_stddev`` (float64), one per target.

    Raises:
        ValueError: If ``params`` has no rows or the shapes do not match.
        DuplicateSelectionError: If two targets select the same sample.
    """
    params = np.asarray(params, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    scale = np.asarray(prior_stddev, dtype=np.float64)
    if params.ndim != 2 or params.shape[0] == 0:
        raise ValueError(
            f"params must have shape (n, n_params) with n > 0, got {params.shape}"
        )
    n_params = params.shape[1]
    if targets.ndim != 2 or targets.shape[1] != n_params:
        raise ValueError(
            f"targets have shape {targets.shape}, expected (n_targets, {n_params})"
        )
    if scale.shape != (n_params,):
        raise ValueError(
            f"prior_stddev has shape {scale.shape}, expected ({n_params},)"
        )
    # compute the scaled distance of every sample to every target
    diff = (params[np.newaxis, :, :] - targets[:, np.newaxis, :]) / scale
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
        data: Dataset slice; its prior must have a ``stddev``.
        targets: Targets of shape ``(n_targets, n_params)``.

    Returns:
        The selected samples with ``targets``, ``selected_param``, and
        ``distance`` in ``info``.

    Raises:
        ValueError: As ``prior_stddev`` and ``nearest_param_indices``.
    """
    targets = np.asarray(targets, dtype=np.float64)
    idx, dist = nearest_param_indices(data.params, targets, prior_stddev(data.prior))
    return IndexSet(
        samples=idx,
        info={
            "targets": targets.tolist(),
            "selected_param": data.params[idx].tolist(),
            "distance": dist.tolist(),
        },
    )
