# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Index selector of the FHN factories: samples nearest to representative params."""

import sys

import numpy as np

from scientific_data_factory.subsets import (
    DatasetSlice,
    DuplicateSelectionError,
    IndexSet,
    nearest_param_index_set,
)

# Representative parameters for a mean of (0.4, 0.4)
_BASE_MEAN = np.array([0.4, 0.4])
_BASE_PARAM_0 = np.array([0.0, 0.25, 0.5, 0.75])
_BASE_PARAM_1 = np.array([-0.2, 0.1, 0.4, 0.6, 1.0])
_BASE_PARAMS = np.stack(
    np.meshgrid(
        _BASE_PARAM_0,
        np.flip(_BASE_PARAM_1),
        indexing="xy",
    ),
    axis=-1,
).reshape(-1, 2)
REPRESENTATIVE_PARAMS: dict[str, np.ndarray] = {
    "train": 1.05 * (_BASE_PARAMS - _BASE_MEAN[None, :]) + _BASE_MEAN[None, :],
    "validation": 0.9 * (_BASE_PARAMS - _BASE_MEAN[None, :]) + _BASE_MEAN[None, :],
    "test": 0.95 * (_BASE_PARAMS - _BASE_MEAN[None, :]) + _BASE_MEAN[None, :],
}


def select_indices(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Pick, per subset, the row nearest to each representative FHN parameter.

    Subsets without targets (e.g. an extra split) get no index sets. If two
    targets select the same sample, a warning is printed and the subset gets no
    ``representative`` set.

    Args:
        data: Dataset slice of one subset.
        rng: Random number generator; unused.

    Returns:
        ``{"representative": index set}``, or ``{}`` for a subset without
        targets or with a duplicate selection.
    """
    del rng  # unused
    if data.subset not in REPRESENTATIVE_PARAMS:
        return {}
    targets = REPRESENTATIVE_PARAMS[data.subset]

    # select the samples nearest to the targets
    try:
        return {"representative": nearest_param_index_set(data, targets)}
    except DuplicateSelectionError as exc:
        print(
            f"warning: subset {data.subset}: {exc}; no representative index set",
            file=sys.stderr,
        )
        return {}


if "__main__" in __name__:
    print("Base parameters:")
    for row in range(_BASE_PARAMS.shape[0]):
        values = ", ".join(f"{v:7.4f}" for v in _BASE_PARAMS[row])
        print(f"  {row:02d}:  {values}")

    for subset, targets in REPRESENTATIVE_PARAMS.items():
        print(f"Representative parameters for the subset {subset!r}:")
        for row in range(targets.shape[0]):
            values = ", ".join(f"{v:7.4f}" for v in targets[row])
            print(f"  {row:02d}:  {values}")
