# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Index selector of the Lorenz-63 factory: samples nearest to representative params."""

import sys

import numpy as np

from scientific_data_factory.subsets import (
    DatasetSlice,
    DuplicateSelectionError,
    IndexSet,
    nearest_param_index_set,
    representative_gaussian_quantile_shell_points,
)

# Settings for computing representative parameters: subset -> (quantiles, n_shell, offset)
REPRESENTATIVE_PARAMS_SETTINGS: dict[str, tuple[tuple[float, ...], int, float]] = {
    "train": ((0.25, 0.5, 0.75), 13, 0.0),
    "validation": ((0.25, 0.5, 0.75), 5, np.pi / 36.0),
    "test": ((0.25, 0.5, 0.75), 5, np.pi / 18.0),
}


def select_indices(data: DatasetSlice, rng: np.random.Generator) -> dict[str, IndexSet]:
    """Pick, per subset, the row nearest to each representative Lorenz-63 parameter.

    Subsets without targets (e.g. an extra split) get no index sets. If two
    targets select the same sample, a warning is printed and the subset gets no
    ``representative`` set.

    Args:
        data: Dataset slice of one subset.
        rng: Random number generator; unused.

    Returns:
        ``{"representative": index set}``, or ``{}`` for a subset without
        targets or with a duplicate selection.

    Raises:
        TypeError: If the prior in ``data`` is not a ``GaussianPrior`` or a
            ``TruncatedGaussianPrior``.
    """
    del rng  # unused
    if data.subset not in REPRESENTATIVE_PARAMS_SETTINGS:
        return {}

    # compute representative points on shells of the Gaussian prior
    quantiles, n_shell, offset = REPRESENTATIVE_PARAMS_SETTINGS[data.subset]
    targets = representative_gaussian_quantile_shell_points(
        data, quantiles, n_shell, offset=offset
    )

    # select the samples nearest to the targets
    try:
        return {"representative": nearest_param_index_set(data, targets)}
    except DuplicateSelectionError as exc:
        print(
            f"warning: subset {data.subset}: {exc}; no representative index set",
            file=sys.stderr,
        )
        return {}
