# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the Lorenz-96 spec: prior map, likelihood, and index selector."""

import numpy as np
import pytest

from helpers import dataset_slice
from scientific_data_factory.factories.lorenz96.factory import (
    INDEX_SELECTOR,
    LIKELIHOOD,
    SPEC,
)
from scientific_data_factory.subsets import (
    representative_gaussian_quantile_shell_points,
)


def test_prior_maps_to_positive_forcing() -> None:
    """Check that the log-normal prior gives the forcing and keeps the initial state."""
    model_params = SPEC.map_to_model_params(np.log([[8.0], [0.5], [12.0]]))
    np.testing.assert_allclose(model_params[:, 0], [8.0, 0.5, 12.0])
    np.testing.assert_array_equal(
        model_params[:, 1:],
        np.broadcast_to(SPEC.model.default_model_params[1:], (3, 40)),
    )


def test_likelihood_observes_even_sites_at_every_time_point() -> None:
    """Check that the operator observes the 20 even sites without a time stride."""
    assert LIKELIHOOD.operator.state_names == tuple(f"x{k}" for k in range(0, 40, 2))
    assert LIKELIHOOD.operator.strides == ()


@pytest.mark.parametrize(
    ("subset", "n_targets"), [("train", 11), ("validation", 5), ("test", 5)]
)
def test_selector_targets_differ_by_quantiles(subset: str, n_targets: int) -> None:
    """Check the number of targets and that subsets share only the prior mean."""
    targets = {}
    for name, shells in INDEX_SELECTOR.targets.items():
        data = dataset_slice(SPEC.prior, np.zeros((1, 1)), name)
        targets[name] = representative_gaussian_quantile_shell_points(
            data, shells.quantiles, shells.n_shell
        )[:, 0]
    assert len(targets[subset]) == n_targets
    others = np.concatenate([t[1:] for name, t in targets.items() if name != subset])
    assert np.min(np.abs(targets[subset][1:, None] - others[None, :])) > 1e-3
