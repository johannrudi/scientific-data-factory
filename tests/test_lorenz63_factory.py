# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the index selector of the Lorenz-63 spec."""

from pathlib import Path

import numpy as np
import pytest

from helpers import dataset_slice
from scientific_data_factory import cli
from scientific_data_factory.factories.lorenz63.factory import INDEX_SELECTOR, SPEC
from scientific_data_factory.factories.lorenz63.model import Lorenz63
from scientific_data_factory.priors import TruncatedGaussianPrior
from scientific_data_factory.stages import ExecOptions, prior_params_path
from scientific_data_factory.subsets import (
    make_subsets,
    representative_gaussian_quantile_shell_points,
)

SUBSETS = tuple(INDEX_SELECTOR.targets)


def truncated_prior() -> TruncatedGaussianPrior:
    """Return the prior of the lorenz63 spec, typed as a truncated Gaussian."""
    prior = SPEC.prior
    assert isinstance(prior, TruncatedGaussianPrior)
    return prior


PRIOR = truncated_prior()
MEAN = PRIOR.variable_layout.broadcast(PRIOR.mean)
LOWER, UPPER = PRIOR.variable_layout.broadcast(PRIOR.bounds)


def expected_targets(subset: str) -> np.ndarray:
    """Return the representative targets of a subset, computed from its shells."""
    shells = INDEX_SELECTOR.targets[subset]
    data = dataset_slice(PRIOR, np.zeros((1, 3)), subset)
    return representative_gaussian_quantile_shell_points(
        data, shells.quantiles, shells.n_shell, offset=shells.offset
    )


def test_selector_wired_into_spec() -> None:
    """Check that lorenz63 uses its selector and defines train, validation, test."""
    assert SPEC.index_selector is INDEX_SELECTOR
    assert set(SUBSETS) == {"train", "validation", "test"}


@pytest.mark.parametrize("subset", SUBSETS)
def test_targets_inside_prior_support(subset: str) -> None:
    """Check that every target is a valid parameter inside the truncation bounds."""
    targets = expected_targets(subset)
    assert np.all(targets > LOWER)
    assert np.all(targets < UPPER)
    assert np.all(Lorenz63.parameters_valid(SPEC.map_to_model_params(targets)))
    assert len(np.unique(targets, axis=0)) == len(targets)


def test_subsets_share_only_the_mean() -> None:
    """Check that the offsets give each subset its own shell points."""
    targets = {subset: expected_targets(subset) for subset in SUBSETS}
    for subset in SUBSETS:
        assert targets[subset][0] == pytest.approx(MEAN)
    for i, first in enumerate(SUBSETS):
        for second in SUBSETS[i + 1 :]:
            a, b = targets[first][1:], targets[second][1:]
            gaps = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
            assert gaps.min() > 1e-3, (first, second)


def test_selector_finds_distinct_samples_at_default_sizes(tmp_path: Path) -> None:
    """Check that every subset gets a representative set from the pipeline's params."""
    for split in SPEC.splits:
        argv = ["params", "--split", split, "--save-dir", str(tmp_path)]
        assert cli.run(SPEC, argv) == 0
    subsets = make_subsets(SPEC.splits, 1, SPEC.validation_fraction)
    for subset in SUBSETS:
        split = subsets[subset].split
        path = prior_params_path(SPEC, split, ExecOptions(tmp_path))
        start, stop = subsets[subset].samples
        params = np.load(path)[start:stop]
        data = dataset_slice(PRIOR, params, subset)
        result = INDEX_SELECTOR(data, np.random.default_rng(0))
        assert list(result) == ["representative"], subset
        assert len(result["representative"].samples) == len(expected_targets(subset))
