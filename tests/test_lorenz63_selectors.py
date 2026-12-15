# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the index selector of the Lorenz-63 factory."""

from pathlib import Path

import numpy as np
import pytest

from helpers import dataset_slice
from scientific_data_factory import cli
from scientific_data_factory.factories.lorenz63.factory import SPEC
from scientific_data_factory.factories.lorenz63.model import Lorenz63
from scientific_data_factory.factories.lorenz63.selectors import (
    REPRESENTATIVE_PARAMS_SETTINGS,
    select_indices,
)
from scientific_data_factory.priors import LoadedPriorParams, TruncatedGaussianPrior
from scientific_data_factory.subsets import (
    make_subsets,
    representative_gaussian_quantile_shell_points,
)

SUBSETS = tuple(REPRESENTATIVE_PARAMS_SETTINGS)


def truncated_prior() -> TruncatedGaussianPrior:
    """Return the prior of the lorenz63 spec, typed as a truncated Gaussian."""
    prior = SPEC.prior
    assert isinstance(prior, TruncatedGaussianPrior)
    return prior


PRIOR = truncated_prior()
MEAN = PRIOR.variable_layout.broadcast(PRIOR.mean)
STDDEV = PRIOR.variable_layout.broadcast(PRIOR.stddev)
LOWER, UPPER = PRIOR.variable_layout.broadcast(PRIOR.bounds)


def expected_targets(subset: str) -> np.ndarray:
    """Return the representative targets of a subset, computed from its settings."""
    quantiles, n_shell, offset = REPRESENTATIVE_PARAMS_SETTINGS[subset]
    data = dataset_slice(PRIOR, np.zeros((1, 3)), subset)
    return representative_gaussian_quantile_shell_points(
        data, quantiles, n_shell, offset=offset
    )


def selector_targets(subset: str) -> np.ndarray:
    """Return the targets that select_indices reports for a subset."""
    data = dataset_slice(PRIOR, expected_targets(subset), subset)
    result = select_indices(data, np.random.default_rng(0))
    assert list(result) == ["representative"], subset
    return np.array(result["representative"].info["targets"])


def test_selector_wired_into_spec() -> None:
    """Check that lorenz63 uses its selector and defines train, validation, test."""
    assert SPEC.index_selector is select_indices
    assert set(SUBSETS) == {"train", "validation", "test"}


@pytest.mark.parametrize("subset", SUBSETS)
def test_targets_inside_prior_support(subset: str) -> None:
    """Check that every target is a valid parameter inside the truncation bounds."""
    targets = selector_targets(subset)
    assert np.all(targets > LOWER)
    assert np.all(targets < UPPER)
    assert np.all(Lorenz63.parameters_valid(targets))
    assert len(np.unique(targets, axis=0)) == len(targets)


def test_subsets_share_only_the_mean() -> None:
    """Check that the offsets give each subset its own shell points."""
    targets = {subset: selector_targets(subset) for subset in SUBSETS}
    for subset in SUBSETS:
        assert targets[subset][0] == pytest.approx(MEAN)
    for i, first in enumerate(SUBSETS):
        for second in SUBSETS[i + 1 :]:
            a, b = targets[first][1:], targets[second][1:]
            gaps = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
            assert gaps.min() > 1e-3, (first, second)


@pytest.mark.parametrize("subset", SUBSETS)
def test_selector_picks_rows_at_the_targets(subset: str) -> None:
    """Check that shuffled target rows among distractors are found exactly."""
    targets = expected_targets(subset)
    rng = np.random.default_rng(1)
    # place far-away distractors and the shuffled targets in one slice
    distractors = MEAN + rng.uniform(5.0, 6.0, size=(20, 3)) * STDDEV
    rows = np.concatenate([distractors, targets[rng.permutation(len(targets))]])
    perm = rng.permutation(len(rows))
    params = rows[perm]
    data = dataset_slice(PRIOR, params, subset)

    result = select_indices(data, np.random.default_rng(0))

    assert list(result) == ["representative"]
    index_set = result["representative"]
    assert len(index_set.samples) == len(targets)
    assert len(set(index_set.samples.tolist())) == len(targets)
    assert params[index_set.samples] == pytest.approx(targets)
    assert np.array(index_set.info["targets"]) == pytest.approx(targets)
    assert np.array(index_set.info["selected_param"]) == pytest.approx(targets)
    assert index_set.info["distance"] == pytest.approx([0.0] * len(targets))
    assert np.all(perm[index_set.samples] >= len(distractors))


def test_selector_ignores_rng() -> None:
    """Check that the selection does not depend on the random number generator."""
    params = np.random.default_rng(2).normal(MEAN, STDDEV, size=(500, 3))
    data = dataset_slice(PRIOR, params, "test")
    first = select_indices(data, np.random.default_rng(0))["representative"]
    second = select_indices(data, np.random.default_rng(99))["representative"]
    assert first.samples.tolist() == second.samples.tolist()


def test_selector_finds_distinct_samples_at_default_sizes(tmp_path: Path) -> None:
    """Check that every subset gets a representative set from the pipeline's params."""
    for split in SPEC.splits:
        argv = ["params", "--split", split, "--save-dir", str(tmp_path)]
        assert cli.run(SPEC, argv) == 0
    subsets = make_subsets(SPEC.splits, 1, SPEC.validation_fraction)
    for subset in SUBSETS:
        split = subsets[subset].split
        path = (
            tmp_path
            / "lorenz63"
            / f"lorenz63_{split}_N{SPEC.splits[split]}_prior_params.npy"
        )
        start, stop = subsets[subset].samples
        params = np.load(path)[start:stop]
        data = dataset_slice(PRIOR, params, subset)
        result = select_indices(data, np.random.default_rng(0))
        assert list(result) == ["representative"], subset
        assert len(result["representative"].samples) == len(expected_targets(subset))


def test_selector_warns_on_duplicate_selection(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a slice too small for distinct samples warns and selects nothing."""
    data = dataset_slice(PRIOR, np.stack([MEAN, MEAN]))
    assert select_indices(data, np.random.default_rng(0)) == {}
    err = capsys.readouterr().err
    assert "warning: subset train:" in err
    assert "select the same sample" in err
    assert "no representative index set" in err


def test_selector_skips_unknown_subset() -> None:
    """Check that a subset without settings gets no index sets."""
    data = dataset_slice(PRIOR, MEAN[None], "extra")
    assert select_indices(data, np.random.default_rng(0)) == {}


def test_selector_rejects_non_gaussian_prior() -> None:
    """Check that a prior other than the two Gaussians raises TypeError."""
    prior = LoadedPriorParams(SPEC.prior.parameters, {}, stddev=dict(PRIOR.stddev))
    data = dataset_slice(prior, [[10.0, 28.0, 2.0]])
    with pytest.raises(TypeError, match="LoadedPriorParams"):
        select_indices(data, np.random.default_rng(0))
