# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the index selector of the FHN factories."""

import numpy as np
import pytest

from helpers import dataset_slice
from scientific_data_factory.factories.fhn.factory import SG_SPEC, SPEC
from scientific_data_factory.factories.fhn.selectors import (
    REPRESENTATIVE_PARAMS,
    select_indices,
)


def test_fhn_selector_wired_into_both_specs() -> None:
    """Check that fhn and fhnsg use the FHN selector."""
    assert SPEC.index_selector is select_indices
    assert SG_SPEC.index_selector is select_indices


@pytest.mark.parametrize("subset", ["train", "validation", "test"])
def test_fhn_selector_picks_nearest_samples(subset: str) -> None:
    """Check that each target selects its nearest, distinct sample."""
    targets = REPRESENTATIVE_PARAMS[subset]
    # reverse the rows and add a small offset so the order is not the identity
    params = targets[::-1] + 1e-3
    data = dataset_slice(SPEC.prior, params, subset)
    result = select_indices(data, np.random.default_rng(0))
    assert list(result) == ["representative"]
    index_set = result["representative"]
    assert index_set.samples.tolist() == list(range(19, -1, -1))
    assert index_set.info["targets"] == targets.tolist()
    assert len(index_set.info["distance"]) == 20


def test_fhn_selector_warns_on_duplicate_selection(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a one-sample slice warns and gets no representative set."""
    data = dataset_slice(SPEC.prior, [[0.5, 0.5]], "validation")
    assert select_indices(data, np.random.default_rng(0)) == {}
    err = capsys.readouterr().err
    assert "warning: subset validation:" in err
    assert "no representative index set" in err


def test_fhn_selector_skips_unknown_subset() -> None:
    """Check that a subset without targets gets no index sets."""
    data = dataset_slice(SPEC.prior, [[0.3, 0.2], [0.7, 0.8]], "extra")
    assert select_indices(data, np.random.default_rng(0)) == {}
