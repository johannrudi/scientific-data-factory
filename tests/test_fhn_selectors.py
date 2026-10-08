"""Tests for the index selector of the FHN factories."""

import numpy as np
import pytest

from helpers import dataset_slice
from scientific_data_factory.factories.fhn.factory import SG_SPEC, SPEC
from scientific_data_factory.factories.fhn.selectors import PLACEHOLDER, select_indices


def test_fhn_selector_wired_into_both_specs() -> None:
    """Check that fhn and fhnsg use the FHN selector."""
    assert SPEC.index_selector is select_indices
    assert SG_SPEC.index_selector is select_indices


def test_fhn_selector_picks_nearest_samples() -> None:
    """Check one representative set with the two targets and distinct samples."""
    params = [[0.0, 0.0], [0.31, 0.2], [0.69, 0.8]]
    data = dataset_slice(SPEC.prior, params, "validation")
    result = select_indices(data, np.random.default_rng(0))
    assert list(result) == ["representative"]
    index_set = result["representative"]
    assert index_set.samples.tolist() == [2, 1]
    assert index_set.info["targets"] == [list(t) for t in PLACEHOLDER.values()]


def test_fhn_selector_warns_on_one_sample(capsys: pytest.CaptureFixture[str]) -> None:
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
