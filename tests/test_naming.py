# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the file naming."""

from typing import Any

import pytest

from scientific_data_factory.naming import (
    MCMC_DATATYPES,
    RESERVED_AXIS_NAMES,
    file_name,
    mcmc_file_name,
)

SHA256 = "7b20e4d1" + "0" * 56


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"name": "fhn", "datatype": "prior_params", "tag": ("train", "N20000")},
            "fhn_train_N20000_prior_params_7b20e4d1.npy",
        ),
        (
            {"name": "ar1", "datatype": "states", "tag": ("test", "N200", "R10")},
            "ar1_test_N200_R10_states_7b20e4d1.npy",
        ),
        (
            {"name": "fhn", "datatype": "timesteps"},
            "fhn_timesteps_7b20e4d1.npy",
        ),
        (
            {"name": "fhn", "datatype": "manifest", "ext": "json"},
            "fhn_manifest_7b20e4d1.json",
        ),
    ],
)
def test_file_name(kwargs: dict, expected: str) -> None:
    """Check that file_name builds the documented names with the short hash."""
    assert file_name(**kwargs, sha256=SHA256) == expected


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "Fhn", "datatype": "prior_params"}, "invalid name"),
        ({"name": "f_hn", "datatype": "prior_params"}, "invalid name"),
        ({"name": "fhn", "datatype": "state_s"}, "invalid datatype"),
        ({"name": "fhn", "datatype": "1x"}, "invalid datatype"),
        ({"name": "fhn", "datatype": "states", "tag": ("a_b",)}, "tag token"),
        ({"name": "fhn", "datatype": "states", "tag": ("",)}, "tag token"),
        ({"name": "fhn", "datatype": "states", "sha256": "7b20e4d1"}, "invalid sha256"),
        ({"name": "fhn", "datatype": "states", "sha256": "X" * 64}, "invalid sha256"),
        ({"name": "fhn", "datatype": "prior_params", "ext": "n.py"}, "extension"),
    ],
)
def test_file_name_rejects(kwargs: dict[str, Any], match: str) -> None:
    """Check that file_name rejects invalid names, datatypes, tokens, and hashes."""
    arguments: dict[str, Any] = {"sha256": SHA256, **kwargs}
    with pytest.raises(ValueError, match=match):
        file_name(**arguments)


def test_reserved_axis_names_cover_every_datatype() -> None:
    """Check that no axis can be named like a datatype or the mcmc token."""
    assert set(RESERVED_AXIS_NAMES) == {
        "prior_params",
        "states",
        "stats",
        "manifest",
        "mcmc",
        "observation",
        "logpost",
        "chain",
    }


def test_mcmc_file_name() -> None:
    """Check the MCMC file name for every datatype, an axis, and an extension."""
    for datatype in (*MCMC_DATATYPES, "timesteps", "x"):
        expected = f"fhn_mcmc_run1_{datatype}.npy"
        assert mcmc_file_name("fhn", "run1", datatype) == expected
    assert mcmc_file_name("fhn", "run1", "chain", ext="json") == (
        "fhn_mcmc_run1_chain.json"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "Fhn", "run_name": "run1", "datatype": "chain"},
        {"name": "fhn", "run_name": "run_1", "datatype": "chain"},
        {"name": "fhn", "run_name": "run1", "datatype": "chain", "ext": "np_y"},
        {"name": "fhn", "run_name": "run1", "datatype": "states"},
        {"name": "fhn", "run_name": "run1", "datatype": "1x"},
        {"name": "fhn", "run_name": "run1", "datatype": "time_steps"},
    ],
)
def test_mcmc_file_name_rejects_bad_tokens(kwargs: dict[str, str]) -> None:
    """Check that a bad name, run name, datatype, or extension raises a ValueError."""
    with pytest.raises(ValueError):
        mcmc_file_name(**kwargs)
