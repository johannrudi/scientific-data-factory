# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the file naming."""

import pytest

from scientific_data_factory.grid import Axis, RectilinearGrid, TimeGrid
from scientific_data_factory.naming import (
    MCMC_DATATYPES,
    RESERVED_AXIS_NAMES,
    axis_file_name,
    file_name,
    mcmc_file_name,
)

GRID = TimeGrid(Nt=2000, dt=0.2)
RECT = RectilinearGrid(axes=(Axis("q", (0.0, 1.0)), Axis("x", (0.0, 0.5, 2.0))))


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"name": "fhn", "datatype": "params", "split": "train", "n_samples": 20000},
            "fhn_train_N20000_params.npy",
        ),
        (
            {
                "name": "fhn",
                "datatype": "states",
                "split": "train",
                "n_samples": 20000,
                "grid_tag": GRID.tag(),
            },
            "fhn_train_N20000_states_Nt2000_dt0.2.npy",
        ),
        (
            {
                "name": "fhn",
                "datatype": "stats",
                "split": "train",
                "n_samples": 20000,
                "grid_tag": GRID.tag(),
            },
            "fhn_train_N20000_stats_Nt2000_dt0.2.npy",
        ),
        (
            {
                "name": "ar1",
                "datatype": "states",
                "split": "train",
                "n_samples": 20000,
                "tag": ("nvars2",),
                "grid_tag": GRID.tag(),
            },
            "ar1_train_N20000_states_nvars2_Nt2000_dt0.2.npy",
        ),
        (
            {
                "name": "ar1",
                "datatype": "params",
                "split": "train",
                "n_samples": 2000,
                "n_replicas": 10,
            },
            "ar1_train_N2000_R10_params.npy",
        ),
        (
            {
                "name": "ar1",
                "datatype": "states",
                "split": "train",
                "n_samples": 2000,
                "n_replicas": 10,
                "tag": ("nvars2",),
                "grid_tag": GRID.tag(),
            },
            "ar1_train_N2000_R10_states_nvars2_Nt2000_dt0.2.npy",
        ),
        (
            {
                "name": "ar1",
                "datatype": "stats",
                "n_replicas": 10,
                "tag": ("nvars2",),
                "grid_tag": GRID.tag(),
                "ext": "json",
            },
            "ar1_stats_R10_nvars2_Nt2000_dt0.2.json",
        ),
        (
            {
                "name": "fhn",
                "datatype": "states",
                "split": "test",
                "n_samples": 5,
                "n_replicas": 1,
                "grid_tag": TimeGrid(Nt=10, dt=0.1 + 0.2).tag(),
            },
            "fhn_test_N5_states_Nt10_dt0.3.npy",
        ),
        (
            {
                "name": "toy",
                "datatype": "states",
                "split": "test",
                "n_samples": 4,
                "grid_tag": ("q2", "x3", "g3f9a1c2"),
            },
            "toy_test_N4_states_q2_x3_g3f9a1c2.npy",
        ),
    ],
)
def test_file_name(kwargs: dict, expected: str) -> None:
    """Check that file_name builds the documented names."""
    assert file_name(**kwargs) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "Fhn", "datatype": "params"},
        {"name": "f_hn", "datatype": "params"},
        {"name": "fhn", "datatype": "state"},
        {"name": "fhn", "datatype": "timesteps"},
        {"name": "fhn", "datatype": "params", "split": "tr_ain", "n_samples": 1},
        {"name": "fhn", "datatype": "params", "split": "train"},
        {"name": "fhn", "datatype": "params", "n_samples": 1},
        {"name": "fhn", "datatype": "params", "split": "train", "n_samples": 0},
        {
            "name": "fhn",
            "datatype": "params",
            "split": "train",
            "n_samples": 1,
            "n_replicas": 0,
        },
        {"name": "fhn", "datatype": "states", "tag": ("Nvars2",)},
        {"name": "fhn", "datatype": "states", "tag": ("a_b",)},
        {"name": "fhn", "datatype": "states", "tag": ("2a",)},
        {"name": "fhn", "datatype": "states", "grid_tag": ("Nt_10",)},
        {"name": "fhn", "datatype": "states", "grid_tag": ("2x",)},
        {"name": "fhn", "datatype": "states", "grid_tag": ("",)},
        {"name": "fhn", "datatype": "params", "ext": "n.py"},
    ],
)
def test_file_name_rejects(kwargs: dict) -> None:
    """Check that file_name rejects invalid datatypes, tokens, and counts."""
    with pytest.raises(ValueError):
        file_name(**kwargs)


def test_record_name() -> None:
    """Check the record name with replicas, a model tag, and the time grid."""
    name = file_name(
        "ar1",
        "record",
        tag=("nvars2",),
        n_replicas=10,
        grid_tag=GRID.tag(),
        ext="json",
    )
    assert name == "ar1_record_R10_nvars2_Nt2000_dt0.2.json"


def test_axis_file_name() -> None:
    """Check the coordinate file names of a time grid and a rectilinear grid."""
    assert axis_file_name("fhn", "timesteps", GRID.tag()) == (
        "fhn_timesteps_Nt2000_dt0.2.npy"
    )
    assert axis_file_name(
        "lorenz", "timesteps", TimeGrid(Nt=400, dt=0.025).tag(), ext="json"
    ) == ("lorenz_timesteps_Nt400_dt0.025.json")
    tokens = "_".join(RECT.tag())
    assert axis_file_name("toy", "x", RECT.tag()) == f"toy_x_{tokens}.npy"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "Fhn", "axis": "x", "grid_tag": ()}, "invalid name"),
        ({"name": "fhn", "axis": "X", "grid_tag": ()}, "axis name"),
        ({"name": "fhn", "axis": "1x", "grid_tag": ()}, "start with a letter"),
        ({"name": "fhn", "axis": "states", "grid_tag": ()}, "reserved"),
        ({"name": "fhn", "axis": "x", "grid_tag": ("a_b",)}, "grid token"),
        ({"name": "fhn", "axis": "x", "grid_tag": (), "ext": "n.py"}, "extension"),
    ],
)
def test_axis_file_name_rejects(kwargs: dict, match: str) -> None:
    """Check that axis_file_name rejects bad names, axes, tokens, and extensions."""
    with pytest.raises(ValueError, match=match):
        axis_file_name(**kwargs)


def test_reserved_axis_names_cover_every_datatype() -> None:
    """Check that no axis can be named like a datatype or the mcmc token."""
    assert set(RESERVED_AXIS_NAMES) == {
        "params",
        "states",
        "stats",
        "record",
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
        {"name": "fhn", "run_name": "run1", "datatype": "params"},
        {"name": "fhn", "run_name": "run1", "datatype": "1x"},
        {"name": "fhn", "run_name": "run1", "datatype": "time_steps"},
    ],
)
def test_mcmc_file_name_rejects_bad_tokens(kwargs: dict[str, str]) -> None:
    """Check that a bad name, run name, datatype, or extension raises a ValueError."""
    with pytest.raises(ValueError):
        mcmc_file_name(**kwargs)
