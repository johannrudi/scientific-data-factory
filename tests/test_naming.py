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
            dict(name="fhn", datatype="params", split="train", n_samples=20000),
            "fhn_train_N20000_params.npy",
        ),
        (
            dict(
                name="fhn",
                datatype="states",
                split="train",
                n_samples=20000,
                grid_tag=GRID.tag(),
            ),
            "fhn_train_N20000_states_Nt2000_dt0.2.npy",
        ),
        (
            dict(
                name="fhn",
                datatype="stats",
                split="train",
                n_samples=20000,
                grid_tag=GRID.tag(),
            ),
            "fhn_train_N20000_stats_Nt2000_dt0.2.npy",
        ),
        (
            dict(
                name="ar1",
                datatype="states",
                split="train",
                n_samples=20000,
                tag=("nvars2",),
                grid_tag=GRID.tag(),
            ),
            "ar1_train_N20000_states_nvars2_Nt2000_dt0.2.npy",
        ),
        (
            dict(
                name="ar1",
                datatype="params",
                split="train",
                n_samples=2000,
                n_replicas=10,
            ),
            "ar1_train_N2000_R10_params.npy",
        ),
        (
            dict(
                name="ar1",
                datatype="states",
                split="train",
                n_samples=2000,
                n_replicas=10,
                tag=("nvars2",),
                grid_tag=GRID.tag(),
            ),
            "ar1_train_N2000_R10_states_nvars2_Nt2000_dt0.2.npy",
        ),
        (
            dict(
                name="ar1",
                datatype="stats",
                n_replicas=10,
                tag=("nvars2",),
                grid_tag=GRID.tag(),
                ext="json",
            ),
            "ar1_stats_R10_nvars2_Nt2000_dt0.2.json",
        ),
        (
            dict(
                name="fhn",
                datatype="states",
                split="test",
                n_samples=5,
                n_replicas=1,
                grid_tag=TimeGrid(Nt=10, dt=0.1 + 0.2).tag(),
            ),
            "fhn_test_N5_states_Nt10_dt0.3.npy",
        ),
        (
            dict(
                name="toy",
                datatype="states",
                split="test",
                n_samples=4,
                grid_tag=("q2", "x3", "g3f9a1c2"),
            ),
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
        dict(name="Fhn", datatype="params"),
        dict(name="f_hn", datatype="params"),
        dict(name="fhn", datatype="state"),
        dict(name="fhn", datatype="timesteps"),
        dict(name="fhn", datatype="params", split="tr_ain", n_samples=1),
        dict(name="fhn", datatype="params", split="train"),
        dict(name="fhn", datatype="params", n_samples=1),
        dict(name="fhn", datatype="params", split="train", n_samples=0),
        dict(name="fhn", datatype="params", split="train", n_samples=1, n_replicas=0),
        dict(name="fhn", datatype="states", tag=("Nvars2",)),
        dict(name="fhn", datatype="states", tag=("a_b",)),
        dict(name="fhn", datatype="states", tag=("2a",)),
        dict(name="fhn", datatype="states", grid_tag=("Nt_10",)),
        dict(name="fhn", datatype="states", grid_tag=("2x",)),
        dict(name="fhn", datatype="states", grid_tag=("",)),
        dict(name="fhn", datatype="params", ext="n.py"),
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
        (dict(name="Fhn", axis="x", grid_tag=()), "invalid name"),
        (dict(name="fhn", axis="X", grid_tag=()), "axis name"),
        (dict(name="fhn", axis="1x", grid_tag=()), "start with a letter"),
        (dict(name="fhn", axis="states", grid_tag=()), "reserved"),
        (dict(name="fhn", axis="x", grid_tag=("a_b",)), "grid token"),
        (dict(name="fhn", axis="x", grid_tag=(), ext="n.py"), "extension"),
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
        dict(name="Fhn", run_name="run1", datatype="chain"),
        dict(name="fhn", run_name="run_1", datatype="chain"),
        dict(name="fhn", run_name="run1", datatype="chain", ext="np_y"),
        dict(name="fhn", run_name="run1", datatype="params"),
        dict(name="fhn", run_name="run1", datatype="1x"),
        dict(name="fhn", run_name="run1", datatype="time_steps"),
    ],
)
def test_mcmc_file_name_rejects_bad_tokens(kwargs: dict[str, str]) -> None:
    """Check that a bad name, run name, datatype, or extension raises a ValueError."""
    with pytest.raises(ValueError):
        mcmc_file_name(**kwargs)
