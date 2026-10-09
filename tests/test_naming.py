"""Tests for the file naming."""

import pytest

from scientific_data_factory.naming import MCMC_DATATYPES, file_name, mcmc_file_name
from scientific_data_factory.spec import TimeGrid

GRID = TimeGrid(Nt=2000, dt=0.2)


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
                time_grid=GRID,
            ),
            "fhn_train_N20000_states_Nt2000_dt0.2.npy",
        ),
        (
            dict(name="fhn", datatype="timesteps", time_grid=GRID),
            "fhn_timesteps_Nt2000_dt0.2.npy",
        ),
        (
            dict(
                name="fhn",
                datatype="stats",
                split="train",
                n_samples=20000,
                time_grid=GRID,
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
                time_grid=GRID,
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
                time_grid=GRID,
            ),
            "ar1_train_N2000_R10_states_nvars2_Nt2000_dt0.2.npy",
        ),
        (
            dict(
                name="ar1",
                datatype="stats",
                n_replicas=10,
                tag=("nvars2",),
                time_grid=GRID,
                ext="json",
            ),
            "ar1_stats_R10_nvars2_Nt2000_dt0.2.json",
        ),
        (
            dict(name="fhn", datatype="timesteps", n_replicas=10, time_grid=GRID),
            "fhn_timesteps_Nt2000_dt0.2.npy",
        ),
        (
            dict(
                name="lorenz",
                datatype="timesteps",
                time_grid=TimeGrid(Nt=400, dt=0.025),
            ),
            "lorenz_timesteps_Nt400_dt0.025.npy",
        ),
        (
            dict(
                name="fhn",
                datatype="states",
                split="test",
                n_samples=5,
                n_replicas=1,
                time_grid=TimeGrid(Nt=10, dt=0.1 + 0.2),
            ),
            "fhn_test_N5_states_Nt10_dt0.3.npy",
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
        dict(name="fhn", datatype="params", split="tr_ain", n_samples=1),
        dict(name="fhn", datatype="params", split="train"),
        dict(name="fhn", datatype="params", n_samples=1),
        dict(name="fhn", datatype="params", split="train", n_samples=0),
        dict(name="fhn", datatype="params", split="train", n_samples=1, n_replicas=0),
        dict(name="fhn", datatype="states", tag=("Nvars2",)),
        dict(name="fhn", datatype="states", tag=("a_b",)),
        dict(name="fhn", datatype="states", tag=("2a",)),
        dict(name="fhn", datatype="params", ext="n.py"),
        dict(name="fhn", datatype="timesteps", time_grid=TimeGrid(Nt=10, dt=0.1234567)),
    ],
)
def test_file_name_rejects(kwargs: dict) -> None:
    """Check that file_name rejects invalid tokens, counts, and dt collisions."""
    with pytest.raises(ValueError):
        file_name(**kwargs)


def test_record_name() -> None:
    """Check the record name with replicas, a model tag, and the time grid."""
    name = file_name(
        "ar1",
        "record",
        tag=("nvars2",),
        n_replicas=10,
        time_grid=GRID,
        ext="json",
    )
    assert name == "ar1_record_R10_nvars2_Nt2000_dt0.2.json"


def test_mcmc_file_name() -> None:
    """Check the MCMC file name for every datatype and an extension."""
    for datatype in MCMC_DATATYPES:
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
    ],
)
def test_mcmc_file_name_rejects_bad_tokens(kwargs: dict[str, str]) -> None:
    """Check that a bad name, run name, datatype, or extension raises a ValueError."""
    with pytest.raises(ValueError):
        mcmc_file_name(**kwargs)
