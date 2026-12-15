# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Ship gate: a factory on a two-axis grid with an array parameter, end to end.

The toy factory of `helpers.py` runs through `cli.run` with every stage
(`params`, `states` in 2 processes, `stats`, `finalize`) and an
`mcmc` run with emcee. The tests check the conversion between shaped
variables and flat files: the shapes, the column entries, the axis files, the
record scales, and the MCMC files on the observed subgrid.
"""

import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest

from helpers import (
    TOY_GRID,
    TOY_SPEC,
    ToyModel,
    ToyStatistics,
    column_shape,
    write_mcmc_config,
)
from scientific_data_factory import cli
from scientific_data_factory.io import sha256_file
from scientific_data_factory.mcmc import mcmc_paths
from scientific_data_factory.naming import MCMC_DATATYPES
from scientific_data_factory.sidecar import read_sidecar

TAG = "g008de997"  # TOY_GRID.tag(), pinned in test_grids.py
W_TAG = "gc7ff744f"  # tag of the index grid of the parameter w
SPLITS = {"test": 4, "train": 6}
W_TRUE = np.array([[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]])

# an inline copy, so that edits to other configs cannot move the gate
MCMC_CONFIG = """\
[observation]
true_prior_params = { a = 1.1, w = { file = "w.npy" } }
state_names = ["u"]
stride = { x = 2 }
noise = "gaussian"
noise_level = 0.05
seed = 0

[sampler]
name = "emcee"
n_steps = 20
seed = 1
n_walkers = 14
move = "de"
"""

FROZEN_FILE_NAMES = sorted(
    [
        *(
            f"toy_{split}_N{n}_{datatype}{suffix}.{ext}"
            for split, n in SPLITS.items()
            for datatype, suffix in (
                ("prior_params", ""),
                ("states", f"_{TAG}"),
                ("stats", f"_{TAG}"),
            )
            for ext in ("npy", "json")
        ),
        *(f"toy_{axis}_{TAG}.{ext}" for axis in ("q", "x") for ext in ("npy", "json")),
        *(
            f"toy_{axis}_{W_TAG}.{ext}"
            for axis in ("i0", "i1")
            for ext in ("npy", "json")
        ),
        f"toy_record_{TAG}.json",
        *(
            f"toy_mcmc_check_{datatype}.{ext}"
            for datatype in ("q", "x", *MCMC_DATATYPES)
            for ext in ("npy", "json")
        ),
    ]
)


class ShipRun(NamedTuple):
    """The written files of the pipeline and the MCMC run."""

    directory: Path
    w_path: Path
    mcmc: dict[str, Path]


@pytest.fixture(scope="module")
def ship_run(tmp_path_factory: pytest.TempPathFactory) -> ShipRun:
    """Run every stage and an MCMC run of the toy factory through `cli.run`."""
    root = tmp_path_factory.mktemp("ship")
    save_dir = root / "out"
    argv = ["all", "--save-dir", str(save_dir), "--n-processes", "2", "--allow-dirty"]
    assert cli.run(TOY_SPEC, argv) == 0
    w_path = root / "w.npy"
    np.save(w_path, W_TRUE)
    config = write_mcmc_config(root, MCMC_CONFIG, "check.toml")
    argv = ["mcmc", "--config", str(config), "--save-dir", str(save_dir)]
    assert cli.run(TOY_SPEC, [*argv, "--allow-dirty"]) == 0
    return ShipRun(save_dir / "toy", w_path, mcmc_paths(TOY_SPEC, "check", save_dir))


def load(run: ShipRun, name: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the array and the sidecar of a file in the factory directory."""
    path = run.directory / name
    return np.load(path), read_sidecar(path)


def test_file_names(ship_run: ShipRun) -> None:
    """Check every file name of the stages, the record, and the MCMC run."""
    names = sorted(p.name for p in ship_run.directory.iterdir())
    assert names == FROZEN_FILE_NAMES


@pytest.mark.parametrize(("split", "n"), list(SPLITS.items()))
def test_params_columns_and_summary(ship_run: ShipRun, split: str, n: int) -> None:
    """Check the flat params and one column entry and summary entry per variable."""
    prior_params, sidecar = load(ship_run, f"toy_{split}_N{n}_prior_params.npy")
    assert prior_params.shape == (n, 7)
    assert sidecar["columns"] == [v.record() for v in TOY_SPEC.prior.parameters]
    assert [column_shape(c) for c in sidecar["columns"]] == [(), (2, 3)]
    summary = sidecar["summary"]
    for key in ("mean", "std", "min", "max", "count_nan"):
        assert len(summary[key]) == 2, key
    # w pools its six elements
    np.testing.assert_allclose(
        summary["mean"][1], prior_params[:, 1:].mean(), rtol=1e-6
    )


@pytest.mark.parametrize(("split", "n"), list(SPLITS.items()))
def test_states_are_the_model_output(ship_run: ShipRun, split: str, n: int) -> None:
    """Check states `(rows, 1, 20)` that reshape exactly to the model output."""
    prior_params, _ = load(ship_run, f"toy_{split}_N{n}_prior_params.npy")
    states, sidecar = load(ship_run, f"toy_{split}_N{n}_states_{TAG}.npy")
    assert states.shape == (n, 1, 20)
    assert sidecar["columns"] == [v.record() for v in TOY_SPEC.model.states]
    assert column_shape(sidecar["columns"][0]) == (4, 5)
    params = TOY_SPEC.map_to_model_params(prior_params)
    for i in range(n):
        expected = ToyModel().simulate(params[i], np.random.default_rng())
        np.testing.assert_array_equal(
            states[i].reshape(1, 4, 5), expected.astype(np.float32)
        )


@pytest.mark.parametrize(("split", "n"), list(SPLITS.items()))
def test_stats_see_the_grid(ship_run: ShipRun, split: str, n: int) -> None:
    """Check that the statistics got shaped states: their slope along q equals a."""
    prior_params, _ = load(ship_run, f"toy_{split}_N{n}_prior_params.npy")
    stats, sidecar = load(ship_run, f"toy_{split}_N{n}_stats_{TAG}.npy")
    assert stats.shape == (n, 2)
    assert sidecar["columns"] == [
        {"name": name, "grid": {"axes": []}} for name in ToyStatistics().names
    ]
    np.testing.assert_allclose(stats[:, 1], prior_params[:, 0], rtol=1e-5)


def test_axis_files_hold_the_points(ship_run: ShipRun) -> None:
    """Check that each axis file holds the grid points bit for bit, as float64."""
    for axis in ("q", "x"):
        points, sidecar = load(ship_run, f"toy_{axis}_{TAG}.npy")
        assert points.dtype == np.float64
        assert points.tobytes() == TOY_GRID.points(axis).tobytes()
        assert sidecar["columns"] == []
        assert sidecar["config"] == {"grid": TOY_GRID.record()}


def test_record_scales_per_variable(ship_run: ShipRun) -> None:
    """Check one add and mult per variable for params and per state for states."""
    record = json.loads((ship_run.directory / f"toy_record_{TAG}.json").read_text())
    scales = record["scales"]
    assert scales["prior_params"]["columns"] == ["a", "w"]
    assert (
        len(scales["prior_params"]["add"]) == len(scales["prior_params"]["mult"]) == 2
    )
    assert scales["states"]["columns"] == ["u"]
    assert len(scales["states"]["add"]) == len(scales["states"]["mult"]) == 1
    assert record["config"]["components"]["model"]["grid"] == TOY_GRID.record()
    assert sorted(record["artifacts"]["axes"]) == [
        f"toy_i0_{W_TAG}.npy",
        f"toy_i1_{W_TAG}.npy",
        f"toy_q_{TAG}.npy",
        f"toy_x_{TAG}.npy",
    ]


def test_mcmc_files_on_the_subgrid(ship_run: ShipRun) -> None:
    """Check the MCMC axis files, observation, chain, and true_prior_params from a file."""
    paths = ship_run.mcmc
    assert list(paths) == ["q", "x", *MCMC_DATATYPES]
    observed = TOY_GRID.subgrid({"x": 2})
    assert observed.shape == (4, 3)
    for axis in ("q", "x"):
        points = np.load(paths[axis])
        assert points.tobytes() == observed.points(axis).tobytes()
    observation = np.load(paths["observation"])
    assert observation.shape == (1, 1, 12)
    columns = read_sidecar(paths["observation"])["columns"]
    assert [c["name"] for c in columns] == ["u"]
    assert columns[0]["grid"] == observed.record()
    assert column_shape(columns[0]) == (4, 3)
    chain = np.load(paths["chain"])
    assert chain.shape == (20, 14, 7)
    sidecar = read_sidecar(paths["chain"])
    assert sidecar["columns"] == [v.record() for v in TOY_SPEC.prior.parameters]
    recorded = sidecar["config"]["observation"]
    assert recorded["strides"] == {"x": 2}
    assert recorded["true_prior_params"] == {
        "a": 1.1,
        "w": {"file": str(ship_run.w_path), "sha256": sha256_file(ship_run.w_path)},
    }
