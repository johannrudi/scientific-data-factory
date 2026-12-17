# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Ship gate: a factory on a two-axis grid with an array parameter, end to end.

The toy factory of `helpers.py`, with a likelihood, runs through `cli.run`
with every stage (`params`, `states` in 2 processes, `stats`, `finalize`), a
`manufacture` run, and an `mcmc` run with emcee. The tests check the
conversion between shaped variables and flat files: the shapes, the column
entries, the axis files, the manifest scales, and the observation and MCMC
files on the observed subgrid.
"""

import dataclasses
import json
import re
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
from scientific_data_factory.factory import axis_view
from scientific_data_factory.finalize import manifest_path
from scientific_data_factory.io import sha256_file
from scientific_data_factory.likelihoods import (
    AdditiveNoiseLikelihood,
    ObservationOperator,
)
from scientific_data_factory.mcmc import mcmc_paths
from scientific_data_factory.naming import MCMC_DATATYPES
from scientific_data_factory.noise import GaussianNoise
from scientific_data_factory.sidecar import read_sidecar
from scientific_data_factory.stages import (
    ExecOptions,
    prior_params_path,
    states_path,
    stats_path,
)

# Short view hashes of the model's grid and of the index grid of the parameter w
TAG = axis_view(TOY_GRID).sha256()[:8]
W_TAG = axis_view(TOY_SPEC.prior.parameters[1].grid).sha256()[:8]
SPLITS = {"test": 4, "train": 6}
W_TRUE = np.array([[0.5, -0.2, 0.3], [0.0, 0.1, -0.4]])
# Options of the path functions; only the file names are compared
NAME_OPTIONS = ExecOptions(Path("."))
PATHS = {
    "prior_params": prior_params_path,
    "states": states_path,
    "stats": stats_path,
}


def file_name(datatype: str, split: str) -> str:
    """Return the name of the per-split array file of a datatype.

    Args:
        datatype: `prior_params`, `states`, or `stats`.
        split: Split name.

    Returns:
        The file name.
    """
    return PATHS[datatype](TOY_SPEC, split, NAME_OPTIONS).name


# The toy spec with u observed at every second x; a likelihood changes no file
# name of the stages
SPEC = dataclasses.replace(
    TOY_SPEC,
    likelihood=AdditiveNoiseLikelihood(
        operator=ObservationOperator(("u",), (("x", 2),)),
        noise=GaussianNoise(),
        sigma={"u": 0.1},
        observation_file="observation.npy",
    ),
)

# an inline copy, so that edits to other configs cannot move the gate;
# `write_mcmc_config` fills in the observation file
MCMC_CONFIG = """\
[spec]
observation_file = "{observation_file}"

[manufacture]
true_prior_params = { a = 1.1, w = { file = "w.npy" } }
noise_level = 0.05
seed = 0

[mcmc]
n_steps = 20
seed = 1

[mcmc.sampler]
name = "emcee"
n_walkers = 14
move = "de"
"""

FILE_NAMES = sorted(
    [
        *(
            str(Path(file_name(datatype, split)).with_suffix(f".{ext}"))
            for split in SPLITS
            for datatype in PATHS
            for ext in ("npy", "json")
        ),
        *(f"toy_{axis}_{TAG}.{ext}" for axis in ("q", "x") for ext in ("npy", "json")),
        *(
            f"toy_{axis}_{W_TAG}.{ext}"
            for axis in ("i0", "i1")
            for ext in ("npy", "json")
        ),
        manifest_path(TOY_SPEC, NAME_OPTIONS).name,
        *(
            f"toy_mcmc_check_{datatype}.{ext}"
            for datatype in MCMC_DATATYPES
            for ext in ("npy", "json")
        ),
    ]
)


class ShipRun(NamedTuple):
    """The written files of the pipeline, the observation, and the MCMC run."""

    directory: Path
    root: Path
    w_path: Path
    mcmc: dict[str, Path]


@pytest.fixture(scope="module")
def ship_run(tmp_path_factory: pytest.TempPathFactory) -> ShipRun:
    """Run every stage, manufacture, and an MCMC run of the toy factory through `cli.run`."""
    root = tmp_path_factory.mktemp("ship")
    save_dir = root / "out"
    argv = ["all", "--save-dir", str(save_dir), "--n-processes", "2", "--allow-dirty"]
    assert cli.run(SPEC, argv) == 0
    w_path = root / "w.npy"
    np.save(w_path, W_TRUE)
    config = write_mcmc_config(root, MCMC_CONFIG, "check.toml", "toy_observation.npy")
    argv = ["manufacture", "--config", str(config), "--allow-dirty"]
    assert cli.run(SPEC, argv) == 0
    argv = ["mcmc", "--config", str(config), "--save-dir", str(save_dir)]
    assert cli.run(SPEC, [*argv, "--allow-dirty"]) == 0
    return ShipRun(save_dir / "toy", root, w_path, mcmc_paths(SPEC, "check", save_dir))


def load(run: ShipRun, name: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the array and the sidecar of a file in the factory directory."""
    path = run.directory / name
    return np.load(path), read_sidecar(path)


def test_file_names(ship_run: ShipRun) -> None:
    """Check every file name of the stages, the manifest, and the MCMC run."""
    names = sorted(p.name for p in ship_run.directory.iterdir())
    assert names == FILE_NAMES
    assert re.fullmatch(
        r"toy_test_N4_states_[0-9a-f]{8}\.npy", file_name("states", "test")
    )


@pytest.mark.parametrize(("split", "n"), list(SPLITS.items()))
def test_params_columns_and_summary(ship_run: ShipRun, split: str, n: int) -> None:
    """Check the flat params and one column entry and summary entry per variable."""
    prior_params, sidecar = load(ship_run, file_name("prior_params", split))
    artifact = sidecar["artifact"]
    assert prior_params.shape == (n, 7)
    assert artifact["columns"] == [v.record() for v in TOY_SPEC.prior.parameters]
    assert [column_shape(c) for c in artifact["columns"]] == [(), (2, 3)]
    summary = artifact["summary"]
    for key in ("mean", "std", "min", "max", "count_nan"):
        assert len(summary[key]) == 2, key
    # w pools its six elements
    np.testing.assert_allclose(
        summary["mean"][1], prior_params[:, 1:].mean(), rtol=1e-6
    )


@pytest.mark.parametrize(("split", "n"), list(SPLITS.items()))
def test_states_are_the_model_output(ship_run: ShipRun, split: str, n: int) -> None:
    """Check states `(rows, 1, 20)` that reshape exactly to the model output."""
    prior_params, _ = load(ship_run, file_name("prior_params", split))
    states, sidecar = load(ship_run, file_name("states", split))
    columns = sidecar["artifact"]["columns"]
    assert states.shape == (n, 1, 20)
    assert columns == [v.record() for v in TOY_SPEC.model.states]
    assert column_shape(columns[0]) == (4, 5)
    params = TOY_SPEC.map_to_model_params(prior_params)
    for i in range(n):
        expected = ToyModel().simulate(params[i], np.random.default_rng())
        np.testing.assert_array_equal(
            states[i].reshape(1, 4, 5), expected.astype(np.float32)
        )


@pytest.mark.parametrize(("split", "n"), list(SPLITS.items()))
def test_stats_see_the_grid(ship_run: ShipRun, split: str, n: int) -> None:
    """Check that the statistics got shaped states: their slope along q equals a."""
    prior_params, _ = load(ship_run, file_name("prior_params", split))
    stats, sidecar = load(ship_run, file_name("stats", split))
    assert stats.shape == (n, 2)
    assert sidecar["artifact"]["columns"] == [
        {"name": name, "grid": {"axes": []}} for name in ToyStatistics().names
    ]
    np.testing.assert_allclose(stats[:, 1], prior_params[:, 0], rtol=1e-5)


def test_axis_files_hold_the_points(ship_run: ShipRun) -> None:
    """Check that each axis file holds the grid points bit for bit, as float64."""
    for axis in ("q", "x"):
        points, sidecar = load(ship_run, f"toy_{axis}_{TAG}.npy")
        assert points.dtype == np.float64
        assert points.tobytes() == TOY_GRID.points(axis).tobytes()
        assert sidecar["artifact"]["columns"] == []
        assert sidecar["spec_view"] == axis_view(TOY_GRID).record()


def test_manifest_scales_per_variable(ship_run: ShipRun) -> None:
    """Check one add and mult per variable for params and per state for states."""
    name = manifest_path(TOY_SPEC, NAME_OPTIONS).name
    manifest = json.loads((ship_run.directory / name).read_text())
    scales = manifest["scales"]
    assert scales["prior_params"]["columns"] == ["a", "w"]
    assert (
        len(scales["prior_params"]["add"]) == len(scales["prior_params"]["mult"]) == 2
    )
    assert scales["states"]["columns"] == ["u"]
    assert len(scales["states"]["add"]) == len(scales["states"]["mult"]) == 1
    assert manifest["spec_view"]["fields"]["model"]["grid"] == TOY_GRID.record()
    axes = manifest["artifacts"]["axes"]
    assert [(entry["axis"], entry["file"]) for entry in axes] == [
        ("i0", f"toy_i0_{W_TAG}.npy"),
        ("i1", f"toy_i1_{W_TAG}.npy"),
        ("q", f"toy_q_{TAG}.npy"),
        ("x", f"toy_x_{TAG}.npy"),
    ]


def test_observation_and_mcmc_files_on_the_subgrid(ship_run: ShipRun) -> None:
    """Check the observation, its axis files, the chain, and true_prior_params from a file."""
    observed = TOY_GRID.subgrid({"x": 2})
    assert observed.shape == (4, 3)
    observation_path = ship_run.root / "toy_observation.npy"
    for axis in ("q", "x"):
        points = np.load(observation_path.with_name(f"toy_observation_{axis}.npy"))
        assert points.tobytes() == observed.points(axis).tobytes()
    observation = np.load(observation_path)
    assert observation.shape == (1, 1, 12)
    sidecar = read_sidecar(observation_path)
    columns = sidecar["artifact"]["columns"]
    assert [c["name"] for c in columns] == ["u"]
    assert columns[0]["grid"] == observed.record()
    assert column_shape(columns[0]) == (4, 3)
    w_entry = {"file": str(ship_run.w_path), "sha256": sha256_file(ship_run.w_path)}
    assert sidecar["manufacture"]["true_prior_params"] == {"a": 1.1, "w": w_entry}

    # the chain and its references to the data
    paths = ship_run.mcmc
    assert list(paths) == list(MCMC_DATATYPES)
    chain = np.load(paths["chain"])
    assert chain.shape == (20, 14, 7)
    sidecar = read_sidecar(paths["chain"])
    assert sidecar["artifact"]["columns"] == [
        v.record() for v in TOY_SPEC.prior.parameters
    ]
    assert [Path(e["file"]).name for e in sidecar["activity"]["inputs"]] == [
        "toy_observation.npy",
        "toy_observation_q.npy",
        "toy_observation_x.npy",
    ]
    operator = sidecar["spec_view"]["fields"]["likelihood"]["operator"]
    assert (operator["state_names"], operator["strides"]) == (["u"], [["x", 2]])
