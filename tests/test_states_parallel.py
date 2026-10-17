# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests that the ``states`` files do not depend on the process count.

The ship gate runs the real factories in spawned worker processes, which can
unpickle their package-level models. 38 rows in blocks of 6 rows end with a
short block.
"""

import pickle
import shutil
from pathlib import Path
from typing import Any

import pytest

from helpers import time_grid
from scientific_data_factory.factories import FACTORIES
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grid import TimeGrid
from scientific_data_factory.sidecar import read_sidecar
from scientific_data_factory.stages import RunConfig, generate_params, generate_states

N_ROWS = 38
BLOCK_ROWS = 6
NT = 50
N_REPLICAS_STOCHASTIC = 2
DETERMINISTIC = ("fhn", "lorenz63")
STOCHASTIC = [n for n, s in FACTORIES.items() if type(s.model).stochastic]
CASES = [(n, 1) for n in DETERMINISTIC] + [
    (n, N_REPLICAS_STOCHASTIC) for n in STOCHASTIC
]


def build_runconfig(
    spec: FactorySpec, n_replicas: int, save_dir: Path, n_processes: int
) -> RunConfig:
    """Return the run config of the tests, with ``N_ROWS`` rows.

    Args:
        spec: Factory spec.
        n_replicas: Replicas per sample, a divisor of ``N_ROWS``.
        save_dir: Root directory of the generated files.
        n_processes: Number of processes of the ``states`` stage.

    Returns:
        The run config of split ``check`` with a short time grid.
    """
    return RunConfig(
        split="check",
        n_samples=N_ROWS // n_replicas,
        n_replicas=n_replicas,
        grid=TimeGrid(Nt=NT, dt=time_grid(spec).dt),
        seed=0,
        save_dir=save_dir,
        block_rows=BLOCK_ROWS,
        n_processes=n_processes,
    )


def states_in_copy(
    spec: FactorySpec,
    n_replicas: int,
    params_dir: Path,
    save_dir: Path,
    n_processes: int,
) -> tuple[bytes, dict[str, Any]]:
    """Copy the params of a directory to another and run ``states`` there.

    Args:
        spec: Factory spec.
        n_replicas: Replicas per sample.
        params_dir: Root directory holding the ``params`` file and its sidecar.
        save_dir: New root directory of the run.
        n_processes: Number of processes of the ``states`` stage.

    Returns:
        The bytes of the ``states`` file and its sidecar.
    """
    shutil.copytree(params_dir, save_dir)
    path = generate_states(
        spec, build_runconfig(spec, n_replicas, save_dir, n_processes)
    )
    return path.read_bytes(), read_sidecar(path)


@pytest.mark.parametrize(("name", "n_replicas"), CASES)
def test_process_count_does_not_change_states(
    name: str, n_replicas: int, tmp_path: Path
) -> None:
    """Check that 1 and 2 processes give identical states bytes, summary, and sha256 (ship gate)."""
    spec = FACTORIES[name]
    params_dir = tmp_path / "params"
    generate_params(spec, build_runconfig(spec, n_replicas, params_dir, 1))
    bytes1, sidecar1 = states_in_copy(spec, n_replicas, params_dir, tmp_path / "1", 1)
    bytes2, sidecar2 = states_in_copy(spec, n_replicas, params_dir, tmp_path / "2", 2)
    assert bytes1 == bytes2
    assert sidecar1["summary"] == sidecar2["summary"]
    assert sidecar1["sha256"] == sidecar2["sha256"]


@pytest.mark.parametrize("name", list(FACTORIES))
def test_every_registered_model_pickles(name: str) -> None:
    """Check that the model of every registered factory pickles to an equal model."""
    model = FACTORIES[name].model
    assert pickle.loads(pickle.dumps(model)) == model
