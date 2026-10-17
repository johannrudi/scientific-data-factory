# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests that freeze the output of the serial ``states`` stage.

The values were generated before the stage was parallelized and guard that the
output does not depend on how the rows are computed. The deterministic models
ignore the random generator, so the stochastic factories pin the generator key
``rng_for(seed, split, STATES_STAGE, i // n_replicas, i % n_replicas)``.
"""

import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from helpers import time_grid
from scientific_data_factory.factories import FACTORIES
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grid import TimeGrid
from scientific_data_factory.sidecar import read_sidecar
from scientific_data_factory.stages import RunConfig, generate_params, generate_states

N_SAMPLES = 4
BLOCK_ROWS = 3
N_REPLICAS_STOCHASTIC = 2
NT = 50
INDICES = (0, 10, 25, 40, 49)
DETERMINISTIC_ROWS = (0, 3)
STOCHASTIC_ROWS = (0, 1, 5, 7)
DETERMINISTIC = ("fhn", "lorenz63")
STOCHASTIC = [n for n, s in FACTORIES.items() if type(s.model).stochastic]

# freeze values generated with SciPy 1.18.1 and NumPy 2.5.3 and reproduced exactly
# with SciPy 1.17.1 and NumPy 2.4.6; regenerate them with
# ``uv run python tests/test_states_baseline.py`` on the serial code only;
# each entry maps (row, time index) to the values of the state variables
Frozen = dict[tuple[int, int], list[float]]
FROZEN_DETERMINISTIC: dict[str, Frozen] = {
    "fhn": {
        (0, 0): [0.0, 0.0],
        (0, 10): [-1.228983759880066, 1.2684394121170044],
        (0, 25): [1.9961862564086914, 1.012845516204834],
        (0, 40): [1.449697732925415, -0.1268838495016098],
        (0, 49): [0.2448287308216095, -0.57068932056427],
        (3, 0): [0.0, 0.0],
        (3, 10): [-1.361492395401001, 1.0749595165252686],
        (3, 25): [1.8300468921661377, 0.5422443747520447],
        (3, 40): [1.0844110250473022, -0.3749428391456604],
        (3, 49): [-1.4785815477371216, -0.15996120870113373],
    },
    "lorenz63": {
        (0, 0): [0.0, 1.0, 1.0],
        (0, 10): [2.004013776779175, 3.1555263996124268, 0.8508433699607849],
        (0, 25): [10.06558895111084, 9.650450706481934, 15.411369323730469],
        (0, 40): [2.1554603576660156, 1.889580488204956, 8.53888988494873],
        (0, 49): [3.101285457611084, 4.0841498374938965, 5.37225341796875],
        (3, 0): [0.0, 1.0, 1.0],
        (3, 10): [4.844240665435791, 8.813362121582031, 2.210677146911621],
        (3, 25): [0.8438301086425781, -2.9302268028259277, 21.9229736328125],
        (3, 40): [-9.093911170959473, -13.103453636169434, 14.156333923339844],
        (3, 49): [-9.166641235351562, -4.404208660125732, 27.377151489257812],
    },
}
FROZEN_SUMMARY_MEAN: dict[str, list[float]] = {
    "fhn": [0.334189501121291, 0.5584303444495891],
    "lorenz63": [1.916566712334752, 1.8299969208240512, 13.432001707553864],
}
FROZEN_STOCHASTIC: dict[str, Frozen] = {
    "ar1": {
        (0, 0): [0.06534983217716217],
        (0, 10): [0.2067907601594925],
        (0, 25): [0.055622976273298264],
        (0, 40): [-0.04259021580219269],
        (0, 49): [0.04805925115942955],
        (1, 0): [-0.24996334314346313],
        (1, 10): [-0.26910004019737244],
        (1, 25): [-0.25289276242256165],
        (1, 40): [0.22179386019706726],
        (1, 49): [-0.12237236648797989],
        (5, 0): [0.18444666266441345],
        (5, 10): [0.8087475895881653],
        (5, 25): [0.06793686002492905],
        (5, 40): [0.12001943588256836],
        (5, 49): [-0.01526834536343813],
        (7, 0): [-0.017560552805662155],
        (7, 10): [-0.5930843949317932],
        (7, 25): [0.0062886932864785194],
        (7, 40): [-0.6471264362335205],
        (7, 49): [-0.0812031701207161],
    },
}


def run_states(
    spec: FactorySpec, n_replicas: int, save_dir: Path
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the serial ``params`` and ``states`` stages of the baseline.

    Args:
        spec: Factory spec.
        n_replicas: Replicas per sample.
        save_dir: Root directory of the generated files.

    Returns:
        The states array of shape ``(N_SAMPLES * n_replicas, n_state_vars, NT)``
        and the sidecar of the ``states`` file.
    """
    runconfig = RunConfig(
        split="check",
        n_samples=N_SAMPLES,
        n_replicas=n_replicas,
        grid=TimeGrid(Nt=NT, dt=time_grid(spec).dt),
        seed=0,
        save_dir=save_dir,
        block_rows=BLOCK_ROWS,
    )
    generate_params(spec, runconfig)
    path = generate_states(spec, runconfig)
    return np.load(path), read_sidecar(path)


def pick(states: np.ndarray, rows: tuple[int, ...]) -> Frozen:
    """Pick rows and time indices of a states array.

    Args:
        states: States of shape ``(rows, n_state_vars, NT)``.
        rows: Rows to pick.

    Returns:
        The values of the state variables per ``(row, time index)``.
    """
    return {(i, t): [float(v) for v in states[i, :, t]] for i in rows for t in INDICES}


def assert_matches(states: np.ndarray, frozen: Frozen, rtol: float) -> None:
    """Check picked entries of a states array against frozen values.

    Args:
        states: States of shape ``(rows, n_state_vars, NT)``.
        frozen: Frozen values per ``(row, time index)``, from ``pick``.
        rtol: Relative tolerance.
    """
    assert frozen, "no frozen values"
    for (i, t), values in frozen.items():
        np.testing.assert_allclose(
            states[i, :, t], values, rtol=rtol, err_msg=f"row {i}, time index {t}"
        )


@pytest.mark.parametrize("name", DETERMINISTIC)
def test_deterministic_states_match_frozen(name: str, tmp_path: Path) -> None:
    """Check that the serial states of a deterministic model equal the frozen values."""
    states, _ = run_states(FACTORIES[name], 1, tmp_path)
    assert states.shape[0] == N_SAMPLES
    assert states.dtype == np.float32
    assert {i for i, _ in FROZEN_DETERMINISTIC[name]} == set(DETERMINISTIC_ROWS)
    assert_matches(states, FROZEN_DETERMINISTIC[name], rtol=1e-5)


@pytest.mark.parametrize("name", DETERMINISTIC)
def test_deterministic_summary_matches_frozen(name: str, tmp_path: Path) -> None:
    """Check that the sidecar summary means of the serial states equal the frozen means."""
    _, sidecar = run_states(FACTORIES[name], 1, tmp_path)
    assert name in FROZEN_SUMMARY_MEAN, f"no frozen summary for {name}"
    np.testing.assert_allclose(
        sidecar["summary"]["mean"], FROZEN_SUMMARY_MEAN[name], rtol=1e-5
    )


@pytest.mark.parametrize("name", STOCHASTIC)
def test_stochastic_states_match_frozen(name: str, tmp_path: Path) -> None:
    """Check that the serial states of a stochastic factory pin its generator key."""
    assert name in FROZEN_STOCHASTIC, f"stochastic factory {name!r} has no frozen entry"
    states, _ = run_states(FACTORIES[name], N_REPLICAS_STOCHASTIC, tmp_path)
    assert states.shape[0] == N_SAMPLES * N_REPLICAS_STOCHASTIC
    assert_matches(states, FROZEN_STOCHASTIC[name], rtol=1e-6)


def run_states_to_stderr(
    spec: FactorySpec, n_replicas: int, save_dir: Path
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run ``run_states`` with the stage output on stderr, so stdout holds only constants.

    Args:
        spec: Factory spec.
        n_replicas: Replicas per sample.
        save_dir: Root directory of the generated files.

    Returns:
        The result of ``run_states``.
    """
    with redirect_stdout(sys.stderr):
        return run_states(spec, n_replicas, save_dir)


def print_entries(frozen: Frozen, indent: str) -> None:
    """Print the entries of a frozen dict, one line each.

    Args:
        frozen: Frozen values per ``(row, time index)``.
        indent: Indentation of every line.
    """
    for key, values in frozen.items():
        print(f"{indent}{key!r}: {values!r},")


def print_frozen() -> None:
    """Print all constants of this file for pasting."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        means: dict[str, list[float]] = {}
        print("FROZEN_DETERMINISTIC: dict[str, Frozen] = {")
        for name in DETERMINISTIC:
            states, sidecar = run_states_to_stderr(FACTORIES[name], 1, root / name)
            means[name] = sidecar["summary"]["mean"]
            print(f"    {name!r}: {{")
            print_entries(pick(states, DETERMINISTIC_ROWS), "        ")
            print("    },")
        print("}")
        print("FROZEN_SUMMARY_MEAN: dict[str, list[float]] = {")
        for name, mean in means.items():
            print(f"    {name!r}: {mean!r},")
        print("}")
        print("FROZEN_STOCHASTIC: dict[str, Frozen] = {")
        for name in STOCHASTIC:
            states, _ = run_states_to_stderr(
                FACTORIES[name], N_REPLICAS_STOCHASTIC, root / name
            )
            print(f"    {name!r}: {{")
            print_entries(pick(states, STOCHASTIC_ROWS), "        ")
            print("    },")
        print("}")


if __name__ == "__main__":
    print_frozen()
