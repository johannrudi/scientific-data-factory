# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests that freeze the file names and values of the stages and of an MCMC observation.

The values were generated before parameters and states were generalized to
shaped variables on grids (plan 2026.005) and guard that the time series
factories keep their file names and values. The states values are frozen in
`test_states_baseline.py`; this file freezes the names of all files, the
`params`, `timesteps`, and `stats` values, and for `fhn` the observed
time points, the observation, and the log posterior of a short MCMC config.
"""

import dataclasses
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
import scipy

from helpers import OBSERVATION_FILE, with_nt, write_mcmc_config
from scientific_data_factory.config import load_config
from scientific_data_factory.factories import FACTORIES
from scientific_data_factory.factories.fhn.factory import SPEC as FHN_SPEC
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.likelihoods import (
    AdditiveNoiseLikelihood,
    ObservationOperator,
)
from scientific_data_factory.manufacture import (
    Observation,
    execute_manufacture,
    prepare_manufacture,
)
from scientific_data_factory.mcmc import McmcRun, mcmc_paths, prepare_mcmc
from scientific_data_factory.stages import (
    ExecOptions,
    generate_params,
    generate_states,
    generate_stats,
)

SPLIT = "test"
N_SAMPLES = 4
# use 100 time points, so the fhn statistics are finite
NT = 100
N_REPLICAS = {"ar1": 2, "fhn": 1, "lorenz63": 1}
PARAMS_ROWS = (0, 3)
STATS_ROWS = (0, 3)
TIME_INDICES = (0, 1, 50, 99)
OBS_INDICES = (0, 10, 33, 50, 66)
RUN_NAME = "check"
# use stride 3, so that recomputing the observed points from dt * stride
# changes their last bits, while stride 10 gives the same 2.0 * k
FHN_LIKELIHOOD = FHN_SPEC.likelihood
assert isinstance(FHN_LIKELIHOOD, AdditiveNoiseLikelihood), (
    f"expected an AdditiveNoiseLikelihood, got {FHN_LIKELIHOOD}"
)
BASELINE_LIKELIHOOD = dataclasses.replace(
    FHN_LIKELIHOOD, operator=ObservationOperator(("x",), (("timesteps", 3),))
)
BASELINE_SPEC = dataclasses.replace(FHN_SPEC, likelihood=BASELINE_LIKELIHOOD)
# the tolerances of the observation before plan 2026.013
MCMC_CONFIG = f"""\
[spec]
nt = 200
dt = 0.2
observation_file = "{OBSERVATION_FILE}"

[manufacture]
true_prior_params = {{ alpha = 0.7, beta = 0.8 }}
noise_level = 0.05
seed = 0

[manufacture.spec]
rtol = 1e-8
atol = 1e-10

[mcmc]
n_steps = 20
seed = 1

[mcmc.sampler]
name = "emcee"
n_walkers = 4
move = "de"
"""
LOGPOST_SAMPLED_PARAMS = ((0.7, 0.8), (0.5, 0.6))

# freeze values generated with SciPy 1.17.1 and NumPy 2.4.6; regenerate them with
# `uv run python tests/test_outputs_baseline.py` on the code before plan 2026.005;
# float32 values are frozen as their float64 conversion
# the file names follow plan 2026.012: the split's tags and the view hash, so a
# change of a recorded spec field, or of its module path, changes them; the
# hashes were regenerated for the view key `scope` of plan 2026.013, and the
# lorenz63 states hash for its initial state parameters and `t_spinup` of plan
# 2026.014
FROZEN_FILE_NAMES: dict[str, list[str]] = {
    "ar1": [
        "ar1_test_N4_R2_prior_params_ad87f9f8.json",
        "ar1_test_N4_R2_prior_params_ad87f9f8.npy",
        "ar1_test_N4_R2_states_209bbef4.json",
        "ar1_test_N4_R2_states_209bbef4.npy",
        "ar1_timesteps_40407dce.json",
        "ar1_timesteps_40407dce.npy",
    ],
    "fhn": [
        "fhn_test_N4_prior_params_d4251f2c.json",
        "fhn_test_N4_prior_params_d4251f2c.npy",
        "fhn_test_N4_states_b316d1ac.json",
        "fhn_test_N4_states_b316d1ac.npy",
        "fhn_test_N4_stats_3f47122e.json",
        "fhn_test_N4_stats_3f47122e.npy",
        "fhn_timesteps_40407dce.json",
        "fhn_timesteps_40407dce.npy",
    ],
    "lorenz63": [
        "lorenz63_test_N4_prior_params_8638dabe.json",
        "lorenz63_test_N4_prior_params_8638dabe.npy",
        "lorenz63_test_N4_states_4cae7081.json",
        "lorenz63_test_N4_states_4cae7081.npy",
        "lorenz63_timesteps_a37e6f55.json",
        "lorenz63_timesteps_a37e6f55.npy",
    ],
}
FROZEN_PARAMS: dict[str, dict[int, list[float]]] = {
    "ar1": {
        0: [0.5831833481788635, 0.0748446062207222],
        3: [0.6836254000663757, 0.0781673714518547],
    },
    "fhn": {
        0: [0.30175238847732544, 0.7266948819160461],
        3: [0.40025070309638977, 0.11539804190397263],
    },
    "lorenz63": {
        0: [2.990999937057495, 32.0694694519043, 2.4046730995178223],
        3: [7.865485191345215, 23.019847869873047, 2.7202885150909424],
    },
}
FROZEN_TIMESTEPS: dict[str, dict[int, float]] = {
    "ar1": {0: 0.0, 1: 0.2, 50: 10.0, 99: 19.8},
    "fhn": {0: 0.0, 1: 0.2, 50: 10.0, 99: 19.8},
    "lorenz63": {0: 0.0, 1: 0.025, 50: 1.25, 99: 2.475},
}
FROZEN_STATS: dict[int, list[float]] = {
    0: [101.01010131835938, 2.0],
    3: [101.01010131835938, 3.0999999046325684],
}
FROZEN_MCMC_FILE_NAMES: list[str] = [
    "fhn_mcmc_check_logpost.npy",
    "fhn_mcmc_check_chain.npy",
]
FROZEN_OBS_TIMESTEPS: list[float] = [
    0.0,
    0.6000000000000001,
    1.2000000000000002,
    1.8,
    2.4000000000000004,
    3.0,
    3.6,
    4.2,
    4.800000000000001,
    5.4,
    6.0,
    6.6000000000000005,
    7.2,
    7.800000000000001,
    8.4,
    9.0,
    9.600000000000001,
    10.200000000000001,
    10.8,
    11.4,
    12.0,
    12.600000000000001,
    13.200000000000001,
    13.8,
    14.4,
    15.0,
    15.600000000000001,
    16.2,
    16.8,
    17.400000000000002,
    18.0,
    18.6,
    19.200000000000003,
    19.8,
    20.400000000000002,
    21.0,
    21.6,
    22.200000000000003,
    22.8,
    23.400000000000002,
    24.0,
    24.6,
    25.200000000000003,
    25.8,
    26.400000000000002,
    27.0,
    27.6,
    28.200000000000003,
    28.8,
    29.400000000000002,
    30.0,
    30.6,
    31.200000000000003,
    31.8,
    32.4,
    33.0,
    33.6,
    34.2,
    34.800000000000004,
    35.4,
    36.0,
    36.6,
    37.2,
    37.800000000000004,
    38.400000000000006,
    39.0,
    39.6,
]
FROZEN_OBS_VALUES: dict[int, list[float]] = {
    0: [0.04655788185990413],
    10: [1.4489650573356192],
    33: [0.9547994997177297],
    50: [1.3113811992767999],
    66: [1.6060672146046766],
}
FROZEN_LOGPOST: list[float] = [-33.77745906296615, -16010.0461341496]


class StagePaths(NamedTuple):
    """Paths written by the stages of one factory."""

    params: Path
    states: Path
    stats: Path | None


def run_stages(spec: FactorySpec, save_dir: Path) -> StagePaths:
    """Run the `params`, `states`, and `stats` stages of the baseline.

    Args:
        spec: Factory spec; its model runs on `NT` time points.
        save_dir: Root directory of the generated files.

    Returns:
        The path written by each stage; `stats` is `None` for a factory
        without statistics.
    """
    spec = with_nt(spec, NT).with_settings(
        {
            "splits": {SPLIT: N_SAMPLES},
            "n_replicas": N_REPLICAS[spec.name],
            "seed": 0,
        }
    )
    options = ExecOptions(save_dir)
    return StagePaths(
        params=generate_params(spec, SPLIT, options),
        states=generate_states(spec, SPLIT, options),
        stats=generate_stats(spec, SPLIT, options),
    )


def file_names(directory: Path) -> list[str]:
    """Return the sorted names of the files in a directory.

    Args:
        directory: Directory to list.

    Returns:
        The sorted file names, sidecars included.
    """
    return sorted(p.name for p in directory.iterdir())


def load_timesteps(paths: StagePaths, name: str) -> np.ndarray:
    """Load the `timesteps` file next to the `params` file of a factory.

    Args:
        paths: Paths written by the stages.
        name: Factory name.

    Returns:
        The time points.
    """
    (path,) = paths.params.parent.glob(f"{name}_timesteps_*.npy")
    return np.load(path)


class BaselineMcmc(NamedTuple):
    """The manufactured observation and the prepared run of the baseline config."""

    observation: Observation
    run: McmcRun


def prepare_fhn_mcmc(directory: Path) -> BaselineMcmc:
    """Write the baseline config, manufacture its observation, and prepare its run.

    The likelihood's `sigma` is the manufactured one, as before plan 2026.013.

    Args:
        directory: Directory of the config file and the observation.

    Returns:
        The observation and the prepared run with its log posterior.
    """
    path = write_mcmc_config(directory, MCMC_CONFIG, "baseline.toml")
    config = load_config(path, BASELINE_SPEC)
    manufacture_run = prepare_manufacture(BASELINE_SPEC, config)
    execute_manufacture(manufacture_run)
    observation = manufacture_run.observation
    likelihood = dataclasses.replace(
        BASELINE_LIKELIHOOD, sigma={"x": float(observation.sigma[0])}
    )
    spec = dataclasses.replace(BASELINE_SPEC, likelihood=likelihood)
    return BaselineMcmc(observation, prepare_mcmc(spec, config))


def log_posteriors(run: McmcRun) -> list[float]:
    """Evaluate the log posterior of a run at `LOGPOST_SAMPLED_PARAMS`.

    Args:
        run: Prepared run.

    Returns:
        One value per point.
    """
    return [run.log_posterior(np.array(p)) for p in LOGPOST_SAMPLED_PARAMS]


@pytest.fixture(scope="module")
def stage_paths(tmp_path_factory: pytest.TempPathFactory) -> dict[str, StagePaths]:
    """Run the stages of every baseline factory once."""
    save_dir = tmp_path_factory.mktemp("baseline")
    return {name: run_stages(FACTORIES[name], save_dir) for name in N_REPLICAS}


@pytest.fixture(scope="module")
def mcmc_run(tmp_path_factory: pytest.TempPathFactory) -> BaselineMcmc:
    """Manufacture and prepare the baseline `fhn` MCMC run once."""
    return prepare_fhn_mcmc(tmp_path_factory.mktemp("mcmc"))


@pytest.mark.parametrize("name", N_REPLICAS)
def test_file_names_match_frozen(name: str, stage_paths: dict[str, StagePaths]) -> None:
    """Check that the stages write exactly the frozen files, sidecars included."""
    directory = stage_paths[name].params.parent
    assert file_names(directory) == FROZEN_FILE_NAMES[name]


def test_stats_only_for_fhn(stage_paths: dict[str, StagePaths]) -> None:
    """Check that only `fhn` writes a `stats` file."""
    written = {name for name, paths in stage_paths.items() if paths.stats}
    assert written == {"fhn"}


@pytest.mark.parametrize("name", N_REPLICAS)
def test_params_match_frozen(name: str, stage_paths: dict[str, StagePaths]) -> None:
    """Check that rows 0 and 3 of the `params` file equal the frozen values exactly."""
    params = np.load(stage_paths[name].params)
    assert params.shape[0] == N_SAMPLES * N_REPLICAS[name]
    assert params.dtype == np.float32
    assert set(FROZEN_PARAMS[name]) == set(PARAMS_ROWS)
    for i, values in FROZEN_PARAMS[name].items():
        assert params[i].tolist() == values, f"row {i}"


@pytest.mark.parametrize("name", N_REPLICAS)
def test_timesteps_match_frozen(name: str, stage_paths: dict[str, StagePaths]) -> None:
    """Check that the float64 `timesteps` file equals the frozen values exactly."""
    timesteps = load_timesteps(stage_paths[name], name)
    assert timesteps.shape == (NT,)
    assert timesteps.dtype == np.float64
    assert set(FROZEN_TIMESTEPS[name]) == set(TIME_INDICES)
    for t, value in FROZEN_TIMESTEPS[name].items():
        assert timesteps[t] == value, f"time index {t}"


def test_stats_match_frozen(stage_paths: dict[str, StagePaths]) -> None:
    """Check that rows 0 and 3 of the `fhn` `stats` file equal the frozen values."""
    path = stage_paths["fhn"].stats
    assert path is not None
    stats = np.load(path)
    assert stats.shape[0] == N_SAMPLES
    assert set(FROZEN_STATS) == set(STATS_ROWS)
    for i, values in FROZEN_STATS.items():
        np.testing.assert_allclose(stats[i], values, rtol=1e-5, err_msg=f"row {i}")


def test_mcmc_file_names_match_frozen(tmp_path: Path) -> None:
    """Check that the `fhn` MCMC run names its files as frozen."""
    paths = mcmc_paths(FHN_SPEC, RUN_NAME, tmp_path)
    assert [p.name for p in paths.values()] == FROZEN_MCMC_FILE_NAMES


def test_observed_timesteps_match_frozen(mcmc_run: BaselineMcmc) -> None:
    """Check that the observed time points equal the frozen values bit for bit."""
    timesteps = mcmc_run.observation.grid.points("timesteps")
    assert timesteps.dtype == np.float64
    assert timesteps.tolist() == FROZEN_OBS_TIMESTEPS


def test_observation_matches_frozen(mcmc_run: BaselineMcmc) -> None:
    """Check that five values of the observation equal the frozen values."""
    data = mcmc_run.observation.data
    assert data.shape == (1, len(FROZEN_OBS_TIMESTEPS))
    assert set(FROZEN_OBS_VALUES) == set(OBS_INDICES)
    for t, values in FROZEN_OBS_VALUES.items():
        np.testing.assert_allclose(
            data[:, t], values, rtol=1e-5, err_msg=f"time index {t}"
        )


def test_log_posterior_matches_frozen(mcmc_run: BaselineMcmc) -> None:
    """Check that the log posterior at two points equals the frozen values."""
    assert len(FROZEN_LOGPOST) == len(LOGPOST_SAMPLED_PARAMS)
    # the posterior simulates on the model's whole grid since plan 2026.009, so
    # the solver ends at another time; the model's rtol=1e-6 bounds the change
    logpost = log_posteriors(mcmc_run.run)
    np.testing.assert_allclose(logpost, FROZEN_LOGPOST, rtol=1e-6)


def floats(values: np.ndarray) -> list[float]:
    """Convert an array to a flat list of Python floats.

    Args:
        values: Array of numbers.

    Returns:
        The values as float64 Python floats.
    """
    return [float(v) for v in values.reshape(-1)]


def print_frozen() -> None:
    """Print all constants of this file for pasting; the stage output goes to stderr."""
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(sys.stderr):
        root = Path(tmp)
        paths = {name: run_stages(FACTORIES[name], root) for name in N_REPLICAS}
        baseline = prepare_fhn_mcmc(root)
        names = {name: file_names(p.params.parent) for name, p in paths.items()}
        params = {name: np.load(p.params) for name, p in paths.items()}
        timesteps = {name: load_timesteps(p, name) for name, p in paths.items()}
        stats_path = paths["fhn"].stats
        assert stats_path is not None
        stats = np.load(stats_path)
        mcmc_names = [p.name for p in mcmc_paths(FHN_SPEC, RUN_NAME, root).values()]
        logpost = log_posteriors(baseline.run)
    print(f"# NumPy {np.__version__}, SciPy {scipy.__version__}")
    print("FROZEN_FILE_NAMES: dict[str, list[str]] = {")
    for name, listed in names.items():
        print(f"    {name!r}: {listed!r},")
    print("}")
    print("FROZEN_PARAMS: dict[str, dict[int, list[float]]] = {")
    for name, array in params.items():
        print(f"    {name!r}: {{")
        for i in PARAMS_ROWS:
            print(f"        {i}: {floats(array[i])!r},")
        print("    },")
    print("}")
    print("FROZEN_TIMESTEPS: dict[str, dict[int, float]] = {")
    for name, array in timesteps.items():
        entries = ", ".join(f"{t}: {float(array[t])!r}" for t in TIME_INDICES)
        print(f"    {name!r}: {{{entries}}},")
    print("}")
    print("FROZEN_STATS: dict[int, list[float]] = {")
    for i in STATS_ROWS:
        print(f"    {i}: {floats(stats[i])!r},")
    print("}")
    print(f"FROZEN_MCMC_FILE_NAMES: list[str] = {mcmc_names!r}")
    observed = baseline.observation.grid.points("timesteps")
    print(f"FROZEN_OBS_TIMESTEPS: list[float] = {floats(observed)!r}")
    print("FROZEN_OBS_VALUES: dict[int, list[float]] = {")
    for t in OBS_INDICES:
        print(f"    {t}: {floats(baseline.observation.data[:, t])!r},")
    print("}")
    print(f"FROZEN_LOGPOST: list[float] = {logpost!r}")


if __name__ == "__main__":
    print_frozen()
