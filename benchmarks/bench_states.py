# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Benchmarks of the `states` stage for several process counts.

The benchmarks run only when asked for, because each takes seconds to tens of
seconds: `uv run pytest benchmarks`. `uv run pytest` collects `tests/`
only. Save a run with `--benchmark-autosave` and compare a later run with
`--benchmark-compare`; `--benchmark-compare-fail=mean:10%` fails on a
slowdown. Times depend on the machine, so compare runs of the same machine
only.
"""

import os
from pathlib import Path

import pytest
from pytest_benchmark.fixture import BenchmarkFixture

from scientific_data_factory.factories import FACTORIES
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.stages import (
    ExecOptions,
    generate_params,
    generate_states,
    n_rows,
)

N_SAMPLES = 32
ROUNDS = 2
FACTORY_NAMES = ("fhn", "lorenz63")
N_PROCESSES = (1, 4, 8)
SPLIT = "check"


def bench_spec(name: str) -> FactorySpec:
    """Return the spec of a factory with the split `check` of `N_SAMPLES` samples.

    Args:
        name: Factory name.

    Returns:
        The spec of the benchmarks.
    """
    return FACTORIES[name].with_settings({"splits": {SPLIT: N_SAMPLES}})


def build_options(save_dir: Path, n_processes: int) -> ExecOptions:
    """Return the execution options of the benchmarks.

    Args:
        save_dir: Root directory of the generated files.
        n_processes: Number of processes of the `states` stage.

    Returns:
        The options.
    """
    return ExecOptions(save_dir=save_dir, n_processes=n_processes)


@pytest.fixture(scope="module")
def params_dirs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Generate the `params` file of every benchmarked factory once.

    Args:
        tmp_path_factory: Factory of temporary directories.

    Returns:
        The root directory holding the `params` file, per factory name.
    """
    dirs = {}
    for name in FACTORY_NAMES:
        save_dir = tmp_path_factory.mktemp(name)
        generate_params(bench_spec(name), SPLIT, build_options(save_dir, 1))
        dirs[name] = save_dir
    return dirs


@pytest.mark.parametrize("n_processes", N_PROCESSES)
@pytest.mark.parametrize("name", FACTORY_NAMES)
def bench_states(
    benchmark: BenchmarkFixture,
    params_dirs: dict[str, Path],
    name: str,
    n_processes: int,
) -> None:
    """Time the `states` stage of a factory with a given number of processes."""
    if n_processes > (os.cpu_count() or 1):
        pytest.skip(f"{n_processes} processes need as many CPUs")
    spec = bench_spec(name)
    options = build_options(params_dirs[name], n_processes)
    benchmark.group = name
    benchmark.extra_info["n_rows"] = n_rows(spec, SPLIT)
    benchmark.pedantic(generate_states, args=(spec, SPLIT, options), rounds=ROUNDS)
