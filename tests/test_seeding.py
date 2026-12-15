# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for reproducible seeding, run through the CLI with the real factories."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scientific_data_factory import cli
from scientific_data_factory.seeding import (
    FINALIZE_STAGE,
    PARAMS_STAGE,
    POSTERIOR_STAGE,
    STATES_STAGE,
    rng_for,
)

N_SAMPLES = 4
NT = 50


def run_ar1(
    save_dir: Path, split: str = "test", seed: int = 0, n_replicas: int = 1
) -> tuple[Path, Path]:
    """Run `ar1 all` for one split and return the paths of its files.

    Args:
        save_dir: Save directory of the run.
        split: Split name.
        seed: Base seed.
        n_replicas: Replicas per sample.

    Returns:
        The paths of the `params` and `states` files.
    """
    splits = f"test={N_SAMPLES},train={N_SAMPLES}"
    opts = ["--split", split, "--splits", splits, "--nt", str(NT)]
    opts += ["--seed", str(seed), "--n-replicas", str(n_replicas)]
    assert cli.main(["ar1", "all", *opts, "--save-dir", str(save_dir)]) == 0
    stem = f"ar1_{split}_N{N_SAMPLES}" + (f"_R{n_replicas}" if n_replicas > 1 else "")
    directory = save_dir / "ar1"
    (params,) = directory.glob(f"{stem}_prior_params_*.npy")
    (states,) = directory.glob(f"{stem}_states_*.npy")
    return params, states


def load_ar1(paths: tuple[Path, Path]) -> tuple[np.ndarray, np.ndarray]:
    """Load the `params` and `states` arrays of an `ar1` run.

    Args:
        paths: The paths returned by `run_ar1`.

    Returns:
        The `params` and `states` arrays.
    """
    params_file, states_file = paths
    return (
        np.load(params_file, allow_pickle=False),
        np.load(states_file, allow_pickle=False),
    )


def test_same_seed_is_bitwise_equal(tmp_path: Path) -> None:
    """Check that two runs with the same seed give bitwise-equal files."""
    files_a = run_ar1(tmp_path / "a")
    files_b = run_ar1(tmp_path / "b")
    for file_a, file_b in zip(files_a, files_b):
        assert file_a.read_bytes() == file_b.read_bytes()


@pytest.mark.parametrize(
    "kwargs", [{"split": "train"}, {"seed": 1}], ids=["split", "seed"]
)
def test_variant_differs(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    """Check that another split or another --seed gives different rows."""
    params_a, states_a = load_ar1(run_ar1(tmp_path / "a"))
    params_b, states_b = load_ar1(run_ar1(tmp_path / "b", **kwargs))
    assert not np.array_equal(params_a, params_b)
    assert not np.array_equal(states_a, states_b)


def test_replicas(tmp_path: Path) -> None:
    """Check params rows and replica 0 against R1, and that replicas differ."""
    params_r1, states_r1 = load_ar1(run_ar1(tmp_path / "r1", n_replicas=1))
    params_r3, states_r3 = load_ar1(run_ar1(tmp_path / "r3", n_replicas=3))
    assert params_r3.shape == (3 * N_SAMPLES, 2)
    assert states_r3.shape == (3 * N_SAMPLES, 1, NT)
    np.testing.assert_array_equal(params_r3[::3], params_r1)
    for j in range(N_SAMPLES):
        np.testing.assert_array_equal(states_r3[3 * j], states_r1[j])
        rows = [states_r3[3 * j + k] for k in range(3)]
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            assert not np.array_equal(rows[a], rows[b])


def test_lorenz_params_positive(tmp_path: Path) -> None:
    """Check that lorenz63 runs and saves only positive parameter rows (T1)."""
    argv = ["lorenz63", "all", "--splits", "check=3", "--nt", "40"]
    assert cli.main([*argv, "--save-dir", str(tmp_path)]) == 0
    (path,) = (tmp_path / "lorenz63").glob("lorenz63_check_N3_prior_params_*.npy")
    params = np.load(path, allow_pickle=False)
    assert params.shape == (3, 3)
    assert np.all(params > 0)


def test_posterior_stage_differs_from_other_stages() -> None:
    """Check that the posterior stage gives a stream unlike the other stages."""
    others = (PARAMS_STAGE, STATES_STAGE, FINALIZE_STAGE)
    draw = rng_for(0, "test", POSTERIOR_STAGE).random(5)
    for stage in others:
        assert not np.array_equal(draw, rng_for(0, "test", stage).random(5))
