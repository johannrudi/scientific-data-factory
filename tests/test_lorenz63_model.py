# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the Lorenz-63 model."""

from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from scientific_data_factory.factories.lorenz63.factory import SPEC
from scientific_data_factory.factories.lorenz63.model import Lorenz63
from scientific_data_factory.grids import time_grid

GRID = time_grid(50, 0.025)
MODEL = replace(cast(Lorenz63, SPEC.model), grid=GRID)
LOOSE_MODEL = replace(MODEL, rtol=1e-3, atol=1e-6)
INDICES = (0, 10, 25, 40, 49)

# frozen with SciPy 1.18.1; regenerate with `uv run python tests/test_lorenz63_model.py`
FROZEN_LOOSE: dict[int, list[float]] = {
    0: [0.0, 1.0, 1.0],
    10: [5.244852195527257, 11.152895822051711, 2.8206826846763846],
    25: [-3.083344761921759, -8.462878978560447, 28.621733911314077],
    40: [-9.655370178478218, -9.649858678936539, 28.53639760286223],
    49: [-7.549352476968082, -6.7453437466710415, 26.960749707858874],
}
FROZEN: dict[int, list[float]] = {
    0: [0.0, 1.0, 1.0],
    10: [5.241900206356518, 11.1496824986195, 2.81144539893273],
    25: [-3.0214172794503056, -8.389561834356062, 28.540519674106022],
    40: [-9.707665463997001, -9.690100309555175, 28.615703735945154],
    49: [-7.503331945857999, -6.658432035864055, 26.959800588668514],
}


def default_trajectory(model: Lorenz63) -> np.ndarray:
    """Simulate the model at its default params on the short grid.

    Args:
        model: Model to simulate.

    Returns:
        Trajectory of shape `(3, *GRID.shape)`.
    """
    return model.simulate(model.default_model_params, np.random.default_rng(0))


def test_simulate_matches_frozen_trajectory() -> None:
    """Check that the default trajectory equals the frozen values."""
    y = default_trajectory(MODEL)
    for i in INDICES:
        np.testing.assert_allclose(y[:, i], FROZEN[i], rtol=1e-10)


def test_loose_tolerances_match_frozen_trajectory() -> None:
    """Check that the former loose tolerances still give the frozen loose values."""
    y = default_trajectory(LOOSE_MODEL)
    for i in INDICES:
        np.testing.assert_allclose(y[:, i], FROZEN_LOOSE[i], rtol=1e-10)


def test_tight_tolerances_change_little() -> None:
    """Check that tight tolerances give a close but not identical trajectory."""
    default = default_trajectory(MODEL)
    tight = default_trajectory(replace(MODEL, rtol=1e-8, atol=1e-10))
    assert not np.array_equal(default, tight)
    assert np.max(np.abs(default - tight)) / np.max(np.abs(tight)) < 5e-2


def test_nonpositive_tolerance_raises() -> None:
    """Check that a non-positive rtol or atol raises."""
    with pytest.raises(ValueError, match="positive"):
        Lorenz63(rtol=0.0, grid=GRID)
    with pytest.raises(ValueError, match="positive"):
        Lorenz63(atol=-1e-6, grid=GRID)


def test_negative_spinup_raises() -> None:
    """Check that a negative t_spinup raises."""
    with pytest.raises(ValueError, match="t_spinup"):
        Lorenz63(t_spinup=-1.0, grid=GRID)


def test_parameters_valid_checks_coefficients_by_name() -> None:
    """Check that only sigma, rho, beta must be positive, not the initial state."""
    rows = np.array(
        [
            [10.0, 28.0, 8.0 / 3.0, 0.0, -1.0, 0.0],
            [10.0, -1.0, 8.0 / 3.0, 0.0, 1.0, 1.0],
            [10.0, 28.0, 0.0, 0.0, 1.0, 1.0],
        ]
    )
    assert Lorenz63.parameters_valid(rows).tolist() == [True, False, False]


def test_initial_state_is_a_parameter() -> None:
    """Check that the trajectory starts at the initial state of the parameters."""
    model_params = np.array([10.0, 28.0, 8.0 / 3.0, 1.0, -2.0, 3.0])
    y = MODEL.simulate(model_params, np.random.default_rng(0))
    np.testing.assert_allclose(y[:, 0], [1.0, -2.0, 3.0])


def test_spinup_shifts_the_trajectory() -> None:
    """Check that a spin-up of k time steps shifts the trajectory by k points."""
    k = 10
    tight = replace(MODEL, rtol=1e-10, atol=1e-12)
    spun = replace(tight, t_spinup=k * 0.025)
    y = default_trajectory(tight)
    y_spun = default_trajectory(spun)
    np.testing.assert_allclose(y_spun[:, :-k], y[:, k:], rtol=1e-6, atol=1e-6)


def print_frozen(name: str, traj: np.ndarray) -> None:
    """Print a frozen-values constant for pasting into this file.

    Args:
        name: Name of the constant.
        traj: Trajectory of shape `(3, *GRID.shape)`.
    """
    print(f"{name}: dict[int, list[float]] = {{")
    for idx in INDICES:
        print(f"    {idx}: {[float(v) for v in traj[:, idx]]!r},")
    print("}")


if __name__ == "__main__":
    print_frozen("FROZEN_LOOSE", default_trajectory(LOOSE_MODEL))
    print_frozen("FROZEN", default_trajectory(MODEL))
