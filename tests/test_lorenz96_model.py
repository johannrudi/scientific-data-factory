# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the Lorenz-96 model."""

from dataclasses import replace

import numpy as np
import pytest

from scientific_data_factory.factories.lorenz96.model import X_INIT_DEFAULT, Lorenz96
from scientific_data_factory.grids import time_grid
from scientific_data_factory.variables import VariableLayout

GRID = time_grid(50, 0.05)
MODEL = Lorenz96(grid=GRID, t_spinup=0.0)


def model_params(forcing: float, x_init: np.ndarray) -> np.ndarray:
    """Return the full parameter vector of `MODEL`."""
    return VariableLayout(MODEL.parameters).flatten(
        {"forcing": forcing, "x_init": x_init}
    )


def test_rhs_matches_loop() -> None:
    """Check that the vectorized right-hand side equals the loop over sites."""
    x = np.random.default_rng(0).normal(size=40)
    expected = np.array(
        [(x[(k + 1) % 40] - x[k - 2]) * x[k - 1] - x[k] + 8.0 for k in range(40)]
    )
    np.testing.assert_allclose(MODEL.rhs(0.0, x, 8.0), expected, rtol=1e-14)


def test_simulate_starts_at_the_initial_state() -> None:
    """Check the shape and that the trajectory starts at `x_init` without spin-up."""
    y = MODEL.simulate(MODEL.default_model_params, np.random.default_rng(0))
    assert y.shape == (40, 50)
    np.testing.assert_array_equal(y[:, 0], X_INIT_DEFAULT)


def test_equilibrium_stays_put() -> None:
    """Check that the uniform state `x = forcing` is an equilibrium."""
    y = MODEL.simulate(model_params(8.0, np.full(40, 8.0)), np.random.default_rng(0))
    np.testing.assert_allclose(y, 8.0, rtol=1e-12)


def test_spinup_shifts_the_trajectory() -> None:
    """Check that a spin-up of k time steps shifts the trajectory by k points."""
    k = 10
    tight = replace(MODEL, rtol=1e-10, atol=1e-12)
    spun = replace(tight, t_spinup=k * 0.05)
    rng = np.random.default_rng(0)
    y = tight.simulate(tight.default_model_params, rng)
    y_spun = spun.simulate(spun.default_model_params, rng)
    np.testing.assert_allclose(y_spun[:, :-k], y[:, k:], rtol=1e-6, atol=1e-6)


def test_default_initial_state_needs_40_variables() -> None:
    """Check that other `n_vars` have no default initial state, and below 4 raise."""
    with pytest.raises(ValueError, match="does not broadcast"):
        Lorenz96(grid=GRID, n_vars=20)
    with pytest.raises(ValueError, match="at least 4"):
        Lorenz96(grid=GRID, n_vars=3)


def test_invalid_settings_raise() -> None:
    """Check that a negative t_spinup or a non-positive tolerance raises."""
    with pytest.raises(ValueError, match="t_spinup"):
        Lorenz96(grid=GRID, t_spinup=-1.0)
    with pytest.raises(ValueError, match="positive"):
        Lorenz96(grid=GRID, rtol=0.0)
