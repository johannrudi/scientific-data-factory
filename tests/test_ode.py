# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the ODE solving helper."""

import numpy as np
import pytest

from scientific_data_factory.ode import SimulationError, solve_ode

TIMESTEPS = np.linspace(0.0, 5.0, 20)


def test_nan_rhs_raises_simulation_error() -> None:
    """Check that a NaN right-hand side under BDF raises SimulationError."""
    with pytest.raises(SimulationError, match="non-finite"):
        solve_ode(lambda t, y: np.full_like(y, np.nan), [1.0], TIMESTEPS, "BDF")


def test_finite_rhs_solves() -> None:
    """Check that a finite right-hand side gives the decaying solution."""
    y = solve_ode(lambda t, y: -y, [1.0], TIMESTEPS)
    assert y.shape == (1, 20)
    np.testing.assert_allclose(y[0], np.exp(-TIMESTEPS), rtol=1e-2)


def decay(t: float, y: np.ndarray, rate: float, offset: float) -> np.ndarray:
    """Return the decay `-rate * (y - offset)`, a right-hand side with `args`."""
    return -rate * (y - offset)


def test_args_are_passed_to_rhs() -> None:
    """Check that `args` follow `t` and `y` in the right-hand side."""
    y = solve_ode(decay, [1.0], TIMESTEPS, args=(2.0, 0.5))
    exact = 0.5 + 0.5 * np.exp(-2.0 * TIMESTEPS)
    np.testing.assert_allclose(y[0], exact, rtol=1e-2)


def test_tolerances_are_passed() -> None:
    """Check that a tighter rtol brings the solution closer to the exact one."""
    exact = np.exp(-TIMESTEPS)
    loose = solve_ode(lambda t, y: -y, [1.0], TIMESTEPS, rtol=1e-3, atol=1e-6)
    tight = solve_ode(lambda t, y: -y, [1.0], TIMESTEPS, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(tight[0] - exact)) < np.max(np.abs(loose[0] - exact))


def test_spinup_starts_before_the_time_points() -> None:
    """Check that the integration starts `t_spinup` before the first time point."""
    y = solve_ode(
        lambda t, y: -y, [1.0], TIMESTEPS, rtol=1e-10, atol=1e-12, t_spinup=2.0
    )
    assert y.shape == (1, 20)
    np.testing.assert_allclose(y[0], np.exp(-2.0 - TIMESTEPS), rtol=1e-6)


def test_negative_spinup_raises() -> None:
    """Check that a negative `t_spinup` raises ValueError."""
    with pytest.raises(ValueError, match="t_spinup"):
        solve_ode(lambda t, y: -y, [1.0], TIMESTEPS, t_spinup=-1.0)
