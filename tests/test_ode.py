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
