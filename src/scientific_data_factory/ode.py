"""ODE solving helper shared by the models."""

from collections.abc import Callable

import numpy as np
import scipy.integrate
from numpy.typing import ArrayLike


class SimulationError(RuntimeError):
    """Raised when an ODE solver fails."""


def solve_ode(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    y0: ArrayLike,
    timesteps: np.ndarray,
    method: str = "BDF",
) -> np.ndarray:
    """Integrate an ODE and evaluate it at the given time points.

    Args:
        rhs: Right-hand side ``f(t, y)``.
        y0: Initial state.
        timesteps: Increasing time points; the first and last bound the integration.
        method: Method name of ``scipy.integrate.solve_ivp``.

    Returns:
        The solution of shape ``(n_state_vars, len(timesteps))``.

    Raises:
        SimulationError: If the solver reports failure or the right-hand side
            returns non-finite values.
    """

    def checked_rhs(t: float, y: np.ndarray) -> np.ndarray:
        """Return ``rhs(t, y)`` unchanged, raising if it is not finite."""
        dy = rhs(t, y)
        if not np.all(np.isfinite(dy)):
            raise SimulationError(
                f"right-hand side returned non-finite values at t={t}"
            )
        return dy

    # check the rhs, since BDF fails on inf/NaN with a scipy ValueError
    sol = scipy.integrate.solve_ivp(
        checked_rhs, [timesteps[0], timesteps[-1]], y0, method=method, t_eval=timesteps
    )
    if not sol.success:
        raise SimulationError(sol.message)
    return sol.y
