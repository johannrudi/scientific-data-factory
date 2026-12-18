# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""ODE solving helper shared by the models."""

from collections.abc import Callable

import numpy as np
import scipy.integrate
from numpy.typing import ArrayLike


class SimulationError(RuntimeError):
    """Raised when an ODE solver fails."""


def solve_ode(
    rhs: Callable[..., np.ndarray],
    y0: ArrayLike,
    timesteps_eval: np.ndarray,
    method: str = "BDF",
    t_spinup: float = 0.0,
    rtol: float = 1e-3,
    atol: float = 1e-6,
    args: tuple[object, ...] = (),
) -> np.ndarray:
    """Integrate an ODE and evaluate it at the given time points.

    Wrapper for `scipy.integrate.solve_ivp` with error checking. The
    integration starts at the initial state `t_spinup` time units before the
    first time point; the states of this spin-up are not returned.

    Args:
        rhs: Right-hand side `f(t, y, *args)`, wrapped into a function checking
            for NaN's and Inf's, `fun` of `scipy.integrate.solve_ivp`.
        y0: Initial state, `y0` of `scipy.integrate.solve_ivp`.
        timesteps_eval: Increasing time points, `t_eval` of
            `scipy.integrate.solve_ivp`; the last one ends the integration.
        method: Method name of `scipy.integrate.solve_ivp`.
        t_spinup: Time of the spin-up, at least 0.
        rtol: Relative tolerance, `rtol` of `scipy.integrate.solve_ivp`.
        atol: Absolute tolerance, `atol` of `scipy.integrate.solve_ivp`.
        args: Extra arguments of `rhs`, passed after `t` and `y`, like `args` of
            `scipy.integrate.solve_ivp`.

    Returns:
        The solution of shape `(n_state_vars, len(timesteps_eval))`.

    Raises:
        ValueError: If `t_spinup` is negative.
        SimulationError: If the solver reports failure or the right-hand side
            returns non-finite values.
    """
    # reject a negative spin-up, which would start inside the time points
    if not t_spinup >= 0:
        raise ValueError(f"t_spinup must be at least 0, got {t_spinup}")

    def checked_rhs(t: float, y: np.ndarray) -> np.ndarray:
        """Return `rhs(t, y, *args)` unchanged, raising if it is not finite."""
        dy = rhs(t, y, *args)
        if not np.all(np.isfinite(dy)):
            raise SimulationError(
                f"right-hand side returned non-finite values at t={t}"
            )
        return dy

    # check the rhs, since BDF fails on inf/NaN with a scipy ValueError
    sol = scipy.integrate.solve_ivp(
        fun=checked_rhs,
        t_span=[timesteps_eval[0] - t_spinup, timesteps_eval[-1]],
        y0=y0,
        method=method,
        t_eval=timesteps_eval,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise SimulationError(sol.message)
    return sol.y
