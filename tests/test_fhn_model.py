# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the FitzHugh-Nagumo model."""

from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from scientific_data_factory.factories.fhn.factory import SPEC
from scientific_data_factory.factories.fhn.model import FitzhughNagumo
from scientific_data_factory.grid import time_grid

GRID = time_grid(50, 0.2)
MODEL = replace(cast(FitzhughNagumo, SPEC.model), grid=GRID)
LOOSE_MODEL = replace(MODEL, rtol=1e-3, atol=1e-6)
INDICES = (0, 10, 25, 40, 49)

# frozen with SciPy 1.18.1; regenerate with ``uv run python tests/test_fhn_model.py``
FROZEN_LOOSE: dict[int, list[float]] = {
    0: [0.0, 0.0],
    10: [-1.3789687684553908, 1.0392828803525793],
    25: [1.8243253308667353, 0.5251363016090282],
    40: [1.2002029383673418, -0.29072324814577755],
    49: [0.8034334639242584, -0.3205735544129604],
}
FROZEN: dict[int, list[float]] = {
    0: [0.0, 0.0],
    10: [-1.3787045677946521, 1.0396587003634477],
    25: [1.8256494524614257, 0.5284801614052553],
    40: [1.201360119914631, -0.2902001325860405],
    49: [0.8086719256513077, -0.32171684529648015],
}


def nominal_trajectory(model: FitzhughNagumo) -> np.ndarray:
    """Simulate the model at the nominal parameters on the short grid.

    Args:
        model: Model to simulate.

    Returns:
        Trajectory of shape ``(2, *GRID.shape)``.
    """
    param = np.array(list(model.nominal.values()), dtype=np.float64)
    return model.simulate(param, np.random.default_rng(0))


def test_simulate_matches_frozen_trajectory() -> None:
    """Check that the nominal trajectory equals the frozen values."""
    y = nominal_trajectory(MODEL)
    for i in INDICES:
        np.testing.assert_allclose(y[:, i], FROZEN[i], rtol=1e-10)


def test_loose_tolerances_match_frozen_trajectory() -> None:
    """Check that the former loose tolerances still give the frozen loose values."""
    y = nominal_trajectory(LOOSE_MODEL)
    for i in INDICES:
        np.testing.assert_allclose(y[:, i], FROZEN_LOOSE[i], rtol=1e-10)


def test_tight_tolerances_change_little() -> None:
    """Check that tight tolerances give a close but not identical trajectory."""
    default = nominal_trajectory(MODEL)
    tight = nominal_trajectory(replace(MODEL, rtol=1e-8, atol=1e-10))
    assert not np.array_equal(default, tight)
    assert np.max(np.abs(default - tight)) / np.max(np.abs(tight)) < 5e-2


def test_nonpositive_tolerance_raises() -> None:
    """Check that a non-positive rtol or atol raises."""
    with pytest.raises(ValueError, match="positive"):
        FitzhughNagumo(rtol=0.0, grid=GRID)
    with pytest.raises(ValueError, match="positive"):
        FitzhughNagumo(atol=-1e-6, grid=GRID)


def print_frozen(name: str, traj: np.ndarray) -> None:
    """Print a frozen-values constant for pasting into this file.

    Args:
        name: Name of the constant.
        traj: Trajectory of shape ``(2, *GRID.shape)``.
    """
    print(f"{name}: dict[int, list[float]] = {{")
    for idx in INDICES:
        print(f"    {idx}: {[float(v) for v in traj[:, idx]]!r},")
    print("}")


if __name__ == "__main__":
    print_frozen("FROZEN_LOOSE", nominal_trajectory(LOOSE_MODEL))
    print_frozen("FROZEN", nominal_trajectory(MODEL))
