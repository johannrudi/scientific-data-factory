# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Spike statistics of FitzHugh-Nagumo trajectories."""

from dataclasses import dataclass

import numpy as np

from scientific_data_factory.grid import Grid
from scientific_data_factory.statistics import Statistics


def compute_spike_indicator(
    state0: np.ndarray,
    threshold: float,
    delta_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the spike indicator of a voltage trace and its discrete gradient.

    Args:
        state0: Voltage trace, shape ``(Nt,)``.
        threshold: Voltage above which the indicator is 1.
        delta_threshold: Minimum peak-to-trough difference between two spike
            onsets; smaller spikes are removed.

    Returns:
        The indicator and its gradient, both of shape ``(Nt,)``.
    """
    # compute indicator for spikes
    indicator = np.empty_like(state0)
    indicator[state0 <= threshold] = 0.0
    indicator[state0 > threshold] = 1.0

    # compute the gradient of the indicator
    indicator_grad = np.zeros_like(indicator)
    indicator_grad[1:] = indicator[1:] - indicator[:-1]

    # extract indices with positive gradients
    idx_begin = np.where(0.0 < indicator_grad)[0]

    # eliminate spikes below delta threshold; append the length of the state to process
    # the last spike
    idx_begin = np.append(idx_begin, len(state0))
    for i in range(len(idx_begin) - 1):
        state_min = np.amin(state0[idx_begin[i] : idx_begin[i + 1]])
        state_max = np.amax(state0[idx_begin[i] : idx_begin[i + 1]])
        if state_max - state_min < delta_threshold:
            indicator[idx_begin[i] : idx_begin[i + 1]] = 0.0

    # re-compute gradient of indicator
    indicator_grad[1:] = indicator[1:] - indicator[:-1]
    return indicator, indicator_grad


def compute_spike_rate_and_duration(
    state0: np.ndarray,
    time_steps_ms: np.ndarray,
    threshold: float,
    delta_threshold: float,
) -> tuple[float, float | np.ndarray]:
    """Compute the spike rate and the mean spike duration of a voltage trace.

    Args:
        state0: Voltage trace, shape ``(Nt,)``.
        time_steps_ms: Time points in milliseconds, shape ``(Nt,)``.
        threshold: Voltage above which the indicator is 1.
        delta_threshold: Minimum peak-to-trough difference between two spike
            onsets.

    Returns:
        The spike rate in spikes per second (``NaN`` with fewer than two spikes)
        and the mean spike duration in milliseconds (``0.0`` without spikes);
        both are scalars, the duration is typed as ``np.trapezoid`` returns.
    """
    indicator, indicator_grad = compute_spike_indicator(
        state0, threshold, delta_threshold
    )
    n_spikes = np.count_nonzero(0.0 < indicator_grad)
    if 1 < n_spikes:
        spike_rate = float(n_spikes) / time_steps_ms[-1] * 1.0e3
    else:
        spike_rate = np.nan
    if 1 <= n_spikes:
        duration = np.trapezoid(indicator, time_steps_ms) / float(n_spikes)
    else:
        duration = 0.0
    return spike_rate, duration


@dataclass(frozen=True)
class SpikeStatistics(Statistics):
    """Spike rate and duration of the voltage ``x``.

    Attributes:
        threshold: Voltage above which a spike is detected.
        delta_threshold: Minimum peak-to-trough difference of a spike.
    """

    threshold: float = 1.5
    delta_threshold: float = 1.0

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the statistics, ``("spike_rate", "spike_duration")``."""
        return ("spike_rate", "spike_duration")

    def summarize(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Compute the spike statistics of one trajectory.

        Args:
            state: Trajectory of shape ``(2, nt)``; only ``state[0]`` is used.
            grid: Grid with the axis ``timesteps`` of time points in
                milliseconds, shape ``(nt,)``.

        Returns:
            Float64 array ``(spike_rate, spike_duration)`` of shape ``(2,)``.

        Raises:
            KeyError: If the grid has no axis ``timesteps``.
        """
        rate, duration = compute_spike_rate_and_duration(
            state[0], grid.points("timesteps"), self.threshold, self.delta_threshold
        )
        return np.array([rate, duration], dtype=np.float64)
