"""Shared helpers for the tests that are not fixtures."""

import numpy as np

from scientific_data_factory.prior import Prior
from scientific_data_factory.subsets import DatasetSlice


def dataset_slice(
    prior: Prior,
    params: np.ndarray | list[list[float]],
    subset: str = "train",
    n_state_vars: int = 1,
    n_timesteps: int = 1,
) -> DatasetSlice:
    """Build a dataset slice with the given parameter rows and zero states.

    Args:
        prior: Prior of the slice.
        params: Parameters of shape ``(n, n_params)``, one row per sample.
        subset: Subset name.
        n_state_vars: Number of state variables of the zero states.
        n_timesteps: Number of time points of the zero states.

    Returns:
        Slice with one replica, states of shape
        ``(n, 1, n_state_vars, n_timesteps)``, timesteps ``0, 1, ...``, and no
        statistics.
    """
    params = np.asarray(params, dtype=np.float64)
    n = len(params)
    return DatasetSlice(
        subset=subset,
        n_replicas=1,
        params=params,
        states=np.zeros((n, 1, n_state_vars, n_timesteps)),
        stats=None,
        timesteps=np.arange(float(n_timesteps)),
        prior=prior,
    )
