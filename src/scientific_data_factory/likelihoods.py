# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Likelihoods of a spec: the log density of its data given the model output.

A `Likelihood` is a component of `FactorySpec`. `posterior.LogPosterior`
calls `log_likelihood(state, model)` with the model output of one parameter
vector; the likelihood holds or loads its data itself, so manufactured and
real data look the same to it.
"""

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import ClassVar

import numpy as np

from scientific_data_factory.components import Component
from scientific_data_factory.grids import Grid
from scientific_data_factory.models import Model
from scientific_data_factory.noise import Noise

# --------------------------------------
# Likelihood Interface
# --------------------------------------


class Likelihood(Component):
    """Log density of the data of a spec given the output of its model."""

    @abstractmethod
    def check_model_output(self, model: Model) -> None:
        """Check that the model's states and grid provide what the likelihood reads.

        Runs at every spec construction, so it reads no files.

        Args:
            model: Model of the spec.

        Raises:
            ValueError: If the model output does not fit the likelihood.
        """

    @abstractmethod
    def log_likelihood(self, state: np.ndarray, model: Model) -> float:
        """Return the log-likelihood of the data up to a constant.

        Args:
            state: Model output of shape `(n_state_vars, *model.grid.shape)`.
            model: Model whose `states` and `grid` label `state`.

        Returns:
            The log-likelihood; `-inf` or a non-finite value means zero
            likelihood.
        """

    def check_data(self, model: Model) -> None:
        """Check the likelihood's data against the model output; nothing by default.

        Runs before sampling, so a missing or mismatched file fails early.

        Args:
            model: Model of the spec.
        """
        del model  # unused

    def data_files(self, model: Model) -> tuple[Path, ...]:
        """Return the files the likelihood reads; none by default.

        Args:
            model: Model of the spec.

        Returns:
            The paths, recorded with their sha256 in the sidecars of a run.
        """
        del model  # unused
        return ()


# --------------------------------------
# Observation Operator
# --------------------------------------


@dataclass(frozen=True)
class ObservationOperator:
    """Observed state variables and the stride per grid axis.

    Attributes:
        state_names: Names of the observed state variables, in output order.
        strides: `(axis, k)` pairs: every `k`-th point of that axis is
            observed; an axis not listed has stride 1. Pairs keep the operator
            hashable.
    """

    state_names: tuple[str, ...]
    strides: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        """Validate the state names and the strides.

        Raises:
            ValueError: If `state_names` is empty or has duplicates, an axis
                is listed twice in `strides`, or a stride is below 1.
        """
        object.__setattr__(self, "state_names", tuple(self.state_names))
        object.__setattr__(self, "strides", tuple(tuple(s) for s in self.strides))
        if not self.state_names:
            raise ValueError("state_names must not be empty")
        if len(set(self.state_names)) != len(self.state_names):
            raise ValueError(f"state_names has duplicates: {self.state_names}")
        axes = [axis for axis, _ in self.strides]
        if len(set(axes)) != len(axes):
            raise ValueError(f"strides lists an axis twice: {axes}")
        for axis, stride in self.strides:
            if stride < 1:
                raise ValueError(
                    f"stride of axis {axis!r} must be at least 1, got {stride}"
                )

    def observed_grid(self, model: Model) -> Grid:
        """Check the operator against a model and return the observed grid.

        Args:
            model: Model whose state names and grid are observed.

        Returns:
            The observed grid `model.grid.subgrid(dict(strides))`, its
            points copied bit for bit.

        Raises:
            ValueError: If a name is not a state variable of the model, a
                stride names an axis the grid does not have, or fewer than 2
                points remain.
        """
        grid = model.grid
        observed = grid.subgrid(dict(self.strides))
        if observed.n_points < 2:
            raise ValueError(
                f"the grid ({grid.describe()}) with strides {dict(self.strides)} "
                f"leaves {observed.n_points} observed point, need at least 2"
            )
        known = [v.name for v in model.states]
        unknown = [n for n in self.state_names if n not in known]
        if unknown:
            raise ValueError(f"unknown state names {unknown}; known: {known}")
        return observed

    def observe(self, model: Model, state: np.ndarray) -> np.ndarray:
        """Return the observed rows of a model output on the observed grid.

        Args:
            model: Model whose `states` label the rows of `state` and
                whose grid carries it.
            state: Model output of shape `(n_state_vars, *model.grid.shape)`.

        Returns:
            The rows for `state_names` at every `k`-th point per axis, the
            grid points flattened, shape `(n_obs_vars, n_obs_points)`.
        """
        names = [v.name for v in model.states]
        rows = [names.index(n) for n in self.state_names]
        strides = dict(self.strides)
        points = tuple(
            slice(None, None, strides.get(n, 1)) for n in model.grid.axis_names
        )
        data = np.asarray(state)[rows][(slice(None), *points)]
        return data.reshape(len(rows), -1)


# --------------------------------------
# Additive Noise Likelihood
# --------------------------------------


def observation_axis_path(observation_file: Path, axis: str) -> Path:
    """Return the path of the points file of an observed axis.

    Args:
        observation_file: Path of the observation.
        axis: Axis name.

    Returns:
        `<stem>_<axis>.npy` next to the observation.
    """
    return observation_file.with_name(f"{observation_file.stem}_{axis}.npy")


@dataclass(frozen=True)
class AdditiveNoiseLikelihood(Likelihood):
    """Likelihood of the model `y = H(state) + noise` with known `sigma`.

    The observation file holds float64 data of shape
    `(1, n_obs_vars, n_obs_points)`; next to it, `<stem>_<axis>.npy` holds the
    points of each observed axis. The data are read on first use in each
    process.

    Attributes:
        operator: Observed state variables and strides, `H`.
        noise: Noise model of the residual.
        sigma: Noise standard deviation by observed state name.
        observation_file: Path of the observation, relative to the working
            directory; a setting.
    """

    operator: ObservationOperator
    noise: Noise
    sigma: Mapping[str, float]
    observation_file: str
    setting_fields: ClassVar[tuple[str, ...]] = ("observation_file",)

    def __post_init__(self) -> None:
        """Validate `sigma` and `observation_file`.

        Raises:
            ValueError: If the keys of `sigma` differ from the observed state
                names, a value is not positive and finite, or
                `observation_file` is empty or no `.npy` path.
        """
        names = self.operator.state_names
        if set(self.sigma) != set(names):
            raise ValueError(
                f"sigma needs one value per observed state {list(names)}, got the "
                f"keys {list(self.sigma)}"
            )
        bad = {k: v for k, v in self.sigma.items() if not (0 < v < np.inf)}
        if bad:
            raise ValueError(f"sigma must be positive and finite, got {bad}")
        if Path(self.observation_file).suffix != ".npy":
            raise ValueError(
                f"observation_file must be a .npy path, got {self.observation_file!r}"
            )

    @property
    def observation_path(self) -> Path:
        """Path of the observation file."""
        return Path(self.observation_file)

    @property
    def sigma_array(self) -> np.ndarray:
        """Float64 `sigma` in the order of `operator.state_names`."""
        return np.array(
            [self.sigma[n] for n in self.operator.state_names], dtype=np.float64
        )

    @cached_property
    def observation(self) -> np.ndarray:
        """Observed data of shape `(n_obs_vars, n_obs_points)`, read once, cached."""
        data = np.load(self.observation_path, allow_pickle=False)
        expected = (1, len(self.operator.state_names))
        if data.ndim != 3 or data.shape[:2] != expected:
            raise ValueError(
                f"observation file {self.observation_path} has shape {data.shape}, "
                f"expected (1, {expected[1]}, n_obs_points)"
            )
        return np.asarray(data[0], dtype=np.float64)

    def check_model_output(self, model: Model) -> None:
        """Check the observed names and strides, and the grid of the noise model.

        Args:
            model: Model of the spec.

        Raises:
            ValueError: If `operator.observed_grid` or `noise.check_grid`
                rejects the model.
        """
        self.noise.check_grid(self.operator.observed_grid(model))

    def check_data(self, model: Model) -> None:
        """Check the observation and its axis files against the observed grid.

        Args:
            model: Model of the spec.

        Raises:
            FileNotFoundError: If a file is missing.
            ValueError: If the data shape or an axis file differs from the
                observed grid.
        """
        grid = self.operator.observed_grid(model)
        data = self.observation
        if data.shape[1] != grid.n_points:
            raise ValueError(
                f"observation file {self.observation_path} has {data.shape[1]} "
                f"points, the observed grid ({grid.describe()}) has {grid.n_points}"
            )
        for axis in grid.axis_names:
            path = observation_axis_path(self.observation_path, axis)
            points = np.load(path, allow_pickle=False)
            expected = grid.points(axis)
            if points.shape != expected.shape or not np.allclose(
                points, expected, rtol=1e-9, atol=1e-12
            ):
                raise ValueError(
                    f"axis file {path} differs from the points of axis {axis!r} of "
                    f"the observed grid ({grid.describe()})"
                )

    def data_files(self, model: Model) -> tuple[Path, ...]:
        """Return the observation file and the points file of each observed axis.

        Args:
            model: Model of the spec.

        Returns:
            The paths.
        """
        axes = self.operator.observed_grid(model).axis_names
        return (
            self.observation_path,
            *(observation_axis_path(self.observation_path, a) for a in axes),
        )

    def log_likelihood(self, state: np.ndarray, model: Model) -> float:
        """Return `noise.log_likelihood` of the observed model output.

        Args:
            state: Model output of shape `(n_state_vars, *model.grid.shape)`.
            model: Model whose `states` and `grid` label `state`.

        Returns:
            The log-likelihood up to a constant.
        """
        predicted = self.operator.observe(model, state)
        return self.noise.log_likelihood(predicted, self.observation, self.sigma_array)
