# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Noise models of observations: noise draws and their log-likelihoods."""

from abc import abstractmethod
from dataclasses import dataclass

import numpy as np

from scientific_data_factory.components import Component
from scientific_data_factory.grids import Grid


class Noise(Component):
    """Additive noise of an observation with known standard deviation per variable.

    Shapes: `clean`, `predicted`, and `observed` are
    `(n_obs_vars, n_obs_points)`, the observed grid points flattened in C
    order; `sigma` is `(n_obs_vars,)`.
    """

    def check_grid(self, grid: Grid) -> None:
        """Check that the noise model applies to an observed grid; any grid by default.

        Args:
            grid: Observed grid.
        """
        del grid  # unused

    @abstractmethod
    def sample(
        self,
        clean: np.ndarray,
        sigma: np.ndarray,
        grid: Grid,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return the clean observation plus one noise draw.

        Args:
            clean: Noise-free observation, shape `(n_obs_vars, n_obs_points)`.
            sigma: Standard deviation per variable, shape `(n_obs_vars,)`.
            grid: Observed grid, with `n_points == n_obs_points`.
            rng: Random number generator of the noise.

        Returns:
            Noisy observation, shape `(n_obs_vars, n_obs_points)`.
        """

    @abstractmethod
    def log_likelihood(
        self, predicted: np.ndarray, observed: np.ndarray, sigma: np.ndarray
    ) -> float:
        """Return the log density of the residual up to a constant.

        Args:
            predicted: Model prediction, shape `(n_obs_vars, n_obs_points)`.
            observed: Observed data, shape `(n_obs_vars, n_obs_points)`.
            sigma: Standard deviation per variable, shape `(n_obs_vars,)`.

        Returns:
            The log-likelihood without terms that depend only on `sigma`.
        """


@dataclass(frozen=True)
class GaussianNoise(Noise):
    """I.i.d. Gaussian noise with known standard deviation per variable."""

    def sample(
        self,
        clean: np.ndarray,
        sigma: np.ndarray,
        grid: Grid,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return `clean` plus independent Gaussian noise.

        Args:
            clean: Noise-free observation, shape `(n_obs_vars, n_obs_points)`.
            sigma: Standard deviation per variable, shape `(n_obs_vars,)`.
            grid: Observed grid (unused).
            rng: Random number generator of the noise.

        Returns:
            Noisy observation, shape `(n_obs_vars, n_obs_points)`.
        """
        del grid  # unused
        return clean + rng.normal(0.0, np.asarray(sigma)[:, None], clean.shape)

    def log_likelihood(
        self, predicted: np.ndarray, observed: np.ndarray, sigma: np.ndarray
    ) -> float:
        """Return `-0.5 * sum(((predicted - observed) / sigma[:, None]) ** 2)`.

        Args:
            predicted: Model prediction, shape `(n_obs_vars, n_obs_points)`.
            observed: Observed data, shape `(n_obs_vars, n_obs_points)`.
            sigma: Standard deviation per variable, shape `(n_obs_vars,)`.

        Returns:
            The log-likelihood up to a constant.
        """
        r = (predicted - observed) / np.asarray(sigma)[:, None]
        return float(-0.5 * np.sum(r**2))


@dataclass(frozen=True)
class AR1Noise(Noise):
    """AR(1) correlated Gaussian noise, stationary with marginal std sigma_k per variable.

    The noise is correlated along the single axis of the observed grid.

    Attributes:
        rho: Correlation coefficient of neighbouring points.
    """

    rho: float = 0.7

    def __post_init__(self) -> None:
        """Validate the correlation coefficient.

        Raises:
            ValueError: If `abs(rho) >= 1`.
        """
        if not abs(self.rho) < 1:
            raise ValueError(f"rho must satisfy abs(rho) < 1, got {self.rho}")

    def check_grid(self, grid: Grid) -> None:
        """Check that the observed grid is one axis of at least 2 evenly spaced points.

        `rho` applies per observed point, so the points must be evenly spaced.

        Args:
            grid: Observed grid.

        Raises:
            ValueError: If the grid has more than one axis, fewer than two
                points, or unevenly spaced points.
        """
        if len(grid.axes) != 1:
            raise ValueError(
                f"AR(1) noise needs a grid with one axis, got the axes {grid.axis_names}"
            )
        name = grid.axis_names[0]
        points = grid.points(name)
        if len(points) < 2:
            raise ValueError(f"AR(1) noise needs at least 2 points, got {len(points)}")
        # allow the last-bit rounding of strided points
        spacing = np.diff(points)
        if not np.allclose(spacing, spacing.mean(), rtol=1e-9, atol=0.0):
            raise ValueError(
                f"AR(1) noise needs evenly spaced points; the spacing of axis "
                f"{name!r} varies from {spacing.min():g} to {spacing.max():g}"
            )

    def sample(
        self,
        clean: np.ndarray,
        sigma: np.ndarray,
        grid: Grid,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return `clean` plus stationary AR(1) noise with marginal std `sigma`.

        The series `e_0 ~ N(0, 1)`, `e_i = rho * e_{i-1} + N(0, 1 - rho**2)`
        has unit marginal variance and is scaled by `sigma` per variable.

        Args:
            clean: Noise-free observation, shape `(n_obs_vars, n_obs_points)`.
            sigma: Marginal standard deviation per variable, shape `(n_obs_vars,)`.
            grid: Observed grid with one axis of evenly spaced points.
            rng: Random number generator of the noise.

        Returns:
            Noisy observation, shape `(n_obs_vars, n_obs_points)`.

        Raises:
            ValueError: If `check_grid` rejects the grid.
        """
        self.check_grid(grid)
        # draw the innovations before the first value, as the ar1 factory does
        n_vars, n_points = clean.shape[0], grid.n_points
        innovations = rng.normal(0.0, np.sqrt(1.0 - self.rho**2), (n_vars, n_points))
        series = np.empty((n_vars, n_points))
        series[:, 0] = rng.normal(0.0, 1.0, n_vars)
        for i in range(1, n_points):
            series[:, i] = self.rho * series[:, i - 1] + innovations[:, i]
        return clean + np.asarray(sigma)[:, None] * series

    def log_likelihood(
        self, predicted: np.ndarray, observed: np.ndarray, sigma: np.ndarray
    ) -> float:
        """Return the exact log density of a stationary AR(1) residual up to a constant.

        With `r = (predicted - observed) / sigma[:, None]`, the value is
        `-0.5 * sum(r[:, 0] ** 2)
        - 0.5 * sum((r[:, 1:] - rho * r[:, :-1]) ** 2) / (1 - rho**2)`.

        Args:
            predicted: Model prediction, shape `(n_obs_vars, n_obs_points)`.
            observed: Observed data, shape `(n_obs_vars, n_obs_points)`.
            sigma: Marginal standard deviation per variable, shape `(n_obs_vars,)`.

        Returns:
            The log-likelihood up to a constant.
        """
        rho = self.rho
        r = (predicted - observed) / np.asarray(sigma)[:, None]
        first = np.sum(r[:, 0] ** 2)
        rest = np.sum((r[:, 1:] - rho * r[:, :-1]) ** 2) / (1.0 - rho**2)
        return float(-0.5 * first - 0.5 * rest)
