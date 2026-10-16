"""Noise models of manufactured observations and their log-likelihoods."""

from abc import abstractmethod
from dataclasses import dataclass

import numpy as np

from scientific_data_factory.factories.ar1.model import AR1
from scientific_data_factory.frozen import Frozen
from scientific_data_factory.grid import Axis, Grid, RectilinearGrid


class Noise(Frozen):
    """Additive noise of an observation with known standard deviation per variable.

    Shapes: ``clean``, ``predicted``, and ``observed`` are
    ``(n_obs_vars, n_obs_points)``, the observed grid points flattened in C
    order; ``sigma`` is ``(n_obs_vars,)``.
    """

    @abstractmethod
    def sigma(self, clean: np.ndarray) -> np.ndarray:
        """Return the noise standard deviation per observed variable.

        Args:
            clean: Noise-free observation, shape ``(n_obs_vars, n_obs_points)``.

        Returns:
            Float64 standard deviations, shape ``(n_obs_vars,)``.
        """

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
            clean: Noise-free observation, shape ``(n_obs_vars, n_obs_points)``.
            sigma: Standard deviation per variable, shape ``(n_obs_vars,)``.
            grid: Observed grid, with ``n_points == n_obs_points``.
            rng: Random number generator of the noise.

        Returns:
            Noisy observation, shape ``(n_obs_vars, n_obs_points)``.
        """

    @abstractmethod
    def log_likelihood(
        self, predicted: np.ndarray, observed: np.ndarray, sigma: np.ndarray
    ) -> float:
        """Return the log density of the residual up to a constant.

        Args:
            predicted: Model prediction, shape ``(n_obs_vars, n_obs_points)``.
            observed: Observed data, shape ``(n_obs_vars, n_obs_points)``.
            sigma: Standard deviation per variable, shape ``(n_obs_vars,)``.

        Returns:
            The log-likelihood without terms that depend only on ``sigma``.
        """


@dataclass(frozen=True)
class _RelativeNoise(Noise):
    """Shared noise level and standard deviation of the noise models.

    Attributes:
        noise_level: Noise standard deviation relative to the standard deviation
            of the clean observation over the observed points, per variable.
    """

    noise_level: float = 0.05

    def __post_init__(self) -> None:
        """Validate the noise level.

        Raises:
            ValueError: If ``noise_level <= 0``.
        """
        if not self.noise_level > 0:
            raise ValueError(f"noise_level must be positive, got {self.noise_level}")

    def sigma(self, clean: np.ndarray) -> np.ndarray:
        """Return ``noise_level * clean.std(axis=1)``.

        Args:
            clean: Noise-free observation, shape ``(n_obs_vars, n_obs_points)``.

        Returns:
            Float64 standard deviations, shape ``(n_obs_vars,)``.

        Raises:
            ValueError: If a variable is constant over the observed points, so
                its std is 0.
        """
        sigma = self.noise_level * np.asarray(clean, dtype=np.float64).std(axis=1)
        zero = np.flatnonzero(sigma == 0)
        if zero.size:
            raise ValueError(
                f"observed variables {zero.tolist()} are constant over the observed "
                "points; their noise standard deviation would be 0"
            )
        return sigma


@dataclass(frozen=True)
class GaussianNoise(_RelativeNoise):
    """I.i.d. Gaussian noise with known standard deviation per variable.

    Attributes:
        noise_level: Noise standard deviation relative to the standard deviation
            of the clean observation over the observed points, per variable.
    """

    def sample(
        self,
        clean: np.ndarray,
        sigma: np.ndarray,
        grid: Grid,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return ``clean`` plus independent Gaussian noise.

        Args:
            clean: Noise-free observation, shape ``(n_obs_vars, n_obs_points)``.
            sigma: Standard deviation per variable, shape ``(n_obs_vars,)``.
            grid: Observed grid (unused).
            rng: Random number generator of the noise.

        Returns:
            Noisy observation, shape ``(n_obs_vars, n_obs_points)``.
        """
        del grid  # unused
        return clean + rng.normal(0.0, np.asarray(sigma)[:, None], clean.shape)

    def log_likelihood(
        self, predicted: np.ndarray, observed: np.ndarray, sigma: np.ndarray
    ) -> float:
        """Return ``-0.5 * sum(((predicted - observed) / sigma[:, None]) ** 2)``.

        Args:
            predicted: Model prediction, shape ``(n_obs_vars, n_obs_points)``.
            observed: Observed data, shape ``(n_obs_vars, n_obs_points)``.
            sigma: Standard deviation per variable, shape ``(n_obs_vars,)``.

        Returns:
            The log-likelihood up to a constant.
        """
        r = (predicted - observed) / np.asarray(sigma)[:, None]
        return float(-0.5 * np.sum(r**2))


@dataclass(frozen=True)
class AR1Noise(_RelativeNoise):
    """AR(1) correlated Gaussian noise, stationary with marginal std sigma_k per variable.

    The noise is correlated along the single axis of the observed grid.

    Attributes:
        noise_level: Marginal noise standard deviation relative to the standard
            deviation of the clean observation over the observed points, per
            variable.
        rho: Correlation coefficient of neighbouring points.
    """

    rho: float = 0.7

    def __post_init__(self) -> None:
        """Validate the noise level and the correlation coefficient.

        Raises:
            ValueError: If ``noise_level <= 0`` or ``abs(rho) >= 1``.
        """
        super().__post_init__()
        if not abs(self.rho) < 1:
            raise ValueError(f"rho must satisfy abs(rho) < 1, got {self.rho}")

    def sample(
        self,
        clean: np.ndarray,
        sigma: np.ndarray,
        grid: Grid,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return ``clean`` plus stationary AR(1) noise with marginal std ``sigma``.

        ``AR1.simulate`` scales by ``stddev / dt``, so ``stddev = dt`` gives
        unit marginal variance.

        Args:
            clean: Noise-free observation, shape ``(n_obs_vars, n_obs_points)``.
            sigma: Marginal standard deviation per variable, shape ``(n_obs_vars,)``.
            grid: Observed grid with one axis of equidistant points.
            rng: Random number generator of the noise.

        Returns:
            Noisy observation, shape ``(n_obs_vars, n_obs_points)``.

        Raises:
            ValueError: If the grid has more than one axis or fewer than two
                points.
        """
        if len(grid.axes) != 1:
            raise ValueError(
                f"AR(1) noise needs a grid with one axis, got the axes {grid.axis_names}"
            )
        points = grid.points(grid.axis_names[0])
        if len(points) < 2:
            raise ValueError(f"AR(1) noise needs at least 2 points, got {len(points)}")
        dt = float(points[1] - points[0])
        # rename the axis, since AR1.simulate reads the axis timesteps
        timesteps = RectilinearGrid((Axis("timesteps", grid.axes[0].points),))
        series = AR1(n_vars=clean.shape[0]).simulate(
            np.array([self.rho, dt]), timesteps, rng
        )
        return clean + np.asarray(sigma)[:, None] * series

    def log_likelihood(
        self, predicted: np.ndarray, observed: np.ndarray, sigma: np.ndarray
    ) -> float:
        """Return the exact log density of a stationary AR(1) residual up to a constant.

        With ``r = (predicted - observed) / sigma[:, None]``, the value is
        ``-0.5 * sum(r[:, 0] ** 2)
        - 0.5 * sum((r[:, 1:] - rho * r[:, :-1]) ** 2) / (1 - rho**2)``.

        Args:
            predicted: Model prediction, shape ``(n_obs_vars, n_obs_points)``.
            observed: Observed data, shape ``(n_obs_vars, n_obs_points)``.
            sigma: Marginal standard deviation per variable, shape ``(n_obs_vars,)``.

        Returns:
            The log-likelihood up to a constant.
        """
        rho = self.rho
        r = (predicted - observed) / np.asarray(sigma)[:, None]
        first = np.sum(r[:, 0] ** 2)
        rest = np.sum((r[:, 1:] - rho * r[:, :-1]) ** 2) / (1.0 - rho**2)
        return float(-0.5 * first - 0.5 * rest)
