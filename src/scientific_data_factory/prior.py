"""Priors that draw the sampled model parameters."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


class Prior(Protocol):
    """Distribution of the sampled parameters.

    ``stddev``, if present and not ``None``, is the per-parameter scale for
    nearest-parameter distances.
    """

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the sampled parameters, in column order."""
        ...

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Return float64 parameters of shape (n_samples, n_params).

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name.

        Returns:
            Parameters of shape ``(n_samples, n_params)``.
        """
        ...


def rejection_sample(
    draw: Callable[[int], np.ndarray],
    keep: Callable[[np.ndarray], np.ndarray],
    n_samples: int,
) -> np.ndarray:
    """Draw rows until exactly ``n_samples`` of them pass a filter.

    Args:
        draw: Function returning ``n`` candidate rows of shape ``(n, n_params)``.
        keep: Function mapping rows to a boolean mask of the rows to keep.
        n_samples: Number of rows to return.

    Returns:
        The kept rows in draw order, float64, shape ``(n_samples, n_params)``.

    Raises:
        ValueError: If ``n_samples < 1``.
        RuntimeError: If fewer than 1 in 1000 draws are kept.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    kept: list[np.ndarray] = []
    total_drawn = 0
    total_kept = 0
    while total_kept < n_samples:
        candidates = np.asarray(draw(n_samples - total_kept), dtype=np.float64)
        accepted = candidates[np.asarray(keep(candidates), dtype=bool)]
        kept.append(accepted)
        total_drawn += len(candidates)
        total_kept += len(accepted)
        if total_drawn >= 1000 and 1000 * total_kept < total_drawn:
            raise RuntimeError(
                f"rejection sampling accepts too few draws: {total_kept} of "
                f"{total_drawn} ({total_kept / total_drawn:.2e}), need at least 1 in 1000"
            )
    return np.concatenate(kept, axis=0)


@dataclass(frozen=True)
class _GaussianBase:
    """Shared fields and objective functions of the Gaussian priors.

    Attributes:
        names: Names of the sampled parameters.
        mean: Mean per parameter.
        stddev: Standard deviation per parameter.
    """

    names: tuple[str, ...]
    mean: tuple[float, ...]
    stddev: tuple[float, ...]

    def __post_init__(self) -> None:
        """Validate the lengths and the standard deviations.

        Raises:
            ValueError: If a length differs from ``len(names)`` or a standard
                deviation is not positive.
        """
        n = len(self.names)
        if len(self.mean) != n or len(self.stddev) != n:
            raise ValueError(
                f"names, mean, and stddev must have equal lengths, got "
                f"{n}, {len(self.mean)}, {len(self.stddev)}"
            )
        if not all(s > 0 for s in self.stddev):
            raise ValueError(f"stddev must be positive, got {self.stddev}")

    def objective(self, parameters_inversion: np.ndarray) -> float:
        """Return the negative log density up to a constant.

        Args:
            parameters_inversion: Parameter vector of shape ``(n_params,)``.

        Returns:
            The objective value.
        """
        mean = np.asarray(self.mean)
        stddev = np.asarray(self.stddev)
        assert mean.shape == parameters_inversion.shape, (
            mean.shape,
            parameters_inversion.shape,
        )
        return 0.5 * np.sum((parameters_inversion - mean) ** 2 / (stddev**2))

    def gradient(self, parameters_inversion: np.ndarray) -> np.ndarray:
        """Return the gradient of the objective.

        Args:
            parameters_inversion: Parameter vector of shape ``(n_params,)``.

        Returns:
            The gradient of shape ``(n_params,)``.
        """
        mean = np.asarray(self.mean)
        stddev = np.asarray(self.stddev)
        assert mean.shape == parameters_inversion.shape, (
            mean.shape,
            parameters_inversion.shape,
        )
        return (parameters_inversion - mean) / (stddev**2)

    def objective_i(self, idx: int, parameter_inversion: float) -> float:
        """Return the objective of one parameter.

        Args:
            idx: Parameter index.
            parameter_inversion: Value of that parameter.

        Returns:
            The objective value of the parameter.
        """
        mean = np.asarray(self.mean)
        stddev = np.asarray(self.stddev)
        return 0.5 * (parameter_inversion - mean[idx]) ** 2 / (stddev[idx] ** 2)

    def gradient_i(self, idx: int, parameter_inversion: float) -> float:
        """Return the objective gradient of one parameter.

        Args:
            idx: Parameter index.
            parameter_inversion: Value of that parameter.

        Returns:
            The partial derivative of the objective.
        """
        mean = np.asarray(self.mean)
        stddev = np.asarray(self.stddev)
        return (parameter_inversion - mean[idx]) / (stddev[idx] ** 2)

    def log_density(self, theta: np.ndarray) -> float:
        """Return the log density up to a constant.

        Args:
            theta: Parameter vector of shape ``(n_params,)``.

        Returns:
            Minus the objective at ``theta``.
        """
        return float(-self.objective(theta))

    def _draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(self.mean, self.stddev, (n, len(self.names)))


@dataclass(frozen=True)
class GaussianPrior(_GaussianBase):
    """Independent Gaussian prior."""

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Draw samples; ``split`` is ignored.

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name (unused).

        Returns:
            Float64 parameters of shape ``(n_samples, n_params)``.
        """
        del split  # unused
        return self._draw(n_samples, rng)


@dataclass(frozen=True)
class TruncatedGaussianPrior(_GaussianBase):
    """Independent Gaussian prior truncated to a box.

    Attributes:
        bounds: ``(lo, hi)`` per parameter.
    """

    bounds: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        """Validate the lengths, the standard deviations, and the bounds.

        Raises:
            ValueError: If a length differs from ``len(names)``, a standard
                deviation is not positive, or a bound has ``lo > hi``.
        """
        super().__post_init__()
        if len(self.bounds) != len(self.names):
            raise ValueError(
                f"bounds must have length {len(self.names)}, got {len(self.bounds)}"
            )
        if not all(lo <= hi for lo, hi in self.bounds):
            raise ValueError(f"each bound must satisfy lo <= hi, got {self.bounds}")

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Draw samples inside the bounds in every dimension.

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name (unused).

        Returns:
            Float64 parameters of shape ``(n_samples, n_params)``.

        Raises:
            RuntimeError: If the bounds reject almost all draws.
        """
        del split  # unused
        lo, hi = np.asarray(self.bounds).T
        return rejection_sample(
            lambda n: self._draw(n, rng),
            lambda s: np.all((lo <= s) & (s <= hi), axis=1),
            n_samples,
        )

    def log_density(self, theta: np.ndarray) -> float:
        """Return the log density up to a constant, ``-inf`` outside the box.

        The normalizing constant of the truncation does not depend on ``theta``
        and is dropped.

        Args:
            theta: Parameter vector of shape ``(n_params,)``.

        Returns:
            ``-inf`` if an entry lies outside the closed box ``bounds``, else
            minus the objective at ``theta``.
        """
        lo, hi = np.asarray(self.bounds).T
        if not np.all((lo <= theta) & (theta <= hi)):
            return -np.inf
        return super().log_density(theta)


@dataclass(frozen=True)
class LoadedParams:
    """Parameters loaded from files, one file per split.

    Attributes:
        names: Names of the sampled parameters.
        param_files: Path of the parameter file for each split.
        stddev: Optional positive scale per parameter for nearest-parameter
            distances, one value per entry of ``names``.
    """

    names: tuple[str, ...]
    param_files: Mapping[str, Path]
    stddev: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        """Validate the scale.

        Raises:
            ValueError: If ``stddev`` is given and its length differs from
                ``len(names)`` or a value is not positive.
        """
        if self.stddev is None:
            return
        if len(self.stddev) != len(self.names):
            raise ValueError(
                f"stddev must have length {len(self.names)}, got {len(self.stddev)}"
            )
        if not all(s > 0 for s in self.stddev):
            raise ValueError(f"stddev must be positive, got {self.stddev}")

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Load the rows of a split in file order.

        Args:
            n_samples: Expected number of rows.
            rng: Random number generator (unused).
            split: Split name.

        Returns:
            Float64 parameters of shape ``(n_samples, n_params)``.

        Raises:
            ValueError: If the split has no file or the shape does not match.
            FileNotFoundError: If the file does not exist.
        """
        del rng  # unused
        if split not in self.param_files:
            raise ValueError(
                f"no parameter file for split {split!r}; known splits: "
                f"{sorted(self.param_files)} (see --load-params)"
            )
        path = self.param_files[split].resolve()
        if not path.is_file():
            raise FileNotFoundError(f"parameter file not found: {path}")
        param = np.load(path, allow_pickle=False)
        expected = (n_samples, len(self.names))
        if param.shape != expected:
            raise ValueError(
                f"parameter file {path} has shape {param.shape}, expected {expected}"
            )
        return np.asarray(param, dtype=np.float64)
