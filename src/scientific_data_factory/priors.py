# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Priors that draw prior params in their own space.

The prior's `parameters` are variables (`variables.Variable`); a row of
`prior_params` is their flat layout of length `flat_size` (`variables.VariableLayout`).
"""

from abc import abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular

from scientific_data_factory.components import Component, record_fields
from scientific_data_factory.grids import Grid, coordinates
from scientific_data_factory.variables import Variable, VariableLayout

# --------------------------------------
# Prior Interface
# --------------------------------------


@dataclass(frozen=True)
class Prior(Component):
    """Distribution of the prior params.

    `stddev`, if present and not `None`, is the scale for nearest-parameter
    distances: one value per parameter name, or one value for every element. A
    subclass that derives `parameters` from its other fields redeclares it with
    `field(init=False)`.

    Attributes:
        parameters: Variables of the prior params, in the order of the flat
            layout.
    """

    parameters: tuple[Variable, ...]

    @cached_property
    def variable_layout(self) -> VariableLayout:
        """Flat layout of `parameters`, cached; derived, so not in the record."""
        return VariableLayout(self.parameters)

    @abstractmethod
    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Return float64 prior params of shape (n_samples, flat_size).

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name.

        Returns:
            Prior params of shape `(n_samples, flat_size)`, each row in the
            flat layout of `parameters`.
        """


class DensityPrior(Prior):
    """Prior with a log density, as a posterior needs."""

    @abstractmethod
    def log_density(self, prior_params: np.ndarray) -> float:
        """Return the log density up to a constant.

        Args:
            prior_params: Flat parameter vector of shape `(flat_size,)`.

        Returns:
            The log density, `-inf` outside the support of the prior.
        """


def rejection_sample(
    draw: Callable[[int], np.ndarray],
    keep: Callable[[np.ndarray], np.ndarray],
    n_samples: int,
) -> np.ndarray:
    """Draw rows until exactly `n_samples` of them pass a filter.

    Args:
        draw: Function returning `n` candidate rows of shape `(n, flat_size)`.
        keep: Function mapping rows to a boolean mask of the rows to keep.
        n_samples: Number of rows to return.

    Returns:
        The kept rows in draw order, float64, shape `(n_samples, flat_size)`.

    Raises:
        ValueError: If `n_samples < 1`.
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


# --------------------------------------
# Gaussian (Pointwise)
# --------------------------------------


@dataclass(frozen=True)
class _GaussianBase(DensityPrior):
    """Shared fields and objective functions of the Gaussian priors.

    Every element of a variable is drawn independently from the Gaussian of its
    variable; for scalar variables this is one Gaussian per parameter.

    Attributes:
        parameters: Sampled parameters; any sequence is converted to a tuple.
        mean: Mean by variable name, shared by the variable's elements.
        stddev: Standard deviation by variable name, shared by the variable's
            elements.
    """

    mean: Mapping[str, float]
    stddev: Mapping[str, float]

    def __post_init__(self) -> None:
        """Validate the parameters, the keys, and the standard deviations.

        Raises:
            ValueError: If the parameters are no valid layout, the keys of
                `mean` or `stddev` differ from the parameter names, or a
                standard deviation is not positive.
        """
        object.__setattr__(self, "parameters", tuple(self.parameters))
        self.variable_layout.check_keys(self.mean, "mean")
        self.variable_layout.check_keys(self.stddev, "stddev")
        if not all(s > 0 for s in self.stddev.values()):
            raise ValueError(f"stddev must be positive, got {self.stddev}")

    def objective(self, prior_params: np.ndarray) -> float:
        """Return the negative log density up to a constant.

        Args:
            prior_params: Flat parameter vector of shape `(flat_size,)`.

        Returns:
            The sum over the elements of `(prior_params - mean)**2 / (2 * stddev**2)`.

        Raises:
            ValueError: If `prior_params` does not have shape `(flat_size,)`.
        """
        mean = self.variable_layout.broadcast(self.mean)
        stddev = self.variable_layout.broadcast(self.stddev)
        if np.shape(prior_params) != mean.shape:
            raise ValueError(
                f"prior_params needs shape {mean.shape}, got {np.shape(prior_params)}"
            )
        return 0.5 * float(np.sum((prior_params - mean) ** 2 / stddev**2))

    def gradient(self, prior_params: np.ndarray) -> np.ndarray:
        """Return the gradient of the objective.

        Args:
            prior_params: Flat parameter vector of shape `(flat_size,)`.

        Returns:
            The gradient of shape `(flat_size,)`.

        Raises:
            ValueError: If `prior_params` does not have shape `(flat_size,)`.
        """
        mean = self.variable_layout.broadcast(self.mean)
        stddev = self.variable_layout.broadcast(self.stddev)
        if np.shape(prior_params) != mean.shape:
            raise ValueError(
                f"prior_params needs shape {mean.shape}, got {np.shape(prior_params)}"
            )
        return (prior_params - mean) / stddev**2

    def log_density(self, prior_params: np.ndarray) -> float:
        """Return the log density up to a constant.

        Args:
            prior_params: Flat parameter vector of shape `(flat_size,)`.

        Returns:
            Minus the objective at `prior_params`.
        """
        return -self.objective(prior_params)

    def _draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `n` flat rows; for scalar variables as `rng.normal(mean, stddev)`.

        Args:
            n: Number of rows.
            rng: Random number generator.

        Returns:
            Float64 array of shape `(n, flat_size)`.
        """
        mean = self.variable_layout.broadcast(self.mean)
        stddev = self.variable_layout.broadcast(self.stddev)
        return rng.normal(mean, stddev, (n, mean.size))


@dataclass(frozen=True)
class GaussianPrior(_GaussianBase):
    """Independent Gaussian prior, i.i.d. over the elements of each variable."""

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Draw samples; `split` is ignored.

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name (unused).

        Returns:
            Float64 prior params of shape `(n_samples, flat_size)`.
        """
        del split  # unused
        return self._draw(n_samples, rng)


@dataclass(frozen=True)
class TruncatedGaussianPrior(_GaussianBase):
    """Independent Gaussian prior truncated to a box.

    Attributes:
        bounds: `(lo, hi)` by variable name, shared by the variable's
            elements.
    """

    bounds: Mapping[str, tuple[float, float]]

    def __post_init__(self) -> None:
        """Validate the keys, the standard deviations, and the bounds.

        Raises:
            ValueError: If the keys of `mean`, `stddev`, or `bounds`
                differ from the variable names, a standard deviation is not
                positive, or a bound has `lo > hi`.
        """
        super().__post_init__()
        self.variable_layout.check_keys(self.bounds, "bounds")
        if not all(lo <= hi for lo, hi in self.bounds.values()):
            raise ValueError(f"each bound must satisfy lo <= hi, got {self.bounds}")

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Draw samples inside the bounds in every element.

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name (unused).

        Returns:
            Float64 prior params of shape `(n_samples, flat_size)`.

        Raises:
            RuntimeError: If the bounds reject almost all draws.
        """
        del split  # unused
        lo, hi = self.variable_layout.broadcast(self.bounds)
        return rejection_sample(
            lambda n: self._draw(n, rng),
            lambda s: np.all((lo <= s) & (s <= hi), axis=1),
            n_samples,
        )

    def log_density(self, prior_params: np.ndarray) -> float:
        """Return the log density up to a constant, `-inf` outside the box.

        The normalizing constant of the truncation does not depend on `prior_params`
        and is dropped.

        Args:
            prior_params: Flat parameter vector of shape `(flat_size,)`.

        Returns:
            `-inf` if an element lies outside the closed box of its variable,
            else minus the objective at `prior_params`.

        Raises:
            ValueError: If `prior_params` does not have shape `(flat_size,)`.
        """
        lo, hi = self.variable_layout.broadcast(self.bounds)
        if np.shape(prior_params) != lo.shape:
            raise ValueError(
                f"prior_params needs shape {lo.shape}, got {np.shape(prior_params)}"
            )
        if not np.all((lo <= prior_params) & (prior_params <= hi)):
            return -np.inf
        return super().log_density(prior_params)


# --------------------------------------
# Gaussian Fields
# --------------------------------------


MATERN_NU = (0.5, 1.5, 2.5)


@dataclass(frozen=True)
class GaussianFieldPrior(DensityPrior):
    """Gaussian random field on the points of a grid with a Matérn covariance.

    One array variable of shape `grid.shape`; the covariance of two points at
    Euclidean distance `d` is `stddev**2 * k(d / length_scale)` with the
    closed-form Matérn kernel `k` of smoothness `nu`: `exp(-r)` for 1/2
    (exponential), `(1 + s) exp(-s)` with `s = sqrt(3) r` for 3/2, and
    `(1 + s + s**2 / 3) exp(-s)` with `s = sqrt(5) r` for 5/2. The dense
    Cholesky factor costs `O(n_points**3)`, so the prior suits grids of up to
    a few thousand points. The `split` is ignored.

    Attributes:
        name: Name of the variable.
        grid: Grid whose points carry the field; all axes share one length unit.
        mean: Mean of every element.
        stddev: Marginal standard deviation of every element.
        length_scale: Correlation length, in the units of the grid points.
        nu: Smoothness, one of `MATERN_NU`.
        jitter: Relative nugget `jitter * stddev**2` added to the diagonal so
            the Cholesky factorization stays stable.
        parameters: The single parameter `Variable(name, grid)`, derived from
            the other fields.
    """

    name: str
    grid: Grid
    mean: float = 0.0
    stddev: float = 1.0
    length_scale: float = 1.0
    nu: float = 1.5
    jitter: float = 1e-10
    parameters: tuple[Variable, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the settings and derive the variable.

        Raises:
            ValueError: If the name is empty, `stddev`, `length_scale`, or
                `jitter` is out of range, or `nu` is not in `MATERN_NU`.
        """
        Variable(self.name)
        if not (self.stddev > 0 and self.length_scale > 0 and self.jitter >= 0):
            raise ValueError(
                f"stddev and length_scale must be positive and jitter non-negative, "
                f"got {self.stddev}, {self.length_scale}, {self.jitter}"
            )
        if self.nu not in MATERN_NU:
            raise ValueError(f"nu must be one of {MATERN_NU}, got {self.nu}")
        object.__setattr__(self, "parameters", (Variable(self.name, self.grid),))

    def coordinates(self) -> np.ndarray:
        """Return the coordinates of the grid points in C order.

        Returns:
            Float64 array of shape `(n_points, n_axes)`.
        """
        return coordinates(self.grid, self.grid.axis_names)

    def covariance(self) -> np.ndarray:
        """Return the Matérn covariance of the grid points, without the nugget.

        Returns:
            Float64 array of shape `(n_points, n_points)`.
        """
        x = self.coordinates()
        r = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1) / self.length_scale
        if self.nu == 0.5:
            k = np.exp(-r)
        elif self.nu == 1.5:
            s = np.sqrt(3.0) * r
            k = (1.0 + s) * np.exp(-s)
        else:
            s = np.sqrt(5.0) * r
            k = (1.0 + s + s**2 / 3.0) * np.exp(-s)
        return self.stddev**2 * k

    @cached_property
    def _cholesky(self) -> np.ndarray:
        """Lower Cholesky factor of the covariance plus the nugget, cached."""
        cov = self.covariance()
        cov[np.diag_indices_from(cov)] += self.jitter * self.stddev**2
        return np.linalg.cholesky(cov)

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Draw fields as `mean + L z` with standard normal `z`.

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name (unused).

        Returns:
            Float64 prior params of shape `(n_samples, n_points)`, each row a
            field flattened in C order.
        """
        del split  # unused
        z = rng.standard_normal((n_samples, self.grid.n_points))
        return self.mean + z @ self._cholesky.T

    def log_density(self, prior_params: np.ndarray) -> float:
        """Return the log density up to a constant.

        Args:
            prior_params: Flat field of shape `(n_points,)`.

        Returns:
            `-0.5 * (prior_params - mean) C^{-1} (prior_params - mean)`.

        Raises:
            ValueError: If `prior_params` does not have shape `(n_points,)`.
        """
        if np.shape(prior_params) != (self.grid.n_points,):
            raise ValueError(
                f"prior_params needs shape {(self.grid.n_points,)}, got {np.shape(prior_params)}"
            )
        y = solve_triangular(self._cholesky, prior_params - self.mean, lower=True)
        return -0.5 * float(y @ y)

    # --------------------------------------
    # GaussianFieldPrior: Tagger interface
    # --------------------------------------

    def tag(self) -> tuple[str, ...]:
        """Return the tokens of the settings, then the tag of the grid of the field.

        Returns:
            The setting tokens and `grid.tag()`.
        """
        return (*super().tag(), *self.grid.tag())


# --------------------------------------
# Loaded from Files
# --------------------------------------


@dataclass(frozen=True)
class LoadedPriorParams(Prior):
    """Parameters loaded from files, one file per split.

    Attributes:
        parameters: Sampled parameters; any sequence is converted to a tuple.
        param_files: Path of the parameter file for each split.
        stddev: Optional positive scale by variable name for nearest-parameter
            distances, shared by the variable's elements.
    """

    param_files: Mapping[str, Path]
    stddev: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        """Validate the parameters and the scale.

        Raises:
            ValueError: If the parameters are no valid layout, or `stddev` is
                given and its keys differ from the parameter names or a value
                is not positive.
        """
        object.__setattr__(self, "parameters", tuple(self.parameters))
        variable_layout = self.variable_layout
        if self.stddev is None:
            return
        variable_layout.check_keys(self.stddev, "stddev")
        if not all(s > 0 for s in self.stddev.values()):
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
            Float64 prior params of shape `(n_samples, flat_size)`.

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
        expected = (n_samples, self.variable_layout.flat_size)
        if param.shape != expected:
            raise ValueError(
                f"parameter file {path} has shape {param.shape}, expected {expected}"
            )
        return np.asarray(param, dtype=np.float64)

    # --------------------------------------
    # LoadedPriorParams: Recorder interface
    # --------------------------------------

    def record(self) -> dict[str, Any]:
        """Return the record without `param_files`.

        The files are inputs, recorded with their sha256 in the `params`
        sidecar; `--load-params` replaces one of them for the `params`
        stage only, so the spec hash must not depend on them.

        Returns:
            `record_fields(self)` without `param_files`.
        """
        result = record_fields(self)
        del result["param_files"]
        return result
