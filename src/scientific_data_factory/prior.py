# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Priors that draw the sampled model parameters.

The sampled parameters are variables (``variables.Variable``); a row of samples
is their flat layout of length ``n_values`` (``variables.VariableLayout``).
"""

import math
from abc import abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist

from scientific_data_factory.frozen import Frozen
from scientific_data_factory.grid import Grid
from scientific_data_factory.naming import check_axis_name
from scientific_data_factory.variable import Variable, VariableLayout

# --------------------------------------
# Prior Interface
# --------------------------------------


@dataclass(frozen=True)
class Prior(Frozen):
    """Distribution of the sampled parameters.

    `stddev`, if present and not `None`, is the per-variable scale for
    nearest-parameter distances. A subclass that derives `variables` from its
    other fields redeclares it with `field(init=False)`.

    Attributes:
        variables: Sampled variables, in the order of the flat layout.
    """

    variables: tuple[Variable, ...]

    @abstractmethod
    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Return float64 parameters of shape (n_samples, n_values).

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name.

        Returns:
            Parameters of shape ``(n_samples, n_values)``, each row in the flat
            layout of ``variables``.
        """


class DensityPrior(Prior):
    """Prior with a log density, as a posterior needs."""

    @abstractmethod
    def log_density(self, theta: np.ndarray) -> float:
        """Return the log density up to a constant.

        Args:
            theta: Flat parameter vector of shape ``(n_values,)``.

        Returns:
            The log density, ``-inf`` outside the support of the prior.
        """


def _check_per_variable(
    variables: tuple[Variable, ...], **values: tuple[object, ...]
) -> VariableLayout:
    """Check that each sequence has one entry per variable.

    Args:
        variables: The variables.
        **values: Sequences by field name.

    Returns:
        The layout of ``variables``.

    Raises:
        ValueError: If ``variables`` is no valid layout or a length differs
            from the number of variables.
    """
    variable_layout = VariableLayout(variables)
    n = len(variable_layout.variables)
    for name, value in values.items():
        if len(value) != n:
            raise ValueError(
                f"{name} needs one entry per variable {list(variable_layout.names)}, "
                f"got {len(value)}"
            )
    return variable_layout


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


# --------------------------------------
# Gaussian (Pointwise)
# --------------------------------------


@dataclass(frozen=True)
class _GaussianBase(DensityPrior):
    """Shared fields and objective functions of the Gaussian priors.

    Every element of a variable is drawn independently from the Gaussian of its
    variable; for scalar variables this is one Gaussian per parameter.

    Attributes:
        variables: Sampled variables; any sequence is converted to a tuple.
        mean: Mean per variable, shared by its elements.
        stddev: Standard deviation per variable, shared by its elements.
    """

    mean: tuple[float, ...]
    stddev: tuple[float, ...]

    def __post_init__(self) -> None:
        """Validate the variables, the lengths, and the standard deviations.

        Raises:
            ValueError: If the variables are no valid layout, a length differs
                from the number of variables, or a standard deviation is not
                positive.
        """
        object.__setattr__(self, "variables", tuple(self.variables))
        _check_per_variable(self.variables, mean=self.mean, stddev=self.stddev)
        if not all(s > 0 for s in self.stddev):
            raise ValueError(f"stddev must be positive, got {self.stddev}")

    def _per_element(self, values: tuple[object, ...]) -> np.ndarray:
        """Repeat one value per variable over the variable's elements.

        Args:
            values: One value (or bound pair) per variable.

        Returns:
            Float64 array with ``n_values`` entries along axis 0.
        """
        sizes = VariableLayout(self.variables).sizes
        return np.repeat(np.asarray(values, dtype=np.float64), sizes, axis=0)

    def objective(self, theta: np.ndarray) -> float:
        """Return the negative log density up to a constant.

        Args:
            theta: Flat parameter vector of shape ``(n_values,)``.

        Returns:
            The sum over the elements of ``(theta - mean)**2 / (2 * stddev**2)``.

        Raises:
            ValueError: If ``theta`` does not have shape ``(n_values,)``.
        """
        mean = self._per_element(self.mean)
        stddev = self._per_element(self.stddev)
        if np.shape(theta) != mean.shape:
            raise ValueError(f"theta needs shape {mean.shape}, got {np.shape(theta)}")
        return 0.5 * float(np.sum((theta - mean) ** 2 / stddev**2))

    def gradient(self, theta: np.ndarray) -> np.ndarray:
        """Return the gradient of the objective.

        Args:
            theta: Flat parameter vector of shape ``(n_values,)``.

        Returns:
            The gradient of shape ``(n_values,)``.

        Raises:
            ValueError: If ``theta`` does not have shape ``(n_values,)``.
        """
        mean = self._per_element(self.mean)
        stddev = self._per_element(self.stddev)
        if np.shape(theta) != mean.shape:
            raise ValueError(f"theta needs shape {mean.shape}, got {np.shape(theta)}")
        return (theta - mean) / stddev**2

    def log_density(self, theta: np.ndarray) -> float:
        """Return the log density up to a constant.

        Args:
            theta: Flat parameter vector of shape ``(n_values,)``.

        Returns:
            Minus the objective at ``theta``.
        """
        return -self.objective(theta)

    def _draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` flat rows; for scalar variables as ``rng.normal(mean, stddev)``.

        Args:
            n: Number of rows.
            rng: Random number generator.

        Returns:
            Float64 array of shape ``(n, n_values)``.
        """
        mean = self._per_element(self.mean)
        return rng.normal(mean, self._per_element(self.stddev), (n, mean.size))


@dataclass(frozen=True)
class GaussianPrior(_GaussianBase):
    """Independent Gaussian prior, i.i.d. over the elements of each variable."""

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Draw samples; ``split`` is ignored.

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name (unused).

        Returns:
            Float64 parameters of shape ``(n_samples, n_values)``.
        """
        del split  # unused
        return self._draw(n_samples, rng)


@dataclass(frozen=True)
class TruncatedGaussianPrior(_GaussianBase):
    """Independent Gaussian prior truncated to a box.

    Attributes:
        bounds: ``(lo, hi)`` per variable, shared by its elements.
    """

    bounds: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        """Validate the lengths, the standard deviations, and the bounds.

        Raises:
            ValueError: If a length differs from the number of variables, a
                standard deviation is not positive, or a bound has ``lo > hi``.
        """
        super().__post_init__()
        _check_per_variable(self.variables, bounds=self.bounds)
        if not all(lo <= hi for lo, hi in self.bounds):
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
            Float64 parameters of shape ``(n_samples, n_values)``.

        Raises:
            RuntimeError: If the bounds reject almost all draws.
        """
        del split  # unused
        lo, hi = self._per_element(self.bounds).T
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
            theta: Flat parameter vector of shape ``(n_values,)``.

        Returns:
            ``-inf`` if an element lies outside the closed box of its variable,
            else minus the objective at ``theta``.

        Raises:
            ValueError: If ``theta`` does not have shape ``(n_values,)``.
        """
        lo, hi = self._per_element(self.bounds).T
        if np.shape(theta) != lo.shape:
            raise ValueError(f"theta needs shape {lo.shape}, got {np.shape(theta)}")
        if not np.all((lo <= theta) & (theta <= hi)):
            return -np.inf
        return super().log_density(theta)


# --------------------------------------
# Gaussian Fields
# --------------------------------------


def _coordinates(grid: Grid, axis_names: tuple[str, ...]) -> np.ndarray:
    """Return the coordinates of the grid points over some axes in C order.

    Args:
        grid: Grid whose points are listed.
        axis_names: Names of the axes, in the order of the coordinates.

    Returns:
        Float64 array of shape ``(n_points, len(axis_names))``, with
        ``n_points`` the product of the sizes of the named axes.

    Raises:
        KeyError: If ``grid`` has no axis of one of the names.
    """
    mesh = np.meshgrid(*(grid.points(n) for n in axis_names), indexing="ij")
    return np.stack([m.ravel() for m in mesh], axis=-1)


MATERN_NU = (0.5, 1.5, 2.5)


@dataclass(frozen=True)
class GaussianFieldPrior(DensityPrior):
    """Gaussian random field on the points of a grid with a Matérn covariance.

    One array variable of shape ``grid.shape``; the covariance of two points at
    Euclidean distance ``d`` is ``stddev**2 * k(d / length_scale)`` with the
    closed-form Matérn kernel ``k`` of smoothness ``nu``: ``exp(-r)`` for 1/2
    (exponential), ``(1 + s) exp(-s)`` with ``s = sqrt(3) r`` for 3/2, and
    ``(1 + s + s**2 / 3) exp(-s)`` with ``s = sqrt(5) r`` for 5/2. The dense
    Cholesky factor costs ``O(n_points**3)``, so the prior suits grids of up to
    a few thousand points. The ``split`` is ignored.

    Attributes:
        name: Name of the variable.
        grid: Grid whose points carry the field; all axes share one length unit.
        mean: Mean of every element.
        stddev: Marginal standard deviation of every element.
        length_scale: Correlation length, in the units of the grid points.
        nu: Smoothness, one of ``MATERN_NU``.
        jitter: Relative nugget ``jitter * stddev**2`` added to the diagonal so
            the Cholesky factorization stays stable.
        variables: The single variable `Variable(name, grid.shape)`, derived
            from the other fields.
    """

    name: str
    grid: Grid
    mean: float = 0.0
    stddev: float = 1.0
    length_scale: float = 1.0
    nu: float = 1.5
    jitter: float = 1e-10
    variables: tuple[Variable, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the settings and derive the variable.

        Raises:
            ValueError: If the name is empty, ``stddev``, ``length_scale``, or
                ``jitter`` is out of range, or ``nu`` is not in ``MATERN_NU``.
        """
        Variable(self.name)
        if not (self.stddev > 0 and self.length_scale > 0 and self.jitter >= 0):
            raise ValueError(
                f"stddev and length_scale must be positive and jitter non-negative, "
                f"got {self.stddev}, {self.length_scale}, {self.jitter}"
            )
        if self.nu not in MATERN_NU:
            raise ValueError(f"nu must be one of {MATERN_NU}, got {self.nu}")
        object.__setattr__(self, "variables", (Variable(self.name, self.grid.shape),))

    def coordinates(self) -> np.ndarray:
        """Return the coordinates of the grid points in C order.

        Returns:
            Float64 array of shape ``(n_points, n_axes)``.
        """
        return _coordinates(self.grid, self.grid.axis_names)

    def covariance(self) -> np.ndarray:
        """Return the Matérn covariance of the grid points, without the nugget.

        Returns:
            Float64 array of shape ``(n_points, n_points)``.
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
        """Draw fields as ``mean + L z`` with standard normal ``z``.

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name (unused).

        Returns:
            Float64 parameters of shape ``(n_samples, n_points)``, each row a
            field flattened in C order.
        """
        del split  # unused
        z = rng.standard_normal((n_samples, self.grid.n_points))
        return self.mean + z @ self._cholesky.T

    def log_density(self, theta: np.ndarray) -> float:
        """Return the log density up to a constant.

        Args:
            theta: Flat field of shape ``(n_points,)``.

        Returns:
            ``-0.5 * (theta - mean) C^{-1} (theta - mean)``.

        Raises:
            ValueError: If ``theta`` does not have shape ``(n_points,)``.
        """
        if np.shape(theta) != (self.grid.n_points,):
            raise ValueError(
                f"theta needs shape {(self.grid.n_points,)}, got {np.shape(theta)}"
            )
        y = solve_triangular(self._cholesky, theta - self.mean, lower=True)
        return -0.5 * float(y @ y)


# --------------------------------------
# Radial Basis Functions
# --------------------------------------


RBF_KERNELS = ("gaussian", "imq", "wendland")
RBF_WEIGHT_DISTRIBUTIONS = ("gaussian", "halfnormal", "lognormal")


def _rbf_profile(kernel: str, r: np.ndarray, n_axes: int) -> np.ndarray:
    """Return the radial profile of a kernel at scaled distances.

    Args:
        kernel: One of ``RBF_KERNELS``.
        r: Scaled distances ``||x - c|| / length_scale``, non-negative.
        n_axes: Number of axes ``d``; sets the Wendland exponent.

    Returns:
        ``exp(-r**2)`` for ``gaussian``, ``(1 + r**2)**(-1/2)`` for ``imq``,
        and the Wendland function ``(1 - r)_+**(l + 1) * ((l + 1) r + 1)``
        with ``l = d // 2 + 2`` for ``wendland``; same shape as ``r``.

    Raises:
        ValueError: If ``kernel`` is not in ``RBF_KERNELS``.
    """
    if kernel == "gaussian":
        return np.exp(-(r**2))
    if kernel == "imq":
        return 1.0 / np.sqrt(1.0 + r**2)
    if kernel == "wendland":
        l = n_axes // 2 + 2
        return np.maximum(1.0 - r, 0.0) ** (l + 1) * ((l + 1) * r + 1.0)
    raise ValueError(f"kernel must be one of {RBF_KERNELS}, got {kernel!r}")


@dataclass(frozen=True)
class RBFFieldPrior(DensityPrior):
    """Gaussian, half-normal, or log-normal prior on the weights of an RBF expansion.

    The field over the named axes is ``s(x) = sum_j w_j phi(||x - c_j|| /
    length_scale)`` with centers ``c_j`` on a regular lattice in the box
    ``[lower, upper]``. The weights ``w`` are i.i.d. ``N(0, stddev**2)``; for
    ``weight_distribution="halfnormal"`` they are the absolute values of such
    draws, and for ``"lognormal"`` their exponentials. Every kernel is
    non-negative, so half-normal weights give a non-negative field with mean
    ``stddev * sqrt(2 / pi) * sum_j phi_j(x)``, and log-normal weights a
    positive field (non-negative for ``wendland``) with mean
    ``exp(stddev**2 / 2) * sum_j phi_j(x)``.
    The prior holds no grid: sampling and the log density cost ``O(n_total)``
    per row, and ``field`` evaluates the expansion at the points of any grid
    that has the named axes. ``stddev`` is the scale of the weights, not of
    the field, whose interior variance grows like ``(length_scale / h)**d``
    for a lattice spacing ``h`` (and, for ``imq`` with two or more axes, with
    the size of the box). The design matrix of ``n_points * n_total`` float64
    values is stored dense. The ``split`` is ignored. See
    ``docs/dev/features/2026.007__rbf_prior__1-plan.md`` for the mathematics.

    Attributes:
        name: Name of the variable.
        axis_names: Grid axes the field depends on, in the order of the
            lattice and of the field's array axes; all share one length unit.
        lower: Lower corner of the lattice box, one entry per axis.
        upper: Upper corner of the lattice box, one entry per axis.
        n_centers: Number of lattice points per axis; an axis with one point
            puts it at the midpoint of ``[lower, upper]``.
        kernel: Radial profile, one of ``RBF_KERNELS``.
        length_scale: Shape parameter in the unit of the axes; the support
            radius for ``wendland``.
        stddev: Scale ``sigma`` of every weight: the standard deviation of the
            Gaussian weights, of the Gaussian whose absolute value gives the
            half-normal weights, and of the logarithm of the log-normal
            weights (whose median is 1).
        weight_distribution: Distribution of the weights, one of
            ``RBF_WEIGHT_DISTRIBUTIONS``.
        variables: The single variable `Variable(name, (n_total,))`, derived
            from the other fields.
    """

    name: str
    axis_names: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    n_centers: tuple[int, ...]
    kernel: str = "gaussian"
    length_scale: float = 1.0
    stddev: float = 1.0
    weight_distribution: str = "gaussian"
    variables: tuple[Variable, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Convert the sequences to tuples, validate the settings, and derive the variable.

        Raises:
            ValueError: If the name or an axis name is invalid, the axis names
                are empty or repeat, ``lower``, ``upper``, or ``n_centers`` has
                not one entry per axis, a lattice axis has fewer than 1 point
                or an empty box, ``stddev`` or ``length_scale`` is not
                positive, ``kernel`` is not in ``RBF_KERNELS``, or
                ``weight_distribution`` is not in ``RBF_WEIGHT_DISTRIBUTIONS``.
        """
        for field_name in ("axis_names", "lower", "upper", "n_centers"):
            object.__setattr__(self, field_name, tuple(getattr(self, field_name)))
        Variable(self.name)
        if not self.axis_names or len(set(self.axis_names)) != len(self.axis_names):
            raise ValueError(
                f"axis_names must be non-empty and distinct, got {self.axis_names}"
            )
        for axis_name in self.axis_names:
            check_axis_name(axis_name)
        n_axes = len(self.axis_names)
        for field_name in ("lower", "upper", "n_centers"):
            if len(getattr(self, field_name)) != n_axes:
                raise ValueError(
                    f"{field_name} needs one entry per axis {list(self.axis_names)}, "
                    f"got {getattr(self, field_name)}"
                )
        for name, lo, hi, n in zip(
            self.axis_names, self.lower, self.upper, self.n_centers
        ):
            if n < 1:
                raise ValueError(
                    f"n_centers of axis {name!r} must be at least 1, got {n}"
                )
            if not (lo < hi or (n == 1 and lo == hi)):
                raise ValueError(
                    f"axis {name!r} needs lower < upper, got lower={lo}, upper={hi}"
                )
        if not (self.stddev > 0 and self.length_scale > 0):
            raise ValueError(
                f"stddev and length_scale must be positive, "
                f"got {self.stddev}, {self.length_scale}"
            )
        if self.kernel not in RBF_KERNELS:
            raise ValueError(
                f"kernel must be one of {RBF_KERNELS}, got {self.kernel!r}"
            )
        if self.weight_distribution not in RBF_WEIGHT_DISTRIBUTIONS:
            raise ValueError(
                f"weight_distribution must be one of {RBF_WEIGHT_DISTRIBUTIONS}, "
                f"got {self.weight_distribution!r}"
            )
        object.__setattr__(self, "variables", (Variable(self.name, (self.n_total,)),))

    @property
    def n_total(self) -> int:
        """Number of centers and weights, the product of ``n_centers``."""
        return math.prod(self.n_centers)

    def centers(self) -> np.ndarray:
        """Return the lattice of centers in C order.

        Returns:
            Float64 array of shape ``(n_total, n_axes)``; the last axis varies
            fastest.
        """
        points = [
            np.linspace(lo, hi, n) if n > 1 else np.array([0.5 * (lo + hi)])
            for lo, hi, n in zip(self.lower, self.upper, self.n_centers)
        ]
        mesh = np.meshgrid(*points, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=-1)

    def design(self, grid: Grid) -> np.ndarray:
        """Return the design matrix at the points of a grid, cached and read-only.

        Args:
            grid: Grid with every axis of ``axis_names``; further axes are
                ignored.

        Returns:
            Float64 array of shape ``(n_points, n_total)`` with entries
            ``phi(||x_i - c_j|| / length_scale)``, the rows in C order over the
            named axes, ``n_points`` the product of their sizes.

        Raises:
            KeyError: If ``grid`` has no axis of one of the names.
        """
        return _rbf_design(self, grid)

    def field(self, theta: np.ndarray, grid: Grid) -> np.ndarray:
        """Evaluate the expansion at the points of a grid.

        Args:
            theta: Weights of shape ``(..., n_total)``.
            grid: Grid with every axis of ``axis_names``; further axes are
                ignored.

        Returns:
            Float64 array of shape ``(..., *field_shape)``, with ``field_shape``
            the sizes of the named axes of ``grid`` in the order of
            ``axis_names``.

        Raises:
            ValueError: If the last axis of ``theta`` does not have ``n_total``
                entries.
            KeyError: If ``grid`` has no axis of one of the names.
        """
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape[-1:] != (self.n_total,):
            raise ValueError(
                f"theta needs shape (..., {self.n_total}), got {theta.shape}"
            )
        field_shape = tuple(grid.points(n).size for n in self.axis_names)
        values = theta @ self.design(grid).T
        return values.reshape(*theta.shape[:-1], *field_shape)

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Draw weights as ``rng.normal(0, stddev)``, its absolute value, or its exponential.

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name (unused).

        Returns:
            Float64 weights of shape ``(n_samples, n_total)``; non-negative
            for ``halfnormal`` and positive for ``lognormal``.
        """
        del split  # unused
        weights = rng.normal(0.0, self.stddev, (n_samples, self.n_total))
        if self.weight_distribution == "halfnormal":
            return np.abs(weights)
        if self.weight_distribution == "lognormal":
            return np.exp(weights)
        return weights

    def log_density(self, theta: np.ndarray) -> float:
        """Return the log density up to a constant.

        Args:
            theta: Weights of shape ``(n_total,)``.

        Returns:
            ``-0.5 * sum(theta**2) / stddev**2`` for ``gaussian`` and
            ``halfnormal`` (``-inf`` if a weight is negative), and
            ``-0.5 * sum(log(theta)**2) / stddev**2 - sum(log(theta))`` for
            ``lognormal`` (``-inf`` if a weight is not positive).

        Raises:
            ValueError: If ``theta`` does not have shape ``(n_total,)``.
        """
        if np.shape(theta) != (self.n_total,):
            raise ValueError(
                f"theta needs shape {(self.n_total,)}, got {np.shape(theta)}"
            )
        if self.weight_distribution == "halfnormal" and np.any(np.less(theta, 0.0)):
            return -np.inf
        if self.weight_distribution == "lognormal":
            if not np.all(np.greater(theta, 0.0)):
                return -np.inf
            log_theta = np.log(theta)
            return float(
                -0.5 * np.sum(np.square(log_theta)) / self.stddev**2 - np.sum(log_theta)
            )
        return -0.5 * float(np.sum(np.square(theta))) / self.stddev**2


@lru_cache(maxsize=4)
def _rbf_design(prior: RBFFieldPrior, grid: Grid) -> np.ndarray:
    """Return the read-only design matrix of a prior on a grid, cached.

    Args:
        prior: The prior; hashable as a frozen dataclass of tuples.
        grid: Grid with every axis of ``prior.axis_names``.

    Returns:
        Float64 array of shape ``(n_points, n_total)``.
    """
    r = cdist(_coordinates(grid, prior.axis_names), prior.centers())
    design = _rbf_profile(prior.kernel, r / prior.length_scale, len(prior.axis_names))
    design.flags.writeable = False
    return design


# --------------------------------------
# Loaded from Files
# --------------------------------------


@dataclass(frozen=True)
class LoadedParams(Prior):
    """Parameters loaded from files, one file per split.

    Attributes:
        variables: Sampled variables; any sequence is converted to a tuple.
        param_files: Path of the parameter file for each split.
        stddev: Optional positive scale per variable for nearest-parameter
            distances, shared by its elements.
    """

    param_files: Mapping[str, Path]
    stddev: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        """Validate the variables and the scale.

        Raises:
            ValueError: If the variables are no valid layout, or ``stddev`` is
                given and its length differs from the number of variables or a
                value is not positive.
        """
        object.__setattr__(self, "variables", tuple(self.variables))
        if self.stddev is None:
            VariableLayout(self.variables)
            return
        _check_per_variable(self.variables, stddev=self.stddev)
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
            Float64 parameters of shape ``(n_samples, n_values)``.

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
        expected = (n_samples, VariableLayout(self.variables).n_values)
        if param.shape != expected:
            raise ValueError(
                f"parameter file {path} has shape {param.shape}, expected {expected}"
            )
        return np.asarray(param, dtype=np.float64)
