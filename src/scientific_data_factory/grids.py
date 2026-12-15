# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Grids of named axes with explicit points.

A grid is the tensor product of its axes; a variable has one value per grid
point, and the points are flattened in C order in the output files. The empty
grid has no axis, shape `()`, and one point.

An axis records how its points are made: a uniform axis as `(start, step, n)`,
any other axis as its points. Equality, hashing, and the grid tag come from
that record.
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from scientific_data_factory.naming import check_axis_name

# --------------------------------------
# Axis
# --------------------------------------


@dataclass(frozen=True, init=False, eq=False)
class Axis:
    """Named coordinate with strictly increasing points.

    Attributes:
        name: Axis name; also the datatype of its coordinate file.
        points: The coordinates, a read-only float64 array.
        uniform: `(start, step, n)` if the points are
            `start + step * arange(n)`, else `None`.
    """

    name: str
    points: np.ndarray
    uniform: tuple[float, float, int] | None

    def __init__(
        self,
        name: str,
        points: ArrayLike,
        uniform: tuple[float, float, int] | None = None,
    ) -> None:
        """Validate the name and the points, and store a read-only copy.

        Args:
            name: Axis name.
            points: Any 1-D sequence or array of numbers.
            uniform: `(start, step, n)` that made the points; given by
                `uniform_axis`.

        Raises:
            ValueError: If the name is not a valid axis name
                (`naming.check_axis_name`), the points are not 1-D, empty, not
                finite, or not strictly increasing, or `uniform` does not
                make exactly the points.
        """
        check_axis_name(name)
        values = np.array(points, dtype=np.float64)
        if values.ndim != 1 or values.size < 1:
            raise ValueError(
                f"axis {name!r} needs a 1-D sequence of at least 1 point, "
                f"got shape {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"axis {name!r} has non-finite points")
        if not np.all(np.diff(values) > 0):
            raise ValueError(f"axis {name!r} points must be strictly increasing")
        if uniform is not None:
            start, step, n = float(uniform[0]), float(uniform[1]), int(uniform[2])
            if not np.array_equal(
                values, start + step * np.arange(n, dtype=np.float64)
            ):
                raise ValueError(
                    f"axis {name!r}: uniform {uniform} does not make its points"
                )
            uniform = (start, step, n)
        values.flags.writeable = False
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "points", values)
        object.__setattr__(self, "uniform", uniform)

    def __reduce__(self) -> tuple[Any, ...]:
        """Rebuild through `__init__`, so a copy is validated and read-only."""
        return (Axis, (self.name, self.points, self.uniform))

    # --------------------------------------
    # Axis: Recorder interface
    # --------------------------------------

    def record(self) -> dict[str, Any]:
        """Return how the points are made.

        Returns:
            `{"name", "start", "step", "n"}` for a uniform axis, else
            `{"name", "points"}`.
        """
        if self.uniform is not None:
            start, step, n = self.uniform
            return {"name": self.name, "start": start, "step": step, "n": n}
        return {"name": self.name, "points": self.points.tolist()}

    def __eq__(self, other: object) -> bool:
        """Return whether both axes have the same record."""
        if not isinstance(other, Axis):
            return NotImplemented
        return self.record() == other.record()

    def __hash__(self) -> int:
        """Return the hash of the record."""
        return hash(json.dumps(self.record(), sort_keys=True))


def uniform_axis(name: str, start: float, step: float, n: int) -> Axis:
    """Return the axis of the points `start + step * arange(n)`.

    Args:
        name: Axis name.
        start: First point.
        step: Distance of neighbouring points.
        n: Number of points.

    Returns:
        The axis, which records `(start, step, n)`.

    Raises:
        ValueError: If `n < 1` or `step <= 0`.
    """
    if n < 1:
        raise ValueError(f"axis {name!r} needs at least 1 point, got {n}")
    if not step > 0:
        raise ValueError(f"axis {name!r} needs a positive step, got {step}")
    points = float(start) + float(step) * np.arange(n, dtype=np.float64)
    return Axis(name, points, (start, step, n))


# --------------------------------------
# Grid
# --------------------------------------


@dataclass(frozen=True)
class Grid:
    """Tensor product of zero or more named axes.

    Attributes:
        axes: The axes in order, with unique names; the grid's shape is their
            sizes.
    """

    axes: tuple[Axis, ...] = ()

    def __post_init__(self) -> None:
        """Validate the axes and store them as a tuple.

        Raises:
            ValueError: If two axes share a name.
        """
        axes = tuple(self.axes)
        names = [axis.name for axis in axes]
        if len(set(names)) != len(names):
            raise ValueError(f"axis names must be unique, got {names}")
        object.__setattr__(self, "axes", axes)

    @property
    def shape(self) -> tuple[int, ...]:
        """Number of points per axis."""
        return tuple(axis.points.size for axis in self.axes)

    @property
    def n_points(self) -> int:
        """Total number of grid points, the product of `shape`."""
        return math.prod(self.shape)

    @property
    def axis_names(self) -> tuple[str, ...]:
        """Axis names in order."""
        return tuple(axis.name for axis in self.axes)

    def points(self, name: str) -> np.ndarray:
        """Return the points of one axis.

        Args:
            name: Axis name.

        Returns:
            The read-only float64 points, shape `(size,)`.

        Raises:
            KeyError: If the grid has no axis of that name.
        """
        for axis in self.axes:
            if axis.name == name:
                return axis.points
        raise KeyError(
            f"unknown axis {name!r}; the grid has the axes {self.axis_names}"
        )

    def subgrid(self, strides: Mapping[str, int]) -> "Grid":
        """Return every `k`-th point per axis, copying the points bit for bit.

        Args:
            strides: Stride per axis name; a missing axis has stride 1.

        Returns:
            The subgrid, with the same axis names and explicit points.

        Raises:
            ValueError: If a stride names an unknown axis or is below 1.
        """
        unknown = sorted(set(strides) - set(self.axis_names))
        if unknown:
            raise ValueError(
                f"unknown axes {unknown} in strides; the grid has the axes {self.axis_names}"
            )
        for name, stride in strides.items():
            if stride < 1:
                raise ValueError(
                    f"stride of axis {name!r} must be at least 1, got {stride}"
                )
        return Grid(
            tuple(
                Axis(axis.name, axis.points[:: strides.get(axis.name, 1)])
                for axis in self.axes
            )
        )

    def describe(self) -> str:
        """Return a one-line description for printing.

        Returns:
            One `{name}: {size} points in [{first}, {last}]` entry per axis,
            or `no axes`.
        """
        if not self.axes:
            return "no axes"
        return ", ".join(
            f"{axis.name}: {axis.points.size} points in "
            f"[{axis.points[0]:g}, {axis.points[-1]:g}]"
            for axis in self.axes
        )

    # --------------------------------------
    # Grid: Recorder interface
    # --------------------------------------

    def record(self) -> dict[str, Any]:
        """Return the records of the axes.

        Returns:
            `{"axes": [axis.record(), ...]}`.
        """
        return {"axes": [axis.record() for axis in self.axes]}

    # --------------------------------------
    # Grid: Tagger interface
    # --------------------------------------

    def tag(self) -> tuple[str, ...]:
        """Return the file name token of the grid.

        Returns:
            `("g" + the first 8 hex digits of the sha256 of the record,)`,
            or `()` for the empty grid.
        """
        if not self.axes:
            return ()
        text = json.dumps(self.record(), sort_keys=True, separators=(",", ":"))
        return (f"g{hashlib.sha256(text.encode()).hexdigest()[:8]}",)


# --------------------------------------
# Grid generators
# --------------------------------------


def time_grid(nt: int, dt: float, t0: float = 0.0) -> Grid:
    """Return the grid of the single uniform axis `timesteps`.

    Args:
        nt: Number of time points.
        dt: Time step.
        t0: First time point.

    Returns:
        The grid of the points `t0 + dt * arange(nt)`.

    Raises:
        ValueError: If `nt < 1` or `dt <= 0`.
    """
    if nt < 1:
        raise ValueError(f"nt must be at least 1, got {nt}")
    if not dt > 0:
        raise ValueError(f"dt must be positive, got {dt}")
    return Grid((uniform_axis("timesteps", t0, dt, nt),))


# TODO: rename to time_grid_settings


def time_settings(grid: Grid) -> tuple[int, float, float] | None:
    """Return `(nt, dt, t0)` of a grid made by `time_grid`.

    Args:
        grid: Grid to inspect.

    Returns:
        `(nt, dt, t0)`, or `None` if the grid is not one uniform axis
        `timesteps`.
    """
    if grid.axis_names != ("timesteps",) or grid.axes[0].uniform is None:
        return None
    t0, dt, nt = grid.axes[0].uniform
    return nt, dt, t0


# TODO: relation of the following function to other code is unclear


def index_grid(axis: str, n: int) -> Grid:
    """Return the grid of one index axis with the points `0, 1, ..., n-1`.

    Args:
        axis: Axis name.
        n: Number of points.

    Returns:
        The grid, for a vector without coordinates.

    Raises:
        ValueError: If `n < 1`.
    """
    return Grid((uniform_axis(axis, 0.0, 1.0, n),))


def lattice_grid(
    axis_names: Sequence[str],
    lower: Sequence[float],
    upper: Sequence[float],
    n_centers: Sequence[int],
) -> Grid:
    """Return a regular lattice in the box `[lower, upper]`.

    Args:
        axis_names: Axis names, in the order of the lattice.
        lower: Lower corner of the box, one entry per axis.
        upper: Upper corner of the box, one entry per axis.
        n_centers: Number of points per axis; an axis with one point puts it at
            the midpoint of `[lower, upper]`.

    Returns:
        The grid with one uniform axis per name, or an explicit midpoint axis
        for `n = 1`.

    Raises:
        ValueError: If the sequences differ in length, an axis has fewer than
            1 point, or a box is empty.
    """
    n_axes = len(axis_names)
    if not (len(lower) == len(upper) == len(n_centers) == n_axes):
        raise ValueError(
            f"lower, upper, and n_centers need one entry per axis {list(axis_names)}, "
            f"got {list(lower)}, {list(upper)}, {list(n_centers)}"
        )
    axes = []
    for name, lo, hi, n in zip(axis_names, lower, upper, n_centers):
        if n < 1:
            raise ValueError(f"axis {name!r} needs at least 1 point, got {n}")
        if not (lo < hi or (n == 1 and lo == hi)):
            raise ValueError(
                f"axis {name!r} needs lower < upper, got lower={lo}, upper={hi}"
            )
        if n == 1:
            axes.append(Axis(name, [0.5 * (lo + hi)]))
        else:
            axes.append(uniform_axis(name, lo, (hi - lo) / (n - 1), n))
    return Grid(tuple(axes))


# TODO: relation of the following function to other code is unclear


def coordinates(grid: Grid, axis_names: Sequence[str]) -> np.ndarray:
    """Return the coordinates of the grid points over some axes in C order.

    Args:
        grid: Grid whose points are listed.
        axis_names: Names of the axes, in the order of the coordinates.

    Returns:
        Float64 array of shape `(n_points, len(axis_names))`, with
        `n_points` the product of the sizes of the named axes; the last axis
        varies fastest.

    Raises:
        KeyError: If `grid` has no axis of one of the names.
    """
    mesh = np.meshgrid(*(grid.points(n) for n in axis_names), indexing="ij")
    return np.stack([m.ravel() for m in mesh], axis=-1)
