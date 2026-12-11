# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Grids of named axes with explicit points.

A grid is the tensor product of its axes; a state variable has one value per
grid point, and the points are flattened in C order in the ``states`` file.
Models address axes by name, never by grid class, so the same model runs on a
``TimeGrid`` and on a strided ``RectilinearGrid``.
"""

import hashlib
import json
import math
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from scientific_data_factory.frozen import Frozen
from scientific_data_factory.naming import check_axis_name


@dataclass(frozen=True, init=False)
class Axis:
    """Named coordinate with explicit, strictly increasing points.

    Attributes:
        name: Axis name; also the datatype of its coordinate file.
        points: The coordinates as a tuple of Python floats.
    """

    name: str
    points: tuple[float, ...]

    def __init__(self, name: str, points: ArrayLike) -> None:
        """Validate the name and the points, and store the points as floats.

        Args:
            name: Axis name.
            points: Any 1-D sequence or array of numbers; converted to a tuple
                of Python floats, so the record and the spec hash see no numpy
                types.

        Raises:
            ValueError: If the name is not a valid axis name
                (`naming.check_axis_name`), or the points are not 1-D, empty,
                not finite, or not strictly increasing.
        """
        check_axis_name(name)
        values = np.asarray(points, dtype=np.float64)
        if values.ndim != 1 or values.size < 1:
            raise ValueError(
                f"axis {name!r} needs a 1-D sequence of at least 1 point, "
                f"got shape {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"axis {name!r} has non-finite points")
        if not np.all(np.diff(values) > 0):
            raise ValueError(f"axis {name!r} points must be strictly increasing")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "points", tuple(values.tolist()))


@dataclass(frozen=True)
class Grid(Frozen):
    """Tensor product of named axes.

    Subclasses provide `tag` and `to_dict`; a subclass that derives `axes` from
    its other fields redeclares it with `field(init=False)`.

    Attributes:
        axes: The axes in order; the grid's shape is their sizes.
    """

    axes: tuple[Axis, ...]

    @abstractmethod
    def tag(self) -> tuple[str, ...]:
        """Return the tokens the grid adds to file names."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return the grid as a JSON-serializable dict with a ``type`` key."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Number of points per axis."""
        return tuple(len(axis.points) for axis in self.axes)

    @property
    def n_points(self) -> int:
        """Total number of grid points, the product of ``shape``."""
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
            The points as float64, shape ``(size,)``.

        Raises:
            KeyError: If the grid has no axis of that name.
        """
        for axis in self.axes:
            if axis.name == name:
                return np.array(axis.points, dtype=np.float64)
        raise KeyError(
            f"unknown axis {name!r}; the grid has the axes {self.axis_names}"
        )

    def subgrid(self, strides: Mapping[str, int]) -> "RectilinearGrid":
        """Return every ``k``-th point per axis, copying the points bit for bit.

        Args:
            strides: Stride per axis name; a missing axis has stride 1.

        Returns:
            The subgrid, with the same axis names.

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
        return RectilinearGrid(
            axes=tuple(
                Axis(axis.name, axis.points[:: strides.get(axis.name, 1)])
                for axis in self.axes
            )
        )

    def describe(self) -> str:
        """Return a one-line description for printing.

        Returns:
            One ``{name}: {size} points in [{first}, {last}]`` entry per axis.
        """
        return ", ".join(
            f"{axis.name}: {len(axis.points)} points in "
            f"[{axis.points[0]:g}, {axis.points[-1]:g}]"
            for axis in self.axes
        )


@dataclass(frozen=True)
class TimeGrid(Grid):
    """Equidistant time grid with the single axis ``timesteps``.

    Attributes:
        Nt: Number of time points.
        dt: Time step.
        t0: First time point.
        axes: The single axis `timesteps`, derived from the other fields.
    """

    Nt: int
    dt: float
    t0: float = 0.0
    axes: tuple[Axis, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the grid and derive its axis.

        Raises:
            ValueError: If ``Nt < 1`` or ``dt <= 0``.
        """
        if self.Nt < 1:
            raise ValueError(f"Nt must be at least 1, got {self.Nt}")
        if not self.dt > 0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        object.__setattr__(
            self, "axes", (Axis("timesteps", tuple(self.timesteps().tolist())),)
        )

    def timesteps(self) -> np.ndarray:
        """Return exactly Nt float64 points t0 + dt * arange(Nt).

        Returns:
            The time points, shape ``(Nt,)``.
        """
        return self.t0 + self.dt * np.arange(self.Nt, dtype=np.float64)

    def points(self, name: str) -> np.ndarray:
        """Return the time points.

        Args:
            name: Axis name; must be ``timesteps``.

        Returns:
            The time points, shape ``(Nt,)``.

        Raises:
            KeyError: If ``name`` is not ``timesteps``.
        """
        if name != "timesteps":
            raise KeyError(
                f"unknown axis {name!r}; the grid has the axes ('timesteps',)"
            )
        return self.timesteps()

    def tag(self) -> tuple[str, ...]:
        """Return the file name tokens ``Nt{Nt}`` and ``dt{dt:g}``.

        Returns:
            The two tokens.

        Raises:
            ValueError: If ``dt`` has more than 6 significant digits and would
                collide with another ``dt`` under ``{:g}``.
        """
        dt = self.dt
        if abs(float(f"{dt:g}") - dt) > 1e-9 * abs(dt):
            raise ValueError(
                f"dt={dt!r} would collide with another dt in the file name; "
                "use a dt with at most 6 significant digits"
            )
        return (f"Nt{self.Nt}", f"dt{dt:g}")

    def to_dict(self) -> dict[str, Any]:
        """Return ``{"type": "time", "Nt", "dt", "t0"}``.

        Returns:
            The JSON-serializable dict.
        """
        return {
            "type": "time",
            "Nt": int(self.Nt),
            "dt": float(self.dt),
            "t0": float(self.t0),
        }

    def describe(self) -> str:
        """Return a one-line description for printing.

        Returns:
            ``time grid Nt={Nt}, dt={dt:g}, t0={t0:g}``.
        """
        return f"time grid Nt={self.Nt}, dt={self.dt:g}, t0={self.t0:g}"


@dataclass(frozen=True)
class RectilinearGrid(Grid):
    """Axis-aligned grid with explicit, possibly unevenly spaced points per axis.

    Attributes:
        axes: At least one axis, with unique names.
    """

    def __post_init__(self) -> None:
        """Validate the axes and store them as a tuple.

        Raises:
            ValueError: If there is no axis or two axes share a name.
        """
        axes = tuple(self.axes)
        if not axes:
            raise ValueError("a rectilinear grid needs at least one axis")
        names = [axis.name for axis in axes]
        if len(set(names)) != len(names):
            raise ValueError(f"axis names must be unique, got {names}")
        object.__setattr__(self, "axes", axes)

    def tag(self) -> tuple[str, ...]:
        """Return one ``{name}{size}`` token per axis and a hash of the points.

        The hash token ``g`` + the first 8 hex digits of the sha256 of
        ``to_dict()`` tells apart grids whose size tokens agree.

        Returns:
            The tokens, e.g. ``("q4", "x5", "g3f9a1c2")``.
        """
        text = json.dumps(self.to_dict(), sort_keys=True)
        digest = hashlib.sha256(text.encode()).hexdigest()[:8]
        return (*(f"{axis.name}{len(axis.points)}" for axis in self.axes), f"g{digest}")

    def to_dict(self) -> dict[str, Any]:
        """Return ``{"type": "rectilinear", "axes": [{"name", "points"}, ...]}``.

        Returns:
            The JSON-serializable dict.
        """
        return {
            "type": "rectilinear",
            "axes": [
                {"name": axis.name, "points": list(axis.points)} for axis in self.axes
            ],
        }
