# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Named variables on grids and their layout in a flat vector.

A ``Variable`` is one named quantity with one value per point of its grid;
``Variable(name)`` is a scalar on the empty grid, a state variable lives on the
model's grid, and a vector without coordinates on an index grid.

A ``VariableLayout`` concatenates variables in order, each flattened in C order,
into a flat vector of length ``flat_size``. The ``params`` file, the full
parameter vector, ``theta``, and the chain use this layout; the variables live
in the metadata, one ``Variable.record()`` per column.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from scientific_data_factory.grid import Grid


@dataclass(frozen=True)
class Variable:
    """Named quantity with one value per point of its grid.

    Attributes:
        name: Variable name.
        grid: Grid of the values; the default empty grid makes a scalar.
    """

    name: str
    grid: Grid = field(default_factory=Grid)

    def __post_init__(self) -> None:
        """Validate the name.

        Raises:
            ValueError: If the name is empty.
        """
        if not self.name:
            raise ValueError("variable name must not be empty")

    # --------------------------------------
    # Variable: Recorder interface
    # --------------------------------------

    def record(self) -> dict[str, Any]:
        """Return the JSON form, a column entry of a sidecar.

        Returns:
            ``{"name": ..., "grid": grid.record()}``.
        """
        return {"name": self.name, "grid": self.grid.record()}


@dataclass(frozen=True)
class VariableLayout:
    """Layout of variables in a flat vector, in order, each flattened in C order.

    Attributes:
        variables: At least one variable, with unique names.
    """

    variables: tuple[Variable, ...]

    def __post_init__(self) -> None:
        """Validate the variables.

        Raises:
            ValueError: If there is no variable or two variables share a name.
        """
        if not self.variables:
            raise ValueError("a variable layout needs at least one variable")
        names = [v.name for v in self.variables]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate variable names: {names}")

    @property
    def names(self) -> tuple[str, ...]:
        """Variable names in order."""
        return tuple(v.name for v in self.variables)

    @property
    def flat_size(self) -> int:
        """Length of the flat vector, the sum of the variables' `grid.n_points`."""
        return sum(v.grid.n_points for v in self.variables)

    @property
    def slices(self) -> dict[str, slice]:
        """Slice of each variable in the flat vector, by name, in order."""
        result: dict[str, slice] = {}
        start = 0
        for v in self.variables:
            result[v.name] = slice(start, start + v.grid.n_points)
            start += v.grid.n_points
        return result

    def check_keys(self, values: Mapping[str, object], label: str) -> None:
        """Check that a mapping has exactly the variable names as keys.

        Args:
            values: Values by variable name.
            label: What the values are, for the error message, e.g. ``"mean"``.

        Raises:
            ValueError: If the keys differ from the variable names.
        """
        if sorted(values) != sorted(self.names):
            raise ValueError(
                f"{label} must have the keys {list(self.names)}, got {list(values)}"
            )

    def unflatten(self, flat: np.ndarray) -> dict[str, np.ndarray]:
        """Split flat vectors into the variables.

        Args:
            flat: Flat vectors, shape ``(..., flat_size)``.

        Returns:
            A view of shape ``(..., *grid.shape)`` per variable name, in order.

        Raises:
            ValueError: If the last axis of ``flat`` does not have ``flat_size``
                entries.
        """
        flat = np.asarray(flat)
        if flat.ndim < 1 or flat.shape[-1] != self.flat_size:
            raise ValueError(
                f"flat vectors need a last axis of {self.flat_size} values, "
                f"got shape {flat.shape}"
            )
        batch = flat.shape[:-1]
        slices = self.slices
        return {
            v.name: flat[..., slices[v.name]].reshape(batch + v.grid.shape)
            for v in self.variables
        }

    def flatten(self, values: Mapping[str, ArrayLike]) -> np.ndarray:
        """Concatenate the variables into flat vectors, the inverse of ``unflatten``.

        Args:
            values: Array per variable name, shape ``(..., *grid.shape)`` with
                the same leading axes for every variable.

        Returns:
            The flat vectors, shape ``(..., flat_size)``.

        Raises:
            ValueError: If the names of ``values`` differ from the variable
                names, an array does not end in its variable's grid shape, or
                the leading axes differ.
        """
        self.check_keys(values, "values")
        parts: list[np.ndarray] = []
        batch: tuple[int, ...] | None = None
        for v in self.variables:
            array = np.asarray(values[v.name])
            shape = v.grid.shape
            n_batch = array.ndim - len(shape)
            if n_batch < 0 or array.shape[n_batch:] != shape:
                raise ValueError(
                    f"variable {v.name!r} needs shape (..., *{shape}), "
                    f"got {array.shape}"
                )
            if batch is None:
                batch = array.shape[:n_batch]
            elif array.shape[:n_batch] != batch:
                raise ValueError(
                    f"variable {v.name!r} has leading axes {array.shape[:n_batch]}, "
                    f"expected {batch}"
                )
            parts.append(array.reshape(*array.shape[:n_batch], v.grid.n_points))
        return np.concatenate(parts, axis=-1)

    def broadcast(self, values: Mapping[str, ArrayLike]) -> np.ndarray:
        """Give each element of a variable its variable's value, in flat vectors.

        Each value is broadcast to its variable's grid shape, and the result is
        flattened as by ``flatten``.

        Args:
            values: Value per variable name, shape ``(...)`` with the same
                leading axes for every variable, e.g. ``()`` for a scalar or
                ``(2,)`` for a pair.

        Returns:
            The flat vectors, shape ``(..., flat_size)``.

        Raises:
            ValueError: If the names of ``values`` differ from the variable
                names or the leading axes differ.
        """
        self.check_keys(values, "values")
        expanded: dict[str, np.ndarray] = {}
        for v in self.variables:
            value = np.asarray(values[v.name])
            shape = v.grid.shape
            # append one axis of length 1 per grid axis, then broadcast to the grid
            array = value.reshape(value.shape + (1,) * len(shape))
            expanded[v.name] = np.broadcast_to(array, value.shape + shape)
        return self.flatten(expanded)
