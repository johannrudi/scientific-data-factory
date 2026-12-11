# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Named variables of fixed shape and their layout in a flat vector.

A ``Variable`` is one named array; ``Variable(name)`` is a scalar, and a state
variable on a grid is ``Variable(name, grid.shape)``. A ``VariableLayout``
concatenates variables in order, each flattened in C order, into a flat vector
of length ``n_values``. The ``params`` file, the full parameter vector,
``theta``, and the chain use this layout; the shapes live in the metadata, one
``Variable.to_dict()`` per column.
"""

import math
import operator
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, SupportsIndex

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True, init=False)
class Variable:
    """Named array of fixed shape; the default shape `()` is a scalar.

    Attributes:
        name: Variable name.
        shape: Array shape as a tuple of Python ints.
    """

    name: str
    shape: tuple[int, ...]

    def __init__(self, name: str, shape: Iterable[SupportsIndex] = ()) -> None:
        """Validate the name and the shape, and store the shape as a tuple.

        Args:
            name: Variable name.
            shape: Any sequence of non-negative integers, numpy integers
                included; converted to a tuple of Python ints, so the record
                and the spec hash see no numpy types.

        Raises:
            ValueError: If the name is empty or a dimension is negative.
            TypeError: If a dimension is not an integer.
        """
        if not name:
            raise ValueError("variable name must not be empty")
        dims = tuple(operator.index(n) for n in shape)
        if any(n < 0 for n in dims):
            raise ValueError(
                f"shape of variable {name!r} must be non-negative, got {dims}"
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "shape", dims)

    @property
    def size(self) -> int:
        """Number of elements, the product of ``shape``."""
        return math.prod(self.shape)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON form, a column entry of a sidecar.

        Returns:
            ``{"name": ..., "shape": [...]}``.
        """
        return {"name": self.name, "shape": list(self.shape)}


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
    def sizes(self) -> tuple[int, ...]:
        """Number of elements per variable, in order."""
        return tuple(v.size for v in self.variables)

    @property
    def n_values(self) -> int:
        """Length of the flat vector, the sum of ``sizes``."""
        return sum(self.sizes)

    @property
    def slices(self) -> dict[str, slice]:
        """Slice of each variable in the flat vector, by name, in order."""
        result: dict[str, slice] = {}
        start = 0
        for v in self.variables:
            result[v.name] = slice(start, start + v.size)
            start += v.size
        return result

    def unflatten(self, flat: np.ndarray) -> dict[str, np.ndarray]:
        """Split flat vectors into the variables.

        Args:
            flat: Flat vectors, shape ``(..., n_values)``.

        Returns:
            A view of shape ``(..., *shape)`` per variable name, in order.

        Raises:
            ValueError: If the last axis of ``flat`` does not have ``n_values``
                entries.
        """
        flat = np.asarray(flat)
        if flat.ndim < 1 or flat.shape[-1] != self.n_values:
            raise ValueError(
                f"flat vectors need a last axis of {self.n_values} values, "
                f"got shape {flat.shape}"
            )
        batch = flat.shape[:-1]
        slices = self.slices
        return {
            v.name: flat[..., slices[v.name]].reshape(batch + v.shape)
            for v in self.variables
        }

    def flatten(self, values: Mapping[str, ArrayLike]) -> np.ndarray:
        """Concatenate the variables into flat vectors, the inverse of ``unflatten``.

        Args:
            values: Array per variable name, shape ``(..., *shape)`` with the
                same leading axes for every variable.

        Returns:
            The flat vectors, shape ``(..., n_values)``.

        Raises:
            ValueError: If the names of ``values`` differ from the variable
                names, an array does not end in its variable's shape, or the
                leading axes differ.
        """
        if sorted(values) != sorted(self.names):
            raise ValueError(
                f"values must have the keys {list(self.names)}, got {list(values)}"
            )
        parts: list[np.ndarray] = []
        batch: tuple[int, ...] | None = None
        for v in self.variables:
            array = np.asarray(values[v.name])
            n_batch = array.ndim - len(v.shape)
            if n_batch < 0 or array.shape[n_batch:] != v.shape:
                raise ValueError(
                    f"variable {v.name!r} needs shape (..., *{v.shape}), "
                    f"got {array.shape}"
                )
            if batch is None:
                batch = array.shape[:n_batch]
            elif array.shape[:n_batch] != batch:
                raise ValueError(
                    f"variable {v.name!r} has leading axes {array.shape[:n_batch]}, "
                    f"expected {batch}"
                )
            parts.append(array.reshape(*array.shape[:n_batch], v.size))
        return np.concatenate(parts, axis=-1)
