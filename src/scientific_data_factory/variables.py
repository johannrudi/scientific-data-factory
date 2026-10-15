"""Named variables of fixed shape and their flat layout.

A row's variables are concatenated in declaration order, each flattened in C
order, into a flat vector of length ``n_values``. The ``params`` file, the
full parameter vector, ``theta``, and the chain use this layout; the shapes live
in the metadata as column entries.
"""

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from scientific_data_factory.grid import Grid


@dataclass(frozen=True)
class Variable:
    """Named array of fixed shape; the default shape ``()`` is a scalar.

    Attributes:
        name: Variable name.
        shape: Array shape; any sequence of non-negative integers is converted
            to a tuple of ints.
    """

    name: str
    shape: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Validate the name and the shape, and store the shape as a tuple.

        Raises:
            ValueError: If the name is empty or a dimension is negative.
            TypeError: If a dimension is not an integer.
        """
        if not self.name:
            raise ValueError("variable name must not be empty")
        shape = tuple(operator.index(n) for n in self.shape)
        if any(n < 0 for n in shape):
            raise ValueError(
                f"shape of variable {self.name!r} must be non-negative, got {shape}"
            )
        object.__setattr__(self, "shape", shape)

    @property
    def size(self) -> int:
        """Number of elements, the product of ``shape``."""
        return math.prod(self.shape)


def scalars(*names: str) -> tuple[Variable, ...]:
    """Return one scalar variable per name.

    Args:
        names: Variable names.

    Returns:
        The variables of shape ``()``.
    """
    return tuple(Variable(name) for name in names)


def check_variables(variables: Sequence[Variable], what: str) -> None:
    """Check that there is at least one variable and the names are unique.

    Args:
        variables: The variables.
        what: Description of the variables used in the error message.

    Raises:
        ValueError: If there is no variable or two variables share a name.
    """
    if not variables:
        raise ValueError(f"{what} must have at least one variable")
    names = [v.name for v in variables]
    if len(set(names)) != len(names):
        raise ValueError(f"{what} has duplicate variable names: {names}")


def n_values(variables: Sequence[Variable]) -> int:
    """Return the length of the flat layout.

    Args:
        variables: The variables.

    Returns:
        The sum of the variable sizes.
    """
    return sum(v.size for v in variables)


def slices(variables: Sequence[Variable]) -> dict[str, slice]:
    """Return each variable's slice into the flat layout.

    Args:
        variables: The variables.

    Returns:
        Slice per variable name, in declaration order.
    """
    result: dict[str, slice] = {}
    start = 0
    for v in variables:
        result[v.name] = slice(start, start + v.size)
        start += v.size
    return result


def unflatten(variables: Sequence[Variable], flat: np.ndarray) -> dict[str, np.ndarray]:
    """Split flat vectors into the variables.

    Args:
        variables: The variables.
        flat: Flat vectors, shape ``(..., n_values)``.

    Returns:
        A view of shape ``(..., *shape)`` per variable name, in declaration order.

    Raises:
        ValueError: If the last axis of ``flat`` does not have ``n_values``
            entries.
    """
    flat = np.asarray(flat)
    expected = n_values(variables)
    if flat.ndim < 1 or flat.shape[-1] != expected:
        raise ValueError(
            f"flat vectors need a last axis of {expected} values, got shape {flat.shape}"
        )
    batch = flat.shape[:-1]
    return {
        name: flat[..., s].reshape(batch + v.shape)
        for v, (name, s) in zip(variables, slices(variables).items())
    }


def flatten(
    variables: Sequence[Variable], values: Mapping[str, ArrayLike]
) -> np.ndarray:
    """Concatenate the variables into flat vectors, the inverse of ``unflatten``.

    Args:
        variables: The variables.
        values: Array per variable name, shape ``(..., *shape)`` with the same
            leading axes for every variable.

    Returns:
        The flat vectors, shape ``(..., n_values)``.

    Raises:
        ValueError: If the names of ``values`` differ from the variable names,
            an array does not end in its variable's shape, or the leading axes
            differ.
    """
    names = [v.name for v in variables]
    if sorted(values) != sorted(names):
        raise ValueError(f"values must have the keys {names}, got {list(values)}")
    parts: list[np.ndarray] = []
    batch: tuple[int, ...] | None = None
    for v in variables:
        array = np.asarray(values[v.name])
        n_batch = array.ndim - len(v.shape)
        if n_batch < 0 or array.shape[n_batch:] != v.shape:
            raise ValueError(
                f"variable {v.name!r} needs shape (..., *{v.shape}), got {array.shape}"
            )
        if batch is None:
            batch = array.shape[:n_batch]
        elif array.shape[:n_batch] != batch:
            raise ValueError(
                f"variable {v.name!r} has leading axes {array.shape[:n_batch]}, "
                f"expected {batch}"
            )
        parts.append(array.reshape(*array.shape[:n_batch], v.size))
    if not parts:
        return np.zeros((0,))
    return np.concatenate(parts, axis=-1)


def column_entries(variables: Sequence[Variable]) -> list[dict[str, Any]]:
    """Return the sidecar column entries of the variables.

    Args:
        variables: The variables.

    Returns:
        One ``{"name": ..., "shape": [...]}`` per variable.
    """
    return [{"name": v.name, "shape": list(v.shape)} for v in variables]


def state_column_entries(names: Sequence[str], grid: Grid) -> list[dict[str, Any]]:
    """Return the sidecar column entries of state variables on a grid.

    Args:
        names: State variable names.
        grid: The grid; every state variable has its shape.

    Returns:
        One ``{"name": ..., "shape": list(grid.shape)}`` per state variable.
    """
    return [{"name": name, "shape": list(grid.shape)} for name in names]
