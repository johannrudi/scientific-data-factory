# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Named variables on grids, their layout in a flat vector, and maps between them.

A `Variable` is one named quantity with one or more values that are supported on a grid.
`Variable(name)` is a scalar where the grid is empty.

A `VariableLayout` concatenates variables in order, each flattened in C row-major
order, into a flat vector of length `flat_size`.

A `VariableMap` maps the values of named variables to the values of new named variables.
The concrete maps live in `variable_maps`. Variable maps can be chained; only a subset
of the variables can be named, and every other variable passes through unchanged.
"""

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from scientific_data_factory.components import Component
from scientific_data_factory.grids import Grid

# --------------------------------------
# Variable & VariableLayout
# --------------------------------------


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
            `{"name": ..., "grid": grid.record()}`.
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
            label: What the values are, for the error message, e.g. `"mean"`.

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
            flat: Flat vectors, shape `(..., flat_size)`.

        Returns:
            A view of shape `(..., *grid.shape)` per variable name, in order.

        Raises:
            ValueError: If the last axis of `flat` does not have `flat_size`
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
        """Concatenate the variables into flat vectors, the inverse of `unflatten`.

        Args:
            values: Array per variable name, shape `(..., *grid.shape)` with
                the same leading axes for every variable.

        Returns:
            The flat vectors, shape `(..., flat_size)`.

        Raises:
            ValueError: If the names of `values` differ from the variable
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
        flattened as by `flatten`.

        Args:
            values: Value per variable name, shape `(...)` with the same
                leading axes for every variable, e.g. `()` for a scalar or
                `(2,)` for a pair.

        Returns:
            The flat vectors, shape `(..., flat_size)`.

        Raises:
            ValueError: If the names of `values` differ from the variable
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


# --------------------------------------
# VariableMap Interface
# --------------------------------------


@dataclass(frozen=True)
class VariableMap(Component):
    """Deterministic map from the values of input variables to output variables.

    Values are arrays of shape `(..., *grid.shape)` by variable name, with the
    same leading axes for every variable, so one call maps a batch of rows.
    """

    @property
    @abstractmethod
    def inputs(self) -> tuple[Variable, ...]:
        """Variables the map consumes, at least one, with unique names."""

    @property
    @abstractmethod
    def outputs(self) -> tuple[Variable, ...]:
        """Variables the map produces, at least one, with unique names."""

    # TODO: should the "apply" method rather be "__call__"?
    @abstractmethod
    def apply(self, values: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Map the values of the inputs to the values of the outputs.

        Args:
            values: Array of shape `(..., *grid.shape)` per input name.

        Returns:
            Array of shape `(..., *grid.shape)` per output name, with the
            leading axes of the inputs.
        """


def chain_variables(
    maps: Sequence[VariableMap], variables: Sequence[Variable]
) -> tuple[Variable, ...]:
    """Check a chain of maps and return the variables after its last map.

    Each map consumes its inputs and adds its outputs; every other variable
    passes through. An output takes a name that no variable before it had, so
    a name means one quantity along the chain.

    Args:
        maps: The maps, in the order they are applied.
        variables: Variables before the first map.

    Returns:
        The variables after the last map: the passed-through variables in
        their order, then the outputs in the order of the maps.

    Raises:
        ValueError: If a map has no valid layout of inputs or outputs, needs an
            input that is missing or has another grid, or reuses a name.
    """
    current = {v.name: v for v in VariableLayout(tuple(variables)).variables}
    seen = set(current)
    for i, m in enumerate(maps):
        what = f"map {i} ({type(m).__name__})"
        try:
            VariableLayout(m.inputs)
            VariableLayout(m.outputs)
        except ValueError as err:
            raise ValueError(f"{what}: {err}") from err
        for v in m.inputs:
            if v.name not in current:
                raise ValueError(
                    f"{what} needs the input {v.name!r}; available: {list(current)}"
                )
            if current[v.name].grid != v.grid:
                raise ValueError(
                    f"{what} needs {v.name!r} on the grid ({v.grid.describe()}), "
                    f"got the grid ({current[v.name].grid.describe()})"
                )
        for v in m.inputs:
            del current[v.name]
        for v in m.outputs:
            if v.name in seen:
                raise ValueError(
                    f"{what} output {v.name!r} reuses a name of the chain; "
                    f"used: {sorted(seen)}"
                )
            seen.add(v.name)
            current[v.name] = v
    return tuple(current.values())


def apply_maps(
    maps: Sequence[VariableMap], values: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Apply a chain of maps to values by variable name.

    The chain is checked by `chain_variables` beforehand.

    Args:
        maps: The maps, in the order they are applied.
        values: Array of shape `(..., *grid.shape)` per variable name.

    Returns:
        The values after the last map: the passed-through values, then the
        outputs in the order of the maps.
    """
    current = dict(values)
    for m in maps:
        outputs = m.apply({v.name: current.pop(v.name) for v in m.inputs})
        names = [v.name for v in m.outputs]
        assert sorted(outputs) == sorted(names), (
            f"expected the outputs {names} of {type(m).__name__}, got {list(outputs)}"
        )
        current.update({name: outputs[name] for name in names})
    return current
