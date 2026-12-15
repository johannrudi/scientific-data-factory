# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Maps that apply one function to each element of one variable.

The output has a new name and the grid of the input, e.g. `Exp` turns a
Gaussian variable `log_weights` into log-normal `weights`.
"""

import math
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from scientific_data_factory.variables import Variable, VariableMap


@dataclass(frozen=True)
class ElementwiseMap(VariableMap):
    """Map of each element of one variable to a variable of a new name on its grid.

    Attributes:
        input: Variable that the map consumes.
        output: Name of the variable that the map produces.
    """

    input: Variable
    output: str

    def __post_init__(self) -> None:
        """Validate the output name.

        Raises:
            ValueError: If the output name is empty.
        """
        Variable(self.output)

    @property
    def inputs(self) -> tuple[Variable, ...]:
        """The single input variable."""
        return (self.input,)

    @property
    def outputs(self) -> tuple[Variable, ...]:
        """The single output variable, on the grid of the input."""
        return (Variable(self.output, self.input.grid),)

    @abstractmethod
    def function(self, values: np.ndarray) -> np.ndarray:
        """Apply the function to each element.

        Args:
            values: Float64 values of any shape.

        Returns:
            Float64 values of the same shape.
        """

    def apply(self, values: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Apply the function to each element of the input.

        Args:
            values: Array of shape `(..., *grid.shape)` for the input name.

        Returns:
            The array of the same shape for the output name.
        """
        x = np.asarray(values[self.input.name], dtype=np.float64)
        return {self.output: self.function(x)}


@dataclass(frozen=True)
class Exp(ElementwiseMap):
    """Exponential of each element; Gaussian inputs give log-normal outputs."""

    def function(self, values: np.ndarray) -> np.ndarray:
        """Return `exp(values)`.

        Args:
            values: Float64 values of any shape.

        Returns:
            Positive values of the same shape.
        """
        return np.exp(values)


@dataclass(frozen=True)
class Abs(ElementwiseMap):
    """Absolute value of each element; Gaussian inputs give half-normal outputs."""

    def function(self, values: np.ndarray) -> np.ndarray:
        """Return `abs(values)`.

        Args:
            values: Float64 values of any shape.

        Returns:
            Non-negative values of the same shape.
        """
        return np.abs(values)


@dataclass(frozen=True)
class Affine(ElementwiseMap):
    """Affine function `scale * x + shift` of each element.

    Attributes:
        scale: Factor of each element.
        shift: Summand of each element.
    """

    scale: float = 1.0
    shift: float = 0.0

    def __post_init__(self) -> None:
        """Validate the output name, the scale, and the shift.

        Raises:
            ValueError: If the output name is empty, or `scale` or `shift`
                is not finite.
        """
        super().__post_init__()
        if not (math.isfinite(self.scale) and math.isfinite(self.shift)):
            raise ValueError(
                f"scale and shift must be finite, got {self.scale} and {self.shift}"
            )

    def function(self, values: np.ndarray) -> np.ndarray:
        """Return `scale * values + shift`.

        Args:
            values: Float64 values of any shape.

        Returns:
            Values of the same shape.
        """
        return self.scale * values + self.shift
