# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Expansion of weights in radial basis functions (RBFs).

The field over the axes of the centers is `s(x) = sum_j w_j phi(||x - c_j|| /
length_scale)`, with the centers `c_j` at the points of the grid of the
weights, usually a regular lattice from `grids.lattice_grid`, and the field
evaluated at the points of the grid of the output. With `normalize`, the
field is the kernel-weighted average `sum_j w_j phi_j(x) / sum_j phi_j(x)`, so
unit weights give a unit field. See feature plan 2026.007 for the
mathematics of the kernels.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial.distance import cdist

from scientific_data_factory.grids import coordinates
from scientific_data_factory.variables import Variable, VariableMap

RBF_KERNELS = ("gaussian", "imq", "wendland")


def rbf_profile(kernel: str, r: np.ndarray, n_axes: int) -> np.ndarray:
    """Return the radial profile of a kernel at scaled distances.

    Args:
        kernel: One of `RBF_KERNELS`.
        r: Scaled distances `||x - c|| / length_scale`, non-negative.
        n_axes: Number of axes `d`; sets the Wendland exponent.

    Returns:
        `exp(-r**2)` for `gaussian`, `(1 + r**2)**(-1/2)` for `imq`,
        and the Wendland function `(1 - r)_+**(l + 1) * ((l + 1) r + 1)`
        with `l = d // 2 + 2` for `wendland`; same shape as `r`.

    Raises:
        ValueError: If `kernel` is not in `RBF_KERNELS`.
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
class RBFExpansion(VariableMap):
    """Field at the points of the output grid from RBF weights at the input grid.

    The design matrix of `n_points * n_centers` float64 values is stored
    dense and cached.

    Attributes:
        input: Weights, one per center, on the grid of the centers; its axes
            share one length unit.
        output: Field, on a grid with as many axes as the centers.
        output_axes: Axis of the output grid that pairs with each axis of the
            centers, in the order of the center axes. The names of the center
            axes and the output axes may differ, e.g. so that the coordinate
            files of the centers do not share the names of the output's.
            Paired axes must share one length unit.
        kernel: Radial profile, one of `RBF_KERNELS`.
        length_scale: Shape parameter in the unit of the axes; the support
            radius for `wendland`.
        normalize: Divide by the sum of the kernels, so the field is the
            kernel-weighted average of the weights.
    """

    input: Variable
    output: Variable
    output_axes: tuple[str, ...]
    kernel: str = "gaussian"
    length_scale: float = 1.0
    normalize: bool = False

    def __post_init__(self) -> None:
        """Validate the grids and the settings of the kernel.

        Raises:
            ValueError: If the input grid has no axis, `output_axes` does not
                name each axis of the output grid once, one per axis of the
                centers, `length_scale` is not positive, or `kernel` is not in
                `RBF_KERNELS`.
        """
        if not self.input.grid.axes:
            raise ValueError("the grid of the centers needs at least one axis")
        if len(self.output_axes) != len(self.input.grid.axes) or sorted(
            self.output_axes
        ) != sorted(self.output.grid.axis_names):
            raise ValueError(
                f"output_axes must name each of the axes {self.output.grid.axis_names} "
                f"of the output grid once, one per axis {self.input.grid.axis_names} "
                f"of the centers, got {self.output_axes}"
            )
        if not self.length_scale > 0:
            raise ValueError(f"length_scale must be positive, got {self.length_scale}")
        if self.kernel not in RBF_KERNELS:
            raise ValueError(
                f"kernel must be one of {RBF_KERNELS}, got {self.kernel!r}"
            )

    @property
    def inputs(self) -> tuple[Variable, ...]:
        """The weights."""
        return (self.input,)

    @property
    def outputs(self) -> tuple[Variable, ...]:
        """The field."""
        return (self.output,)

    @cached_property
    def design(self) -> np.ndarray:
        """Read-only design matrix, normalized by row with `normalize`, cached.

        Shape `(n_points, n_centers)`, with entries `phi(||x_i - c_j|| /
        length_scale)`, the rows and columns in C order of the grids.
        """
        center_axes = self.input.grid.axis_names
        output_axes = self.output.grid.axis_names
        # points of the output grid in its C order, with the columns paired to
        # the center axes
        pairing = [output_axes.index(name) for name in self.output_axes]
        r = cdist(
            coordinates(self.output.grid, output_axes)[:, pairing],
            coordinates(self.input.grid, center_axes),
        )
        design = rbf_profile(self.kernel, r / self.length_scale, len(center_axes))
        if self.normalize:
            kernel_sum = design.sum(axis=1, keepdims=True)
            if not np.all(kernel_sum > 0):
                raise ValueError(
                    "the kernels vanish at an output point, so normalize divides by "
                    "zero; increase length_scale"
                )
            design = design / kernel_sum
        design.flags.writeable = False
        return design

    def apply(self, values: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Evaluate the expansion at the points of the output grid.

        Args:
            values: Weights of shape `(..., *input.grid.shape)`.

        Returns:
            The field of shape `(..., *output.grid.shape)`.
        """
        weights = np.asarray(values[self.input.name], dtype=np.float64)
        batch = weights.shape[: weights.ndim - len(self.input.grid.shape)]
        flat = weights.reshape(*batch, self.input.grid.n_points)
        field = flat @ self.design.T
        return {self.output.name: field.reshape(*batch, *self.output.grid.shape)}
