# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Interface of a forward model with simulate(), a mapping from parameters to states.

A model declares its `parameters` and `states` as variables and the `defaults`
of its parameters. `params` is a full flat parameter vector in the layout of
`parameters`; `default_params` is the one filled with the defaults.
"""

# TODO: this file has interfaces and implementations of it -> see todo in prior.py

import dataclasses
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, ClassVar, Self

import numpy as np
from numpy.typing import ArrayLike

from scientific_data_factory.components import Component, Setting
from scientific_data_factory.grid import Grid, time_grid, time_settings
from scientific_data_factory.variable import Variable, VariableLayout

_SETTING_TYPES = (int, float, str)


def _setting_token(name: str, value: Any) -> str:
    """Return the file name token of one setting.

    Args:
        name: Setting name.
        value: Setting value.

    Returns:
        ``{name without underscores}{value}``, a float written with ``{:g}``.

    Raises:
        ValueError: If a float has more than 6 significant digits and would
            collide with another value under ``{:g}``.
    """
    if isinstance(value, float):
        text = f"{value:g}"
        if abs(float(text) - value) > 1e-9 * abs(value):
            raise ValueError(
                f"setting {name}={value!r} would collide with another value in the "
                "file name; use a value with at most 6 significant digits"
            )
    else:
        text = str(value)
    return f"{name.replace('_', '')}{text}"


@dataclass(frozen=True)
class Model(Component):
    """Forward model mapping a full parameter vector `params` to states.

    Models own a `grid`, and grid axes are addressed by name (e.g.,
    `grid.points("timesteps")`). `setting_fields` and `stochastic` are adjusted by
    subclasses.

    Attributes:
        setting_fields: Fields that are settings: command-line flags, file name
            tokens, and keys of the `[simulation]` table of an mcmc config.
        stochastic: Whether `simulate` uses its `rng`; only stochastic
            models allow `n_replicas > 1`.
        grid: Grid of the states.
    """

    setting_fields: ClassVar[tuple[str, ...]] = ()
    stochastic: ClassVar[bool] = False
    grid: Grid = field(kw_only=True)

    def __post_init__(self) -> None:
        """Check the declared parameters, defaults, and states.

        Raises:
            ValueError: If the parameters or the states are no valid layout,
                the keys of `defaults` differ from the parameter names, a
                default does not broadcast to its parameter's grid, or a state
                is not on `grid`.
        """
        name = type(self).__name__
        for what, variables in (
            ("parameters", self.parameters),
            ("states", self.states),
        ):
            try:
                VariableLayout(variables)
            except ValueError as err:
                raise ValueError(f"{name} {what}: {err}") from err
        VariableLayout(self.parameters).check_keys(self.defaults, f"{name} defaults")
        for v in self.parameters:
            shape = np.shape(self.defaults[v.name])
            try:
                np.broadcast_to(np.empty(shape), v.grid.shape)
            except ValueError as err:
                raise ValueError(
                    f"{name} default of {v.name!r} has shape {shape}, which does not "
                    f"broadcast to the grid shape {v.grid.shape}"
                ) from err
        off_grid = [v.name for v in self.states if v.grid != self.grid]
        if off_grid:
            raise ValueError(
                f"{name} states {off_grid} are not on the model's grid "
                f"({self.grid.describe()})"
            )

    @property
    @abstractmethod
    def parameters(self) -> tuple[Variable, ...]:
        """Parameters, in the layout of the full flat parameter vector `params`."""

    @property
    @abstractmethod
    def defaults(self) -> Mapping[str, ArrayLike]:
        """Default per parameter name: a scalar or an array that broadcasts to its grid."""

    @property
    @abstractmethod
    def states(self) -> tuple[Variable, ...]:
        """State variables, each on `grid`, in the order of the rows of `simulate`."""

    @cached_property
    def default_params(self) -> np.ndarray:
        """Full parameter vector of the defaults, float64 and read-only, cached."""
        values = {
            v.name: np.broadcast_to(
                np.asarray(self.defaults[v.name], dtype=np.float64), v.grid.shape
            )
            for v in self.parameters
        }
        params = VariableLayout(self.parameters).flatten(values)
        params.flags.writeable = False
        return params

    @abstractmethod
    def simulate(self, params: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Map one full parameter vector to the states on the model's grid.

        Args:
            params: Full flat parameter vector in the layout of `parameters`.
            rng: Random number generator for stochastic models.

        Returns:
            States of shape `(n_state_vars, *grid.shape)`, one row per state.
        """

    # --------------------------------------
    # Model: Settable interface
    # --------------------------------------

    def settings(self) -> Mapping[str, Setting]:
        """Return one setting per name in `setting_fields`.

        Returns:
            The setting per field name, with the field's value as default.

        Raises:
            TypeError: If a value is no int, float, or str.
        """
        result: dict[str, Setting] = {}
        for name in type(self).setting_fields:
            value = getattr(self, name)
            kind = type(value)
            if kind not in _SETTING_TYPES:
                raise TypeError(
                    f"model setting {name!r} has type {kind.__name__}, expected "
                    "int, float, or str"
                )
            result[name] = Setting(kind, value, f"model setting {name}")
        return result

    def with_settings(self, values: Mapping[str, Any]) -> Self:
        """Return a copy with some settings changed.

        Args:
            values: New value per setting name.

        Returns:
            The model with the fields replaced.

        Raises:
            ValueError: If a name is no setting of the model.
        """
        unknown = sorted(set(values) - set(self.settings()))
        if unknown:
            raise ValueError(
                f"unknown model settings {unknown}; known: {list(self.settings())}"
            )
        return dataclasses.replace(self, **values)

    # --------------------------------------
    # Model: Tagger interface
    # --------------------------------------

    def tag(self) -> tuple[str, ...]:
        """Return one token per setting, then the grid's tag.

        Returns:
            The tokens ``{name without underscores}{value}`` and ``grid.tag()``.

        Raises:
            ValueError: If a float setting would collide under ``{:g}``.
        """
        tokens = [_setting_token(n, s.default) for n, s in self.settings().items()]
        return (*tokens, *self.grid.tag())


@dataclass(frozen=True)
class TimeModel(Model):
    """Model on the grid of `grid.time_grid`, with the settings `nt` and `dt`.

    The settings rebuild the grid with `time_grid`, keeping its `t0`; they
    follow the settings of `setting_fields`.
    """

    def __post_init__(self) -> None:
        """Check the grid, then the declarations via the parent class.

        Raises:
            ValueError: If the grid is not one uniform axis ``timesteps``, or a
                declaration is invalid.
        """
        if time_settings(self.grid) is None:
            raise ValueError(
                f"{type(self).__name__} needs a grid made by time_grid, got the grid "
                f"({self.grid.describe()})"
            )
        super().__post_init__()

    # --------------------------------------
    # TimeModel: Settable interface
    # --------------------------------------

    def settings(self) -> Mapping[str, Setting]:
        """Return the settings of `setting_fields`, then `nt` and `dt`.

        Returns:
            The setting per name.
        """
        settings = time_settings(self.grid)
        assert settings is not None, f"expected a time grid, got {self.grid}"
        nt, dt, _ = settings
        return {
            **super().settings(),
            "nt": Setting(int, nt, "number of time points"),
            "dt": Setting(float, dt, "time step"),
        }

    def with_settings(self, values: Mapping[str, Any]) -> Self:
        """Return a copy with some settings changed; `nt` and `dt` rebuild the grid.

        Args:
            values: New value per setting name.

        Returns:
            The model with the fields and the grid replaced.

        Raises:
            ValueError: If a name is no setting of the model.
        """
        unknown = sorted(set(values) - set(self.settings()))
        if unknown:
            raise ValueError(
                f"unknown model settings {unknown}; known: {list(self.settings())}"
            )
        settings = time_settings(self.grid)
        assert settings is not None, f"expected a time grid, got {self.grid}"
        nt, dt, t0 = settings
        fields = {k: v for k, v in values.items() if k not in ("nt", "dt")}
        grid = time_grid(values.get("nt", nt), values.get("dt", dt), t0)
        return dataclasses.replace(self, grid=grid, **fields)
