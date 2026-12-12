# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Interface of a forward model with simulate(), a mapping from parameters to states."""

# TODO: this file has interfaces and implementations of it -> see todo in prior.py

import dataclasses
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

import numpy as np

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
    """Forward model mapping a parameter vector to states.

    Models own a grid, and they address grid axes by name
    (`grid.points("timesteps")`). `setting_fields` and `stochastic` describe
    the class's code: they are read on the class, and a subclass changes them.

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

    # TODO: the reasong for nominal (from which parameter derives) and state_names
    # (from which state_variables derive) are not clear, the choice of names is
    # confusing; simpler would be if the model has "parameters" and "states" that are
    # tuples of Variables, and everything else should follow from that

    @property
    @abstractmethod
    def nominal(self) -> Mapping[str, float]:
        """Fill value per parameter, keys in the order of `parameters`."""

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Model parameters, in the order of the full flat parameter vector.

        By default one scalar parameter per `nominal` key; a model with array
        parameters overrides this.
        """
        return tuple(Variable(n) for n in self.nominal)

    @property
    @abstractmethod
    def state_names(self) -> tuple[str, ...]:
        """Names of the state variables."""

    @property
    def state_variables(self) -> tuple[Variable, ...]:
        """State variables, each on the model's grid."""
        return tuple(Variable(n, self.grid) for n in self.state_names)

    @property
    def n_parameters(self) -> int:
        """Number of parameter variables.

        The flat length is ``VariableLayout(self.parameters).flat_size``.
        """
        return len(self.parameters)

    @property
    def n_states(self) -> int:
        """Number of state variables."""
        return len(self.state_names)

    @abstractmethod
    def simulate(self, param: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Map one full parameter vector to the states on the model's grid.

        Args:
            param: Full flat parameter vector in the layout of ``parameters``.
            rng: Random number generator for stochastic models.

        Returns:
            States of shape ``(n_state_vars, *grid.shape)``.
        """

    # TODO: the name "variables" is used without a connection to parameters (it is
    # implicit in the docstring); this introduces a new concept that is actually
    # strongly coupled to how parameters are defined.

    def check_sampled_variables(self, variables: tuple[Variable, ...]) -> None:
        """Check the sampled variables of a prior against the parameters.

        Args:
            variables: Sampled variables, in the flat layout of the prior.

        Raises:
            ValueError: If the variables or the parameters are no valid layout,
                the ``nominal`` keys differ from the parameter names or their
                order, or a variable is no parameter on an equal grid.
        """
        layouts: list[VariableLayout] = []
        for what, given in (
            ("prior variables", variables),
            ("model parameters", self.parameters),
        ):
            try:
                layouts.append(VariableLayout(given))
            except ValueError as err:
                raise ValueError(f"{what}: {err}") from err
        parameters = {v.name: v for v in layouts[1].variables}
        if list(self.nominal) != list(parameters):
            raise ValueError(
                f"nominal keys {list(self.nominal)} differ from the model "
                f"parameters {list(parameters)}"
            )
        for v in layouts[0].variables:
            if v.name not in parameters:
                raise ValueError(
                    f"prior variable {v.name!r} is no model parameter; known: "
                    f"{list(parameters)}"
                )
            if v.grid != parameters[v.name].grid:
                raise ValueError(
                    f"prior variable {v.name!r} has the grid ({v.grid.describe()}), "
                    f"the model parameter has the grid "
                    f"({parameters[v.name].grid.describe()})"
                )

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
        """Check the grid.

        Raises:
            ValueError: If the grid is not one uniform axis ``timesteps``.
        """
        if time_settings(self.grid) is None:
            raise ValueError(
                f"{type(self).__name__} needs a grid made by time_grid, got the grid "
                f"({self.grid.describe()})"
            )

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
