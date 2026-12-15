# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Specification of a data factory: prior, maps, model, and statistics.

The interface of each component lives in the module of its family (`priors`,
`variables`, `models`, `statistics`). The spec relates the prior and the
model: `prior_to_model_maps` defines how variables of the prior map to model
parameters; and `map_to_model_params` executes the map, turning `prior_params`
into the full `model_params`; it fills the other parameters (i.e., not mapped
from the prior) with the model's defaults.
"""

import dataclasses
import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from scientific_data_factory.components import Component, Setting, check_frozen
from scientific_data_factory.models import Model
from scientific_data_factory.naming import check_identifier
from scientific_data_factory.priors import LoadedPriorParams, Prior
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.subsets import SCALING_METHODS, IndexSelector
from scientific_data_factory.variables import (
    VariableLayout,
    VariableMap,
    apply_maps,
    chain_variables,
)

SCALED_DATATYPES = ("prior_params", "states", "stats")


@dataclass(frozen=True)
class FactorySpec:
    """Complete description of one data factory.

    The settings of the spec are those of its components (`settings`), with
    one flat namespace.

    Attributes:
        name: Factory name, a valid identifier.
        prior: Prior of the prior params.
        prior_to_model_maps: Deterministic maps, applied in order, from the
            variables of the prior to model parameters; the empty default
            passes the prior's variables to the model parameters of the same
            names. Any sequence is converted to a tuple.
        model: Forward model that takes model params and simulates states.
        statistics: Optional summary statistics.
        accept: Optional filter mapping `model_params` of shape
            `(n, flat_size)` to a boolean mask of the rows to keep; it sees
            the model's defaults of the parameters the maps do not produce.
            Defaults that read a model setting are not part of the
            params-stage hash.
        splits: Number of distinct parameter samples per split.
        seed: Base seed.
        n_replicas: Replicas per parameter sample.
        validation_fraction: Fraction of the `train` split, at its end, that
            forms the validation subset; in `[0, 1)`.
        scaling: Scaling method per datatype (`"prior_params"`, `"states"`,
            `"stats"`), `"standardize"` or `"none"`; a missing key means
            `"standardize"`. The `"stats"` entry is ignored without
            statistics.
        index_selector: Optional function selecting named index sets.
    """

    name: str
    prior: Prior
    prior_to_model_maps: tuple[VariableMap, ...] = field(default=(), kw_only=True)
    model: Model
    statistics: Statistics | None = None
    accept: Callable[[np.ndarray], np.ndarray] | None = None
    splits: Mapping[str, int] = field(
        default_factory=lambda: {"test": 2000, "train": 20000}
    )
    seed: int = 0
    n_replicas: int = 1
    validation_fraction: float = 0.2
    scaling: Mapping[str, str] = field(
        default_factory=lambda: {
            "prior_params": "standardize",
            "states": "standardize",
            "stats": "standardize",
        }
    )
    index_selector: IndexSelector | None = None

    def __post_init__(self) -> None:
        """Validate the spec.

        Raises:
            TypeError: If a component does not subclass its interface or is no
                frozen dataclass.
            ValueError: If a field is inconsistent; the message names the factory.
        """
        check_identifier(self.name, "factory name")
        object.__setattr__(self, "prior_to_model_maps", tuple(self.prior_to_model_maps))
        self._check_components()
        self._check_prior_to_model_maps()
        self.settings()
        if self.accept is not None and isinstance(self.prior, LoadedPriorParams):
            raise ValueError(
                f"factory {self.name!r}: accept cannot be used with loaded parameters"
            )
        for split, n in self.splits.items():
            check_identifier(split, f"split name of factory {self.name!r}")
            if not isinstance(n, numbers.Integral) or isinstance(n, bool) or n < 1:
                raise ValueError(
                    f"factory {self.name!r}: split {split!r} needs an int >= 1, got {n!r}"
                )
        if self.n_replicas < 1:
            raise ValueError(
                f"factory {self.name!r}: n_replicas must be at least 1, got {self.n_replicas}"
            )
        if self.n_replicas > 1 and not type(self.model).stochastic:
            raise ValueError(
                f"factory {self.name!r}: n_replicas={self.n_replicas} needs a stochastic "
                f"model; {type(self.model).__name__} is not stochastic, its replicas "
                "would be identical"
            )
        if "train" not in self.splits:
            raise ValueError(
                f"factory {self.name!r}: splits {list(self.splits)} need a 'train' "
                "split, it defines the training subset"
            )
        if "validation" in self.splits:
            raise ValueError(
                f"factory {self.name!r}: split name 'validation' is reserved for the "
                "validation subset of the train split"
            )
        if not 0 <= self.validation_fraction < 1:
            raise ValueError(
                f"factory {self.name!r}: validation_fraction must be in [0, 1), got "
                f"{self.validation_fraction}"
            )
        for key, method in self.scaling.items():
            if key not in SCALED_DATATYPES:
                raise ValueError(
                    f"factory {self.name!r}: scaling key {key!r} is not one of "
                    f"{SCALED_DATATYPES}"
                )
            if method not in SCALING_METHODS:
                raise ValueError(
                    f"factory {self.name!r}: scaling method {method!r} for {key!r} is "
                    f"not one of {SCALING_METHODS}"
                )

    def _check_components(self) -> None:
        """Check that each component subclasses its interface and is frozen.

        Raises:
            TypeError: If the prior, a map, the model, or the statistics (if
                any) do not subclass their interface, or a component or a
                nested member is no frozen dataclass (`components.check_frozen`).
        """
        components: list[tuple[str, object, type]] = [("prior", self.prior, Prior)]
        components += [
            (f"prior_to_model_maps[{i}]", m, VariableMap)
            for i, m in enumerate(self.prior_to_model_maps)
        ]
        components.append(("model", self.model, Model))
        if self.statistics is not None:
            components.append(("statistics", self.statistics, Statistics))
        for what, value, interface in components:
            if not isinstance(value, interface):
                raise TypeError(
                    f"factory {self.name!r}: {what} {type(value).__name__} is no "
                    f"{interface.__name__}; subclass "
                    f"{interface.__module__}.{interface.__name__}"
                )
            try:
                check_frozen(value, what)
            except TypeError as err:
                raise TypeError(f"factory {self.name!r}: {err}") from err

    def _check_prior_to_model_maps(self) -> None:
        """Check that the maps take the prior's variables to model parameters.

        Raises:
            ValueError: If the prior's parameters are no valid layout, the
                chain of maps is invalid (`variables.chain_variables`), or a
                variable after the last map is no model parameter or has a
                different grid.
        """
        try:
            VariableLayout(self.prior.parameters)
        except ValueError as err:
            raise ValueError(f"factory {self.name!r}: prior parameters: {err}") from err
        try:
            variables = chain_variables(self.prior_to_model_maps, self.prior.parameters)
        except ValueError as err:
            raise ValueError(
                f"factory {self.name!r}: prior_to_model_maps: {err}"
            ) from err
        model_parameters = {v.name: v for v in self.model.parameters}
        for v in variables:
            if v.name not in model_parameters:
                raise ValueError(
                    f"factory {self.name!r}: variable {v.name!r} of the prior, after "
                    f"prior_to_model_maps, is no model parameter; known: "
                    f"{list(model_parameters)}"
                )
            if v.grid != model_parameters[v.name].grid:
                raise ValueError(
                    f"factory {self.name!r}: variable {v.name!r} of the prior, after "
                    f"prior_to_model_maps, has the grid ({v.grid.describe()}), the "
                    f"model parameter has the grid "
                    f"({model_parameters[v.name].grid.describe()})"
                )

    @cached_property
    def _default_values(self) -> dict[str, np.ndarray]:
        """Default value per model parameter, shape `grid.shape`, cached."""
        layout = VariableLayout(self.model.parameters)
        return layout.unflatten(self.model.default_model_params)

    # TODO: at some point arbitrary dtype should be supported (not just float64)

    def map_to_model_params(self, prior_params: np.ndarray) -> np.ndarray:
        """Map prior params to full model params.

        Applies `prior_to_model_maps` and fills the model parameters that the
        maps do not produce with the model's defaults.

        Args:
            prior_params: Values of shape `(..., prior.variable_layout.flat_size)`
                in the flat layout of `prior.parameters`.

        Returns:
            Float64 model params of shape `(..., model.default_model_params.size)`
            in the flat layout of `model.parameters`.

        Raises:
            ValueError: If the last axis of `prior_params` has the wrong length.
        """
        prior_params = np.asarray(prior_params, dtype=np.float64)
        prior_layout = self.prior.variable_layout
        if prior_params.ndim < 1 or prior_params.shape[-1] != prior_layout.flat_size:
            raise ValueError(
                f"factory {self.name!r}: prior_params needs a last axis of "
                f"{prior_layout.flat_size} values, got shape {prior_params.shape}"
            )
        batch = prior_params.shape[:-1]

        # map the prior's variables, then fill the other parameters with defaults
        values = apply_maps(
            self.prior_to_model_maps, prior_layout.unflatten(prior_params)
        )
        full = {
            v.name: np.broadcast_to(
                values.get(v.name, self._default_values[v.name]), batch + v.grid.shape
            )
            for v in self.model.parameters
        }  # TODO: the broadcast needs to be applied to default values only, no?
        model_params = VariableLayout(self.model.parameters).flatten(full)
        return np.asarray(model_params, dtype=np.float64)

    # --------------------------------------
    # FactorySpec: Settable interface
    # --------------------------------------

    def _components(self) -> list[Component]:
        """Return the components that can have settings, in spec order.

        Returns:
            The prior, the maps, the model, and the statistics (if any).
        """
        components: list[Component] = [
            self.prior,
            *self.prior_to_model_maps,
            self.model,
        ]
        if self.statistics is not None:
            components.append(self.statistics)
        return components

    def settings(self) -> dict[str, Setting]:
        """Return the settings of every component, in spec order.

        Returns:
            The setting per name.

        Raises:
            ValueError: If two components declare a setting of the same name.
            TypeError: If a setting value is no int, float, or str.
        """
        result: dict[str, Setting] = {}
        owner: dict[str, str] = {}
        for component in self._components():
            for name, setting in component.settings().items():
                if name in owner:
                    raise ValueError(
                        f"factory {self.name!r}: setting {name!r} is declared by "
                        f"{owner[name]} and {type(component).__name__}"
                    )
                owner[name] = type(component).__name__
                result[name] = setting
        return result

    def with_settings(self, values: Mapping[str, Any]) -> "FactorySpec":
        """Return a copy with some settings changed in the components that own them.

        Args:
            values: New value per setting name.

        Returns:
            The spec with the changed components, validated again.

        Raises:
            ValueError: If a name is no setting of the spec, or a component
                rejects its values.
        """
        unknown = sorted(set(values) - set(self.settings()))
        if unknown:
            raise ValueError(
                f"factory {self.name!r}: unknown settings {unknown}; known: "
                f"{list(self.settings())}"
            )
        changes: dict[str, Any] = {
            "prior": self._with_own_settings(self.prior, values),
            "prior_to_model_maps": tuple(
                self._with_own_settings(m, values) for m in self.prior_to_model_maps
            ),
            "model": self._with_own_settings(self.model, values),
        }
        if self.statistics is not None:
            changes["statistics"] = self._with_own_settings(self.statistics, values)
        return dataclasses.replace(self, **changes)

    @staticmethod
    def _with_own_settings(component: Component, values: Mapping[str, Any]) -> Any:
        """Return a component with the values of its own settings applied.

        Args:
            component: Component of a spec.
            values: New value per setting name, of any component.

        Returns:
            `component.with_settings` of the values it owns, or the component
            itself if it owns none.
        """
        own = {k: v for k, v in values.items() if k in component.settings()}
        return component.with_settings(own) if own else component
