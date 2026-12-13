# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Specification of a data factory: prior, model, and statistics.

The interface of each component lives in the module of the same name (`prior`,
`model`, `statistics`). The spec relates the prior and the model:
`prior.parameters` is a subset of `model.parameters`, and `complete_params` turns
`sampled_params` into the full `params`.
"""

import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from scientific_data_factory.components import check_frozen
from scientific_data_factory.model import Model
from scientific_data_factory.naming import check_identifier
from scientific_data_factory.prior import LoadedParams, Prior
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.subsets import SCALING_METHODS, IndexSelector
from scientific_data_factory.variable import VariableLayout

SCALED_DATATYPES = ("params", "states", "stats")


@dataclass(frozen=True)
class FactorySpec:
    """Complete description of one data factory.

    Attributes:
        name: Factory name, a valid identifier.
        prior: Prior of the sampled parameters.
        model: Forward model that takes parameters and simulates states.
        statistics: Optional summary statistics.
        accept: Optional filter mapping full `params` of shape `(n, flat_size)`
            to a boolean mask of the rows to keep; it sees the model's
            defaults of the parameters the prior does not sample. Defaults
            that read a model setting are not part of the params-stage hash.
        splits: Number of distinct parameter samples per split.
        seed: Base seed.
        n_replicas: Replicas per parameter sample.
        validation_fraction: Fraction of the ``train`` split, at its end, that
            forms the validation subset; in ``[0, 1)``.
        scaling: Scaling method per datatype (``"params"``, ``"states"``,
            ``"stats"``), ``"standardize"`` or ``"none"``; a missing key means
            ``"standardize"``. The ``"stats"`` entry is ignored without
            statistics.
        index_selector: Optional function selecting named index sets.
    """

    name: str
    prior: Prior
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
            "params": "standardize",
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
        self._check_components()
        self._check_sampled_parameters()
        if self.accept is not None and isinstance(self.prior, LoadedParams):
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
            TypeError: If the prior, model, or statistics (if any) do not
                subclass their interface, or a component or a nested member is
                no frozen dataclass (`components.check_frozen`).
        """
        components: tuple[tuple[str, object, type], ...] = (
            ("prior", self.prior, Prior),
            ("model", self.model, Model),
            ("statistics", self.statistics, Statistics),
        )
        for what, value, interface in components:
            if what == "statistics" and value is None:
                continue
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

    def _check_sampled_parameters(self) -> None:
        """Check that the prior's parameters are model parameters, in any order.

        Raises:
            ValueError: If the prior's parameters are no valid layout, or one
                is no model parameter or has a different grid.
        """
        try:
            VariableLayout(self.prior.parameters)
        except ValueError as err:
            raise ValueError(f"factory {self.name!r}: prior parameters: {err}") from err
        model_parameters = {v.name: v for v in self.model.parameters}
        for v in self.prior.parameters:
            if v.name not in model_parameters:
                raise ValueError(
                    f"factory {self.name!r}: prior parameter {v.name!r} is no model "
                    f"parameter; known: {list(model_parameters)}"
                )
            if v.grid != model_parameters[v.name].grid:
                raise ValueError(
                    f"factory {self.name!r}: prior parameter {v.name!r} has the grid "
                    f"({v.grid.describe()}), the model parameter has the grid "
                    f"({model_parameters[v.name].grid.describe()})"
                )

    @cached_property
    def _sampled_index(self) -> np.ndarray:
        """Index in the full `params` of each element of `sampled_params`, cached."""
        model_slices = VariableLayout(self.model.parameters).slices
        return np.concatenate(
            [
                np.arange(model_slices[v.name].start, model_slices[v.name].stop)
                for v in self.prior.parameters
            ]
        )

    def complete_params(self, sampled_params: np.ndarray) -> np.ndarray:
        """Complete sampled params to full params with the model's defaults.

        Args:
            sampled_params: Values of shape `(..., prior.variable_layout.flat_size)`
                in the flat layout of `prior.parameters`.

        Returns:
            Float64 params of shape `(..., model.default_params.size)` in the
            flat layout of `model.parameters`: `model.default_params` with the
            sampled elements overwritten.

        Raises:
            ValueError: If the last axis of `sampled_params` has the wrong length.
        """
        sampled_params = np.asarray(sampled_params, dtype=np.float64)
        index = self._sampled_index
        if sampled_params.ndim < 1 or sampled_params.shape[-1] != index.size:
            raise ValueError(
                f"factory {self.name!r}: sampled_params needs a last axis of "
                f"{index.size} values, got shape {sampled_params.shape}"
            )
        default_params = self.model.default_params
        params = np.empty((*sampled_params.shape[:-1], default_params.size))
        params[...] = default_params
        params[..., index] = sampled_params
        return params
