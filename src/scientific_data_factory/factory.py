# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Specification of a data factory: prior, maps, model, statistics, likelihood, and run values.

The interface of each component lives in the module of its family (`priors`,
`variables`, `models`, `statistics`, `likelihoods`). The spec relates the
prior and the model: `prior_to_model_maps` defines how variables of the prior
map to model parameters; and `map_to_model_params` executes the map, turning
`prior_params` into the full `model_params`; it fills the other parameters
(i.e., not mapped from the prior) with the model's defaults. An optional
likelihood makes the spec's posterior available to `manufacture` and `mcmc`.

A `SpecView` is the part of the spec's record that one file depends on; its
record goes into the file's sidecar, its hash and tags into the file name.
The stages build their views from `STAGE_FIELDS`, `manufacture` and `mcmc`
from `POSTERIOR_FIELDS`.
"""

import dataclasses
import hashlib
import json
import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from scientific_data_factory.components import (
    Component,
    Setting,
    check_frozen,
    record_fields,
)
from scientific_data_factory.grids import Grid
from scientific_data_factory.likelihoods import Likelihood
from scientific_data_factory.models import Model
from scientific_data_factory.naming import check_identifier
from scientific_data_factory.priors import DensityPrior, LoadedPriorParams, Prior
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.subsets import SCALING_METHODS, IndexSelector
from scientific_data_factory.variables import (
    VariableLayout,
    VariableMap,
    apply_maps,
    chain_variables,
)

SCALED_DATATYPES = ("prior_params", "states", "stats")
DTYPES = ("float32", "float64")

# TODO: consider to move "prior_to_model_maps" and "accept" to the states stage
# TODO: consider calling stages: parameters, states, statistics, finalize

# spec fields per stage, cumulative: each stage adds the fields it uses
# (`prior_to_model_maps` is in the params stage, since `accept` reads its result)
_PARAMS_FIELDS = (
    "name",
    "prior",
    "prior_to_model_maps",
    "accept",
    "seed",
    "n_replicas",
    "dtype",
)
STAGE_FIELDS: dict[str, tuple[str, ...]] = {
    "params": _PARAMS_FIELDS,
    "states": (*_PARAMS_FIELDS, "model"),
    "stats": (*_PARAMS_FIELDS, "model", "statistics"),
    "finalize": (
        *_PARAMS_FIELDS,
        "model",
        "statistics",
        "splits",
        "validation_fraction",
        "scaling",
        "index_selector",
    ),
}

# spec fields of the posterior: `manufacture` and `mcmc` evaluate the chain
# from prior params to the log-likelihood, which reads these fields
POSTERIOR_FIELDS = (
    "name",
    "prior",
    "prior_to_model_maps",
    "accept",
    "model",
    "likelihood",
)
POSTERIOR_SCOPE = "posterior"

# spec fields that are settings of the spec itself, next to those of its members
_SPEC_SETTINGS = ("splits", "seed", "n_replicas", "dtype")


def format_splits(splits: Mapping[str, int]) -> str:
    """Return the text of the `splits` setting.

    Args:
        splits: Number of samples per split.

    Returns:
        `name=n` per split, joined by commas, e.g. `test=2000,train=20000`.
    """
    return ",".join(f"{split}={n}" for split, n in splits.items())


def parse_splits(text: str) -> dict[str, int]:
    """Parse the text of the `splits` setting.

    Args:
        text: `name=n` per split, joined by commas, e.g. `train=200,test=50`.

    Returns:
        Number of samples per split, in the order of the text.

    Raises:
        ValueError: If an entry is not `name=n` with an integer `n`, or a name
            repeats.
    """
    splits: dict[str, int] = {}
    for entry in text.split(","):
        name, sep, count = entry.strip().partition("=")
        try:
            n = int(count)
        except ValueError:
            n = None
        if not sep or not name or n is None:
            raise ValueError(
                f"invalid splits {text!r}: expected name=n per split, joined by "
                "commas, e.g. train=200,test=50"
            )
        if name in splits:
            raise ValueError(f"invalid splits {text!r}: split {name!r} repeats")
        splits[name] = n
    return splits


@dataclass(frozen=True)
class SpecView:
    """Part of a spec's record that one file depends on.

    The record goes into the file's sidecar, the hash of the record and the
    tags into the file name, so name, sidecar, and input checks agree.

    Attributes:
        scope: Stage whose fields the view holds, `POSTERIOR_SCOPE` for the
            files of `manufacture` and `mcmc`, or `None` for an axis file.
        split: Split of a per-split file; `None` for a file of every split.
        fields: Recorded spec fields; a per-split view adds `n_samples` of its
            split in place of `splits`, an axis view holds only `grid`.
    """

    scope: str | None
    split: str | None
    fields: Mapping[str, Any]

    # --------------------------------------
    # SpecView: Recorder interface
    # --------------------------------------

    def record(self) -> dict[str, Any]:
        """Return the view as JSON data, the `spec_view` of a sidecar.

        Returns:
            Dict with `scope`, `split`, and `fields`.
        """
        return {"scope": self.scope, "split": self.split, "fields": dict(self.fields)}

    def sha256(self) -> str:
        """Return the sha256 of the record, the `spec_view_sha256` of a sidecar.

        Returns:
            Hex digest of the sorted, compact JSON of `record()`.

        Raises:
            ValueError: If a float is not finite.
        """
        text = json.dumps(
            self.record(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(text.encode()).hexdigest()

    # --------------------------------------
    # SpecView: Tagger interface
    # --------------------------------------

    def tag(self) -> tuple[str, ...]:
        """Return the file name tokens of the view.

        Returns:
            The split, `N{n_samples}`, and `R{n_replicas}` if above 1, for a
            per-split view; `()` otherwise.
        """
        if self.split is None:
            return ()
        tokens = [self.split, f"N{self.fields['n_samples']}"]
        if self.fields["n_replicas"] > 1:
            tokens.append(f"R{self.fields['n_replicas']}")
        return tuple(tokens)


def axis_view(grid: Grid) -> SpecView:
    """Return the view of the coordinate files of a grid's axes.

    The files are shared by every split and stage, and their values depend on
    the grid only.

    Args:
        grid: Grid of the axes.

    Returns:
        The view without scope and split, with the field `grid`.
    """
    return SpecView(scope=None, split=None, fields={"grid": grid.record()})


@dataclass(frozen=True)
class FactorySpec:
    """Complete description of one data factory.

    The settings of the spec are its own (`splits`, `seed`, `n_replicas`,
    `dtype`) and those of its members (`settings`), in one flat namespace.

    Attributes:
        name: Factory name, a valid identifier.
        prior: Prior of the prior params.
        prior_to_model_maps: Deterministic maps, applied in order, from the
            variables of the prior to model parameters; the empty default
            passes the prior's variables to the model parameters of the same
            names. Any sequence is converted to a tuple.
        model: Forward model that takes model params and simulates states.
        statistics: Optional summary statistics.
        likelihood: Optional likelihood of data given the model output;
            `manufacture` and `mcmc` need one, the stages ignore it. With a
            likelihood, the prior must have a log density and the model must
            be deterministic.
        accept: Optional filter mapping `model_params` of shape
            `(n, flat_size)` to a boolean mask of the rows to keep; it sees
            the model's defaults of the parameters the maps do not produce.
            Defaults that read a model setting are not part of the
            params view.
        splits: Number of distinct parameter samples per split; `finalize`
            needs a `train` split.
        seed: Base seed.
        n_replicas: Replicas per parameter sample.
        dtype: Dtype of the saved `prior_params`, `states`, and `stats`, one
            of `DTYPES`.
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
    likelihood: Likelihood | None = None
    accept: Callable[[np.ndarray], np.ndarray] | None = None
    splits: Mapping[str, int] = field(
        default_factory=lambda: {"test": 2000, "train": 20000}
    )
    seed: int = 0
    n_replicas: int = 1
    dtype: str = "float32"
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
        self._check_likelihood()
        self.settings()
        if self.accept is not None and isinstance(self.prior, LoadedPriorParams):
            raise ValueError(
                f"factory {self.name!r}: accept cannot be used with loaded parameters"
            )
        if not self.splits:
            raise ValueError(f"factory {self.name!r}: splits are empty")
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
        if self.dtype not in DTYPES:
            raise ValueError(
                f"factory {self.name!r}: dtype {self.dtype!r} is not one of {DTYPES}"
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
        if self.likelihood is not None:
            components.append(("likelihood", self.likelihood, Likelihood))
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

    def _check_likelihood(self) -> None:
        """Check that a likelihood has a prior density, a deterministic model, and fits it.

        Raises:
            TypeError: If the spec has a likelihood and the prior has no log
                density or the model is stochastic.
            ValueError: If `likelihood.check_model_output` rejects the model.
        """
        if self.likelihood is None:
            return
        if not isinstance(self.prior, DensityPrior):
            raise TypeError(
                f"factory {self.name!r}: prior {type(self.prior).__name__} has no "
                "log_density, a likelihood needs a prior density"
            )
        if type(self.model).stochastic:
            raise TypeError(
                f"factory {self.name!r}: model {type(self.model).__name__} is "
                "stochastic; a likelihood needs a deterministic model"
            )
        try:
            self.likelihood.check_model_output(self.model)
        except ValueError as err:
            raise ValueError(f"factory {self.name!r}: likelihood: {err}") from err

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
    # FactorySpec: Recorder interface
    # --------------------------------------

    def record(self) -> dict[str, Any]:
        """Return the init fields as JSON-serializable data.

        Returns:
            `record_fields(self)` without `type`, since the class is fixed.

        Raises:
            ValueError: If a float is not finite; the message names the field.
            TypeError: If a callable has no stable name or a value has an
                unsupported type; the message names the field.
        """
        result = record_fields(self)
        del result["type"]
        return result

    def view(self, stage: str, split: str | None) -> SpecView:
        """Return the view of the files of a stage and split.

        Args:
            stage: Stage name, a key of `STAGE_FIELDS`.
            split: Split of a per-split file, or `None` for a view of every
                split; `finalize` takes `None` only.

        Returns:
            The fields `STAGE_FIELDS[stage]` of `record()`; a per-split view
            adds `n_samples` of the split.

        Raises:
            ValueError: If the stage is unknown, the split is no split of the
                spec, or `finalize` gets a split.
        """
        if stage not in STAGE_FIELDS:
            raise ValueError(
                f"unknown stage {stage!r}, known: {', '.join(STAGE_FIELDS)}"
            )
        if stage == "finalize" and split is not None:
            raise ValueError(f"the finalize view covers every split, got {split!r}")
        if split is not None and split not in self.splits:
            raise ValueError(
                f"factory {self.name!r}: split {split!r} is not in the splits "
                f"{list(self.splits)}"
            )
        record = self.record()
        fields = {name: record[name] for name in STAGE_FIELDS[stage]}
        if split is not None:
            fields["n_samples"] = self.splits[split]
        return SpecView(scope=stage, split=split, fields=fields)

    def posterior_view(self) -> SpecView:
        """Return the view of the files of `manufacture` and `mcmc`.

        Returns:
            The fields `POSTERIOR_FIELDS` of `record()`, with the scope
            `POSTERIOR_SCOPE` and no split.
        """
        record = self.record()
        fields = {name: record[name] for name in POSTERIOR_FIELDS}
        return SpecView(scope=POSTERIOR_SCOPE, split=None, fields=fields)

    # --------------------------------------
    # FactorySpec: Settable interface
    # --------------------------------------

    def _own_settings(self) -> dict[str, Setting]:
        """Return the settings of the spec itself.

        Returns:
            `splits`, `seed`, `n_replicas`, and `dtype` with their values as
            defaults.
        """
        return {
            "splits": Setting(
                str,
                format_splits(self.splits),
                "samples per split as name=n, joined by commas; replaces the splits",
            ),
            "seed": Setting(int, self.seed, "base seed"),
            "n_replicas": Setting(
                int,
                self.n_replicas,
                "replicas per sample; above 1 only for stochastic models",
            ),
            "dtype": Setting(
                str, self.dtype, f"dtype of the saved arrays: {', '.join(DTYPES)}"
            ),
        }

    def _components(self) -> list[Component]:
        """Return the components that can have settings, in spec order.

        Returns:
            The prior, the maps, the model, the statistics, and the
            likelihood, each if any.
        """
        components: list[Component] = [
            self.prior,
            *self.prior_to_model_maps,
            self.model,
        ]
        if self.statistics is not None:
            components.append(self.statistics)
        if self.likelihood is not None:
            components.append(self.likelihood)
        return components

    def settings(self) -> dict[str, Setting]:
        """Return the settings of the spec, then of every component in spec order.

        Returns:
            The setting per name.

        Raises:
            ValueError: If two owners declare a setting of the same name.
            TypeError: If a setting value is no int, float, or str.
        """
        result = self._own_settings()
        owner = dict.fromkeys(result, type(self).__name__)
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
        """Return a copy with some settings changed in the spec and its components.

        Args:
            values: New value per setting name; `splits` is the text of
                `format_splits` or a mapping, and replaces the splits.

        Returns:
            The spec with the changed fields and components, validated again.

        Raises:
            ValueError: If a name is no setting of the spec, the splits do not
                parse, or the spec or a component rejects its values.
        """
        unknown = sorted(set(values) - set(self.settings()))
        if unknown:
            raise ValueError(
                f"factory {self.name!r}: unknown settings {unknown}; known: "
                f"{list(self.settings())}"
            )
        changes: dict[str, Any] = {
            k: v for k, v in values.items() if k in _SPEC_SETTINGS
        }
        if isinstance(changes.get("splits"), str):
            changes["splits"] = parse_splits(changes["splits"])
        changes |= {
            "prior": self._with_own_settings(self.prior, values),
            "prior_to_model_maps": tuple(
                self._with_own_settings(m, values) for m in self.prior_to_model_maps
            ),
            "model": self._with_own_settings(self.model, values),
        }
        if self.statistics is not None:
            changes["statistics"] = self._with_own_settings(self.statistics, values)
        if self.likelihood is not None:
            changes["likelihood"] = self._with_own_settings(self.likelihood, values)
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
