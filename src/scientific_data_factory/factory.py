# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Specification of a data factory: prior, model, and statistics.

The interface of each component lives in the module of the same name
(``prior``, ``model``, ``statistics``).
"""

import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from scientific_data_factory.components import check_frozen
from scientific_data_factory.model import Model
from scientific_data_factory.naming import check_identifier
from scientific_data_factory.prior import LoadedParams, Prior
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.subsets import SCALING_METHODS, IndexSelector
from scientific_data_factory.variable import Variable, VariableLayout

SCALED_DATATYPES = ("params", "states", "stats")


@dataclass(frozen=True)
class FactorySpec:
    """Complete description of one data factory.

    Attributes:
        name: Factory name, a valid identifier.
        prior: Prior of the sampled parameters.
        model: Forward model that takes parameters and simulates states.
        statistics: Optional summary statistics.
        accept: Optional filter returning a boolean mask over parameter rows.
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
        try:
            self.model.check_sampled_variables(self.prior.variables)
        except ValueError as err:
            raise ValueError(f"factory {self.name!r}: {err}") from err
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


# TODO: the embed() function uses "sampled" and "variables" to refer to sampled subsets
# of parameters; this is another confusing part that repeats a todo inside model.py.
# In addition, this embed function takes ownership of something that the model should be
# defining: parameters and which parameters are sampled. Or at least the boundary of
# ownership needs to be clear, currently it is not.


def embed(
    model: Model,
    sampled: tuple[Variable, ...],
    param: np.ndarray,
) -> np.ndarray:
    """Embed sampled variables into the full parameter vector of a model.

    Every element gets the fill value ``model.nominal`` of its parameter; then
    the slices of the sampled variables are overwritten.

    Args:
        model: Model whose ``parameters`` and ``nominal`` define the full vector.
        sampled: Sampled variables, in the flat layout of the last axis of ``param``.
        param: Sampled values of shape ``(..., VariableLayout(sampled).flat_size)``.

    Returns:
        Float64 array of shape ``(..., VariableLayout(model.parameters).flat_size)``.

    Raises:
        ValueError: If a sampled variable is no model parameter on an equal
            grid, or the last axis of ``param`` has the wrong length.
    """
    full_layout = VariableLayout(model.parameters)
    sampled_layout = VariableLayout(sampled)
    grids = {v.name: v.grid for v in full_layout.variables}
    wrong = [v.name for v in sampled_layout.variables if grids.get(v.name) != v.grid]
    if wrong:
        raise ValueError(
            f"sampled variables {wrong} are no model parameters on an equal grid; "
            f"known: {list(full_layout.names)}"
        )
    param = np.asarray(param, dtype=np.float64)
    if param.ndim < 1 or param.shape[-1] != sampled_layout.flat_size:
        raise ValueError(
            f"param needs a last axis of {sampled_layout.flat_size} values, "
            f"got shape {param.shape}"
        )
    full_slices = full_layout.slices
    full = np.empty((*param.shape[:-1], full_layout.flat_size), dtype=np.float64)
    for name, part in full_slices.items():
        full[..., part] = model.nominal[name]
    for name, part in sampled_layout.slices.items():
        full[..., full_slices[name]] = param[..., part]
    return full
