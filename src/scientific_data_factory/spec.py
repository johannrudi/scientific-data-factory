"""Specification of a data factory: prior, model, grid, and statistics."""

import json
import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

import numpy as np

from scientific_data_factory.grid import Grid
from scientific_data_factory.naming import check_identifier
from scientific_data_factory.prior import LoadedParams, Prior
from scientific_data_factory.subsets import SCALING_METHODS, IndexSelector
from scientific_data_factory.variable import Variable, VariableLayout

SCALED_DATATYPES = ("params", "states", "stats")


class Model(Protocol):
    """Forward model mapping a full parameter vector to states on a grid.

    Models address grid axes by name (``grid.points("timesteps")``), never by
    grid class.
    """

    cli_options: ClassVar[tuple[str, ...]]
    stochastic: ClassVar[bool]

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Model parameters, in the order of the full flat parameter vector."""
        ...

    @property
    def nominal(self) -> Mapping[str, float]:
        """Fill value per parameter, keys in the order of ``parameters``."""
        ...

    @property
    def state_names(self) -> tuple[str, ...]:
        """Names of the state variables."""
        ...

    def simulate(
        self, param: np.ndarray, grid: Grid, rng: np.random.Generator
    ) -> np.ndarray:
        """Map one full parameter vector to the states on a grid.

        Args:
            param: Full flat parameter vector in the layout of ``parameters``.
            grid: Grid of the states.
            rng: Random number generator for stochastic models.

        Returns:
            States of shape ``(n_state_vars, *grid.shape)``.
        """
        ...


class Statistics(Protocol):
    """Summary statistics of the states of one row."""

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the statistics."""
        ...

    def compute(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Map the states of one row to a statistics vector.

        Args:
            state: States of shape ``(n_state_vars, *grid.shape)``.
            grid: Grid of the states.

        Returns:
            Statistics of shape ``(n_stats,)``.
        """
        ...


@dataclass(frozen=True)
class FactorySpec:
    """Complete description of one data factory.

    Attributes:
        name: Factory name, a valid identifier.
        prior: Prior of the sampled parameters.
        model: Forward model.
        grid: Grid of the states; the command line can override only a
            ``TimeGrid``.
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
    grid: Grid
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
            ValueError: If a field is inconsistent; the message names the factory.
        """
        check_identifier(self.name, "factory name")
        self._check_variables()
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

    def _check_variables(self) -> None:
        """Check the prior variables against the model parameters.

        Raises:
            ValueError: If the prior variables or the model parameters are no
                valid layout, the ``nominal`` keys differ from the parameter
                names or their order, or a prior variable is no model parameter
                of the same shape.
        """
        layouts: list[VariableLayout] = []
        for what, variables in (
            ("prior variables", self.prior.variables),
            ("model parameters", self.model.parameters),
        ):
            try:
                layouts.append(VariableLayout(variables))
            except ValueError as err:
                raise ValueError(f"factory {self.name!r}: {what}: {err}") from err
        parameters = {v.name: v for v in layouts[1].variables}
        if list(self.model.nominal) != list(parameters):
            raise ValueError(
                f"factory {self.name!r}: nominal keys {list(self.model.nominal)} "
                f"differ from the model parameters {list(parameters)}"
            )
        for v in layouts[0].variables:
            if v.name not in parameters:
                raise ValueError(
                    f"factory {self.name!r}: prior variable {v.name!r} is no model "
                    f"parameter; known: {list(parameters)}"
                )
            if v.shape != parameters[v.name].shape:
                raise ValueError(
                    f"factory {self.name!r}: prior variable {v.name!r} has shape "
                    f"{v.shape}, the model parameter has shape "
                    f"{parameters[v.name].shape}"
                )


def model_options(model: Model) -> dict[str, Any]:
    """Return the model options as JSON values.

    The values pass through a JSON round trip, so they compare equal to the
    values read back from a sidecar (a tuple becomes a list).

    Args:
        model: Model whose ``cli_options`` are read.

    Returns:
        Value per option name.

    Raises:
        TypeError: If a value cannot be written as JSON.
        ValueError: If a value is not finite.
    """
    options = {opt: getattr(model, opt) for opt in type(model).cli_options}
    return json.loads(json.dumps(options, allow_nan=False))


def model_tag(model: Model) -> tuple[str, ...]:
    """Return the file name tag tokens of the model options.

    Args:
        model: Model whose ``cli_options`` are turned into tokens.

    Returns:
        One token ``{option without underscores}{value}`` per option.
    """
    tokens = []
    for opt in model.cli_options:
        value = getattr(model, opt)
        text = f"{value:g}" if isinstance(value, float) else str(value)
        tokens.append(f"{opt.replace('_', '')}{text}")
    return tuple(tokens)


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
        param: Sampled values of shape ``(..., VariableLayout(sampled).n_values)``.

    Returns:
        Float64 array of shape ``(..., VariableLayout(model.parameters).n_values)``.

    Raises:
        ValueError: If a sampled variable is no model parameter of the same
            shape, or the last axis of ``param`` has the wrong length.
    """
    full_layout = VariableLayout(model.parameters)
    sampled_layout = VariableLayout(sampled)
    shapes = {v.name: v.shape for v in full_layout.variables}
    wrong = [v for v in sampled_layout.variables if shapes.get(v.name) != v.shape]
    if wrong:
        raise ValueError(
            f"sampled variables {wrong} are no model parameters of the same shape; "
            f"known: {list(full_layout.variables)}"
        )
    param = np.asarray(param, dtype=np.float64)
    if param.ndim < 1 or param.shape[-1] != sampled_layout.n_values:
        raise ValueError(
            f"param needs a last axis of {sampled_layout.n_values} values, "
            f"got shape {param.shape}"
        )
    full_slices = full_layout.slices
    full = np.empty((*param.shape[:-1], full_layout.n_values), dtype=np.float64)
    for name, part in full_slices.items():
        full[..., part] = model.nominal[name]
    for name, part in sampled_layout.slices.items():
        full[..., full_slices[name]] = param[..., part]
    return full
