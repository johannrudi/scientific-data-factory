"""Specification of a data factory: prior, model, time grid, and statistics."""

import json
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

import numpy as np

from scientific_data_factory.naming import check_identifier
from scientific_data_factory.prior import LoadedParams, Prior
from scientific_data_factory.subsets import SCALING_METHODS, IndexSelector

SCALED_DATATYPES = ("params", "states", "stats")


@dataclass(frozen=True)
class TimeGrid:
    """Equidistant time grid.

    Attributes:
        Nt: Number of time points.
        dt: Time step.
        t0: First time point.
    """

    Nt: int
    dt: float
    t0: float = 0.0

    def __post_init__(self) -> None:
        """Validate the grid.

        Raises:
            ValueError: If ``Nt < 1`` or ``dt <= 0``.
        """
        if self.Nt < 1:
            raise ValueError(f"Nt must be at least 1, got {self.Nt}")
        if not self.dt > 0:
            raise ValueError(f"dt must be positive, got {self.dt}")

    def timesteps(self) -> np.ndarray:
        """Return exactly Nt float64 points t0 + dt * arange(Nt).

        Returns:
            The time points, shape ``(Nt,)``.
        """
        return self.t0 + self.dt * np.arange(self.Nt, dtype=np.float64)


class Model(Protocol):
    """Forward model mapping a full parameter vector to a trajectory."""

    cli_options: ClassVar[tuple[str, ...]]
    stochastic: ClassVar[bool]

    @property
    def nominal(self) -> Mapping[str, float]:
        """Full parameter vector in model order."""
        ...

    @property
    def state_names(self) -> tuple[str, ...]:
        """Names of the state variables."""
        ...

    def simulate(
        self, param: np.ndarray, timesteps: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Map one full parameter vector to a trajectory.

        Args:
            param: Full parameter vector in model order.
            timesteps: Time points, shape ``(Nt,)``.
            rng: Random number generator for stochastic models.

        Returns:
            Trajectory of shape ``(n_state_vars, Nt)``.
        """
        ...


class Statistics(Protocol):
    """Summary statistics of a trajectory."""

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the statistics."""
        ...

    def compute(self, state: np.ndarray, timesteps: np.ndarray) -> np.ndarray:
        """Map one trajectory to a statistics vector.

        Args:
            state: Trajectory of shape ``(n_state_vars, Nt)``.
            timesteps: Time points, shape ``(Nt,)``.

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
        time_grid: Time grid of the simulation.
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
    time_grid: TimeGrid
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
        unknown = [n for n in self.prior.names if n not in self.model.nominal]
        if unknown:
            raise ValueError(
                f"factory {self.name!r}: prior names {unknown} are not model parameters "
                f"{list(self.model.nominal)}"
            )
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
    nominal: Mapping[str, float],
    names: Sequence[str],
    param: np.ndarray,
) -> np.ndarray:
    """Embed sampled parameters into the nominal parameter vector.

    Args:
        nominal: Full nominal parameters in model order.
        names: Names of the sampled parameters, matching the last axis of ``param``.
        param: Sampled values of shape ``(..., len(names))``.

    Returns:
        Float64 array of shape ``(..., len(nominal))``.

    Raises:
        ValueError: If a name is not a key of ``nominal``.
    """
    keys = list(nominal)
    unknown = [n for n in names if n not in nominal]
    if unknown:
        raise ValueError(f"unknown parameter names {unknown}; known: {keys}")
    idx = np.asarray([keys.index(n) for n in names], dtype=np.intp)
    param = np.asarray(param, dtype=np.float64)
    full = np.empty((*param.shape[:-1], len(keys)), dtype=np.float64)
    full[...] = np.asarray([nominal[k] for k in keys], dtype=np.float64)
    full[..., idx] = param
    return full
