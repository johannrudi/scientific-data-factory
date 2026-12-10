# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Interface of a forward model, and the model options it declares."""

import json
from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from scientific_data_factory.frozen import Frozen
from scientific_data_factory.grid import Grid
from scientific_data_factory.variable import Variable


class Model(Frozen):
    """Forward model mapping a full parameter vector to states on a grid.

    Models address grid axes by name (`grid.points("timesteps")`), never by
    grid class. `cli_options` and `stochastic` describe the class's code:
    they are read on the class, and a subclass changes them.

    Attributes:
        cli_options: Fields that are structural options: command-line flags,
            file name tokens, and `model_options` in the sidecars.
        stochastic: Whether `simulate` uses its `rng`; only stochastic
            models allow `n_replicas > 1`.
    """

    cli_options: ClassVar[tuple[str, ...]] = ()
    stochastic: ClassVar[bool] = False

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
    def n_parameters(self) -> int:
        """Number of parameter variables.

        The flat length is ``VariableLayout(self.parameters).n_values``.
        """
        return len(self.parameters)

    @property
    def n_states(self) -> int:
        """Number of state variables."""
        return len(self.state_names)

    @abstractmethod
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
    for opt in type(model).cli_options:
        value = getattr(model, opt)
        text = f"{value:g}" if isinstance(value, float) else str(value)
        tokens.append(f"{opt.replace('_', '')}{text}")
    return tuple(tokens)
