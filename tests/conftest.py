# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Shared fixtures: a tiny test-only factory with toy model and statistics."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from scientific_data_factory import factories
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import Grid, time_grid
from scientific_data_factory.models import TimeModel
from scientific_data_factory.priors import GaussianPrior, LoadedPriorParams
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.variables import Variable

TOY_GRID = time_grid(20, 0.5)


@dataclass(frozen=True)
class ToyModel(TimeModel):
    """Stochastic toy model: a noisy line per state variable."""

    n_vars: int = 1
    grid: Grid = field(default=TOY_GRID, kw_only=True)
    setting_fields: ClassVar[tuple[str, ...]] = ("n_vars",)
    stochastic: ClassVar[bool] = True

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the scalar parameters `a`, `b`, `c`."""
        return (Variable("a"), Variable("b"), Variable("c"))

    @property
    def defaults(self) -> dict[str, float]:
        """Return the default parameters."""
        return {"a": 1.0, "b": 2.0, "c": 3.0}

    @property
    def states(self) -> tuple[Variable, ...]:
        """Return one state variable per `n_vars` on the model's grid."""
        return tuple(Variable(f"v{i}", self.grid) for i in range(self.n_vars))

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return `a + b * t` plus standard normal noise per state variable."""
        timesteps = self.grid.points("timesteps")
        return (
            model_params[0]
            + model_params[1] * timesteps
            + rng.normal(size=(self.n_vars, len(timesteps)))
        )


@dataclass(frozen=True)
class DeterministicToyModel(ToyModel):
    """Toy model without noise and without settings besides the time grid."""

    setting_fields: ClassVar[tuple[str, ...]] = ()
    stochastic: ClassVar[bool] = False

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return `a + b * t` per state variable."""
        timesteps = self.grid.points("timesteps")
        line = model_params[0] + model_params[1] * timesteps
        return np.broadcast_to(line, (self.n_vars, len(timesteps))).copy()


@dataclass(frozen=True)
class ToyStats(Statistics):
    """Mean and standard deviation of a trajectory."""

    @property
    def names(self) -> tuple[str, ...]:
        """Return the statistic names."""
        return ("mean", "std")

    def summarize(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Return the mean and the standard deviation of all entries."""
        return np.array([state.mean(), state.std()])


@pytest.fixture(autouse=True)
def allow_dirty_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the dirty-tree prompt of `all`, as stdin is no terminal under pytest.

    Tests of the prompt remove the variable with `monkeypatch.delenv`.
    """
    monkeypatch.setenv("DATA_FACTORY_ALLOW_DIRTY", "1")


TOY_PRIOR = GaussianPrior(
    (Variable("a"), Variable("b")), {"a": 1.0, "b": 2.0}, {"a": 0.1, "b": 0.1}
)


@pytest.fixture
def toy_spec() -> FactorySpec:
    """Return the stochastic toy factory with statistics."""
    return FactorySpec(
        name="toy",
        prior=TOY_PRIOR,
        model=ToyModel(),
        statistics=ToyStats(),
        splits={"test": 4, "train": 6},
    )


@pytest.fixture
def det_spec() -> FactorySpec:
    """Return the deterministic toy factory without statistics."""
    return FactorySpec(
        name="det",
        prior=TOY_PRIOR,
        model=DeterministicToyModel(),
        splits={"test": 4, "train": 6},
    )


@pytest.fixture
def loaded_spec() -> FactorySpec:
    """Return the toy factory with loaded parameters."""
    return FactorySpec(
        name="toyloaded",
        prior=LoadedPriorParams(
            (Variable("a"), Variable("b")), {"test": Path("missing.npy")}
        ),
        model=ToyModel(),
        statistics=ToyStats(),
        splits={"test": 3, "train": 3},
    )


@pytest.fixture
def toy_registry(
    monkeypatch: pytest.MonkeyPatch,
    toy_spec: FactorySpec,
    det_spec: FactorySpec,
    loaded_spec: FactorySpec,
) -> dict[str, FactorySpec]:
    """Replace the factory registry with the three toy factories."""
    registry = {s.name: s for s in (toy_spec, det_spec, loaded_spec)}
    monkeypatch.setattr(factories, "FACTORIES", registry)
    return registry
