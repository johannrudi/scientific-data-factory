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
from scientific_data_factory.grid import Grid, TimeGrid
from scientific_data_factory.model import Model
from scientific_data_factory.prior import GaussianPrior, LoadedParams
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.variable import Variable


@dataclass(frozen=True)
class ToyModel(Model):
    """Stochastic toy model: a noisy line per state variable."""

    nominal: dict[str, float] = field(
        default_factory=lambda: {"a": 1.0, "b": 2.0, "c": 3.0}
    )
    n_vars: int = 1
    cli_options: ClassVar[tuple[str, ...]] = ("n_vars",)
    stochastic: ClassVar[bool] = True

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return one scalar parameter per ``nominal`` key."""
        return tuple(Variable(n) for n in self.nominal)

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return one name per state variable."""
        return tuple(f"v{i}" for i in range(self.n_vars))

    def simulate(
        self, param: np.ndarray, grid: Grid, rng: np.random.Generator
    ) -> np.ndarray:
        """Return ``a + b * t`` plus standard normal noise per state variable."""
        timesteps = grid.points("timesteps")
        return (
            param[0]
            + param[1] * timesteps
            + rng.normal(size=(self.n_vars, len(timesteps)))
        )


@dataclass(frozen=True)
class DeterministicToyModel(ToyModel):
    """Toy model without noise and without options."""

    cli_options: ClassVar[tuple[str, ...]] = ()
    stochastic: ClassVar[bool] = False

    def simulate(
        self, param: np.ndarray, grid: Grid, rng: np.random.Generator
    ) -> np.ndarray:
        """Return ``a + b * t`` per state variable."""
        timesteps = grid.points("timesteps")
        line = param[0] + param[1] * timesteps
        return np.broadcast_to(line, (self.n_vars, len(timesteps))).copy()


@dataclass(frozen=True)
class ToyStats(Statistics):
    """Mean and standard deviation of a trajectory."""

    names: tuple[str, ...] = ("mean", "std")

    def compute(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Return the mean and the standard deviation of all entries."""
        return np.array([state.mean(), state.std()])


@pytest.fixture(autouse=True)
def allow_dirty_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the dirty-tree prompt of ``all``, as stdin is no terminal under pytest.

    Tests of the prompt remove the variable with ``monkeypatch.delenv``.
    """
    monkeypatch.setenv("DATA_FACTORY_ALLOW_DIRTY", "1")


TOY_PRIOR = GaussianPrior((Variable("a"), Variable("b")), (1.0, 2.0), (0.1, 0.1))
TOY_GRID = TimeGrid(Nt=20, dt=0.5)


@pytest.fixture
def toy_spec() -> FactorySpec:
    """Return the stochastic toy factory with statistics."""
    return FactorySpec(
        name="toy",
        prior=TOY_PRIOR,
        model=ToyModel(),
        grid=TOY_GRID,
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
        grid=TOY_GRID,
        splits={"test": 4, "train": 6},
    )


@pytest.fixture
def loaded_spec() -> FactorySpec:
    """Return the toy factory with loaded parameters."""
    return FactorySpec(
        name="toyloaded",
        prior=LoadedParams(
            (Variable("a"), Variable("b")), {"test": Path("missing.npy")}
        ),
        model=ToyModel(),
        grid=TOY_GRID,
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
