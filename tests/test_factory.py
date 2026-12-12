# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the factory spec and the factory registry."""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from helpers import shaped
from scientific_data_factory.factories import FACTORIES, fhn
from scientific_data_factory.factory import FactorySpec, embed
from scientific_data_factory.grid import Grid, time_grid
from scientific_data_factory.model import Model
from scientific_data_factory.prior import GaussianPrior, LoadedParams
from scientific_data_factory.variable import Variable

GRID = time_grid(10, 0.1)


@dataclass(frozen=True)
class DummyModel(Model):
    """Non-stochastic model with two settings and three scalar parameters."""

    nvars: int = 1
    step: float = 0.5
    grid: Grid = field(default=GRID, kw_only=True)
    setting_fields: ClassVar[tuple[str, ...]] = ("nvars", "step")

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the scalar parameters ``a``, ``b``, ``c``."""
        return (Variable("a"), Variable("b"), Variable("c"))

    @property
    def nominal(self) -> dict[str, float]:
        """Return the nominal parameters."""
        return {"a": 1.0, "b": 2.0, "c": 3.0}

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return the state names."""
        return ("x",)

    def simulate(self, param: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return a zero trajectory."""
        return np.zeros((1, *self.grid.shape))


@dataclass(frozen=True)
class StochasticDummy(DummyModel):
    """Stochastic variant of the dummy model."""

    stochastic: ClassVar[bool] = True


@dataclass(frozen=True)
class ArrayDummy(DummyModel):
    """Dummy model with a scalar ``a`` and an array parameter ``w`` of shape (2, 3)."""

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return ``a`` and ``w``."""
        return (Variable("a"), shaped("w", 2, 3))

    @property
    def nominal(self) -> dict[str, float]:
        """Return the fill values."""
        return {"a": 1.0, "w": -1.0}


@dataclass(frozen=True)
class MisorderedDummy(DummyModel):
    """Dummy model whose ``nominal`` keys differ in order from its parameters."""

    @property
    def nominal(self) -> dict[str, float]:
        """Return the nominal parameters in the wrong order."""
        return {"b": 2.0, "a": 1.0, "c": 3.0}


PRIOR = GaussianPrior(
    variables=(Variable("a"), Variable("c")),
    mean={"a": 0.0, "c": 0.0},
    stddev={"a": 1.0, "c": 1.0},
)


def make_spec(**kwargs: Any) -> FactorySpec:
    """Build a valid dummy spec with overridden fields."""
    base: dict[str, Any] = {"name": "dummy", "prior": PRIOR, "model": DummyModel()}
    return FactorySpec(**{**base, **kwargs})


def test_embed_single_and_batch() -> None:
    """Check that embed fills sampled entries into the nominal vector."""
    sampled = (Variable("c"), Variable("a"))
    np.testing.assert_array_equal(
        embed(DummyModel(), sampled, np.array([30.0, 10.0])), [10, 2, 30]
    )
    batch = embed(DummyModel(), sampled, np.array([[30.0, 10.0], [31.0, 11.0]]))
    assert batch.shape == (2, 3)
    assert batch.dtype == np.float64
    np.testing.assert_array_equal(batch, [[10, 2, 30], [11, 2, 31]])


def test_embed_array_parameter() -> None:
    """Check that embed fills an array parameter and keeps the fill value elsewhere."""
    w = np.arange(6.0)
    full = embed(ArrayDummy(), (shaped("w", 2, 3),), w[None])
    np.testing.assert_array_equal(full, [[1.0, *w]])
    filled = embed(ArrayDummy(), (Variable("a"),), np.array([5.0]))
    np.testing.assert_array_equal(filled, [5.0] + [-1.0] * 6)


@pytest.mark.parametrize(
    ("sampled", "values", "match"),
    [
        ((Variable("zz"),), [1.0], "zz"),
        ((shaped("a", 2),), [1.0, 2.0], "equal grid"),
        ((Variable("a"),), [1.0, 2.0], "last axis of 1"),
    ],
)
def test_embed_rejects(sampled: tuple[Variable, ...], values: list, match: str) -> None:
    """Check that embed rejects an unknown name, a wrong shape, and a wrong length."""
    with pytest.raises(ValueError, match=match):
        embed(DummyModel(), sampled, np.array(values))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "Bad_Name"}, "factory name"),
        (
            {
                "prior": GaussianPrior(
                    variables=(Variable("zz"),), mean={"zz": 0.0}, stddev={"zz": 1.0}
                )
            },
            "prior variable 'zz' is no model parameter",
        ),
        (
            {
                "prior": GaussianPrior(
                    variables=(shaped("a", 2),), mean={"a": 0.0}, stddev={"a": 1.0}
                )
            },
            r"^factory 'dummy': prior variable 'a' has the grid \(i0: 2 points",
        ),
        ({"model": MisorderedDummy()}, "nominal keys"),
        (
            {
                "accept": lambda p: np.ones(len(p), dtype=bool),
                "prior": LoadedParams((Variable("a"),), {}),
            },
            "accept",
        ),
        ({"splits": {"Bad_Split": 5}}, "split"),
        ({"splits": {"train": 0}}, "split"),
        ({"splits": {"train": 2.5}}, "split"),
        ({"splits": {"train": True}}, "split"),
        ({"n_replicas": 0}, "n_replicas"),
        ({"validation_fraction": 1.0}, "validation_fraction"),
        ({"validation_fraction": -0.1}, "validation_fraction"),
        ({"scaling": {"params": "minmax"}}, "scaling method"),
        ({"scaling": {"inputs": "none"}}, "scaling key"),
        ({"splits": {"test": 5}}, "'train'"),
        ({"splits": {"train": 5, "validation": 2}}, "'validation' is reserved"),
    ],
)
def test_spec_rejects(kwargs: dict, match: str) -> None:
    """Check that an inconsistent spec raises."""
    with pytest.raises(ValueError, match=match):
        make_spec(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": StochasticDummy(), "n_replicas": 3},
        {"prior": LoadedParams((Variable("a"),), {"train": Path("x.npy")})},
        {"splits": {"train": np.int64(5)}},
        {
            "model": ArrayDummy(),
            "prior": GaussianPrior((shaped("w", 2, 3),), {"w": 0.0}, {"w": 1.0}),
        },
    ],
)
def test_spec_accepts(kwargs: dict) -> None:
    """Check that valid variants build a spec."""
    spec = make_spec(**kwargs)
    assert spec.name == "dummy"


@dataclass(frozen=True)
class DuckModel:
    """Model with every member of ``Model`` that does not subclass it."""

    nominal: dict[str, float] = dataclasses.field(
        default_factory=lambda: {"a": 1.0, "b": 2.0, "c": 3.0}
    )
    parameters: tuple[Variable, ...] = (Variable("a"), Variable("b"), Variable("c"))
    state_names: tuple[str, ...] = ("x",)
    grid: Grid = GRID

    def simulate(self, param: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return a zero trajectory."""
        return np.zeros((1, *self.grid.shape))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"model": DuckModel()},
            (
                r"^factory 'dummy': model DuckModel is no Model; subclass "
                r"scientific_data_factory\.model\.Model$"
            ),
        ),
        ({"statistics": ("mean",)}, "statistics tuple is no Statistics"),
    ],
)
def test_spec_rejects_components_without_interface(kwargs: dict, match: str) -> None:
    """Check that a component that does not subclass its interface raises."""
    with pytest.raises(TypeError, match=match):
        make_spec(**kwargs)


class UndecoratedDummy(DummyModel):
    """Subclass of a model without a decorator of its own."""


def test_spec_rejects_components_that_are_no_frozen_dataclass() -> None:
    """Check that the spec runs `check_frozen` on its components."""
    with pytest.raises(
        TypeError, match=r"^factory 'dummy': field 'model': UndecoratedDummy must be"
    ):
        make_spec(model=UndecoratedDummy())


def test_replicas_rejected_for_non_stochastic_model() -> None:
    """Check that n_replicas > 1 with the non-stochastic FHN model raises."""
    with pytest.raises(ValueError, match="FitzhughNagumo"):
        dataclasses.replace(fhn.SPEC, n_replicas=2)


def test_registry_keys_equal_spec_names() -> None:
    """Check that every registry key is the name of its spec."""
    assert set(FACTORIES) == {"ar1", "fhn", "fhnsg", "lorenz63"}
    for key, spec in FACTORIES.items():
        assert key == spec.name
