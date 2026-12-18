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
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import Grid, time_grid
from scientific_data_factory.models import Model
from scientific_data_factory.priors import GaussianPrior, LoadedPriorParams
from scientific_data_factory.variable_maps.elementwise import Affine, Exp
from scientific_data_factory.variables import Variable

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
        """Return the scalar parameters `a`, `b`, `c`."""
        return (Variable("a"), Variable("b"), Variable("c"))

    @property
    def defaults(self) -> dict[str, float]:
        """Return the default parameters."""
        return {"a": 1.0, "b": 2.0, "c": 3.0}

    @property
    def states(self) -> tuple[Variable, ...]:
        """Return the state `x` on the model's grid."""
        return (Variable("x", self.grid),)

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return a zero trajectory."""
        return np.zeros((1, *self.grid.shape))


@dataclass(frozen=True)
class StochasticDummy(DummyModel):
    """Stochastic variant of the dummy model."""

    stochastic: ClassVar[bool] = True


@dataclass(frozen=True)
class ArrayDummy(DummyModel):
    """Dummy model with a scalar `a` and an array parameter `w` of shape (2, 3)."""

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return `a` and `w`."""
        return (Variable("a"), shaped("w", 2, 3))

    @property
    def defaults(self) -> dict[str, float]:
        """Return the default parameters."""
        return {"a": 1.0, "w": -1.0}


PRIOR = GaussianPrior(
    parameters=(Variable("a"), Variable("c")),
    mean={"a": 0.0, "c": 0.0},
    stddev={"a": 1.0, "c": 1.0},
)


def make_spec(**kwargs: Any) -> FactorySpec:
    """Build a valid dummy spec with overridden fields."""
    base: dict[str, Any] = {"name": "dummy", "prior": PRIOR, "model": DummyModel()}
    return FactorySpec(**{**base, **kwargs})


def gaussian(*parameters: Variable) -> GaussianPrior:
    """Return a standard Gaussian prior on some parameters."""
    names = [v.name for v in parameters]
    return GaussianPrior(
        parameters, dict.fromkeys(names, 0.0), dict.fromkeys(names, 1.0)
    )


def test_map_to_model_params_single_and_batch() -> None:
    """Check that prior params fill the defaults by name, in any order."""
    spec = make_spec(prior=gaussian(Variable("c"), Variable("a")))
    np.testing.assert_array_equal(
        spec.map_to_model_params(np.array([30.0, 10.0])), [10, 2, 30]
    )
    batch = spec.map_to_model_params(np.array([[30.0, 10.0], [31.0, 11.0]]))
    assert batch.shape == (2, 3)
    assert batch.dtype == np.float64
    np.testing.assert_array_equal(batch, [[10, 2, 30], [11, 2, 31]])


def test_map_to_model_params_array_parameter() -> None:
    """Check that an array parameter is filled and the defaults stay elsewhere."""
    w = np.arange(6.0)
    spec = make_spec(model=ArrayDummy(), prior=gaussian(shaped("w", 2, 3)))
    np.testing.assert_array_equal(spec.map_to_model_params(w[None]), [[1.0, *w]])
    spec = make_spec(model=ArrayDummy(), prior=gaussian(Variable("a")))
    np.testing.assert_array_equal(
        spec.map_to_model_params(np.array([5.0])), [5.0] + [-1.0] * 6
    )


def test_map_to_model_params_rejects_a_wrong_length() -> None:
    """Check that the last axis must have the length of the prior's layout."""
    with pytest.raises(ValueError, match="last axis of 2"):
        make_spec().map_to_model_params(np.array([1.0, 2.0, 3.0]))


def test_map_to_model_params_applies_the_maps() -> None:
    """Check that the maps run in order, `c` passes through, and `b` keeps its default."""
    spec = make_spec(
        prior=gaussian(Variable("la"), Variable("c")),
        prior_to_model_maps=[
            Exp(Variable("la"), "ea"),
            Affine(Variable("ea"), "a", scale=10.0),
        ],
    )
    assert isinstance(spec.prior_to_model_maps, tuple)
    batch = spec.map_to_model_params(np.array([[0.0, 5.0], [np.log(2.0), 6.0]]))
    np.testing.assert_allclose(batch, [[10.0, 2.0, 5.0], [20.0, 2.0, 6.0]])


@pytest.mark.parametrize(
    ("maps", "match"),
    [
        ([Exp(Variable("zz"), "a")], r"map 0 \(Exp\) needs the input 'zz'"),
        ([Exp(shaped("a", 2), "b")], r"map 0 \(Exp\) needs 'a' on the grid"),
        ([Exp(Variable("a"), "c")], "output 'c' reuses a name"),
        ([Exp(Variable("a"), "b"), Exp(Variable("b"), "a")], "output 'a' reuses"),
        ([Exp(Variable("a"), "e")], "variable 'e' of the prior, after"),
    ],
)
def test_spec_rejects_bad_maps(maps: list, match: str) -> None:
    """Check missing inputs, grid mismatches, reused names, and unknown outputs."""
    with pytest.raises(ValueError, match=match):
        make_spec(prior_to_model_maps=maps)


def test_spec_rejects_a_map_that_is_no_variable_map() -> None:
    """Check that every item of the maps subclasses `VariableMap`."""
    with pytest.raises(
        TypeError, match=r"prior_to_model_maps\[0\] str is no VariableMap"
    ):
        make_spec(prior_to_model_maps=("exp",))


@dataclass(frozen=True)
class SettableAffine(Affine):
    """Affine map whose scale is a setting."""

    setting_fields: ClassVar[tuple[str, ...]] = ("scale",)


@dataclass(frozen=True)
class StepAffine(Affine):
    """Affine map with a setting `step`, the name of a setting of `DummyModel`."""

    step: float = 1.0
    setting_fields: ClassVar[tuple[str, ...]] = ("step",)


def test_spec_settings_collect_and_route() -> None:
    """Check that the spec collects the settings of its members and routes changes."""
    scaled = SettableAffine(Variable("la"), "a", scale=2.0)
    spec = make_spec(
        prior=gaussian(Variable("la"), Variable("c")), prior_to_model_maps=(scaled,)
    )
    assert list(spec.settings()) == [
        "splits",
        "seed",
        "n_replicas",
        "dtype",
        "scale",
        "nvars",
        "step",
    ]
    changed = spec.with_settings({"scale": 3.0, "step": 0.25, "seed": 7})
    assert changed.prior_to_model_maps == (dataclasses.replace(scaled, scale=3.0),)
    assert changed.model == DummyModel(step=0.25)
    assert changed.prior == spec.prior
    assert changed.seed == 7
    assert spec.with_settings({}) == spec
    with pytest.raises(ValueError, match=r"unknown settings \['Nt'\]"):
        spec.with_settings({"Nt": 4})


def test_spec_rejects_a_setting_of_two_members() -> None:
    """Check that two members cannot declare a setting of the same name."""
    with pytest.raises(
        ValueError, match="'step' is declared by StepAffine and DummyModel"
    ):
        make_spec(
            prior=gaussian(Variable("la"), Variable("c")),
            prior_to_model_maps=(StepAffine(Variable("la"), "a"),),
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "Bad_Name"}, "factory name"),
        (
            {"prior": gaussian(Variable("zz"))},
            "variable 'zz' of the prior, after prior_to_model_maps, is no model",
        ),
        (
            {"prior": gaussian(shaped("a", 2))},
            r"^factory 'dummy': variable 'a' of the prior, after .* \(i0: 2 points",
        ),
        (
            {
                "accept": lambda p: np.ones(len(p), dtype=bool),
                "prior": LoadedPriorParams((Variable("a"),), {}),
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
        ({"scaling": {"prior_params": "minmax"}}, "scaling method"),
        ({"scaling": {"inputs": "none"}}, "scaling key"),
        ({"splits": {}}, "splits are empty"),
        ({"dtype": "float16"}, "dtype 'float16' is not one of"),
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
        {"prior": LoadedPriorParams((Variable("a"),), {"train": Path("x.npy")})},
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
    """Model with every member of `Model` that does not subclass it."""

    defaults: dict[str, float] = dataclasses.field(
        default_factory=lambda: {"a": 1.0, "b": 2.0, "c": 3.0}
    )
    parameters: tuple[Variable, ...] = (Variable("a"), Variable("b"), Variable("c"))
    states: tuple[Variable, ...] = (Variable("x", GRID),)
    grid: Grid = GRID

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return a zero trajectory."""
        return np.zeros((1, *self.grid.shape))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"model": DuckModel()},
            (
                r"^factory 'dummy': model DuckModel is no Model; subclass "
                r"scientific_data_factory\.models\.Model$"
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
    assert set(FACTORIES) == {"ar1", "fhn", "fhnsg", "lorenz63", "lorenz96"}
    for key, spec in FACTORIES.items():
        assert key == spec.name
