# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests of the model interface: declarations, defaults, grid, settings, and tags."""

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pytest

from helpers import TOY_GRID, TOY_PARAMETERS, ToyModel
from scientific_data_factory.components import Setting
from scientific_data_factory.factories.ar1.model import AR1
from scientific_data_factory.factories.fhn.model import FitzhughNagumo
from scientific_data_factory.factories.fhn.statistics import SpikeStatistics
from scientific_data_factory.factories.lorenz63.model import Lorenz63
from scientific_data_factory.grids import Grid, time_grid
from scientific_data_factory.models import Model
from scientific_data_factory.variables import Variable


@dataclass(frozen=True)
class SettingModel(Model):
    """Model with two settings, one of them a float, and a scalar parameter."""

    nvars: int = 1
    step: float = 0.5
    grid: Grid = field(default_factory=Grid, kw_only=True)
    setting_fields: ClassVar[tuple[str, ...]] = ("nvars", "step")

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the scalar parameter `a`."""
        return (Variable("a"),)

    @property
    def defaults(self) -> dict[str, float]:
        """Return the default of `a`."""
        return {"a": 1.0}

    @property
    def states(self) -> tuple[Variable, ...]:
        """Return one state per `nvars` on the model's grid."""
        return tuple(Variable(f"v{i}", self.grid) for i in range(self.nvars))

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return a zero trajectory."""
        return np.zeros((self.nvars, *self.grid.shape))


@dataclass(frozen=True)
class DeclaredModel(Model):
    """Model whose declarations are fields, to test the checks of the interface.

    Attributes:
        declared_parameters: Returned by `parameters`.
        declared_defaults: `(name, default)` pairs, returned by `defaults` as a dict.
        declared_states: Returned by `states`.
    """

    declared_parameters: tuple[Variable, ...] = TOY_PARAMETERS
    declared_defaults: tuple[tuple[str, Any], ...] = (("a", 1.0), ("w", 0.0))
    declared_states: tuple[Variable, ...] = (Variable("u", TOY_GRID),)
    grid: Grid = field(default=TOY_GRID, kw_only=True)

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the declared parameters."""
        return self.declared_parameters

    @property
    def defaults(self) -> dict[str, Any]:
        """Return the declared defaults."""
        return dict(self.declared_defaults)

    @property
    def states(self) -> tuple[Variable, ...]:
        """Return the declared states."""
        return self.declared_states

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return a zero trajectory."""
        return np.zeros((len(self.states), *self.grid.shape))


@dataclass(frozen=True)
class TupleSettingModel(SettingModel):
    """Model whose setting is no int, float, or str."""

    shape: tuple[int, ...] = (1,)
    setting_fields: ClassVar[tuple[str, ...]] = ("shape",)


TIME_GRID = time_grid(2000, 0.2)


def test_class_level_defaults() -> None:
    """Check the ClassVar defaults and that a subclass overrides them."""
    assert (Model.setting_fields, Model.stochastic) == ((), False)
    for cls in (FitzhughNagumo, Lorenz63, ToyModel):
        assert (cls.setting_fields, cls.stochastic) == ((), False)
    assert (AR1.setting_fields, AR1.stochastic) == (("n_vars",), True)


def test_grid_is_required_and_owned() -> None:
    """Check that a model needs a grid and its states live on it."""
    with pytest.raises(TypeError, match="grid"):
        FitzhughNagumo()  # ty: ignore[missing-argument]
    model = FitzhughNagumo(grid=TIME_GRID)
    assert model.states == (Variable("x", TIME_GRID), Variable("y", TIME_GRID))
    assert ToyModel().grid == TOY_GRID


def test_time_model_rejects_other_grids() -> None:
    """Check that a time model needs a grid made by time_grid."""
    with pytest.raises(ValueError, match="time_grid"):
        FitzhughNagumo(grid=TOY_GRID)
    with pytest.raises(ValueError, match="time_grid"):
        AR1(grid=Grid())


def test_declarations_of_the_factory_models() -> None:
    """Check the parameters, defaults, and states of the factory models."""
    fhn = FitzhughNagumo(grid=TIME_GRID)
    assert [v.name for v in fhn.parameters] == ["alpha", "beta", "gamma", "stimulus"]
    assert [v.name for v in fhn.states] == ["x", "y"]
    ar1 = AR1(n_vars=4, grid=TIME_GRID)
    assert [v.name for v in ar1.states] == ["v0", "v1", "v2", "v3"]
    assert (len(ToyModel().parameters), len(ToyModel().states)) == (2, 1)


def test_default_model_params() -> None:
    """Check that each default broadcasts to its grid, in the parameters' layout."""
    np.testing.assert_array_equal(
        FitzhughNagumo(grid=TIME_GRID).default_model_params, [0.7, 0.8, 3.0, -0.4]
    )
    np.testing.assert_array_equal(ToyModel().default_model_params, [1.0, *[0.0] * 6])
    model = DeclaredModel(declared_defaults=(("w", (1.0, 2.0, 3.0)), ("a", 2.0)))
    params = model.default_model_params
    np.testing.assert_array_equal(params, [2.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    assert params.dtype == np.float64
    assert not params.flags.writeable


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"declared_defaults": (("a", 1.0),)}, "defaults must have the keys"),
        ({"declared_defaults": (("a", 1.0), ("w", (1.0, 2.0)))}, "does not broadcast"),
        (
            {"declared_parameters": (Variable("a"), Variable("a"))},
            "parameters: duplicate",
        ),
        ({"declared_states": ()}, "states: a variable layout needs"),
        ({"declared_states": (Variable("u", time_grid(3, 1.0)),)}, "not on the model"),
    ],
)
def test_declarations_are_checked(kwargs: dict[str, Any], match: str) -> None:
    """Check that wrong defaults, duplicate parameters, and wrong states are rejected."""
    with pytest.raises(ValueError, match=match):
        DeclaredModel(**kwargs)


def test_statistics_count() -> None:
    """Check that n_stats counts the names, a property of SpikeStatistics."""
    assert SpikeStatistics().n_stats == 2


def test_settings_of_fields_and_time_grid() -> None:
    """Check the settings of plain fields and of a time model."""
    assert SettingModel().settings() == {
        "nvars": Setting(int, 1, "setting nvars of SettingModel"),
        "step": Setting(float, 0.5, "setting step of SettingModel"),
    }
    settings = AR1(n_vars=3, grid=TIME_GRID).settings()
    assert list(settings) == ["n_vars", "nt", "dt"]
    assert [s.default for s in settings.values()] == [3, 2000, 0.2]
    assert [s.type for s in settings.values()] == [int, int, float]
    with pytest.raises(TypeError, match="'shape' of TupleSettingModel has type tuple"):
        TupleSettingModel().settings()


def test_with_settings() -> None:
    """Check that settings replace fields and rebuild the time grid with its t0."""
    assert SettingModel().with_settings({"step": 0.25}) == SettingModel(step=0.25)
    model = AR1(grid=time_grid(10, 0.5, t0=1.0))
    changed = model.with_settings({"nt": 4, "n_vars": 2})
    assert changed == AR1(n_vars=2, grid=time_grid(4, 0.5, t0=1.0))
    assert model.with_settings({}) == model
    with pytest.raises(ValueError, match=r"unknown settings \['Nt'\] of AR1"):
        model.with_settings({"Nt": 4})


def test_tag() -> None:
    """Check one token per setting, then the grid tag."""
    assert SettingModel().tag() == ("nvars1", "step0.5")
    assert SettingModel(nvars=2, step=0.25).tag() == ("nvars2", "step0.25")
    assert AR1(grid=TIME_GRID).tag() == ("nvars1", "nt2000", "dt0.2", "g8d4e389d")
    assert ToyModel().tag() == TOY_GRID.tag()
    with pytest.raises(ValueError, match="collide"):
        SettingModel(step=0.1234567).tag()


def test_settings_read_the_class() -> None:
    """Check that an instance attribute named setting_fields is ignored."""
    model = SettingModel()
    object.__setattr__(model, "setting_fields", ())
    assert model.tag() == ("nvars1", "step0.5")
