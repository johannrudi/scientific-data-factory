# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests of the model interface: grid, settings, tags, and sampled variables."""

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import pytest

from helpers import TOY_GRID, ToyModel, shaped
from scientific_data_factory.components import Setting
from scientific_data_factory.factories.ar1.model import AR1
from scientific_data_factory.factories.fhn.model import FitzhughNagumo
from scientific_data_factory.factories.fhn.statistics import SpikeStatistics
from scientific_data_factory.factories.lorenz63.model import Lorenz63
from scientific_data_factory.grid import Grid, time_grid
from scientific_data_factory.model import Model
from scientific_data_factory.variable import Variable


@dataclass(frozen=True)
class SettingModel(Model):
    """Model with two settings, one of them a float, and a scalar parameter."""

    nvars: int = 1
    step: float = 0.5
    grid: Grid = field(default_factory=Grid, kw_only=True)
    setting_fields: ClassVar[tuple[str, ...]] = ("nvars", "step")

    @property
    def nominal(self) -> dict[str, float]:
        """Return the fill value of ``a``."""
        return {"a": 1.0}

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return one state name per variable."""
        return tuple(f"v{i}" for i in range(self.nvars))

    def simulate(self, param: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return a zero trajectory."""
        return np.zeros((self.nvars, *self.grid.shape))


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
    assert model.state_variables == (Variable("x", TIME_GRID), Variable("y", TIME_GRID))
    assert ToyModel().grid == TOY_GRID


def test_time_model_rejects_other_grids() -> None:
    """Check that a time model needs a grid made by time_grid."""
    with pytest.raises(ValueError, match="time_grid"):
        FitzhughNagumo(grid=TOY_GRID)
    with pytest.raises(ValueError, match="time_grid"):
        AR1(grid=Grid())


def test_counts() -> None:
    """Check that the counts are the numbers of variables, not of values."""
    assert (ToyModel().n_parameters, ToyModel().n_states) == (2, 1)
    fhn = FitzhughNagumo(grid=TIME_GRID)
    assert (fhn.n_parameters, fhn.n_states) == (3, 2)
    ar1 = AR1(n_vars=4, grid=TIME_GRID)
    assert (ar1.n_parameters, ar1.n_states) == (2, 4)


def test_statistics_count() -> None:
    """Check that n_stats counts the names, a property of SpikeStatistics."""
    assert SpikeStatistics().n_stats == 2


def test_settings_of_fields_and_time_grid() -> None:
    """Check the settings of plain fields and of a time model."""
    assert SettingModel().settings() == {
        "nvars": Setting(int, 1, "model setting nvars"),
        "step": Setting(float, 0.5, "model setting step"),
    }
    settings = AR1(n_vars=3, grid=TIME_GRID).settings()
    assert list(settings) == ["n_vars", "nt", "dt"]
    assert [s.default for s in settings.values()] == [3, 2000, 0.2]
    assert [s.type for s in settings.values()] == [int, int, float]
    with pytest.raises(TypeError, match="'shape' has type tuple"):
        TupleSettingModel().settings()


def test_with_settings() -> None:
    """Check that settings replace fields and rebuild the time grid with its t0."""
    assert SettingModel().with_settings({"step": 0.25}) == SettingModel(step=0.25)
    model = AR1(grid=time_grid(10, 0.5, t0=1.0))
    changed = model.with_settings({"nt": 4, "n_vars": 2})
    assert changed == AR1(n_vars=2, grid=time_grid(4, 0.5, t0=1.0))
    assert model.with_settings({}) == model
    with pytest.raises(ValueError, match=r"unknown model settings \['Nt'\]"):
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


def test_check_sampled_variables() -> None:
    """Check that the prior's variables must be parameters on equal grids."""
    model = ToyModel()
    model.check_sampled_variables((Variable("a"), shaped("w", 2, 3)))
    model.check_sampled_variables((shaped("w", 2, 3),))
    with pytest.raises(ValueError, match="'z' is no model parameter"):
        model.check_sampled_variables((Variable("z"),))
    with pytest.raises(ValueError, match="'w' has the grid"):
        model.check_sampled_variables((shaped("w", 3, 2),))
    with pytest.raises(ValueError, match="prior variables: .*duplicate"):
        model.check_sampled_variables((Variable("a"), Variable("a")))
