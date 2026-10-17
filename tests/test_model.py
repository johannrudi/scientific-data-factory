# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests of the model interface and the model options."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from helpers import ToyModel
from scientific_data_factory.factories.ar1.model import AR1
from scientific_data_factory.factories.fhn.model import FitzhughNagumo
from scientific_data_factory.factories.fhn.statistics import SpikeStatistics
from scientific_data_factory.factories.lorenz63.model import Lorenz63
from scientific_data_factory.grid import Grid
from scientific_data_factory.model import Model, model_options, model_tag
from scientific_data_factory.variable import Variable


@dataclass(frozen=True)
class OptionModel(Model):
    """Model with two options, one of them a float, and a scalar parameter."""

    nvars: int = 1
    step: float = 0.5
    cli_options: ClassVar[tuple[str, ...]] = ("nvars", "step")

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the scalar parameter ``a``."""
        return (Variable("a"),)

    @property
    def nominal(self) -> dict[str, float]:
        """Return the fill value of ``a``."""
        return {"a": 1.0}

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return one state name per variable."""
        return tuple(f"v{i}" for i in range(self.nvars))

    def simulate(
        self, param: np.ndarray, grid: Grid, rng: np.random.Generator
    ) -> np.ndarray:
        """Return a zero trajectory."""
        return np.zeros((self.nvars, *grid.shape))


def test_class_level_defaults() -> None:
    """Check the ClassVar defaults and that a subclass overrides them."""
    assert (Model.cli_options, Model.stochastic) == ((), False)
    for cls in (FitzhughNagumo, Lorenz63, ToyModel):
        assert (cls.cli_options, cls.stochastic) == ((), False)
    assert (AR1.cli_options, AR1.stochastic) == (("n_vars",), True)
    assert (OptionModel.cli_options, OptionModel.stochastic) == (
        ("nvars", "step"),
        False,
    )


def test_counts() -> None:
    """Check that the counts are the numbers of variables, not of values."""
    assert (ToyModel().n_parameters, ToyModel().n_states) == (2, 1)
    assert (FitzhughNagumo().n_parameters, FitzhughNagumo().n_states) == (3, 2)
    assert (AR1(n_vars=4).n_parameters, AR1(n_vars=4).n_states) == (2, 4)


def test_statistics_count() -> None:
    """Check that n_stats counts the names, a property of SpikeStatistics."""
    assert SpikeStatistics().n_stats == 2


def test_model_tag() -> None:
    """Check that model_tag formats one token per option."""
    assert model_tag(OptionModel()) == ("nvars1", "step0.5")
    assert model_tag(OptionModel(nvars=2, step=0.25)) == ("nvars2", "step0.25")
    assert model_tag(FitzhughNagumo()) == ()


def test_model_tag_and_options_read_the_class() -> None:
    """Check that an instance attribute named cli_options is ignored."""
    model = OptionModel()
    object.__setattr__(model, "cli_options", ())
    assert model_tag(model) == ("nvars1", "step0.5")
    assert model_options(model) == {"nvars": 1, "step": 0.5}


def test_model_options() -> None:
    """Check the options of a model with options and of one without."""
    assert model_options(AR1(n_vars=3)) == {"n_vars": 3}
    assert model_options(FitzhughNagumo()) == {}
