"""Tests for the factory spec."""

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from scientific_data_factory.factories import FACTORIES, fhn
from scientific_data_factory.prior import GaussianPrior, LoadedParams
from scientific_data_factory.spec import FactorySpec, TimeGrid, embed, model_tag


@dataclass(frozen=True)
class DummyModel:
    """Non-stochastic model with two options."""

    nvars: int = 1
    step: float = 0.5
    cli_options: ClassVar[tuple[str, ...]] = ("nvars", "step")
    stochastic: ClassVar[bool] = False

    @property
    def nominal(self) -> dict[str, float]:
        """Return the nominal parameters."""
        return {"a": 1.0, "b": 2.0, "c": 3.0}

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return the state names."""
        return ("x",)

    def simulate(
        self, param: np.ndarray, timesteps: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return a zero trajectory."""
        return np.zeros((1, len(timesteps)))


@dataclass(frozen=True)
class StochasticDummy(DummyModel):
    """Stochastic variant of the dummy model."""

    stochastic: ClassVar[bool] = True


PRIOR = GaussianPrior(names=("a", "c"), mean=(0.0, 0.0), stddev=(1.0, 1.0))
GRID = TimeGrid(Nt=10, dt=0.1)


def make_spec(**kwargs: Any) -> FactorySpec:
    """Build a valid dummy spec with overridden fields."""
    base: dict[str, Any] = dict(
        name="dummy", prior=PRIOR, model=DummyModel(), time_grid=GRID
    )
    return FactorySpec(**{**base, **kwargs})


@pytest.mark.parametrize(
    ("grid", "last"),
    [
        (TimeGrid(Nt=500, dt=0.7), 0.7 * 499),
        (TimeGrid(Nt=3, dt=0.5, t0=1.0), 2.0),
    ],
)
def test_timegrid_has_exactly_nt_points(grid: TimeGrid, last: float) -> None:
    """Check that the grid has exactly Nt float64 points from t0 (D3)."""
    t = grid.timesteps()
    assert t.shape == (grid.Nt,)
    assert t.dtype == np.float64
    assert t[0] == grid.t0
    assert t[-1] == pytest.approx(last)


@pytest.mark.parametrize(
    "kwargs", [dict(Nt=0, dt=0.1), dict(Nt=5, dt=0.0), dict(Nt=5, dt=-1.0)]
)
def test_timegrid_rejects(kwargs: dict) -> None:
    """Check that an invalid grid raises."""
    with pytest.raises(ValueError):
        TimeGrid(**kwargs)


def test_embed_single_and_batch() -> None:
    """Check that embed fills sampled entries into the nominal vector."""
    nominal = {"a": 1.0, "b": 2.0, "c": 3.0}
    np.testing.assert_array_equal(
        embed(nominal, ("c", "a"), np.array([30.0, 10.0])), [10, 2, 30]
    )
    batch = embed(nominal, ("c", "a"), np.array([[30.0, 10.0], [31.0, 11.0]]))
    assert batch.shape == (2, 3)
    assert batch.dtype == np.float64
    np.testing.assert_array_equal(batch, [[10, 2, 30], [11, 2, 31]])


def test_embed_unknown_name() -> None:
    """Check that embed rejects an unknown parameter name."""
    with pytest.raises(ValueError, match="zz"):
        embed({"a": 1.0}, ("zz",), np.array([1.0]))


def test_model_tag() -> None:
    """Check that model_tag formats one token per option."""
    assert model_tag(DummyModel()) == ("nvars1", "step0.5")
    assert model_tag(DummyModel(nvars=2)) == ("nvars2", "step0.5")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(name="Bad_Name"), "factory name"),
        (
            dict(prior=GaussianPrior(names=("zz",), mean=(0.0,), stddev=(1.0,))),
            "zz",
        ),
        (
            dict(
                accept=lambda p: np.ones(len(p), dtype=bool),
                prior=LoadedParams(("a",), {}),
            ),
            "accept",
        ),
        (dict(splits={"Bad_Split": 5}), "split"),
        (dict(splits={"train": 0}), "split"),
        (dict(splits={"train": 2.5}), "split"),
        (dict(splits={"train": True}), "split"),
        (dict(n_replicas=0), "n_replicas"),
        (dict(validation_fraction=1.0), "validation_fraction"),
        (dict(validation_fraction=-0.1), "validation_fraction"),
        (dict(scaling={"params": "minmax"}), "scaling method"),
        (dict(scaling={"inputs": "none"}), "scaling key"),
        (dict(splits={"test": 5}), "'train'"),
        (dict(splits={"train": 5, "validation": 2}), "'validation' is reserved"),
    ],
)
def test_spec_rejects(kwargs: dict, match: str) -> None:
    """Check that an inconsistent spec raises."""
    with pytest.raises(ValueError, match=match):
        make_spec(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(model=StochasticDummy(), n_replicas=3),
        dict(prior=LoadedParams(("a",), {"train": Path("x.npy")})),
        dict(splits={"train": np.int64(5)}),
    ],
)
def test_spec_accepts(kwargs: dict) -> None:
    """Check that valid variants build a spec."""
    spec = make_spec(**kwargs)
    assert spec.name == "dummy"


def test_replicas_rejected_for_non_stochastic_model() -> None:
    """Check that n_replicas > 1 with the non-stochastic FHN model raises."""
    with pytest.raises(ValueError, match="FitzhughNagumo"):
        dataclasses.replace(fhn.SPEC, n_replicas=2)


def test_registry_keys_equal_spec_names() -> None:
    """Check that every registry key is the name of its spec."""
    assert set(FACTORIES) == {"ar1", "fhn", "fhnsg", "lorenz63"}
    for key, spec in FACTORIES.items():
        assert key == spec.name
