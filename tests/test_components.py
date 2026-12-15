# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests of the component base, the capabilities, the records, and the frozen check."""

import copy
import dataclasses
import pickle
from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from scientific_data_factory.components import (
    Component,
    Recorder,
    Settable,
    Tagger,
    check_frozen,
    to_record,
)
from scientific_data_factory.factories import FACTORIES
from scientific_data_factory.models import Model
from scientific_data_factory.noise import AR1Noise, GaussianNoise, Noise
from scientific_data_factory.priors import Prior
from scientific_data_factory.samplers.base import SAMPLER_CONFIGS, SamplerConfig
from scientific_data_factory.statistics import Statistics


class Shape(Component):
    """Interface like `Model`: an abstract property and method, and a class default."""

    kind: ClassVar[str] = "plain"

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the shape."""

    @abstractmethod
    def area(self) -> float:
        """Return the area."""


@dataclass(frozen=True)
class Square(Shape):
    """Implementation with a field."""

    side: float = 1.0

    @property
    def name(self) -> str:
        """Return the name."""
        return "square"

    def area(self) -> float:
        """Return the area."""
        return self.side**2


@dataclass(frozen=True)
class Circle(Shape):
    """Implementation that overrides `kind`."""

    radius: float = 1.0
    kind: ClassVar[str] = "round"

    @property
    def name(self) -> str:
        """Return the name."""
        return "circle"

    def area(self) -> float:
        """Return the area."""
        return 3.0 * self.radius**2


@dataclass(frozen=True)
class _Scaled(Shape):
    """Intermediate base with a field, still abstract."""

    scale: float = 1.0

    @property
    def name(self) -> str:
        """Return the name."""
        return "scaled"


@dataclass(frozen=True)
class ScaledSquare(_Scaled):
    """Implementation through an intermediate base."""

    side: float = 1.0

    def area(self) -> float:
        """Return the area."""
        return (self.scale * self.side) ** 2


class Forgotten(_Scaled):
    """Implementation without a decorator."""

    def area(self) -> float:
        """Return the area."""
        return 0.0


@dataclass
class NotFrozen(Shape):
    """Implementation decorated without `frozen=True`."""

    @property
    def name(self) -> str:
        """Return the name."""
        return "not frozen"

    def area(self) -> float:
        """Return the area."""
        return 0.0


class UndecoratedSquare(Square):
    """Subclass of a frozen dataclass without a decorator of its own."""


@dataclass(frozen=True)
class NoArea(Shape):
    """Implementation missing the abstract method."""

    @property
    def name(self) -> str:
        """Return the name."""
        return "no area"


@dataclass(frozen=True)
class Polygon(Component):
    """Interface that is a frozen dataclass owning the shared field `n_sides`."""

    n_sides: int

    @abstractmethod
    def perimeter(self) -> float:
        """Return the perimeter."""


@dataclass(frozen=True)
class Triangle(Polygon):
    """Implementation that derives the shared field from its other fields."""

    side: float = 1.0
    n_sides: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Derive the number of sides."""
        object.__setattr__(self, "n_sides", 3)

    def perimeter(self) -> float:
        """Return the perimeter."""
        return 3 * self.side


@dataclass(frozen=True)
class Group(Component):
    """Component that holds other components in a tuple and a mapping."""

    members: tuple[Shape, ...] = ()
    named: dict[str, Component] = field(default_factory=dict)


def test_property_implementations_and_class_defaults() -> None:
    """Check that the abstract property is implemented and the ClassVars."""
    square = Square(2.0)
    circle = Circle(2.0)
    assert (square.name, square.area()) == ("square", 4.0)
    assert (circle.name, circle.area()) == ("circle", 12.0)
    assert [f.name for f in dataclasses.fields(square)] == ["side"]
    assert (type(square).kind, type(circle).kind) == ("plain", "round")


def test_intermediate_base_and_derived_field() -> None:
    """Check an implementation through a base with fields and a derived field."""
    shape = ScaledSquare(scale=2.0, side=3.0)
    assert shape.area() == 36.0
    assert [f.name for f in dataclasses.fields(shape)] == ["scale", "side"]
    with pytest.raises(TypeError, match="abstract"):
        _Scaled()  # ty: ignore[abstract-class-instantiation]
    triangle = Triangle(2.0)
    assert (triangle.n_sides, triangle.perimeter()) == (3, 6.0)
    assert triangle == Triangle(2.0)
    assert triangle != Triangle(1.0)


def test_missing_abstract_member_raises() -> None:
    """Check that an implementation missing an abstract method cannot be built."""
    with pytest.raises(TypeError, match="abstract method '?area'?"):
        NoArea()  # ty: ignore[abstract-class-instantiation]


def test_rejects_non_frozen_implementation_of_a_dataclass_interface() -> None:
    """Check that Python itself rejects a non-frozen dataclass below a frozen one."""
    with pytest.raises(TypeError, match="cannot inherit non-frozen dataclass"):
        dataclass(type("NotFrozenPolygon", (Polygon,), {}))


@pytest.mark.parametrize("cls", [Forgotten, NotFrozen, UndecoratedSquare])
def test_check_frozen_rejects_classes_that_are_no_frozen_dataclass(
    cls: type[Shape],
) -> None:
    """Check that a missing or non-frozen decorator raises naming the class."""
    instance = cls()
    with pytest.raises(
        TypeError,
        match=rf"^{cls.__qualname__} must be decorated with @dataclass\(frozen=True\)$",
    ):
        check_frozen(instance)


def test_check_frozen_walks_tuples_and_mappings() -> None:
    """Check that a nested offender is named with its field path."""
    check_frozen(Group((Square(), Circle()), {"a": Triangle()}))
    with pytest.raises(TypeError, match=r"^field 'members\[1\]': NotFrozen must"):
        check_frozen(Group((Square(), NotFrozen())))
    with pytest.raises(TypeError, match=r"^field 'named\[b\]': UndecoratedSquare"):
        check_frozen(Group(named={"b": UndecoratedSquare()}))


@pytest.mark.parametrize(
    "instance",
    [Square(2.0), Circle(2.0), ScaledSquare(scale=2.0, side=3.0), Triangle(2.0)],
)
def test_copies_and_replace_keep_type_and_equality(instance: Component) -> None:
    """Check pickle and deepcopy round trips and `dataclasses.replace`."""
    for other in (pickle.loads(pickle.dumps(instance)), copy.deepcopy(instance)):
        assert type(other) is type(instance)
        assert other == instance
    replaced = dataclasses.replace(instance)
    assert type(replaced) is type(instance)
    assert replaced == instance
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, dataclasses.fields(instance)[-1].name, 0.0)


def test_record_has_type_and_init_fields() -> None:
    """Check the record of a component and of nested values."""
    assert Triangle(2.0).record() == {
        "type": f"{__name__}:Triangle",
        "side": 2.0,
    }
    assert to_record(Group((Square(1.5),), {"c": Circle()})) == {
        "type": f"{__name__}:Group",
        "members": [{"type": f"{__name__}:Square", "side": 1.5}],
        "named": {"c": {"type": f"{__name__}:Circle", "radius": 1.0}},
    }
    assert to_record((Path("a/b"), np.int64(3), np.array([1.0, 2.0]))) == [
        "a/b",
        3,
        [1.0, 2.0],
    ]


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        (float("nan"), ValueError, "non-finite"),
        (Square, TypeError, "unsupported type Square"),
        (object(), TypeError, "unsupported type object"),
    ],
)
def test_record_rejects_values(value: Any, error: type[Exception], match: str) -> None:
    """Check that a non-finite float, a type, and an unknown object raise."""
    with pytest.raises(error, match=match):
        to_record(value)


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_registered_components_subclass_their_interface(name: str) -> None:
    """Check the model, prior, and statistics of every registered factory."""
    spec = FACTORIES[name]
    assert isinstance(spec.model, Model)
    assert isinstance(spec.prior, Prior)
    assert spec.statistics is None or isinstance(spec.statistics, Statistics)
    check_frozen(spec)


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_registered_models_have_the_capabilities(name: str) -> None:
    """Check that every model records and has settings, and does not tag."""
    model = FACTORIES[name].model
    assert isinstance(model, Recorder)
    assert not isinstance(model, Tagger)
    assert isinstance(model, Settable)
    defaults = {k: s.default for k, s in model.settings().items()}
    assert model.with_settings(defaults) == model


def test_noise_and_sampler_configs_subclass_their_interface() -> None:
    """Check the noise models and the sampler configs."""
    for noise in (GaussianNoise(), AR1Noise()):
        assert isinstance(noise, Noise)
    assert len(SAMPLER_CONFIGS) == 3
    for config_class in SAMPLER_CONFIGS.values():
        assert isinstance(config_class(), SamplerConfig)
