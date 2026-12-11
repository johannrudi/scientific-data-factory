# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests of the base of the configuration interfaces and of its implementations."""

import copy
import dataclasses
import pickle
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import pytest

from scientific_data_factory.factories import FACTORIES
from scientific_data_factory.frozen import Frozen
from scientific_data_factory.grid import Grid
from scientific_data_factory.model import Model
from scientific_data_factory.noise import AR1Noise, GaussianNoise, Noise
from scientific_data_factory.prior import Prior
from scientific_data_factory.samplers.base import SAMPLER_CONFIGS, SamplerConfig
from scientific_data_factory.statistics import Statistics


class Shape(Frozen):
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


class Forgotten(Shape):
    """Implementation without a decorator."""

    def area(self) -> float:
        """Return the area."""
        return 0.0


@dataclass
class NotFrozen(Shape):
    """Implementation decorated without `frozen=True`."""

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
class Polygon(Frozen):
    """Interface like `Grid`: a frozen dataclass that owns the shared field `n_sides`."""

    n_sides: int

    @abstractmethod
    def perimeter(self) -> float:
        """Return the perimeter."""


@dataclass(frozen=True)
class RegularPolygon(Polygon):
    """Implementation that takes the shared field in `__init__`."""

    side: float = 1.0

    def perimeter(self) -> float:
        """Return the perimeter."""
        return self.n_sides * self.side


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


class UndecoratedTriangle(Triangle):
    """Subclass of an implementation of a dataclass interface without a decorator."""


def test_property_implementations_and_class_defaults() -> None:
    """Check that the abstract property is implemented and the ClassVars."""
    square = Square(2.0)
    circle = Circle(2.0)
    assert (square.name, square.area()) == ("square", 4.0)
    assert (circle.name, circle.area()) == ("circle", 12.0)
    assert [f.name for f in dataclasses.fields(square)] == ["side"]
    assert [f.name for f in dataclasses.fields(circle)] == ["radius"]
    assert (type(square).kind, type(circle).kind) == ("plain", "round")


def test_intermediate_base_with_fields() -> None:
    """Check that an implementation through an intermediate base instantiates."""
    shape = ScaledSquare(scale=2.0, side=3.0)
    assert shape.area() == 36.0
    assert [f.name for f in dataclasses.fields(shape)] == ["scale", "side"]
    with pytest.raises(TypeError, match="abstract"):
        _Scaled()  # ty: ignore[abstract-class-instantiation]


def test_shared_field_given_or_derived() -> None:
    """Check that a field of the interface is given to `__init__` or derived."""
    hexagon = RegularPolygon(6, side=2.0)
    triangle = Triangle(2.0)
    assert (hexagon.n_sides, hexagon.perimeter()) == (6, 12.0)
    assert (triangle.n_sides, triangle.perimeter()) == (3, 6.0)
    assert [(f.name, f.init) for f in dataclasses.fields(triangle)] == [
        ("n_sides", False),
        ("side", True),
    ]
    assert triangle == Triangle(2.0)
    assert triangle != Triangle(1.0)


@pytest.mark.parametrize(
    "cls", [Forgotten, NotFrozen, UndecoratedSquare, UndecoratedTriangle]
)
def test_rejects_classes_that_are_no_frozen_dataclass(cls: type[Frozen]) -> None:
    """Check that a missing or non-frozen decorator raises naming the class."""
    with pytest.raises(
        TypeError,
        match=rf"^{cls.__qualname__} must be decorated with @dataclass\(frozen=True\)$",
    ):
        cls()


def test_rejects_non_frozen_implementation_of_a_dataclass_interface() -> None:
    """Check that Python itself rejects a non-frozen dataclass below a frozen one."""
    with pytest.raises(TypeError, match="cannot inherit non-frozen dataclass"):
        dataclass(type("NotFrozenPolygon", (Polygon,), {}))


def test_missing_abstract_member_raises() -> None:
    """Check that an implementation missing an abstract method cannot be built."""
    with pytest.raises(TypeError, match="abstract method '?area'?"):
        NoArea()  # ty: ignore[abstract-class-instantiation]


@pytest.mark.parametrize(
    "instance",
    [
        Square(2.0),
        Circle(2.0),
        ScaledSquare(scale=2.0, side=3.0),
        RegularPolygon(6, side=2.0),
        Triangle(2.0),
    ],
)
def test_copies_and_replace_keep_type_and_equality(instance: Frozen) -> None:
    """Check pickle and deepcopy round trips and `dataclasses.replace`."""
    for other in (pickle.loads(pickle.dumps(instance)), copy.deepcopy(instance)):
        assert type(other) is type(instance)
        assert other == instance
    replaced = dataclasses.replace(instance)
    assert type(replaced) is type(instance)
    assert replaced == instance
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, dataclasses.fields(instance)[-1].name, 0.0)


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_registered_components_subclass_their_interface(name: str) -> None:
    """Check the model, grid, prior, and statistics of every registered factory."""
    spec = FACTORIES[name]
    assert isinstance(spec.model, Model)
    assert isinstance(spec.grid, Grid)
    assert isinstance(spec.prior, Prior)
    assert spec.statistics is None or isinstance(spec.statistics, Statistics)


def test_noise_and_sampler_configs_subclass_their_interface() -> None:
    """Check the noise models and the sampler configs."""
    for noise in (GaussianNoise(), AR1Noise()):
        assert isinstance(noise, Noise)
    assert len(SAMPLER_CONFIGS) == 3
    for config_class in SAMPLER_CONFIGS.values():
        assert isinstance(config_class(), SamplerConfig)
