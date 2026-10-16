"""Tests of the base of the configuration interfaces."""

import copy
import dataclasses
import pickle
from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import pytest

from scientific_data_factory.frozen import Frozen


class Shape(Frozen):
    """Interface with an abstract method, a class-level default, and an annotation."""

    kind: ClassVar[str] = "plain"
    name: str

    @abstractmethod
    def area(self) -> float:
        """Return the area."""


@dataclass(frozen=True)
class Square(Shape):
    """Implementation that provides ``name`` as a field."""

    side: float = 1.0
    name: str = "square"

    def area(self) -> float:
        """Return the area."""
        return self.side**2


@dataclass(frozen=True)
class Circle(Shape):
    """Implementation that provides ``name`` as a property and overrides ``kind``."""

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
    name: str = "scaled"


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
    """Implementation decorated without ``frozen=True``."""

    name: str = "not frozen"

    def area(self) -> float:
        """Return the area."""
        return 0.0


class UndecoratedSquare(Square):
    """Subclass of a frozen dataclass without a decorator of its own."""


@dataclass(frozen=True)
class NoArea(Shape):
    """Implementation missing the abstract method."""

    name: str = "no area"


def test_field_and_property_implementations() -> None:
    """Check that the annotation can be a field or a property, and the ClassVars."""
    square = Square(2.0)
    circle = Circle(2.0)
    assert (square.name, square.area()) == ("square", 4.0)
    assert (circle.name, circle.area()) == ("circle", 12.0)
    assert [f.name for f in dataclasses.fields(square)] == ["side", "name"]
    assert [f.name for f in dataclasses.fields(circle)] == ["radius"]
    assert (type(square).kind, type(circle).kind) == ("plain", "round")


def test_intermediate_base_with_fields() -> None:
    """Check that an implementation through an intermediate base instantiates."""
    shape = ScaledSquare(scale=2.0, side=3.0)
    assert shape.area() == 36.0
    assert [f.name for f in dataclasses.fields(shape)] == ["scale", "name", "side"]
    with pytest.raises(TypeError, match="abstract"):
        _Scaled()  # pyright: ignore[reportAbstractUsage]


@pytest.mark.parametrize("cls", [Forgotten, NotFrozen, UndecoratedSquare])
def test_rejects_classes_that_are_no_frozen_dataclass(cls: type[Shape]) -> None:
    """Check that a missing or non-frozen decorator raises naming the class."""
    with pytest.raises(
        TypeError,
        match=rf"^{cls.__qualname__} must be decorated with @dataclass\(frozen=True\)$",
    ):
        cls()


def test_missing_abstract_member_raises() -> None:
    """Check that an implementation missing an abstract method cannot be built."""
    with pytest.raises(TypeError, match="abstract method '?area'?"):
        NoArea()  # pyright: ignore[reportAbstractUsage]


@pytest.mark.parametrize(
    "shape", [Square(2.0), Circle(2.0), ScaledSquare(2.0, side=3.0)]
)
def test_copies_and_replace_keep_type_and_equality(shape: Shape) -> None:
    """Check pickle and deepcopy round trips and ``dataclasses.replace``."""
    for other in (pickle.loads(pickle.dumps(shape)), copy.deepcopy(shape)):
        assert type(other) is type(shape)
        assert other == shape
    replaced = dataclasses.replace(shape)
    assert type(replaced) is type(shape)
    assert replaced == shape
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(shape, "name", "other")
