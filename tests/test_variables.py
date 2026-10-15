"""Tests of the shaped variables and their flat layout."""

import numpy as np
import pytest

from scientific_data_factory.grid import Axis, RectilinearGrid, TimeGrid
from scientific_data_factory.variables import (
    Variable,
    check_variables,
    column_entries,
    flatten,
    n_values,
    scalars,
    slices,
    state_column_entries,
    unflatten,
)

VARIABLES = (Variable("a"), Variable("w", (2, 3)), Variable("b"))


def test_variable_size_and_shape() -> None:
    """Check sizes and that the shape is stored as a tuple of ints."""
    assert Variable("a").size == 1
    assert Variable("w", (2, 3)).size == 6
    assert Variable("e", (0, 4)).size == 0
    v = Variable("w", [np.int64(2), 3])  # pyright: ignore[reportArgumentType]
    assert v.shape == (2, 3)
    assert all(type(n) is int for n in v.shape)


@pytest.mark.parametrize(
    ("name", "shape", "error"),
    [("", (), ValueError), ("w", (2, -1), ValueError), ("w", (2.0,), TypeError)],
)
def test_variable_rejects(name: str, shape: tuple, error: type[Exception]) -> None:
    """Check that an empty name, a negative, or a non-integer dimension raises."""
    with pytest.raises(error):
        Variable(name, shape)


def test_scalars() -> None:
    """Check that scalars builds shape-() variables in order."""
    assert scalars("x", "y") == (Variable("x", ()), Variable("y", ()))


def test_check_variables() -> None:
    """Check that duplicate names and an empty sequence raise."""
    check_variables(VARIABLES, "prior")
    with pytest.raises(ValueError, match="duplicate"):
        check_variables((Variable("a"), Variable("a", (2,))), "prior")
    with pytest.raises(ValueError, match="at least one"):
        check_variables((), "prior")


def test_n_values_and_slices() -> None:
    """Check the flat length and each variable's slice."""
    assert n_values(VARIABLES) == 8
    assert slices(VARIABLES) == {"a": slice(0, 1), "w": slice(1, 7), "b": slice(7, 8)}


def test_unflatten_single_row() -> None:
    """Check that unflatten splits one row into views of each shape."""
    flat = np.arange(8.0)
    values = unflatten(VARIABLES, flat)
    assert list(values) == ["a", "w", "b"]
    assert values["a"].shape == ()
    np.testing.assert_array_equal(values["w"], [[1, 2, 3], [4, 5, 6]])
    assert values["b"] == 7.0
    assert np.shares_memory(values["w"], flat)


def test_flatten_unflatten_round_trip_with_batch() -> None:
    """Check the round trip on leading batch axes, exactly."""
    flat = np.random.default_rng(0).normal(size=(3, 4, 8))
    values = unflatten(VARIABLES, flat)
    assert values["a"].shape == (3, 4)
    assert values["w"].shape == (3, 4, 2, 3)
    np.testing.assert_array_equal(values["w"][1, 2], flat[1, 2, 1:7].reshape(2, 3))
    restored = flatten(VARIABLES, values)
    assert restored.shape == flat.shape
    np.testing.assert_array_equal(restored, flat)


def test_flatten_from_nested_lists() -> None:
    """Check that flatten takes nested lists and floats."""
    flat = flatten(VARIABLES, {"b": 7.0, "a": 0.0, "w": [[1, 2, 3], [4, 5, 6]]})
    np.testing.assert_array_equal(flat, np.arange(8.0))


def test_unflatten_rejects_wrong_length() -> None:
    """Check that unflatten rejects a last axis of the wrong length."""
    with pytest.raises(ValueError, match="8 values"):
        unflatten(VARIABLES, np.zeros(7))
    with pytest.raises(ValueError, match="8 values"):
        unflatten(VARIABLES, np.float64(0.0))  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ({"a": 0.0, "w": np.zeros((2, 3))}, "keys"),
        ({"a": 0.0, "w": np.zeros((2, 3)), "b": 0.0, "c": 0.0}, "keys"),
        ({"a": 0.0, "w": np.zeros((3, 2)), "b": 0.0}, "'w' needs shape"),
        ({"a": 0.0, "w": np.zeros(6), "b": 0.0}, "'w' needs shape"),
        ({"a": np.zeros(2), "w": np.zeros((3, 2, 3)), "b": np.zeros(2)}, "leading"),
    ],
)
def test_flatten_rejects(values: dict, match: str) -> None:
    """Check that flatten rejects wrong keys, shapes, and leading axes."""
    with pytest.raises(ValueError, match=match):
        flatten(VARIABLES, values)


def test_column_entries() -> None:
    """Check the sidecar column entries of variables and of states."""
    assert column_entries(VARIABLES) == [
        {"name": "a", "shape": []},
        {"name": "w", "shape": [2, 3]},
        {"name": "b", "shape": []},
    ]
    grid = RectilinearGrid(axes=(Axis("q", (0.0, 1.0)), Axis("x", (0.0, 1.0, 2.0))))
    assert state_column_entries(("u", "v"), grid) == [
        {"name": "u", "shape": [2, 3]},
        {"name": "v", "shape": [2, 3]},
    ]
    assert state_column_entries(("x",), TimeGrid(Nt=5, dt=0.1)) == [
        {"name": "x", "shape": [5]}
    ]
