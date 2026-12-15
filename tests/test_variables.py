# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests of the shaped variables, their layout in a flat vector, and chains of maps."""

import numpy as np
import pytest

from helpers import shaped
from scientific_data_factory.grids import Grid, time_grid
from scientific_data_factory.variable_maps.elementwise import Affine, Exp
from scientific_data_factory.variables import (
    Variable,
    VariableLayout,
    apply_maps,
    chain_variables,
)

VARIABLES = (Variable("a"), shaped("w", 2, 3), Variable("b"))
VARIABLE_LAYOUT = VariableLayout(VARIABLES)


def test_variable_is_scalar_by_default() -> None:
    """Check that a variable without a grid lives on the empty grid, one value."""
    grid = Variable("a").grid
    assert grid == Grid()
    assert (grid.shape, grid.n_points) == ((), 1)


def test_variable_rejects_empty_name() -> None:
    """Check that an empty name raises."""
    with pytest.raises(ValueError):
        Variable("")


def test_variable_record() -> None:
    """Check the record of a scalar and of a variable on a grid."""
    assert Variable("a").record() == {"name": "a", "grid": {"axes": []}}
    grid = time_grid(2, 0.5)
    assert Variable("x", grid).record() == {"name": "x", "grid": grid.record()}


def test_variables_compare_by_name_and_grid() -> None:
    """Check that equal names and grids give equal variables."""
    assert Variable("x", time_grid(5, 0.1)) == Variable("x", time_grid(5, 0.1))
    assert Variable("x", time_grid(5, 0.1)) != Variable("x", time_grid(5, 0.2))
    assert shaped("w", 2, 3) == shaped("w", 2, 3)


def test_variable_layout_rejects() -> None:
    """Check that duplicate names and an empty sequence raise."""
    with pytest.raises(ValueError, match="duplicate"):
        VariableLayout((Variable("a"), shaped("a", 2)))
    with pytest.raises(ValueError, match="at least one"):
        VariableLayout(())


def test_variable_layout_names_flat_size_and_slices() -> None:
    """Check the names, the flat length, and each variable's slice."""
    assert VARIABLE_LAYOUT.names == ("a", "w", "b")
    assert VARIABLE_LAYOUT.flat_size == 8
    assert VARIABLE_LAYOUT.slices == {
        "a": slice(0, 1),
        "w": slice(1, 7),
        "b": slice(7, 8),
    }


def test_check_keys_names_the_label() -> None:
    """Check that check_keys accepts the variable names in any order and names the label otherwise."""
    VARIABLE_LAYOUT.check_keys({"b": 0, "a": 0, "w": 0}, "mean")
    with pytest.raises(ValueError, match=r"mean must have the keys \['a', 'w', 'b'\]"):
        VARIABLE_LAYOUT.check_keys({"a": 0, "w": 0}, "mean")


def test_unflatten_single_row() -> None:
    """Check that unflatten splits one row into views of each shape."""
    flat = np.arange(8.0)
    values = VARIABLE_LAYOUT.unflatten(flat)
    assert list(values) == ["a", "w", "b"]
    assert values["a"].shape == ()
    np.testing.assert_array_equal(values["w"], [[1, 2, 3], [4, 5, 6]])
    assert values["b"] == 7.0
    assert np.shares_memory(values["w"], flat)


def test_flatten_unflatten_round_trip_with_batch() -> None:
    """Check the round trip on leading batch axes, exactly."""
    flat = np.random.default_rng(0).normal(size=(3, 4, 8))
    values = VARIABLE_LAYOUT.unflatten(flat)
    assert values["a"].shape == (3, 4)
    assert values["w"].shape == (3, 4, 2, 3)
    np.testing.assert_array_equal(values["w"][1, 2], flat[1, 2, 1:7].reshape(2, 3))
    restored = VARIABLE_LAYOUT.flatten(values)
    assert restored.shape == flat.shape
    np.testing.assert_array_equal(restored, flat)


def test_flatten_from_nested_lists() -> None:
    """Check that flatten takes nested lists and floats."""
    flat = VARIABLE_LAYOUT.flatten({"b": 7.0, "a": 0.0, "w": [[1, 2, 3], [4, 5, 6]]})
    np.testing.assert_array_equal(flat, np.arange(8.0))


def test_unflatten_rejects_wrong_length() -> None:
    """Check that unflatten rejects a last axis of the wrong length."""
    with pytest.raises(ValueError, match="8 values"):
        VARIABLE_LAYOUT.unflatten(np.zeros(7))
    with pytest.raises(ValueError, match="8 values"):
        VARIABLE_LAYOUT.unflatten(np.zeros(()))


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
        VARIABLE_LAYOUT.flatten(values)


def test_broadcast_gives_each_element_its_variables_value() -> None:
    """Check that broadcast repeats a scalar per variable over its elements."""
    flat = VARIABLE_LAYOUT.broadcast({"b": 3.0, "a": 1.0, "w": 2.0})
    np.testing.assert_array_equal(flat, [1.0, 2, 2, 2, 2, 2, 2, 3])


def test_broadcast_keeps_leading_axes() -> None:
    """Check that a pair per variable gives two flat vectors, one per entry."""
    lo, hi = VARIABLE_LAYOUT.broadcast({"a": (0, 1), "w": (2, 3), "b": (4, 5)})
    np.testing.assert_array_equal(lo, [0, 2, 2, 2, 2, 2, 2, 4])
    np.testing.assert_array_equal(hi, [1, 3, 3, 3, 3, 3, 3, 5])


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ({"a": 0.0, "w": 0.0}, "keys"),
        ({"a": (0.0, 1.0), "w": 0.0, "b": 0.0}, "leading"),
    ],
)
def test_broadcast_rejects(values: dict, match: str) -> None:
    """Check that broadcast rejects wrong keys and differing leading axes."""
    with pytest.raises(ValueError, match=match):
        VARIABLE_LAYOUT.broadcast(values)


def test_chain_passes_through_and_appends_outputs() -> None:
    """Check that a chain consumes inputs, keeps the other variables, and appends outputs."""
    maps = (Exp(Variable("a"), "ea"), Affine(Variable("ea"), "fa", scale=2.0))
    assert chain_variables(maps, VARIABLES) == (
        shaped("w", 2, 3),
        Variable("b"),
        Variable("fa"),
    )
    assert chain_variables((), VARIABLES) == VARIABLES
    w = np.arange(12.0).reshape(2, 2, 3)
    values = apply_maps(maps, {"a": np.zeros(2), "w": w, "b": np.ones(2)})
    assert list(values) == ["w", "b", "fa"]
    np.testing.assert_array_equal(values["fa"], [2.0, 2.0])
    assert values["w"] is w


@pytest.mark.parametrize(
    ("maps", "match"),
    [
        ((Exp(Variable("zz"), "e"),), r"map 0 \(Exp\) needs the input 'zz'"),
        ((Exp(shaped("a", 2), "e"),), "needs 'a' on the grid"),
        ((Exp(Variable("a"), "b"),), "output 'b' reuses a name"),
        ((Exp(Variable("a"), "e"), Exp(Variable("e"), "a")), "output 'a' reuses"),
        ((Exp(Variable("a"), "e"), Exp(Variable("a"), "f")), r"map 1 \(Exp\) needs"),
    ],
)
def test_chain_rejects(maps: tuple, match: str) -> None:
    """Check missing and consumed inputs, grid mismatches, and reused names."""
    with pytest.raises(ValueError, match=match):
        chain_variables(maps, VARIABLES)
