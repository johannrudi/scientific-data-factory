# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests of the grids: axes, records and tags, constructors, and subgrids."""

import copy
import json
import pickle

import numpy as np
import pytest

from scientific_data_factory.grids import (
    Axis,
    Grid,
    index_grid,
    lattice_grid,
    time_grid,
    time_settings,
    uniform_axis,
)

Q = (0.0, 0.5, 2.0, 3.0)
X = (-1.0, 0.1, 0.25, 0.7, 4.0)
GRID = Grid((Axis("q", Q), Axis("x", X)))


@pytest.mark.parametrize(
    ("grid", "last"),
    [(time_grid(500, 0.7), 0.7 * 499), (time_grid(3, 0.5, t0=1.0), 2.0)],
)
def test_time_grid_has_exactly_nt_points(grid: Grid, last: float) -> None:
    """Check that a time grid has exactly nt float64 points from t0."""
    nt, _, t0 = time_settings(grid) or (0, 0.0, 0.0)
    t = grid.points("timesteps")
    assert grid.axis_names == ("timesteps",)
    assert t.shape == (nt,) == grid.shape
    assert t.dtype == np.float64
    assert t[0] == t0
    assert t[-1] == pytest.approx(last)


@pytest.mark.parametrize(("nt", "dt"), [(0, 0.1), (5, 0.0), (5, -1.0)])
def test_time_grid_rejects(nt: int, dt: float) -> None:
    """Check that an invalid time grid raises."""
    with pytest.raises(ValueError):
        time_grid(nt, dt)


def test_time_settings() -> None:
    """Check that time_settings reads a time grid and rejects other grids."""
    assert time_settings(time_grid(7, 0.3, t0=1.0)) == (7, 0.3, 1.0)
    assert time_settings(GRID) is None
    assert time_settings(Grid((Axis("timesteps", (0.0, 1.0, 3.0)),))) is None
    assert time_settings(Grid()) is None


def test_axis_points_are_read_only_float64() -> None:
    """Check that an axis stores a read-only float64 copy of its points."""
    source = np.array([1, 2, 4])
    axis = Axis("x", source)
    assert axis.points.dtype == np.float64
    np.testing.assert_array_equal(axis.points, (1.0, 2.0, 4.0))
    with pytest.raises(ValueError, match="read-only"):
        axis.points[0] = 0.0
    source[0] = 9
    assert axis.points[0] == 1.0


@pytest.mark.parametrize(
    ("name", "points", "match"),
    [
        ("X", (0.0,), "axis name"),
        ("a_b", (0.0,), "axis name"),
        ("1x", (0.0,), "start with a letter"),
        ("states", (0.0,), "reserved"),
        ("x", (), "at least 1 point"),
        ("x", ((0.0, 1.0),), "1-D"),
        ("x", (0.0, np.inf), "non-finite"),
        ("x", (0.0, np.nan), "non-finite"),
        ("x", (0.0, 1.0, 1.0), "strictly increasing"),
        ("x", (1.0, 0.0), "strictly increasing"),
    ],
)
def test_axis_rejects(name: str, points: tuple, match: str) -> None:
    """Check that an axis rejects bad names and points."""
    with pytest.raises(ValueError, match=match):
        Axis(name, points)


def test_uniform_axis_records_its_config() -> None:
    """Check that a uniform axis records start, step, and n instead of points."""
    axis = uniform_axis("t", 1.0, 0.5, 4)
    np.testing.assert_array_equal(axis.points, (1.0, 1.5, 2.0, 2.5))
    assert axis.record() == {"name": "t", "start": 1.0, "step": 0.5, "n": 4}
    assert Axis("t", (1.0, 1.5, 2.0, 2.5)).record() == {
        "name": "t",
        "points": [1.0, 1.5, 2.0, 2.5],
    }
    with pytest.raises(ValueError, match="does not make its points"):
        Axis("t", (1.0, 1.5), (1.0, 0.5, 3))
    for n, step in ((0, 1.0), (3, 0.0)):
        with pytest.raises(ValueError):
            uniform_axis("t", 0.0, step, n)


def test_axis_equality_and_hash_from_record() -> None:
    """Check that equal records give equal, hashable axes, and copies round trip."""
    a = uniform_axis("t", 0.0, 0.5, 3)
    assert a == uniform_axis("t", 0.0, 0.5, 3)
    assert hash(a) == hash(uniform_axis("t", 0.0, 0.5, 3))
    assert a != Axis("t", (0.0, 0.5, 1.0))
    assert a != uniform_axis("s", 0.0, 0.5, 3)
    for other in (pickle.loads(pickle.dumps(a)), copy.deepcopy(a)):
        assert other == a
        assert not other.points.flags.writeable


def test_grid_shape_and_points() -> None:
    """Check shape, size, names, and points of a grid."""
    assert GRID.shape == (4, 5)
    assert GRID.n_points == 20
    assert GRID.axis_names == ("q", "x")
    x = GRID.points("x")
    assert x.dtype == np.float64
    np.testing.assert_array_equal(x, X)
    with pytest.raises(KeyError, match=r"'q', 'x'"):
        GRID.points("t")


def test_empty_grid() -> None:
    """Check that the empty grid has shape (), one point, and no tag."""
    grid = Grid()
    assert (grid.shape, grid.n_points, grid.axis_names) == ((), 1, ())
    assert grid.tag() == ()
    assert grid.record() == {"axes": []}
    assert grid.describe() == "no axes"


def test_grid_rejects_duplicate_axis_names() -> None:
    """Check that axis names must be unique."""
    with pytest.raises(ValueError, match="unique"):
        Grid((Axis("x", (0.0,)), Axis("x", (1.0,))))


def test_tag_pinned_hash() -> None:
    """Check the pinned tags, and that one changed point changes the hash."""
    assert GRID.tag() == ("g008de997",)
    assert time_grid(2000, 0.2).tag() == ("g8d4e389d",)
    moved = Grid((Axis("q", Q), Axis("x", (*X[:-1], 4.5))))
    assert moved.tag() != GRID.tag()


def test_record_survives_json() -> None:
    """Check that a record survives a JSON round trip and rebuilds the grid."""
    data = GRID.record()
    assert data == {
        "axes": [{"name": "q", "points": list(Q)}, {"name": "x", "points": list(X)}]
    }
    restored = json.loads(json.dumps(data))
    rebuilt = Grid(tuple(Axis(a["name"], a["points"]) for a in restored["axes"]))
    assert rebuilt == GRID
    assert rebuilt.tag() == GRID.tag()


def test_subgrid_copies_points_bit_for_bit() -> None:
    """Check that a subgrid holds points[::k] per axis, exactly."""
    grid = time_grid(200, 0.2)
    t = grid.points("timesteps")
    sub = grid.subgrid({"timesteps": 3})
    assert sub.points("timesteps").tobytes() == t[::3].tobytes()
    sub = GRID.subgrid({"x": 2})
    assert sub.shape == (4, 3)
    np.testing.assert_array_equal(sub.points("q"), Q)
    np.testing.assert_array_equal(sub.points("x"), X[::2])


def test_subgrid_rejects() -> None:
    """Check that subgrid rejects an unknown axis and a stride below 1."""
    with pytest.raises(ValueError, match="unknown axes"):
        GRID.subgrid({"t": 2})
    with pytest.raises(ValueError, match="at least 1"):
        GRID.subgrid({"x": 0})


def test_describe() -> None:
    """Check the one-line description of a grid."""
    assert GRID.describe() == "q: 4 points in [0, 3], x: 5 points in [-1, 4]"


def test_index_and_lattice_grids() -> None:
    """Check the index grid and a lattice with a one-point axis."""
    np.testing.assert_array_equal(index_grid("k", 3).points("k"), (0.0, 1.0, 2.0))
    grid = lattice_grid(("x", "y"), (0.0, -1.0), (1.0, 1.0), (5, 1))
    assert grid.shape == (5, 1)
    np.testing.assert_allclose(grid.points("x"), np.linspace(0.0, 1.0, 5))
    np.testing.assert_array_equal(grid.points("y"), (0.0,))
    with pytest.raises(ValueError, match="one entry per axis"):
        lattice_grid(("x",), (0.0, 0.0), (1.0,), (2,))
    with pytest.raises(ValueError, match="lower < upper"):
        lattice_grid(("x",), (1.0,), (0.0,), (2,))
