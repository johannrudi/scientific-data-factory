# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests of the grids: axes, time grid, rectilinear grid, and subgrids."""

import json

import numpy as np
import pytest

from scientific_data_factory.grid import Axis, RectilinearGrid, TimeGrid

Q = (0.0, 0.5, 2.0, 3.0)
X = (-1.0, 0.1, 0.25, 0.7, 4.0)
GRID = RectilinearGrid(axes=(Axis("q", Q), Axis("x", X)))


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


def test_axis_stores_floats() -> None:
    """Check that an axis converts array points to a tuple of floats."""
    axis = Axis("x", np.array([1, 2, 4]))  # pyright: ignore[reportArgumentType]
    assert axis.points == (1.0, 2.0, 4.0)
    assert all(type(p) is float for p in axis.points)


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


def test_timegrid_axis_and_points() -> None:
    """Check that a time grid has the one axis timesteps equal to timesteps()."""
    grid = TimeGrid(Nt=7, dt=0.3, t0=1.0)
    assert grid.axis_names == ("timesteps",)
    assert grid.shape == (7,)
    assert grid.n_points == 7
    t = grid.points("timesteps")
    assert t.dtype == np.float64
    np.testing.assert_array_equal(t, grid.timesteps())
    np.testing.assert_array_equal(grid.axes[0].points, grid.timesteps())
    with pytest.raises(KeyError, match="timesteps"):
        grid.points("x")


def test_timegrid_tag_and_dict() -> None:
    """Check the time grid's file name tokens, dict, and description."""
    grid = TimeGrid(Nt=2000, dt=0.2)
    assert grid.tag() == ("Nt2000", "dt0.2")
    assert TimeGrid(Nt=10, dt=0.1 + 0.2).tag() == ("Nt10", "dt0.3")
    assert grid.to_dict() == {"type": "time", "Nt": 2000, "dt": 0.2, "t0": 0.0}
    assert grid.describe() == "time grid Nt=2000, dt=0.2, t0=0"


def test_timegrid_tag_rejects_dt_collision() -> None:
    """Check that a dt with more than 6 significant digits raises."""
    with pytest.raises(ValueError, match="collide"):
        TimeGrid(Nt=10, dt=0.1234567).tag()


def test_rectilinear_grid_shape_and_points() -> None:
    """Check shape, size, names, and points of a rectilinear grid."""
    assert GRID.shape == (4, 5)
    assert GRID.n_points == 20
    assert GRID.axis_names == ("q", "x")
    x = GRID.points("x")
    assert x.dtype == np.float64
    np.testing.assert_array_equal(x, X)
    with pytest.raises(KeyError, match=r"'q', 'x'"):
        GRID.points("t")


@pytest.mark.parametrize("axes", [(), (Axis("x", (0.0,)), Axis("x", (1.0,)))])
def test_rectilinear_grid_rejects(axes: tuple[Axis, ...]) -> None:
    """Check that a grid needs at least one axis and unique names."""
    with pytest.raises(ValueError):
        RectilinearGrid(axes=axes)


def test_rectilinear_tag_pinned_hash() -> None:
    """Check the pinned tag, and that one changed point changes the hash."""
    assert GRID.tag() == ("q4", "x5", "gb198cc02")
    moved = RectilinearGrid(axes=(Axis("q", Q), Axis("x", (*X[:-1], 4.5))))
    assert moved.tag()[:2] == ("q4", "x5")
    assert moved.tag()[2] != GRID.tag()[2]


def test_rectilinear_tag_tells_apart_equal_size_tokens() -> None:
    """Check that axes x (110 points) and x1 (10 points) give different tags."""
    a = RectilinearGrid(axes=(Axis("x", np.arange(110.0)),))  # pyright: ignore
    b = RectilinearGrid(axes=(Axis("x1", np.arange(10.0)),))  # pyright: ignore
    assert a.tag()[0] == b.tag()[0] == "x110"
    assert a.tag() != b.tag()


def test_rectilinear_to_dict_survives_json() -> None:
    """Check that to_dict survives a JSON round trip bit for bit."""
    data = GRID.to_dict()
    assert data == {
        "type": "rectilinear",
        "axes": [{"name": "q", "points": list(Q)}, {"name": "x", "points": list(X)}],
    }
    restored = json.loads(json.dumps(data))
    assert restored == data
    rebuilt = RectilinearGrid(
        axes=tuple(Axis(a["name"], tuple(a["points"])) for a in restored["axes"])
    )
    assert rebuilt == GRID
    assert rebuilt.tag() == GRID.tag()


def test_subgrid_copies_points_bit_for_bit() -> None:
    """Check that a subgrid holds points[::k] per axis, exactly."""
    grid = TimeGrid(Nt=200, dt=0.2)
    sub = grid.subgrid({"timesteps": 3})
    assert isinstance(sub, RectilinearGrid)
    np.testing.assert_array_equal(sub.points("timesteps"), grid.timesteps()[::3])
    assert sub.points("timesteps").tobytes() == grid.timesteps()[::3].tobytes()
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


def test_rectilinear_describe() -> None:
    """Check the one-line description of a rectilinear grid."""
    assert GRID.describe() == "q: 4 points in [0, 3], x: 5 points in [-1, 4]"
