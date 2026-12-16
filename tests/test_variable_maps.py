# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the concrete variable maps: elementwise maps and the RBF expansion."""

from typing import Any

import numpy as np
import pytest

from helpers import shaped
from scientific_data_factory.grids import Axis, Grid, lattice_grid, time_grid
from scientific_data_factory.priors import GaussianPrior
from scientific_data_factory.variable_maps.elementwise import Abs, Affine, Exp
from scientific_data_factory.variable_maps.rbf import RBF_KERNELS, RBFExpansion
from scientific_data_factory.variables import Variable

FIELD_GRID = Grid(
    (Axis("q", (0.0, 0.5, 1.5, 3.0)), Axis("x", (-1.0, 0.0, 0.5, 2.0, 4.0)))
)
RBF_AXES = ("x", "y", "z")
RBF_GRIDS = {
    1: Grid((Axis("x", (-1.0, 0.0, 0.5, 2.0)),)),
    2: FIELD_GRID,
    3: Grid(
        (Axis("x", (0.0, 1.0)), Axis("y", (-0.5, 0.5, 1.0)), Axis("z", (0.0, 2.0)))
    ),
}
# lattice over the axes of each grid in RBF_GRIDS
RBF_LATTICES = {
    1: (("x",), (-2.0,), (3.0,), (6,)),
    2: (("q", "x"), (-1.0, -2.0), (4.0, 5.0), (3, 4)),
    3: (RBF_AXES, (-1.0, -1.0, -1.0), (2.0, 2.0, 3.0), (3, 2, 4)),
}


def expansion(
    lattice: tuple[
        tuple[str, ...], tuple[float, ...], tuple[float, ...], tuple[int, ...]
    ],
    grid: Grid,
    **kwargs: Any,
) -> RBFExpansion:
    """Return an expansion of weights `w` on a lattice to the field `s` on a grid.

    Args:
        lattice: Axis names, lower corner, upper corner, and number of centers
            per axis of `lattice_grid`.
        grid: Grid of the field.
        **kwargs: Further keyword arguments of `RBFExpansion`.

    Returns:
        The expansion.
    """
    centers = lattice_grid(*lattice)
    kwargs.setdefault("output_axes", lattice[0])
    return RBFExpansion(Variable("w", centers), Variable("s", grid), **kwargs)


def at(*points: tuple[float, ...], axes: tuple[str, ...] = ("x",)) -> Grid:
    """Return a grid with one explicit axis per name.

    Args:
        *points: Points per axis.
        axes: Axis names.

    Returns:
        The grid.
    """
    return Grid(tuple(Axis(name, p) for name, p in zip(axes, points, strict=True)))


def _rbf_closed_form(kernel: str, r: float, d: int) -> float:
    """Return the radial profile of a kernel from its closed form.

    Args:
        kernel: One of `RBF_KERNELS`.
        r: Scaled distance.
        d: Number of axes.

    Returns:
        The profile value.
    """
    if kernel == "gaussian":
        return float(np.exp(-(r**2)))
    if kernel == "imq":
        return float((1.0 + r**2) ** -0.5)
    exponent = {1: 3, 2: 4, 3: 4, 4: 5}[d]
    return max(1.0 - r, 0.0) ** exponent * (exponent * r + 1.0)


# --------------------------------------
# Elementwise maps
# --------------------------------------


def test_elementwise_maps_keep_the_grid_and_rename() -> None:
    """Check the declared variables and the values of `Exp`, `Abs`, and `Affine`."""
    w = shaped("w", 2, 3)
    x = np.random.default_rng(0).normal(size=(4, 2, 3))
    cases = (
        (Exp(w, "e"), np.exp(x)),
        (Abs(w, "a"), np.abs(x)),
        (Affine(w, "f", scale=-0.4, shift=1.0), -0.4 * x + 1.0),
    )
    for m, expected in cases:
        assert m.inputs == (w,)
        assert m.outputs == (Variable(m.output, w.grid),)
        values = m.apply({"w": x})
        assert list(values) == [m.output]
        np.testing.assert_array_equal(values[m.output], expected)


def test_affine_defaults_to_identity() -> None:
    """Check that `Affine` without scale and shift returns its input."""
    x = np.arange(3.0)
    np.testing.assert_array_equal(Affine(Variable("a"), "b").apply({"a": x})["b"], x)


@pytest.mark.parametrize(
    "kwargs",
    [{"output": ""}, {"scale": np.inf}, {"shift": np.nan}],
)
def test_elementwise_maps_reject(kwargs: dict[str, Any]) -> None:
    """Check that an empty output name and a non-finite scale or shift raise."""
    arguments: dict[str, Any] = {"input": Variable("a"), "output": "b", **kwargs}
    with pytest.raises(ValueError):
        Affine(**arguments)


def test_exp_and_abs_of_gaussian_give_lognormal_and_halfnormal() -> None:
    """Check the moments of `Exp` and `Abs` of Gaussian prior params."""
    prior = GaussianPrior((Variable("g"),), {"g": 0.0}, {"g": 0.5})
    g = prior.sample(200000, np.random.default_rng(1), "train")[:, 0]
    lognormal = Exp(Variable("g"), "w").apply({"g": g})["w"]
    halfnormal = Abs(Variable("g"), "w").apply({"g": g})["w"]
    assert np.median(lognormal) == pytest.approx(1.0, rel=0.01)
    assert lognormal.mean() == pytest.approx(np.exp(0.125), rel=0.01)
    assert halfnormal.mean() == pytest.approx(0.5 * np.sqrt(2 / np.pi), rel=0.01)


# --------------------------------------
# RBF expansion
# --------------------------------------


def test_rbf_variables_and_record() -> None:
    """Check the declared variables and that the record holds no design matrix."""
    m = expansion(RBF_LATTICES[1], RBF_GRIDS[1], kernel="imq", length_scale=2.0)
    assert m.inputs == (Variable("w", lattice_grid(*RBF_LATTICES[1])),)
    assert m.outputs == (Variable("s", RBF_GRIDS[1]),)
    assert m.design.shape == (4, 6)
    assert "design" not in m.record()
    assert m.record()["kernel"] == "imq"


@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_rbf_kernel_profiles(d: int) -> None:
    """Check each profile against its closed form, with one center at the origin."""
    r = (0.0, 0.3, 0.9, 1.0, 1.5, 3.0)
    axes = ("x", "y", "z", "u")[:d]
    grid = Grid(
        (Axis("x", tuple(2.0 * v for v in r)),)
        + tuple(Axis(name, (0.0,)) for name in axes[1:])
    )
    origin = (axes, (0.0,) * d, (0.0,) * d, (1,) * d)
    for kernel in RBF_KERNELS:
        design = expansion(origin, grid, kernel=kernel, length_scale=2.0).design
        expected = [_rbf_closed_form(kernel, v, d) for v in r]
        np.testing.assert_allclose(design[:, 0], expected, rtol=1e-14)
    wendland = expansion(origin, grid, kernel="wendland", length_scale=2.0).design
    assert wendland[0, 0] == 1.0
    assert np.all(wendland[3:, 0] == 0.0)


@pytest.mark.parametrize("kernel", RBF_KERNELS)
@pytest.mark.parametrize("d", [1, 2, 3])
def test_rbf_positive_definite_interpolation(kernel: str, d: int) -> None:
    """Check that the interpolation matrix at random distinct centers is positive definite."""
    centers = np.random.default_rng(d).uniform(size=(10, d))
    r = np.linalg.norm(centers[:, None] - centers[None], axis=-1) / 0.4
    matrix = np.vectorize(_rbf_closed_form)(kernel, r, d)
    assert np.linalg.eigvalsh(matrix).min() > 0.0


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("kernel", RBF_KERNELS)
@pytest.mark.parametrize("d", [1, 2, 3])
def test_rbf_field_matches_brute_force_sum(
    kernel: str, d: int, normalize: bool
) -> None:
    """Check the field against an explicit loop over points and centers."""
    grid = RBF_GRIDS[d]
    # normalize needs every point inside the support of a wendland kernel
    eps = 3.0 if normalize else 1.5
    m = expansion(
        RBF_LATTICES[d], grid, kernel=kernel, length_scale=eps, normalize=normalize
    )
    centers_grid = m.input.grid
    weights = np.random.default_rng(0).normal(size=centers_grid.shape)
    field = m.apply({"w": weights})["s"]
    assert field.shape == grid.shape
    axes = grid.axis_names
    centers = np.stack(
        [
            m.ravel()
            for m in np.meshgrid(*(centers_grid.points(n) for n in axes), indexing="ij")
        ],
        axis=-1,
    )
    for index in np.ndindex(*grid.shape):
        x = np.array([grid.points(name)[i] for name, i in zip(axes, index)])
        phi = [
            _rbf_closed_form(kernel, float(np.linalg.norm(x - c)) / eps, d)
            for c in centers
        ]
        expected = float(np.dot(weights.ravel(), phi))
        if normalize:
            expected /= sum(phi)
        assert field[index] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_rbf_normalized_unit_weights_give_unit_field() -> None:
    """Check that `normalize` makes unit weights a unit field."""
    m = expansion(RBF_LATTICES[2], FIELD_GRID, length_scale=2.0, normalize=True)
    field = m.apply({"w": np.ones(m.input.grid.shape)})["s"]
    np.testing.assert_allclose(field, 1.0, rtol=1e-14)


def test_rbf_normalize_rejects_vanishing_kernels() -> None:
    """Check that a Wendland support that misses an output point raises."""
    m = RBFExpansion(
        Variable("w", at((0.0, 1.0))),
        Variable("s", at((0.0, 5.0))),
        output_axes=("x",),
        kernel="wendland",
        normalize=True,
    )
    with pytest.raises(ValueError, match="kernels vanish"):
        _ = m.design


def test_rbf_field_follows_the_axis_order() -> None:
    """Check that the field over `(x, t)` is the transpose of the field over `(t, x)`."""
    t, x = (0.0, 1.0, 2.0), (0.0, 0.5, 1.0, 1.5)
    tx = expansion(
        (("t", "x"), (-1.0, -0.5), (3.0, 2.0), (3, 4)), at(t, x, axes=("t", "x"))
    )
    xt = expansion(
        (("x", "t"), (-0.5, -1.0), (2.0, 3.0), (4, 3)), at(x, t, axes=("x", "t"))
    )
    w_tx = np.random.default_rng(0).normal(size=(3, 4))
    field_xt = xt.apply({"w": w_tx.T})["s"]
    assert field_xt.shape == (4, 3)
    np.testing.assert_allclose(field_xt, tx.apply({"w": w_tx})["s"].T, rtol=1e-12)


def test_rbf_pairs_center_axes_with_output_axes_by_output_axes() -> None:
    """Check that renamed or reordered center axes give the field of the paired axes."""
    t, x = (0.0, 1.0, 2.0), (0.0, 0.5, 1.0, 1.5)
    lower, upper, n = (-1.0, -0.5), (3.0, 2.0), (3, 4)
    reference = expansion((("t", "x"), lower, upper, n), at(t, x, axes=("t", "x")))
    weights = np.random.default_rng(0).normal(size=(3, 4))
    field = reference.apply({"w": weights})["s"]

    # centers named differently, paired with (t, x)
    renamed = expansion(
        (("rbft", "rbfx"), lower, upper, n),
        at(t, x, axes=("t", "x")),
        output_axes=("t", "x"),
    )
    np.testing.assert_array_equal(renamed.design, reference.design)
    np.testing.assert_allclose(renamed.apply({"w": weights})["s"], field, rtol=1e-12)

    # output grid in the order (x, t), the centers paired as (t, x)
    swapped = expansion(
        (("rbft", "rbfx"), lower, upper, n),
        at(x, t, axes=("x", "t")),
        output_axes=("t", "x"),
    )
    np.testing.assert_allclose(swapped.apply({"w": weights})["s"], field.T, rtol=1e-12)


def test_rbf_field_batches_rows() -> None:
    """Check that a batch of weights gives the stacked fields."""
    m = expansion(RBF_LATTICES[2], FIELD_GRID)
    weights = np.random.default_rng(0).normal(size=(5, 3, 4))
    batch = m.apply({"w": weights})["s"]
    assert batch.shape == (5, 4, 5)
    for row, field in zip(weights, batch):
        np.testing.assert_allclose(
            field, m.apply({"w": row})["s"], rtol=1e-12, atol=1e-15
        )


def test_rbf_design_is_cached_and_read_only() -> None:
    """Check that the design matrix is computed once and read-only."""
    m = expansion((("x",), (0.0,), (1.0,), (4,)), at((0.0, 0.5)), kernel="imq")
    assert m.design is m.design
    assert m.design.shape == (2, 4)
    assert not m.design.flags.writeable


@pytest.mark.parametrize(
    "kwargs",
    [
        {"output": Variable("s", at((0.0,), axes=("y",)))},
        {"output": Variable("s", at((0.0,), (0.0,), axes=("x", "y")))},
        {"output": Variable("s")},
        {"output_axes": ("y",)},
        {"output_axes": ("x", "x")},
        {"output_axes": ()},
        {"input": Variable("w")},
        {"length_scale": 0.0},
        {"kernel": "matern"},
    ],
)
def test_rbf_rejects(kwargs: dict[str, Any]) -> None:
    """Check that bad output axes, centers without axes, and bad kernels raise."""
    base: dict[str, Any] = {
        "input": Variable("w", at((0.0, 1.0))),
        "output": Variable("s", at((0.5,))),
        "output_axes": ("x",),
    }
    with pytest.raises(ValueError):
        RBFExpansion(**{**base, **kwargs})


# kernel, d, length scale (lattice spacing 1), margin, interior variance constant
RBF_VARIANCE_CASES = [
    ("gaussian", 1, 1.5, 6.0, np.sqrt(np.pi / 2)),
    ("gaussian", 2, 1.5, 6.0, np.pi / 2),
    ("gaussian", 3, 1.5, 6.0, (np.pi / 2) ** 1.5),
    ("wendland", 1, 4.0, 5.0, 4 / 7),
    ("wendland", 2, 4.0, 5.0, 7 * np.pi / 99),
    ("wendland", 3, 4.0, 5.0, 4 * np.pi / 117),
    ("imq", 1, 2.0, 2000.0, np.pi),
]


@pytest.mark.parametrize(
    ("kernel", "d", "eps", "margin", "constant"), RBF_VARIANCE_CASES
)
def test_rbf_interior_variance_matches_constant(
    kernel: str, d: int, eps: float, margin: float, constant: float
) -> None:
    """Check the interior field variance against `stddev**2 eps**d C / prod(h)`."""
    axes = RBF_AXES[:d]
    lattice = (axes, (-margin,) * d, (margin,) * d, (int(2 * margin) + 1,) * d)
    grid = Grid(tuple(Axis(name, (0.25,)) for name in axes))
    row = expansion(lattice, grid, kernel=kernel, length_scale=eps).design[0]
    assert 0.25 * row @ row == pytest.approx(0.25 * eps**d * constant, rel=2e-3)


# kernel, d, length scale (lattice spacing 1), margin, interior mean constant
RBF_MEAN_CASES = [
    ("gaussian", 1, 1.5, 6.0, np.sqrt(np.pi)),
    ("gaussian", 2, 1.5, 6.0, np.pi),
    ("gaussian", 3, 1.5, 6.0, np.pi**1.5),
    ("wendland", 1, 4.0, 5.0, 4 / 5),
    ("wendland", 2, 4.0, 5.0, np.pi / 7),
    ("wendland", 3, 4.0, 5.0, 2 * np.pi / 21),
]


@pytest.mark.parametrize(("kernel", "d", "eps", "margin", "constant"), RBF_MEAN_CASES)
def test_rbf_interior_kernel_sum_matches_constant(
    kernel: str, d: int, eps: float, margin: float, constant: float
) -> None:
    """Check the interior sum of the kernels, the mean field of unit mean weights."""
    axes = RBF_AXES[:d]
    lattice = (axes, (-margin,) * d, (margin,) * d, (int(2 * margin) + 1,) * d)
    grid = Grid(tuple(Axis(name, (0.25,)) for name in axes))
    design = expansion(lattice, grid, kernel=kernel, length_scale=eps).design
    assert design[0].sum() == pytest.approx(eps**d * constant, rel=2e-3)


def test_rbf_gaussian_covariance_is_squared_exponential() -> None:
    """Check that Gaussian weights give a squared-exponential covariance inside."""
    x = np.linspace(-3.0, 3.0, 13)
    m = expansion((("x",), (-20.0,), (20.0,), (41,)), at(tuple(x)), length_scale=1.5)
    a = m.design
    expected = 4.0 * np.sqrt(np.pi / 2) * 1.5 * np.exp(-((x[:, None] - x) ** 2) / 4.5)
    np.testing.assert_allclose(4.0 * a @ a.T, expected, rtol=1e-3)


@pytest.mark.parametrize("positive", [Exp, Abs])
@pytest.mark.parametrize("kernel", RBF_KERNELS)
def test_rbf_positive_weights_give_positive_field(kernel: str, positive: type) -> None:
    """Check that log-normal and half-normal weights give positive fields inside the box."""
    m = expansion(RBF_LATTICES[2], FIELD_GRID, kernel=kernel, length_scale=3.0)
    g = np.random.default_rng(0).normal(size=(50, *m.input.grid.shape))
    weights = positive(Variable("g", m.input.grid), "w").apply({"g": g})["w"]
    # every grid point lies within length_scale of a center, so wendland is positive too
    assert np.all(m.apply({"w": weights})["s"] > 0.0)


def test_rbf_lognormal_field_moments() -> None:
    """Check the field's mean and covariance against `exp(s**2/2) A 1` and `A A^T`."""
    m = expansion(
        (("x",), (-6.0,), (6.0,), (13,)), at((-1.0, 0.25, 1.0)), length_scale=1.5
    )
    g = np.random.default_rng(0).normal(0.0, 0.5, size=(200000, 13))
    s = m.apply({"w": np.exp(g)})["s"]
    a = m.design
    var = 0.25
    np.testing.assert_allclose(
        s.mean(axis=0), np.exp(var / 2) * a.sum(axis=1), rtol=0.01
    )
    expected_cov = (np.exp(var) - 1.0) * np.exp(var) * a @ a.T
    np.testing.assert_allclose(np.cov(s.T), expected_cov, rtol=0.03)


def test_rbf_on_time_grid() -> None:
    """Check that centers over `timesteps` give a field of shape `(nt,)`."""
    m = expansion(
        (("timesteps",), (-1.0,), (5.0,), (4,)),
        time_grid(8, 0.5),
        kernel="wendland",
        length_scale=4.0,
    )
    assert m.apply({"w": np.ones(4)})["s"].shape == (8,)
