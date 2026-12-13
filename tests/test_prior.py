# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the priors."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

from helpers import shaped
from scientific_data_factory.grid import Axis, Grid, lattice_grid, time_grid
from scientific_data_factory.prior import (
    RBF_KERNELS,
    DensityPrior,
    GaussianFieldPrior,
    GaussianPrior,
    LoadedParams,
    Prior,
    RBFFieldPrior,
    TruncatedGaussianPrior,
    rejection_sample,
)
from scientific_data_factory.variable import Variable

MEAN = {"a": 0.5, "b": -1.0, "c": 2.0}
STDDEV = {"a": 1.0, "b": 2.0, "c": 0.5}
VARIABLES = (Variable("a"), Variable("b"), Variable("c"))
WIDE = dict.fromkeys(MEAN, (-100.0, 100.0))

# a scalar and an array variable, 1 + 6 = 7 values per row
ARRAY_VARIABLES = (Variable("a"), shaped("w", 2, 3))
ARRAY_MEAN = {"a": 1.0, "w": -2.0}
ARRAY_STDDEV = {"a": 0.2, "w": 3.0}
ARRAY_SIZES = (1, 6)


def per_element(values: dict[str, float], sizes: tuple[int, ...]) -> np.ndarray:
    """Repeat each value, in key order, by its variable's number of elements."""
    return np.repeat(list(values.values()), sizes)


def rbf(
    axis_names: tuple[str, ...],
    lower: tuple[float, ...],
    upper: tuple[float, ...],
    n_centers: tuple[int, ...],
    *args: Any,
    name: str = "w",
    **kwargs: Any,
) -> RBFFieldPrior:
    """Return an RBF prior with its centers on `lattice_grid`.

    Args:
        axis_names: Axis names of the lattice.
        lower: Lower corner of the lattice box.
        upper: Upper corner of the lattice box.
        n_centers: Number of centers per axis.
        *args: Further positional arguments of `RBFFieldPrior`, from `kernel`.
        name: Variable name.
        **kwargs: Further keyword arguments of `RBFFieldPrior`.

    Returns:
        The prior.
    """
    grid = lattice_grid(axis_names, lower, upper, n_centers)
    return RBFFieldPrior(name, grid, *args, **kwargs)


def test_density_priors() -> None:
    """Check that the Gaussian priors are density priors and loaded ones are not."""
    density_priors = (
        GaussianPrior(VARIABLES, MEAN, STDDEV),
        TruncatedGaussianPrior(VARIABLES, MEAN, STDDEV, WIDE),
        GaussianFieldPrior("f", time_grid(5, 1.0)),
        rbf(("x",), (0.0,), (1.0,), (3,)),
    )
    for prior in density_priors:
        assert isinstance(prior, DensityPrior)
    loaded = LoadedParams(VARIABLES, {"train": Path("x.npy")})
    assert isinstance(loaded, Prior)
    assert not isinstance(loaded, DensityPrior)


def test_variable_layout_is_cached_and_not_recorded() -> None:
    """Check that the layout is built once from the variables and stays out of the record."""
    prior = GaussianPrior(VARIABLES, MEAN, STDDEV)
    assert prior.variable_layout is prior.variable_layout
    assert prior.variable_layout.variables == VARIABLES
    record = prior.record()
    assert "variable_layout" not in record
    assert record["mean"] == MEAN


def test_gaussian_sample_shape_and_determinism() -> None:
    """Check shape, dtype, and reproducibility of Gaussian samples."""
    prior = GaussianPrior(VARIABLES, MEAN, STDDEV)
    s1 = prior.sample(50, np.random.default_rng(1), "train")
    s2 = prior.sample(50, np.random.default_rng(1), "test")
    assert s1.shape == (50, 3)
    assert s1.dtype == np.float64
    np.testing.assert_array_equal(s1, s2)


def test_gaussian_scalar_draws_are_unchanged() -> None:
    """Check that scalar variables draw ``rng.normal(mean, stddev, (n, d))``."""
    prior = GaussianPrior(VARIABLES, MEAN, STDDEV)
    out = prior.sample(20, np.random.default_rng(3), "train")
    expected = np.random.default_rng(3).normal(
        list(MEAN.values()), list(STDDEV.values()), (20, 3)
    )
    np.testing.assert_array_equal(out, expected)


def test_gaussian_array_draws_repeat_mean_and_stddev() -> None:
    """Check that an array variable draws every element from its variable's Gaussian."""
    prior = GaussianPrior(ARRAY_VARIABLES, ARRAY_MEAN, ARRAY_STDDEV)
    out = prior.sample(20, np.random.default_rng(3), "train")
    expected = np.random.default_rng(3).normal(
        per_element(ARRAY_MEAN, ARRAY_SIZES),
        per_element(ARRAY_STDDEV, ARRAY_SIZES),
        (20, 7),
    )
    assert out.shape == (20, 7)
    np.testing.assert_array_equal(out, expected)


def test_gaussian_array_mean_and_std_per_variable() -> None:
    """Check the sample mean and std of every element against its variable."""
    prior = GaussianPrior(ARRAY_VARIABLES, ARRAY_MEAN, ARRAY_STDDEV)
    out = prior.sample(20000, np.random.default_rng(0), "train")
    mean = per_element(ARRAY_MEAN, ARRAY_SIZES)
    std = per_element(ARRAY_STDDEV, ARRAY_SIZES)
    assert np.all(np.abs(out.mean(axis=0) - mean) < 4 * std / np.sqrt(20000))
    np.testing.assert_allclose(out.std(axis=0), std, rtol=0.03)


def test_gaussian_array_log_density_matches_scipy() -> None:
    """Check log density differences against the sum of ``scipy.stats.norm.logpdf``."""
    prior = GaussianPrior(ARRAY_VARIABLES, ARRAY_MEAN, ARRAY_STDDEV)
    mean = per_element(ARRAY_MEAN, ARRAY_SIZES)
    std = per_element(ARRAY_STDDEV, ARRAY_SIZES)
    rng = np.random.default_rng(1)
    sampled_params0, sampled_params1 = rng.normal(size=(2, 7))

    def logpdf(sampled_params: np.ndarray) -> float:
        """Return the exact log density of the elementwise Gaussian."""
        return float(np.sum(stats.norm.logpdf(sampled_params, mean, std)))

    assert prior.log_density(sampled_params1) - prior.log_density(
        sampled_params0
    ) == pytest.approx(logpdf(sampled_params1) - logpdf(sampled_params0))


def test_truncated_respects_bounds_in_every_dimension() -> None:
    """Check that truncation applies to all three dimensions (D2)."""
    bounds = {"a": (0.0, 1.0), "b": (-2.0, 0.0), "c": (1.9, 2.1)}
    prior = TruncatedGaussianPrior(VARIABLES, MEAN, STDDEV, bounds)
    s = prior.sample(500, np.random.default_rng(0), "train")
    assert s.shape == (500, 3)
    for j, (lo, hi) in enumerate(bounds.values()):
        assert np.all(s[:, j] >= lo) and np.all(s[:, j] <= hi)


def test_truncated_array_bounds_apply_per_element() -> None:
    """Check that the bounds of an array variable apply to each of its elements."""
    bounds = {"a": (0.8, 1.2), "w": (-6.0, 1.0)}
    prior = TruncatedGaussianPrior(ARRAY_VARIABLES, ARRAY_MEAN, ARRAY_STDDEV, bounds)
    s = prior.sample(200, np.random.default_rng(0), "train")
    assert s.shape == (200, 7)
    assert np.all((0.8 <= s[:, 0]) & (s[:, 0] <= 1.2))
    assert np.all((-6.0 <= s[:, 1:]) & (s[:, 1:] <= 1.0))
    inside = np.array([1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
    assert np.isfinite(prior.log_density(inside))
    outside = inside.copy()
    outside[6] = 1.5
    assert prior.log_density(outside) == -np.inf


def test_truncated_low_acceptance_raises() -> None:
    """Check that bounds rejecting almost all draws raise instead of looping."""
    prior = TruncatedGaussianPrior(
        (Variable("a"),), {"a": 0.0}, {"a": 1.0}, {"a": (100.0, 101.0)}
    )
    with pytest.raises(RuntimeError, match="1 in 1000"):
        prior.sample(10, np.random.default_rng(0), "train")


A = (Variable("a"),)


@pytest.mark.parametrize(
    ("cls", "args"),
    [
        (GaussianPrior, (A, {"a": 0.0, "b": 1.0}, {"a": 1.0})),
        (GaussianPrior, (A, {"a": 0.0}, {"a": 0.0})),
        (GaussianPrior, ((), {}, {})),
        (GaussianPrior, ((Variable("a"), Variable("a")), {"a": 0.0}, {"a": 1.0})),
        (GaussianPrior, (ARRAY_VARIABLES, {"a": 0.0}, {"a": 1.0, "w": 1.0})),
        (GaussianPrior, (A, (0.0,), (1.0,))),
        (TruncatedGaussianPrior, (A, {"a": 0.0}, {"a": 1.0}, {"a": (1.0, 0.0)})),
        (TruncatedGaussianPrior, (A, {"a": 0.0}, {"a": 1.0}, {})),
    ],
)
def test_prior_validation(cls: type, args: tuple) -> None:
    """Check that inconsistent prior arguments raise, including values not keyed by name."""
    with pytest.raises(ValueError):
        cls(*args)


def test_rejection_sample_redraws_until_full() -> None:
    """Check that rejection_sample redraws until n_samples rows are kept."""
    rng = np.random.default_rng(0)
    out = rejection_sample(lambda n: rng.normal(size=(n, 2)), lambda s: s[:, 0] > 0, 40)
    assert out.shape == (40, 2)
    assert np.all(out[:, 0] > 0.0)


def test_rejection_sample_rejects_empty_request() -> None:
    """Check that rejection_sample raises for n_samples below 1."""
    with pytest.raises(ValueError, match="n_samples"):
        rejection_sample(lambda n: np.zeros((n, 1)), lambda s: s[:, 0] == 0, 0)


@pytest.mark.parametrize(
    "prior",
    [
        GaussianPrior(VARIABLES, MEAN, STDDEV),
        TruncatedGaussianPrior(VARIABLES, MEAN, STDDEV, WIDE),
    ],
)
def test_objective_and_gradient_formulas(
    prior: GaussianPrior | TruncatedGaussianPrior,
) -> None:
    """Check objective and gradient against formulas."""
    mean, std = np.array(list(MEAN.values())), np.array(list(STDDEV.values()))
    p = np.array([0.1, 0.7, -0.3])
    assert prior.objective(p) == pytest.approx(0.5 * np.sum((p - mean) ** 2 / std**2))
    np.testing.assert_allclose(prior.gradient(p), (p - mean) / std**2)


def test_objective_rejects_wrong_shape() -> None:
    """Check that objective, gradient, and log density reject a wrong sampled_params shape."""
    gaussian = GaussianPrior(VARIABLES, MEAN, STDDEV)
    truncated = TruncatedGaussianPrior(VARIABLES, MEAN, STDDEV, WIDE)
    p = np.zeros(2)
    for call in (gaussian.objective, gaussian.gradient, truncated.log_density):
        with pytest.raises(ValueError, match="sampled_params needs shape"):
            call(p)


def test_log_density_is_negative_objective() -> None:
    """Check that the log density is minus the objective (inside the box)."""
    p = np.array([0.1, 0.7, -0.3])
    gaussian = GaussianPrior(VARIABLES, MEAN, STDDEV)
    truncated = TruncatedGaussianPrior(VARIABLES, MEAN, STDDEV, WIDE)
    for prior in (gaussian, truncated):
        value = prior.log_density(p)
        assert value == pytest.approx(-prior.objective(p))
        assert isinstance(value, float)


def test_truncated_log_density_is_minus_inf_outside_box() -> None:
    """Check that the truncated log density is -inf outside the box, finite on it."""
    bounds = {"a": (0.0, 1.0), "b": (-2.0, 0.0), "c": (1.9, 2.1)}
    prior = TruncatedGaussianPrior(VARIABLES, MEAN, STDDEV, bounds)
    inside = np.array([0.5, -1.0, 2.0])
    assert np.isfinite(prior.log_density(inside))
    pairs = list(bounds.values())
    for j in range(3):
        for value in (pairs[j][0] - 1e-9, pairs[j][1] + 1e-9):
            outside = inside.copy()
            outside[j] = value
            assert prior.log_density(outside) == -np.inf
    corner = np.array([pairs[0][0], pairs[1][1], pairs[2][0]])
    assert np.isfinite(prior.log_density(corner))


FIELD_GRID = Grid(
    (Axis("q", (0.0, 0.5, 1.5, 3.0)), Axis("x", (-1.0, 0.0, 0.5, 2.0, 4.0)))
)


def test_field_variable_and_coordinates_in_c_order() -> None:
    """Check the variable shape and that the coordinates run in C order."""
    prior = GaussianFieldPrior("f", FIELD_GRID)
    assert prior.parameters == (Variable("f", FIELD_GRID),)
    assert prior.variable_layout.flat_size == 20
    assert prior.tag() == FIELD_GRID.tag()
    xy = prior.coordinates()
    assert xy.shape == (20, 2)
    np.testing.assert_array_equal(
        xy[:6], [[0, -1], [0, 0], [0, 0.5], [0, 2], [0, 4], [0.5, -1]]
    )


@pytest.mark.parametrize(
    ("nu", "kernel"),
    [
        (0.5, lambda r: np.exp(-r)),
        (1.5, lambda r: (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)),
        (2.5, lambda r: (1 + np.sqrt(5) * r + 5 * r**2 / 3) * np.exp(-np.sqrt(5) * r)),
    ],
)
def test_field_covariance_is_matern(nu: float, kernel: Any) -> None:
    """Check the covariance against the closed-form Matérn kernels."""
    prior = GaussianFieldPrior("f", FIELD_GRID, stddev=2.0, length_scale=1.5, nu=nu)
    xy = prior.coordinates()
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    np.testing.assert_allclose(prior.covariance(), 4.0 * kernel(d / 1.5), rtol=1e-12)


def test_field_sample_shape_and_covariance() -> None:
    """Check sample shape, mean, and empirical covariance against the kernel."""
    prior = GaussianFieldPrior("f", FIELD_GRID, mean=1.0, stddev=2.0, length_scale=1.5)
    s = prior.sample(20000, np.random.default_rng(0), "train")
    assert s.shape == (20000, 20)
    assert s.dtype == np.float64
    assert np.all(np.abs(s.mean(axis=0) - 1.0) < 4 * 2.0 / np.sqrt(20000))
    np.testing.assert_allclose(np.cov(s.T), prior.covariance(), atol=0.15)


def test_field_log_density_matches_dense_solve() -> None:
    """Check the log density against ``-0.5 r C^{-1} r`` from a dense solve."""
    prior = GaussianFieldPrior(
        "f", FIELD_GRID, mean=1.0, stddev=2.0, nu=2.5, jitter=1e-6
    )
    cov = prior.covariance() + 1e-6 * 4.0 * np.eye(20)
    for sampled_params in prior.sample(2, np.random.default_rng(1), "train"):
        r = sampled_params - 1.0
        assert prior.log_density(sampled_params) == pytest.approx(
            -0.5 * r @ np.linalg.solve(cov, r), rel=1e-8
        )
    with pytest.raises(ValueError, match="sampled_params needs shape"):
        prior.log_density(np.zeros(5))


def test_field_on_time_grid() -> None:
    """Check that a one-axis time grid carries a field of shape ``(Nt,)``."""
    prior = GaussianFieldPrior("f", time_grid(8, 0.5), nu=0.5)
    assert prior.parameters == (Variable("f", time_grid(8, 0.5)),)
    assert prior.sample(3, np.random.default_rng(0), "train").shape == (3, 8)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nu": 1.0},
        {"stddev": 0.0},
        {"length_scale": -1.0},
        {"jitter": -1.0},
        {"name": ""},
    ],
)
def test_field_rejects(kwargs: dict[str, Any]) -> None:
    """Check that invalid field settings raise."""
    params: dict[str, Any] = {"name": "f", "grid": FIELD_GRID, **kwargs}
    with pytest.raises(ValueError):
        GaussianFieldPrior(**params)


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


def _rbf_closed_form(kernel: str, r: float, d: int) -> float:
    """Return the radial profile of a kernel from its closed form.

    Args:
        kernel: One of ``RBF_KERNELS``.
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


def test_rbf_variable_and_centers_in_c_order() -> None:
    """Check the variable shape and that the lattice runs in C order."""
    prior = rbf(("x", "y"), (0.0, -1.0), (1.0, 1.0), (2, 3))
    assert prior.parameters == (Variable("w", prior.grid),)
    assert prior.variable_layout.flat_size == 6
    assert prior.tag() == prior.grid.tag()
    np.testing.assert_array_equal(
        prior.centers(), [[0, -1], [0, 0], [0, 1], [1, -1], [1, 0], [1, 1]]
    )
    single = rbf(("x", "y"), (0.0, 2.0), (1.0, 4.0), (2, 1))
    np.testing.assert_array_equal(single.centers(), [[0, 3], [1, 3]])


@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_rbf_kernel_profiles(d: int) -> None:
    """Check each profile against its closed form, with one center at the origin."""
    r = (0.0, 0.3, 0.9, 1.0, 1.5, 3.0)
    axes = ("x", "y", "z", "u")[:d]
    grid = Grid(
        (Axis("x", tuple(2.0 * v for v in r)),)
        + tuple(Axis(name, (0.0,)) for name in axes[1:])
    )
    for kernel in RBF_KERNELS:
        prior = rbf(axes, (0.0,) * d, (0.0,) * d, (1,) * d, kernel, length_scale=2.0)
        expected = [_rbf_closed_form(kernel, v, d) for v in r]
        np.testing.assert_allclose(prior.design(grid)[:, 0], expected, rtol=1e-14)
    wendland = rbf(
        axes, (0.0,) * d, (0.0,) * d, (1,) * d, "wendland", length_scale=2.0
    ).design(grid)[:, 0]
    assert wendland[0] == 1.0
    assert np.all(wendland[3:] == 0.0)


@pytest.mark.parametrize("kernel", RBF_KERNELS)
@pytest.mark.parametrize("d", [1, 2, 3])
def test_rbf_positive_definite_interpolation(kernel: str, d: int) -> None:
    """Check that the interpolation matrix at random distinct centers is positive definite."""
    centers = np.random.default_rng(d).uniform(size=(10, d))
    r = np.linalg.norm(centers[:, None] - centers[None], axis=-1) / 0.4
    matrix = np.vectorize(_rbf_closed_form)(kernel, r, d)
    assert np.linalg.eigvalsh(matrix).min() > 0.0


@pytest.mark.parametrize("kernel", RBF_KERNELS)
@pytest.mark.parametrize("d", [1, 2, 3])
def test_rbf_field_matches_brute_force_sum(kernel: str, d: int) -> None:
    """Check field against an explicit loop over points and centers."""
    grid = RBF_GRIDS[d]
    axes, lower, upper, n_centers = RBF_LATTICES[d]
    prior = rbf(axes, lower, upper, n_centers, kernel, length_scale=1.5)
    sampled_params = np.random.default_rng(0).normal(size=prior.n_total)
    field = prior.field(sampled_params, grid)
    assert field.shape == grid.shape
    centers = prior.centers()
    for index in np.ndindex(*grid.shape):
        x = np.array([grid.points(name)[i] for name, i in zip(axes, index)])
        expected = sum(
            w * _rbf_closed_form(kernel, float(np.linalg.norm(x - c)) / 1.5, d)
            for w, c in zip(sampled_params, centers)
        )
        assert field[index] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_rbf_field_uses_named_axes() -> None:
    """Check that field evaluates over the named axes only, in the prior's order."""
    grid = Grid((Axis("t", (0.0, 1.0, 2.0)), Axis("x", (0.0, 0.5, 1.0, 1.5))))
    space = rbf(("x",), (-0.5,), (2.0,), (3,))
    assert space.field(np.ones(3), grid).shape == (4,)
    tx = rbf(("t", "x"), (-1.0, -0.5), (3.0, 2.0), (3, 4))
    xt = rbf(("x", "t"), (-0.5, -1.0), (2.0, 3.0), (4, 3))
    w_tx = np.random.default_rng(0).normal(size=12)
    w_xt = w_tx.reshape(3, 4).T.ravel()
    field_xt = xt.field(w_xt, grid)
    assert field_xt.shape == (4, 3)
    np.testing.assert_allclose(field_xt, tx.field(w_tx, grid).T, rtol=1e-12)
    with pytest.raises(KeyError, match="unknown axis"):
        rbf(("y",), (0.0,), (1.0,), (2,)).field(np.ones(2), grid)


def test_rbf_field_batches_rows() -> None:
    """Check that a batch of rows gives the stacked fields; a wrong last axis raises."""
    axes, lower, upper, n_centers = RBF_LATTICES[2]
    prior = rbf(axes, lower, upper, n_centers)
    sampled_params = prior.sample(5, np.random.default_rng(0), "train")
    batch = prior.field(sampled_params, FIELD_GRID)
    assert batch.shape == (5, 4, 5)
    for row, field in zip(sampled_params, batch):
        np.testing.assert_allclose(
            field, prior.field(row, FIELD_GRID), rtol=1e-12, atol=1e-15
        )
    with pytest.raises(ValueError, match="sampled_params needs shape"):
        prior.field(np.zeros((5, 3)), FIELD_GRID)


def test_rbf_design_is_cached_and_read_only() -> None:
    """Check that equal grids reuse one read-only design matrix."""
    prior = rbf(("x",), (0.0,), (1.0,), (4,), "imq")
    first = prior.design(Grid((Axis("x", (0.0, 0.5)),)))
    second = prior.design(Grid((Axis("x", (0.0, 0.5)),)))
    assert first is second
    assert first.shape == (2, 4)
    assert not first.flags.writeable


def test_rbf_sample_shape_and_determinism() -> None:
    """Check shape, dtype, reproducibility, mean, and std of the weights."""
    prior = rbf(("x", "y"), (0.0, 0.0), (1.0, 1.0), (3, 4), stddev=2.0)
    s1 = prior.sample(20000, np.random.default_rng(1), "train")
    s2 = prior.sample(20000, np.random.default_rng(1), "test")
    assert s1.shape == (20000, 12)
    assert s1.dtype == np.float64
    np.testing.assert_array_equal(s1, s2)
    assert np.all(np.abs(s1.mean(axis=0)) < 4 * 2.0 / np.sqrt(20000))
    np.testing.assert_allclose(s1.std(axis=0), 2.0, rtol=0.03)


def test_rbf_log_density_matches_scipy() -> None:
    """Check log density differences against the sum of ``scipy.stats.norm.logpdf``."""
    prior = rbf(("x",), (0.0,), (1.0,), (5,), stddev=1.5)
    sampled_params0, sampled_params1 = np.random.default_rng(1).normal(size=(2, 5))

    def logpdf(sampled_params: np.ndarray) -> float:
        """Return the exact log density of the weights."""
        return float(np.sum(stats.norm.logpdf(sampled_params, 0.0, 1.5)))

    assert prior.log_density(sampled_params1) - prior.log_density(
        sampled_params0
    ) == pytest.approx(logpdf(sampled_params1) - logpdf(sampled_params0))
    with pytest.raises(ValueError, match="sampled_params needs shape"):
        prior.log_density(np.zeros(4))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"axis_names": ()},
        {"axis_names": ("x", "x")},
        {"axis_names": ("1x", "y")},
        {"lower": (0.0,)},
        {"n_centers": (2, 2, 2)},
        {"n_centers": (2, 0)},
        {"upper": (0.0, 1.0)},
        {"lower": (1.0, 0.0), "upper": (0.0, 1.0), "n_centers": (1, 2)},
        {"stddev": 0.0},
        {"length_scale": -1.0},
        {"kernel": "matern"},
        {"weight_distribution": "uniform"},
        {"name": ""},
    ],
)
def test_rbf_rejects(kwargs: dict[str, Any]) -> None:
    """Check that invalid RBF settings raise."""
    base: dict[str, Any] = {
        "name": "w",
        "axis_names": ("x", "y"),
        "lower": (0.0, 0.0),
        "upper": (1.0, 1.0),
        "n_centers": (2, 2),
    }
    with pytest.raises(ValueError):
        rbf(**{**base, **kwargs})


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
    """Check the interior field variance against ``stddev**2 eps**d C / prod(h)``."""
    axes = RBF_AXES[:d]
    prior = rbf(
        axes,
        (-margin,) * d,
        (margin,) * d,
        (int(2 * margin) + 1,) * d,
        kernel,
        length_scale=eps,
        stddev=0.5,
    )
    grid = Grid(tuple(Axis(name, (0.25,)) for name in axes))
    row = prior.design(grid)[0]
    assert 0.25 * row @ row == pytest.approx(0.25 * eps**d * constant, rel=2e-3)


def test_rbf_gaussian_covariance_is_squared_exponential() -> None:
    """Check that the Gaussian kernel gives a squared-exponential covariance inside."""
    prior = rbf(("x",), (-20.0,), (20.0,), (41,), length_scale=1.5, stddev=2.0)
    x = np.linspace(-3.0, 3.0, 13)
    a = prior.design(Grid((Axis("x", tuple(x)),)))
    expected = 4.0 * np.sqrt(np.pi / 2) * 1.5 * np.exp(-((x[:, None] - x) ** 2) / 4.5)
    np.testing.assert_allclose(4.0 * a @ a.T, expected, rtol=1e-3)


def test_rbf_halfnormal_sample_is_abs_of_gaussian() -> None:
    """Check that half-normal weights are the absolute Gaussian draws, with their moments."""
    kwargs: dict[str, Any] = {
        "name": "w",
        "axis_names": ("x",),
        "lower": (0.0,),
        "upper": (1.0,),
        "n_centers": (6,),
    }
    gaussian = rbf(**kwargs, stddev=2.0)
    halfnormal = rbf(**kwargs, stddev=2.0, weight_distribution="halfnormal")
    s = halfnormal.sample(20000, np.random.default_rng(1), "train")
    expected = np.abs(gaussian.sample(20000, np.random.default_rng(1), "train"))
    np.testing.assert_array_equal(s, expected)
    assert np.all(s >= 0.0)
    np.testing.assert_allclose(s.mean(axis=0), 2.0 * np.sqrt(2 / np.pi), rtol=0.02)
    np.testing.assert_allclose(s.std(axis=0), 2.0 * np.sqrt(1 - 2 / np.pi), rtol=0.03)


def test_rbf_halfnormal_log_density() -> None:
    """Check half-normal log density differences against scipy, at 0, and outside."""
    prior = rbf(
        ("x",), (0.0,), (1.0,), (5,), stddev=1.5, weight_distribution="halfnormal"
    )
    sampled_params0, sampled_params1 = np.abs(
        np.random.default_rng(1).normal(size=(2, 5))
    )

    def logpdf(sampled_params: np.ndarray) -> float:
        """Return the exact log density of the half-normal weights."""
        return float(np.sum(stats.halfnorm.logpdf(sampled_params, scale=1.5)))

    assert prior.log_density(sampled_params1) - prior.log_density(
        sampled_params0
    ) == pytest.approx(logpdf(sampled_params1) - logpdf(sampled_params0))
    assert prior.log_density(np.zeros(5)) == 0.0
    outside = sampled_params1.copy()
    outside[2] = -1e-12
    assert prior.log_density(outside) == -np.inf


@pytest.mark.parametrize("distribution", ["halfnormal", "lognormal"])
@pytest.mark.parametrize("kernel", RBF_KERNELS)
def test_rbf_positive_weights_give_positive_field(
    kernel: str, distribution: str
) -> None:
    """Check that half-normal and log-normal weights give positive fields inside the box."""
    axes, lower, upper, n_centers = RBF_LATTICES[2]
    prior = rbf(
        axes,
        lower,
        upper,
        n_centers,
        kernel,
        length_scale=3.0,
        weight_distribution=distribution,
    )
    fields = prior.field(
        prior.sample(50, np.random.default_rng(0), "train"), FIELD_GRID
    )
    # every grid point lies within length_scale of a center, so wendland is positive too
    assert np.all(fields > 0.0)


def test_rbf_lognormal_sample_is_exp_of_gaussian() -> None:
    """Check that log-normal weights are the exponentials of the Gaussian draws."""
    kwargs: dict[str, Any] = {
        "name": "w",
        "axis_names": ("x",),
        "lower": (0.0,),
        "upper": (1.0,),
        "n_centers": (6,),
    }
    gaussian = rbf(**kwargs, stddev=0.5)
    lognormal = rbf(**kwargs, stddev=0.5, weight_distribution="lognormal")
    s = lognormal.sample(20000, np.random.default_rng(1), "train")
    expected = np.exp(gaussian.sample(20000, np.random.default_rng(1), "train"))
    np.testing.assert_array_equal(s, expected)
    assert np.all(s > 0.0)
    np.testing.assert_allclose(np.median(s, axis=0), 1.0, rtol=0.03)
    np.testing.assert_allclose(s.mean(axis=0), np.exp(0.125), rtol=0.02)


def test_rbf_lognormal_log_density() -> None:
    """Check log-normal log density differences against scipy, at 0, and outside."""
    prior = rbf(
        ("x",), (0.0,), (1.0,), (5,), stddev=0.7, weight_distribution="lognormal"
    )
    sampled_params0, sampled_params1 = np.exp(
        np.random.default_rng(1).normal(size=(2, 5))
    )

    def logpdf(sampled_params: np.ndarray) -> float:
        """Return the exact log density of the log-normal weights."""
        return float(np.sum(stats.lognorm.logpdf(sampled_params, s=0.7)))

    assert prior.log_density(sampled_params1) - prior.log_density(
        sampled_params0
    ) == pytest.approx(logpdf(sampled_params1) - logpdf(sampled_params0))
    assert prior.log_density(np.ones(5)) == 0.0
    for value in (0.0, -1.0):
        outside = sampled_params1.copy()
        outside[2] = value
        assert prior.log_density(outside) == -np.inf


def test_rbf_lognormal_field_moments() -> None:
    """Check the field's mean and variance against ``exp(s**2/2) A 1`` and ``A A^T``."""
    prior = rbf(
        ("x",),
        (-6.0,),
        (6.0,),
        (13,),
        length_scale=1.5,
        stddev=0.5,
        weight_distribution="lognormal",
    )
    grid = Grid((Axis("x", (-1.0, 0.25, 1.0)),))
    a = prior.design(grid)
    s = prior.field(prior.sample(200000, np.random.default_rng(0), "train"), grid)
    var = 0.25
    np.testing.assert_allclose(
        s.mean(axis=0), np.exp(var / 2) * a.sum(axis=1), rtol=0.01
    )
    expected_cov = (np.exp(var) - 1.0) * np.exp(var) * a @ a.T
    np.testing.assert_allclose(np.cov(s.T), expected_cov, rtol=0.03)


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
def test_rbf_halfnormal_interior_mean_matches_constant(
    kernel: str, d: int, eps: float, margin: float, constant: float
) -> None:
    """Check the interior field mean against ``stddev sqrt(2/pi) eps**d M / prod(h)``."""
    axes = RBF_AXES[:d]
    prior = rbf(
        axes,
        (-margin,) * d,
        (margin,) * d,
        (int(2 * margin) + 1,) * d,
        kernel,
        length_scale=eps,
        stddev=0.5,
        weight_distribution="halfnormal",
    )
    grid = Grid(tuple(Axis(name, (0.25,)) for name in axes))
    mean_weight = 0.5 * np.sqrt(2 / np.pi)
    assert mean_weight * prior.design(grid)[0].sum() == pytest.approx(
        mean_weight * eps**d * constant, rel=2e-3
    )


def test_rbf_on_time_grid() -> None:
    """Check that a prior over ``timesteps`` gives a field of shape ``(Nt,)``."""
    prior = rbf(("timesteps",), (-1.0,), (5.0,), (4,), "wendland", 4.0)
    assert prior.field(np.ones(4), time_grid(8, 0.5)).shape == (8,)


def test_loaded_params_keeps_file_order(tmp_path: Path) -> None:
    """Check that LoadedParams returns the rows in file order as float64."""
    rows = np.array([[3.0, 1.0], [1.0, 2.0], [2.0, 0.0]], dtype=np.float32)
    path = tmp_path / "p.npy"
    np.save(path, rows, allow_pickle=False)
    prior = LoadedParams((Variable("a"), Variable("b")), {"train": path})
    out = prior.sample(3, np.random.default_rng(0), "train")
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, rows)


def test_loaded_params_array_variable_uses_flat_size(tmp_path: Path) -> None:
    """Check that the file of an array variable has ``flat_size`` columns."""
    path = tmp_path / "p.npy"
    np.save(path, np.zeros((3, 7)), allow_pickle=False)
    prior = LoadedParams(ARRAY_VARIABLES, {"train": path}, stddev={"a": 1.0, "w": 2.0})
    assert prior.sample(3, np.random.default_rng(0), "train").shape == (3, 7)


def test_loaded_params_errors(tmp_path: Path) -> None:
    """Check the errors for a missing split, missing file, and wrong shape."""
    path = tmp_path / "p.npy"
    np.save(path, np.zeros((3, 2)), allow_pickle=False)
    rng = np.random.default_rng(0)
    prior = LoadedParams(
        (Variable("a"), Variable("b")),
        {"train": path, "test": tmp_path / "missing.npy"},
    )
    with pytest.raises(ValueError, match="--load-params"):
        prior.sample(3, rng, "other")
    with pytest.raises(FileNotFoundError, match="missing.npy"):
        prior.sample(3, rng, "test")
    with pytest.raises(ValueError, match="p.npy"):
        prior.sample(4, rng, "train")
    with pytest.raises(ValueError, match="p.npy"):
        LoadedParams(A, {"train": path}).sample(3, rng, "train")


def test_loaded_params_error_names_resolved_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a relative path is reported as its resolved absolute path."""
    monkeypatch.chdir(tmp_path)
    prior = LoadedParams(A, {"train": Path("missing.npy")})
    with pytest.raises(FileNotFoundError) as excinfo:
        prior.sample(1, np.random.default_rng(0), "train")
    assert str(tmp_path.resolve() / "missing.npy") in str(excinfo.value)


@pytest.mark.parametrize(
    "stddev",
    [{"a": 0.3}, {"a": 0.3, "b": 0.0}, {"a": 0.3, "b": -1.0}, (0.3, 0.4)],
)
def test_loaded_params_rejects_bad_stddev(stddev: dict[str, float]) -> None:
    """Check that a stddev with wrong keys, not by name, or a value <= 0 raises."""
    with pytest.raises(ValueError, match="stddev"):
        LoadedParams(
            (Variable("a"), Variable("b")), {"train": Path("x.npy")}, stddev=stddev
        )
