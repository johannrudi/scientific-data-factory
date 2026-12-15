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
from scientific_data_factory.grids import Axis, Grid, time_grid
from scientific_data_factory.priors import (
    DensityPrior,
    GaussianFieldPrior,
    GaussianPrior,
    LoadedPriorParams,
    Prior,
    TruncatedGaussianPrior,
    rejection_sample,
)
from scientific_data_factory.variables import Variable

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


def test_density_priors() -> None:
    """Check that the Gaussian priors are density priors and loaded ones are not."""
    density_priors = (
        GaussianPrior(VARIABLES, MEAN, STDDEV),
        TruncatedGaussianPrior(VARIABLES, MEAN, STDDEV, WIDE),
        GaussianFieldPrior("f", time_grid(5, 1.0)),
    )
    for prior in density_priors:
        assert isinstance(prior, DensityPrior)
    loaded = LoadedPriorParams(VARIABLES, {"train": Path("x.npy")})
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
    """Check that scalar variables draw `rng.normal(mean, stddev, (n, d))`."""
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
    """Check log density differences against the sum of `scipy.stats.norm.logpdf`."""
    prior = GaussianPrior(ARRAY_VARIABLES, ARRAY_MEAN, ARRAY_STDDEV)
    mean = per_element(ARRAY_MEAN, ARRAY_SIZES)
    std = per_element(ARRAY_STDDEV, ARRAY_SIZES)
    rng = np.random.default_rng(1)
    prior_params0, prior_params1 = rng.normal(size=(2, 7))

    def logpdf(prior_params: np.ndarray) -> float:
        """Return the exact log density of the elementwise Gaussian."""
        return float(np.sum(stats.norm.logpdf(prior_params, mean, std)))

    assert prior.log_density(prior_params1) - prior.log_density(
        prior_params0
    ) == pytest.approx(logpdf(prior_params1) - logpdf(prior_params0))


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
    """Check that objective, gradient, and log density reject a wrong prior_params shape."""
    gaussian = GaussianPrior(VARIABLES, MEAN, STDDEV)
    truncated = TruncatedGaussianPrior(VARIABLES, MEAN, STDDEV, WIDE)
    p = np.zeros(2)
    for call in (gaussian.objective, gaussian.gradient, truncated.log_density):
        with pytest.raises(ValueError, match="prior_params needs shape"):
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
    """Check the log density against `-0.5 r C^{-1} r` from a dense solve."""
    prior = GaussianFieldPrior(
        "f", FIELD_GRID, mean=1.0, stddev=2.0, nu=2.5, jitter=1e-6
    )
    cov = prior.covariance() + 1e-6 * 4.0 * np.eye(20)
    for prior_params in prior.sample(2, np.random.default_rng(1), "train"):
        r = prior_params - 1.0
        assert prior.log_density(prior_params) == pytest.approx(
            -0.5 * r @ np.linalg.solve(cov, r), rel=1e-8
        )
    with pytest.raises(ValueError, match="prior_params needs shape"):
        prior.log_density(np.zeros(5))


def test_field_on_time_grid() -> None:
    """Check that a one-axis time grid carries a field of shape `(Nt,)`."""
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


def test_loaded_params_keeps_file_order(tmp_path: Path) -> None:
    """Check that LoadedPriorParams returns the rows in file order as float64."""
    rows = np.array([[3.0, 1.0], [1.0, 2.0], [2.0, 0.0]], dtype=np.float32)
    path = tmp_path / "p.npy"
    np.save(path, rows, allow_pickle=False)
    prior = LoadedPriorParams((Variable("a"), Variable("b")), {"train": path})
    out = prior.sample(3, np.random.default_rng(0), "train")
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, rows)


def test_loaded_params_array_variable_uses_flat_size(tmp_path: Path) -> None:
    """Check that the file of an array variable has `flat_size` columns."""
    path = tmp_path / "p.npy"
    np.save(path, np.zeros((3, 7)), allow_pickle=False)
    prior = LoadedPriorParams(
        ARRAY_VARIABLES, {"train": path}, stddev={"a": 1.0, "w": 2.0}
    )
    assert prior.sample(3, np.random.default_rng(0), "train").shape == (3, 7)


def test_loaded_params_errors(tmp_path: Path) -> None:
    """Check the errors for a missing split, missing file, and wrong shape."""
    path = tmp_path / "p.npy"
    np.save(path, np.zeros((3, 2)), allow_pickle=False)
    rng = np.random.default_rng(0)
    prior = LoadedPriorParams(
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
        LoadedPriorParams(A, {"train": path}).sample(3, rng, "train")


def test_loaded_params_error_names_resolved_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a relative path is reported as its resolved absolute path."""
    monkeypatch.chdir(tmp_path)
    prior = LoadedPriorParams(A, {"train": Path("missing.npy")})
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
        LoadedPriorParams(
            (Variable("a"), Variable("b")), {"train": Path("x.npy")}, stddev=stddev
        )
