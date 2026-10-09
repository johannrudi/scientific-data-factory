"""Tests for the priors."""

from pathlib import Path

import numpy as np
import pytest

from scientific_data_factory.prior import (
    GaussianPrior,
    LoadedParams,
    TruncatedGaussianPrior,
    rejection_sample,
)

MEAN = (0.5, -1.0, 2.0)
STDDEV = (1.0, 2.0, 0.5)
NAMES = ("a", "b", "c")
WIDE = ((-100.0, 100.0),) * 3


def test_gaussian_sample_shape_and_determinism() -> None:
    """Check shape, dtype, and reproducibility of Gaussian samples."""
    prior = GaussianPrior(NAMES, MEAN, STDDEV)
    s1 = prior.sample(50, np.random.default_rng(1), "train")
    s2 = prior.sample(50, np.random.default_rng(1), "test")
    assert s1.shape == (50, 3)
    assert s1.dtype == np.float64
    np.testing.assert_array_equal(s1, s2)


def test_truncated_respects_bounds_in_every_dimension() -> None:
    """Check that truncation applies to all three dimensions (D2)."""
    bounds = ((0.0, 1.0), (-2.0, 0.0), (1.9, 2.1))
    prior = TruncatedGaussianPrior(NAMES, MEAN, STDDEV, bounds)
    s = prior.sample(500, np.random.default_rng(0), "train")
    assert s.shape == (500, 3)
    for j, (lo, hi) in enumerate(bounds):
        assert np.all(s[:, j] >= lo) and np.all(s[:, j] <= hi)


def test_truncated_low_acceptance_raises() -> None:
    """Check that bounds rejecting almost all draws raise instead of looping."""
    prior = TruncatedGaussianPrior(("a",), (0.0,), (1.0,), ((100.0, 101.0),))
    with pytest.raises(RuntimeError, match="1 in 1000"):
        prior.sample(10, np.random.default_rng(0), "train")


@pytest.mark.parametrize(
    ("cls", "args"),
    [
        (GaussianPrior, (("a",), (0.0, 1.0), (1.0,))),
        (GaussianPrior, (("a",), (0.0,), (0.0,))),
        (TruncatedGaussianPrior, (("a",), (0.0,), (1.0,), ((1.0, 0.0),))),
        (TruncatedGaussianPrior, (("a",), (0.0,), (1.0,), ())),
    ],
)
def test_prior_validation(cls: type, args: tuple) -> None:
    """Check that inconsistent prior arguments raise."""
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
        GaussianPrior(NAMES, MEAN, STDDEV),
        TruncatedGaussianPrior(NAMES, MEAN, STDDEV, WIDE),
    ],
)
def test_objective_and_gradient_formulas(
    prior: GaussianPrior | TruncatedGaussianPrior,
) -> None:
    """Check objective, gradient, and the per-parameter variants against formulas."""
    mean, std = np.array(MEAN), np.array(STDDEV)
    p = np.array([0.1, 0.7, -0.3])
    assert prior.objective(p) == pytest.approx(0.5 * np.sum((p - mean) ** 2 / std**2))
    np.testing.assert_allclose(prior.gradient(p), (p - mean) / std**2)
    for i in range(3):
        assert prior.objective_i(i, p[i]) == pytest.approx(
            0.5 * (p[i] - mean[i]) ** 2 / std[i] ** 2
        )
        assert prior.gradient_i(i, p[i]) == pytest.approx(
            (p[i] - mean[i]) / std[i] ** 2
        )


def test_log_density_is_negative_objective() -> None:
    """Check that the log density is minus the objective (inside the box)."""
    p = np.array([0.1, 0.7, -0.3])
    gaussian = GaussianPrior(NAMES, MEAN, STDDEV)
    truncated = TruncatedGaussianPrior(NAMES, MEAN, STDDEV, WIDE)
    for prior in (gaussian, truncated):
        value = prior.log_density(p)
        assert value == pytest.approx(-prior.objective(p))
        assert isinstance(value, float)


def test_truncated_log_density_is_minus_inf_outside_box() -> None:
    """Check that the truncated log density is -inf outside the box, finite on it."""
    bounds = ((0.0, 1.0), (-2.0, 0.0), (1.9, 2.1))
    prior = TruncatedGaussianPrior(NAMES, MEAN, STDDEV, bounds)
    inside = np.array([0.5, -1.0, 2.0])
    assert np.isfinite(prior.log_density(inside))
    for j in range(3):
        for value in (bounds[j][0] - 1e-9, bounds[j][1] + 1e-9):
            outside = inside.copy()
            outside[j] = value
            assert prior.log_density(outside) == -np.inf
    corner = np.array([bounds[0][0], bounds[1][1], bounds[2][0]])
    assert np.isfinite(prior.log_density(corner))


def test_loaded_params_keeps_file_order(tmp_path: Path) -> None:
    """Check that LoadedParams returns the rows in file order as float64."""
    rows = np.array([[3.0, 1.0], [1.0, 2.0], [2.0, 0.0]], dtype=np.float32)
    path = tmp_path / "p.npy"
    np.save(path, rows, allow_pickle=False)
    prior = LoadedParams(("a", "b"), {"train": path})
    out = prior.sample(3, np.random.default_rng(0), "train")
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, rows)


def test_loaded_params_errors(tmp_path: Path) -> None:
    """Check the errors for a missing split, missing file, and wrong shape."""
    path = tmp_path / "p.npy"
    np.save(path, np.zeros((3, 2)), allow_pickle=False)
    rng = np.random.default_rng(0)
    prior = LoadedParams(("a", "b"), {"train": path, "test": tmp_path / "missing.npy"})
    with pytest.raises(ValueError, match="--load-params"):
        prior.sample(3, rng, "other")
    with pytest.raises(FileNotFoundError, match="missing.npy"):
        prior.sample(3, rng, "test")
    with pytest.raises(ValueError, match="p.npy"):
        prior.sample(4, rng, "train")
    with pytest.raises(ValueError, match="p.npy"):
        LoadedParams(("a",), {"train": path}).sample(3, rng, "train")


def test_loaded_params_error_names_resolved_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a relative path is reported as its resolved absolute path."""
    monkeypatch.chdir(tmp_path)
    prior = LoadedParams(("a",), {"train": Path("missing.npy")})
    with pytest.raises(FileNotFoundError) as excinfo:
        prior.sample(1, np.random.default_rng(0), "train")
    assert str(tmp_path.resolve() / "missing.npy") in str(excinfo.value)


@pytest.mark.parametrize("stddev", [(0.3,), (0.3, 0.0), (0.3, -1.0)])
def test_loaded_params_rejects_bad_stddev(stddev: tuple[float, ...]) -> None:
    """Check that a stddev of wrong length or a value <= 0 raises."""
    with pytest.raises(ValueError, match="stddev"):
        LoadedParams(("a", "b"), {"train": Path("x.npy")}, stddev=stddev)
