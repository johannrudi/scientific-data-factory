# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the noise models and their log-likelihoods."""

import numpy as np
import pytest
import scipy.stats

from scientific_data_factory.grid import Axis, RectilinearGrid, TimeGrid
from scientific_data_factory.noise import AR1Noise, GaussianNoise


def ar1_mvn_logpdf(
    predicted: np.ndarray, observed: np.ndarray, sigma: np.ndarray, rho: float
) -> float:
    """Return the summed multivariate normal log density of the AR(1) residual.

    Args:
        predicted: Predicted states, shape `(n_vars, nt)`.
        observed: Observed states, shape `(n_vars, nt)`.
        sigma: Noise standard deviation per variable, shape `(n_vars,)`.
        rho: AR(1) coefficient; the covariance is `sigma**2 * rho**|i - j|`.

    Returns:
        The log density, summed over the variables.
    """
    n_vars, nt = observed.shape
    lags = np.abs(np.subtract.outer(np.arange(nt), np.arange(nt)))
    return sum(
        float(
            scipy.stats.multivariate_normal.logpdf(
                predicted[k] - observed[k],
                mean=np.zeros(nt),
                cov=sigma[k] ** 2 * rho**lags,
            )
        )
        for k in range(n_vars)
    )


def test_ar1_log_likelihood_matches_multivariate_normal() -> None:
    """Check that AR(1) log-likelihood differences equal the multivariate normal ones."""
    rng = np.random.default_rng(42)
    n_vars, nt = 3, 12
    for rho in (-0.8, 0.0, 0.3, 0.95):
        noise = AR1Noise(noise_level=0.1, rho=rho)
        sigma = rng.uniform(0.2, 2.0, n_vars)
        observed = rng.normal(size=(n_vars, nt))
        pred_a = observed + rng.normal(size=(n_vars, nt))
        pred_b = observed + rng.normal(size=(n_vars, nt))
        expected = ar1_mvn_logpdf(pred_a, observed, sigma, rho) - ar1_mvn_logpdf(
            pred_b, observed, sigma, rho
        )
        actual = noise.log_likelihood(pred_a, observed, sigma) - noise.log_likelihood(
            pred_b, observed, sigma
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_gaussian_log_likelihood_matches_scipy() -> None:
    """Check that Gaussian log-likelihood differences equal the scipy normal ones."""
    rng = np.random.default_rng(7)
    n_vars, nt = 3, 15
    noise = GaussianNoise(noise_level=0.1)
    sigma = rng.uniform(0.2, 2.0, n_vars)
    observed = rng.normal(size=(n_vars, nt))
    pred_a = observed + rng.normal(size=(n_vars, nt))
    pred_b = observed + rng.normal(size=(n_vars, nt))

    def norm_logpdf(predicted: np.ndarray) -> float:
        """Return the summed normal log density of the residual."""
        return float(
            np.sum(scipy.stats.norm.logpdf(predicted - observed, scale=sigma[:, None]))
        )

    expected = norm_logpdf(pred_a) - norm_logpdf(pred_b)
    actual = noise.log_likelihood(pred_a, observed, sigma) - noise.log_likelihood(
        pred_b, observed, sigma
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_sigma_is_level_times_std() -> None:
    """Check that sigma is the noise level times the std over time, as float64."""
    clean = np.array([[0.0, 1.0, 2.0, 3.0], [1.0, -1.0, 1.0, -1.0]], dtype=np.float32)
    expected = 0.1 * clean.astype(np.float64).std(axis=1)
    for noise in (GaussianNoise(noise_level=0.1), AR1Noise(noise_level=0.1)):
        sigma = noise.sigma(clean)
        assert sigma.dtype == np.float64
        assert sigma.shape == (2,)
        np.testing.assert_allclose(sigma, expected)
        with pytest.raises(ValueError, match="constant"):
            noise.sigma(np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]]))


def test_sample_is_seeded() -> None:
    """Check that the same rng gives the same noisy sample and another seed differs."""
    clean = np.sin(np.linspace(0.0, 6.0, 50))[None, :].repeat(2, axis=0)
    points = tuple(np.linspace(0.0, 4.9, 50).tolist())
    grid = RectilinearGrid((Axis("timesteps", points),))
    for noise in (GaussianNoise(), AR1Noise()):
        sigma = noise.sigma(clean)
        a = noise.sample(clean, sigma, grid, np.random.default_rng(3))
        b = noise.sample(clean, sigma, grid, np.random.default_rng(3))
        c = noise.sample(clean, sigma, grid, np.random.default_rng(4))
        assert a.shape == clean.shape
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)


def test_ar1_sample_on_any_single_axis() -> None:
    """Check that AR(1) noise is the same on an axis of another name and on a time grid."""
    clean = np.zeros((2, 30))
    sigma = np.array([0.5, 2.0])
    noise = AR1Noise()
    time_grid = TimeGrid(Nt=30, dt=0.2)
    other_axis = RectilinearGrid((Axis("x", tuple(time_grid.timesteps().tolist())),))
    a = noise.sample(clean, sigma, time_grid, np.random.default_rng(5))
    b = noise.sample(clean, sigma, other_axis, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_ar1_sample_rejects_grid() -> None:
    """Check that AR(1) noise rejects two axes, one point, or uneven points."""
    noise = AR1Noise()
    two_axes = RectilinearGrid((Axis("q", (0.0, 1.0)), Axis("x", (0.0, 1.0, 2.0))))
    with pytest.raises(ValueError, match=r"one axis, got the axes \('q', 'x'\)"):
        noise.sample(np.zeros((1, 6)), np.ones(1), two_axes, np.random.default_rng())
    uneven = RectilinearGrid((Axis("x", (0.0, 0.15, 3.45)),))
    with pytest.raises(ValueError, match="spacing of axis 'x' varies from 0.15 to 3.3"):
        noise.sample(np.zeros((1, 3)), np.ones(1), uneven, np.random.default_rng())
    with pytest.raises(ValueError, match="at least 2 points, got 1"):
        noise.sample(
            np.zeros((1, 1)),
            np.ones(1),
            TimeGrid(Nt=1, dt=0.1),
            np.random.default_rng(),
        )


def test_ar1_sample_has_target_std_and_correlation() -> None:
    """Check that a long AR(1) series has the target marginal std and lag-1 correlation."""
    nt = 200_000
    clean = np.zeros((2, nt))
    sigma = np.array([0.5, 2.0])
    grid = TimeGrid(Nt=nt, dt=0.3)
    noise = AR1Noise(noise_level=0.1, rho=0.7)
    eps = noise.sample(clean, sigma, grid, np.random.default_rng(11))
    np.testing.assert_allclose(eps.std(axis=1), sigma, rtol=0.05)
    for k in range(2):
        lag1 = np.corrcoef(eps[k, 1:], eps[k, :-1])[0, 1]
        assert abs(lag1 - 0.7) < 0.05


def test_invalid_settings_raise() -> None:
    """Check that a non-positive noise level or abs(rho) >= 1 raises ValueError."""
    for level in (0.0, -0.1):
        with pytest.raises(ValueError, match="noise_level"):
            GaussianNoise(noise_level=level)
        with pytest.raises(ValueError, match="noise_level"):
            AR1Noise(noise_level=level)
    for rho in (1.0, -1.0, 1.5):
        with pytest.raises(ValueError, match="rho"):
            AR1Noise(rho=rho)
