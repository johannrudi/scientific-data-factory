# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the MCMC convergence diagnostics."""

import json

import emcee
import numpy as np
import pytest

from scientific_data_factory.diagnostics import (
    effective_sample_size,
    frozen_chains,
    integrated_autocorr_time,
    split_rhat,
    summarize,
)


def ar1_series(
    n_steps: int, n_chains: int, d: int, phi: float, seed: int
) -> np.ndarray:
    """Return AR(1) chains with unit stationary variance.

    Args:
        n_steps: Number of steps.
        n_chains: Number of chains.
        d: Number of parameters.
        phi: Lag-1 coefficient.
        seed: Seed of the generator.

    Returns:
        Float64 chain of shape ``(n_steps, n_chains, d)``.
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n_steps, n_chains, d)) * np.sqrt(1.0 - phi**2)
    chain = np.empty_like(noise)
    chain[0] = rng.standard_normal((n_chains, d))
    for t in range(1, n_steps):
        chain[t] = phi * chain[t - 1] + noise[t]
    return chain


def test_autocorr_time_matches_emcee() -> None:
    """One AR(1) chain gives emcee's tau and is within 15 % of the exact 19."""
    chain = ar1_series(100_000, 1, 1, phi=0.9, seed=0)
    tau = integrated_autocorr_time(chain, c=5.0)
    # pass c as the int 5, the type of emcee's default
    expected = emcee.autocorr.integrated_time(chain, c=5, quiet=True)
    np.testing.assert_allclose(tau, expected, rtol=1e-10)
    assert abs(tau[0] - 19.0) <= 0.15 * 19.0


def test_ess_of_independent_draws() -> None:
    """Independent draws have an ESS near ``n_steps * n_chains``."""
    rng = np.random.default_rng(1)
    chain = rng.standard_normal((2000, 4, 3))
    ess = effective_sample_size(chain)
    assert ess.shape == (3,)
    np.testing.assert_allclose(ess, 8000, rtol=0.2)


def test_split_rhat_near_one_for_agreeing_chains() -> None:
    """Chains from the same distribution give R-hat near 1."""
    chain = ar1_series(2000, 4, 2, phi=0.5, seed=2)
    rhat = split_rhat(chain)
    assert rhat.shape == (2,)
    assert np.all(np.abs(rhat - 1.0) < 0.02)


def test_split_rhat_large_for_shifted_chains() -> None:
    """Chains with shifted means give R-hat above 1.1."""
    chain = ar1_series(2000, 4, 2, phi=0.5, seed=3)
    chain[:, 2:] += 3.0
    assert np.all(split_rhat(chain) > 1.1)


def test_frozen_chain_keeps_tau_finite() -> None:
    """One constant chain among moving ones keeps tau, ESS, and R-hat finite."""
    chain = ar1_series(1000, 4, 2, phi=0.5, seed=4)
    chain[:, 0] = chain[0, 0]
    assert np.all(np.isfinite(integrated_autocorr_time(chain)))
    assert np.all(np.isfinite(effective_sample_size(chain)))
    assert np.all(np.isfinite(split_rhat(chain)))


def test_all_frozen_gives_nan() -> None:
    """Constant chains give NaN or inf and do not raise."""
    chain = np.broadcast_to(np.arange(6.0).reshape(1, 3, 2), (100, 3, 2)).copy()
    assert np.all(np.isnan(integrated_autocorr_time(chain)))
    assert np.all(np.isnan(effective_sample_size(chain)))
    assert np.all(~np.isfinite(split_rhat(chain)))


def test_frozen_chains_counts_constant_chains() -> None:
    """``frozen_chains`` counts the chains in which no coordinate changes."""
    chain = ar1_series(50, 5, 2, phi=0.5, seed=5)
    chain[:, 1] = chain[0, 1]
    chain[:, 3] = chain[0, 3]
    # a chain that is constant in one parameter only still moves
    chain[:, 4, 0] = chain[0, 4, 0]
    assert frozen_chains(chain) == 2
    assert frozen_chains(chain[:1]) == 5


@pytest.mark.parametrize("discard", [50, np.int64(50)])
def test_summarize_discards_and_is_json(discard: int) -> None:
    """The summary is strict JSON with the right counts."""
    chain = ar1_series(200, 4, 2, phi=0.5, seed=6)
    chain[:, 2] = chain[0, 2]
    summary = summarize(chain, discard=discard)
    json.dumps(summary, allow_nan=False)
    assert type(summary["discard"]) is int
    assert summary["discard"] == 50
    assert summary["n_kept"] == 150
    assert summary["n_frozen_chains"] == 1
    assert summary["note"] is None
    for key in ("split_rhat", "autocorr_time", "ess"):
        assert len(summary[key]) == 2
        assert all(isinstance(v, float) for v in summary[key])


@pytest.mark.parametrize("case", ["few_steps", "all_constant"])
def test_summarize_writes_null_with_note(case: str) -> None:
    """Values that are not computable are ``None`` and the note names the reason."""
    if case == "few_steps":
        chain = ar1_series(10, 3, 2, phi=0.5, seed=7)
        summary = summarize(chain, discard=7)
        expected_none = [0, 1]
        assert summary["note"] == "3 kept steps, need at least 4"
    else:
        chain = ar1_series(100, 3, 2, phi=0.5, seed=8)
        chain[:, :, 1] = chain[0, :, 1]
        summary = summarize(chain, discard=0)
        expected_none = [1]
        assert summary["note"] == "all chains constant in parameter 1"
    json.dumps(summary, allow_nan=False)
    for key in ("split_rhat", "autocorr_time", "ess"):
        values = summary[key]
        assert [j for j, v in enumerate(values) if v is None] == expected_none


def test_too_few_steps_raise() -> None:
    """The numerical functions raise ``ValueError`` below 4 steps."""
    chain = np.random.default_rng(9).standard_normal((3, 2, 2))
    for func in (integrated_autocorr_time, effective_sample_size, split_rhat):
        with pytest.raises(ValueError, match="3 steps, need at least 4"):
            func(chain)
