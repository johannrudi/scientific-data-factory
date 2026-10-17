# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Convergence diagnostics of MCMC chains.

The module has two layers. The numerical functions take a chain of shape
``(n_steps, n_chains, d)`` and return float64 arrays of shape ``(d,)``; they
raise ``ValueError`` for fewer than 4 steps and return NaN or inf in degenerate
cases, as NumPy does. ``summarize`` applies them to the kept part of a chain and
turns the results into JSON values, with ``None`` where a value is not finite.
"""

from typing import Any

import numpy as np

MIN_STEPS = 4

# --------------------------------------
# Numerical Functions
# --------------------------------------


def _check_chain(chain: np.ndarray, min_steps: int = MIN_STEPS) -> np.ndarray:
    """Return a chain as float64 after checking its shape.

    Args:
        chain: Chain of shape ``(n_steps, n_chains, d)``.
        min_steps: Minimum number of steps.

    Returns:
        The chain as a float64 array.

    Raises:
        ValueError: If the chain is not 3-dimensional, has no chains or no
            parameters, or has fewer than ``min_steps`` steps.
    """
    chain = np.asarray(chain, dtype=np.float64)
    if chain.ndim != 3:
        raise ValueError(
            f"chain must have shape (n_steps, n_chains, d), got shape {chain.shape}"
        )
    if chain.shape[1] < 1 or chain.shape[2] < 1:
        raise ValueError(
            f"chain must have at least one chain and one parameter, got shape "
            f"{chain.shape}"
        )
    if chain.shape[0] < min_steps:
        raise ValueError(f"chain has {chain.shape[0]} steps, need at least {min_steps}")
    return chain


def integrated_autocorr_time(chain: np.ndarray, c: float = 5.0) -> np.ndarray:
    """Return the integrated autocorrelation time per parameter.

    The autocovariance of each chain is computed by FFT, averaged over chains,
    and normalized once by the averaged lag-0 autocovariance, so a constant
    chain adds only zeros. The normalized autocorrelation is summed up to
    Sokal's automatic window, the first ``M`` with ``M >= c * tau(M)``. For one
    chain this equals ``emcee.autocorr.integrated_time``.

    Args:
        chain: Chain of shape ``(n_steps, n_chains, d)``.
        c: Window factor of Sokal's automatic window.

    Returns:
        Float64 array of shape ``(d,)``; NaN for a parameter in which every
        chain is constant.

    Raises:
        ValueError: If the chain has a wrong shape or fewer than 4 steps.
    """
    chain = _check_chain(chain)
    n_steps = chain.shape[0]
    # pad to twice the next power of two, as emcee does
    n_fft = 2 * (1 << (n_steps - 1).bit_length())
    # shift by the first step so a constant chain centers to exact zeros
    shifted = chain - chain[:1]
    centered = shifted - shifted.mean(axis=0, keepdims=True)
    # compute the autocovariance of each chain by FFT
    f = np.fft.fft(centered, n=n_fft, axis=0)
    acov = np.fft.ifft(f * np.conjugate(f), axis=0)[:n_steps].real
    # average over chains, then normalize once
    acov = acov.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = acov / acov[0]
    taus = 2.0 * np.cumsum(rho, axis=0) - 1.0
    result = np.empty(chain.shape[2], dtype=np.float64)
    lags = np.arange(n_steps)
    for j in range(chain.shape[2]):
        inside = lags < c * taus[:, j]
        window = int(np.argmin(inside)) if np.any(inside) else n_steps - 1
        result[j] = taus[window, j]
    return result


def effective_sample_size(chain: np.ndarray) -> np.ndarray:
    """Return the effective sample size per parameter.

    Args:
        chain: Chain of shape ``(n_steps, n_chains, d)``.

    Returns:
        ``n_steps * n_chains / integrated_autocorr_time(chain)``, float64 of
        shape ``(d,)``.

    Raises:
        ValueError: If the chain has a wrong shape or fewer than 4 steps.
    """
    tau = integrated_autocorr_time(chain)
    n_steps, n_chains = np.shape(chain)[:2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.float64(n_steps * n_chains) / tau


def split_rhat(chain: np.ndarray) -> np.ndarray:
    """Return the split R-hat per parameter.

    Each chain is split into two halves of ``n = n_steps // 2`` steps (the
    middle step is dropped for an odd ``n_steps``). With ``W`` the mean
    within-half variance and ``B`` the variance of the half means times ``n``,
    R-hat is ``sqrt(((n - 1) / n * W + B / n) / W)`` (Gelman et al., Bayesian
    Data Analysis, 3rd ed., section 11.4).

    Args:
        chain: Chain of shape ``(n_steps, n_chains, d)``.

    Returns:
        Float64 array of shape ``(d,)``; NaN or inf for a parameter in which
        every half-chain is constant.

    Raises:
        ValueError: If the chain has a wrong shape or fewer than 4 steps.
    """
    chain = _check_chain(chain)
    n_steps = chain.shape[0]
    n = n_steps // 2
    # split each chain into halves, shape (n, 2 * n_chains, d)
    halves = np.concatenate([chain[:n], chain[n_steps - n :]], axis=1)
    # shift by the first step so a constant half has exactly zero variance
    within = (halves - halves[:1]).var(axis=0, ddof=1).mean(axis=0)
    between = n * halves.mean(axis=0).var(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(((n - 1) / n * within + between / n) / within)


def frozen_chains(chain: np.ndarray) -> int:
    """Return the number of chains in which no coordinate changes.

    Args:
        chain: Chain of shape ``(n_steps, n_chains, d)``; any number of steps.

    Returns:
        The number of constant chains; every chain counts for zero steps.

    Raises:
        ValueError: If the chain has a wrong shape.
    """
    chain = _check_chain(chain, min_steps=0)
    return int(np.sum(np.all(chain == chain[:1], axis=(0, 2))))


# --------------------------------------
# Summary
# --------------------------------------


def _json_list(values: np.ndarray) -> list[float | None]:
    """Return a list of floats with ``None`` where a value is not finite.

    Args:
        values: Float array of shape ``(d,)``.

    Returns:
        One entry per value.
    """
    return [float(v) if np.isfinite(v) else None for v in values]


def summarize(chain: np.ndarray, discard: int) -> dict[str, Any]:
    """Return the diagnostics of the kept part of a chain as JSON values.

    Args:
        chain: Chain of shape ``(n_steps, n_chains, d)``.
        discard: Number of leading steps to ignore (burn-in).

    Returns:
        A dict with ``discard``, ``n_kept``, ``n_frozen_chains``, the lists
        ``split_rhat``, ``autocorr_time``, and ``ess`` of length ``d`` (a float,
        or ``None`` where the value is not finite), and ``note``, ``None`` or
        the reasons for every ``None``.

    Raises:
        ValueError: If the chain has a wrong shape or ``discard < 0``.
    """
    chain = _check_chain(chain, min_steps=0)
    if discard < 0:
        raise ValueError(f"discard must be at least 0, got {discard}")
    kept = chain[discard:]
    n_kept, _, d = kept.shape
    summary: dict[str, Any] = {
        # cast to int, so a numpy integer stays JSON-serializable
        "discard": int(discard),
        "n_kept": int(n_kept),
        "n_frozen_chains": frozen_chains(kept),
    }
    if n_kept < MIN_STEPS:
        summary |= {
            "split_rhat": [None] * d,
            "autocorr_time": [None] * d,
            "ess": [None] * d,
            "note": f"{n_kept} kept steps, need at least {MIN_STEPS}",
        }
        return summary
    rhat = split_rhat(kept)
    tau = integrated_autocorr_time(kept)
    # reuse tau instead of a second FFT in effective_sample_size
    with np.errstate(divide="ignore", invalid="ignore"):
        ess = np.float64(n_kept * kept.shape[1]) / tau
    reasons = []
    for j in range(d):
        if np.all(np.isfinite([rhat[j], tau[j], ess[j]])):
            continue
        if np.all(kept[:, :, j] == kept[:1, :, j]):
            reasons.append(f"all chains constant in parameter {j}")
        else:
            reasons.append(f"non-finite value in parameter {j}")
    summary |= {
        "split_rhat": _json_list(rhat),
        "autocorr_time": _json_list(tau),
        "ess": _json_list(ess),
        "note": "; ".join(reasons) if reasons else None,
    }
    return summary
