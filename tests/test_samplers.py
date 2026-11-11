# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the sampler configs, ``run_sampler``, and the three adapters."""

import json
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import reddemcee

from helpers import GaussianTarget
from scientific_data_factory.diagnostics import effective_sample_size
from scientific_data_factory.samplers import reddemcee_sampler
from scientific_data_factory.samplers.base import (
    SAMPLER_CONFIGS,
    EmceeConfig,
    PintsConfig,
    ReddemceeConfig,
    SamplerConfig,
    SamplerResult,
    acceptance_fraction,
    package_seeds,
    run_sampler,
    seeded_global_numpy,
)

TARGET = GaussianTarget()

# ship gate budgets of plan 2026.002-M2, section 5.2
SHIP_GATE: dict[str, tuple[SamplerConfig, int]] = {
    "emcee": (EmceeConfig(n_walkers=32, move="de"), 2000),
    "reddemcee": (ReddemceeConfig(n_walkers=32, n_temps=4, steps_per_sweep=1), 2000),
    "pints": (PintsConfig(method="HaarioBardenetACMC", n_chains=4), 8000),
}

# small budgets for the other tests
SMALL: dict[str, tuple[SamplerConfig, int]] = {
    "emcee": (EmceeConfig(n_walkers=4), 100),
    "reddemcee": (ReddemceeConfig(n_walkers=4, n_temps=2), 100),
    "pints": (PintsConfig(method="HaarioBardenetACMC", n_chains=2), 200),
}
PACKAGES = list(SMALL)


class RecordingPTSampler(reddemcee.PTSampler):
    """reddemcee's sampler recording its log densities and its random streams.

    Attributes:
        records: One dict per instance, with the ``log_like`` and ``log_prior``
            arguments, the ``sampler`` itself, and, once sampling starts, the
            ``move_state`` of the stream the moves draw from and the
            ``global_state`` of NumPy.
    """

    records: list[dict[str, Any]] = []

    def __init__(
        self,
        nwalkers: int,
        ndim: int,
        log_like: Callable[..., float],
        log_prior: Callable[..., float],
        **kwargs: Any,
    ) -> None:
        """Record the log densities and build the sampler.

        Args:
            nwalkers: Number of walkers per temperature.
            ndim: Number of parameters.
            log_like: Log-likelihood.
            log_prior: Log prior.
            **kwargs: Further arguments of ``PTSampler``.
        """
        self.record: dict[str, Any] = {
            "log_like": log_like,
            "log_prior": log_prior,
            "sampler": self,
        }
        RecordingPTSampler.records.append(self.record)
        super().__init__(nwalkers, ndim, log_like, log_prior, **kwargs)

    def _create_model(self, map_fn: Callable[..., Any]) -> Any:
        """Record the move stream and the global state, then build the model.

        Args:
            map_fn: Map function of the sampler.

        Returns:
            The model of ``PTSampler._create_model``.
        """
        model = super()._create_model(map_fn)
        self.record["move_state"] = model.random.get_state()
        self.record["global_state"] = np.random.get_state()
        return model


def hot_betas(self: reddemcee.PTSampler, **kwargs: Any) -> np.ndarray:
    """Return a ladder history whose first row ends at ``beta = 0.5``.

    Args:
        self: The sampler.
        **kwargs: Ignored arguments of ``get_betas``.

    Returns:
        Betas of shape ``(2, 2)``, ``(n_temps, n_sweeps)``.
    """
    return np.array([[1.0, 0.5], [0.1, 0.2]])


def first_draws(state: Any) -> np.ndarray:
    """Return the first 5 uniform draws of a ``RandomState`` state.

    Args:
        state: State tuple of ``RandomState.get_state``.

    Returns:
        Five draws in ``[0, 1)``.
    """
    rs = np.random.RandomState()
    rs.set_state(state)
    return rs.uniform(size=5)


def assert_same_state(a: Any, b: Any) -> None:
    """Assert that two ``RandomState`` states have the same keys and position.

    Args:
        a: First state tuple.
        b: Second state tuple.
    """
    np.testing.assert_array_equal(a[1], b[1])
    assert a[2] == b[2]


def run_small(package: str, seed: int = 0, n_processes: int = 1) -> SamplerResult:
    """Run a package with its small budget on the Gaussian target.

    Args:
        package: ``"emcee"``, ``"reddemcee"``, or ``"pints"``.
        seed: Seed of the run.
        n_processes: Number of processes.

    Returns:
        The result of ``run_sampler`` with ``progress=False``.
    """
    config, n_steps = SMALL[package]
    return run_sampler(
        TARGET, config, n_steps, seed=seed, n_processes=n_processes, progress=False
    )


def assert_same_result(a: SamplerResult, b: SamplerResult) -> None:
    """Assert that two results are identical.

    Args:
        a: First result.
        b: Second result.
    """
    np.testing.assert_array_equal(a.chain, b.chain)
    np.testing.assert_array_equal(a.log_posterior, b.log_posterior)
    np.testing.assert_array_equal(a.acceptance, b.acceptance)


@pytest.mark.parametrize("package", list(SHIP_GATE))
def test_sampler_recovers_gaussian_target(package: str) -> None:
    """The kept half recovers the Gaussian's mean and covariance with ESS >= 1000."""
    config, n_steps = SHIP_GATE[package]
    result = run_sampler(TARGET, config, n_steps, seed=0, n_processes=1, progress=False)
    kept = result.chain[n_steps // 2 :]
    samples = kept.reshape(-1, 2)
    mean_error = np.abs(samples.mean(axis=0) - np.array(TARGET.mean)) / np.array(
        TARGET.sd
    )
    cov_error = np.abs(np.cov(samples, rowvar=False) - TARGET.cov) / np.abs(TARGET.cov)
    assert np.all(mean_error <= 0.1)
    assert np.all(cov_error <= 0.1)
    assert effective_sample_size(kept).min() >= 1000


@pytest.mark.parametrize("package", PACKAGES)
def test_same_seed_gives_identical_result(package: str) -> None:
    """Two runs with the same seed give identical results."""
    a = run_small(package, seed=3)
    b = run_small(package, seed=3)
    assert_same_result(a, b)
    assert dict(a.info) == dict(b.info)


@pytest.mark.parametrize("package", PACKAGES)
def test_other_seed_gives_other_result(package: str) -> None:
    """Another seed gives another chain."""
    a = run_small(package, seed=3)
    b = run_small(package, seed=4)
    assert not np.array_equal(a.chain, b.chain)


@pytest.mark.parametrize("package", ["emcee", "reddemcee"])
def test_pool_equals_serial(package: str) -> None:
    """A spawned pool of 2 processes gives exactly the serial result."""
    assert_same_result(run_small(package, n_processes=2), run_small(package))


def test_pints_parallel_is_reproducible() -> None:
    """Two parallel PINTS runs give identical results."""
    a = run_small("pints", n_processes=2)
    b = run_small("pints", n_processes=2)
    assert_same_result(a, b)
    assert a.info["parallel"] is True


@pytest.mark.parametrize("package", ["reddemcee", "pints"])
def test_global_numpy_state_is_restored(package: str) -> None:
    """A run leaves ``np.random``'s global state unchanged."""
    np.random.seed(123)
    before = np.random.get_state(legacy=False)
    run_small(package)
    after = np.random.get_state(legacy=False)
    np.testing.assert_equal(after, before)


@pytest.mark.parametrize("package", PACKAGES)
def test_result_layout(package: str) -> None:
    """The result has the common shapes, finite float64 values, and JSON info."""
    config, n_steps = SMALL[package]
    if isinstance(config, PintsConfig):
        n_chains = config.n_chains
    else:
        assert isinstance(config, EmceeConfig | ReddemceeConfig)
        n_chains = config.n_walkers
    result = run_small(package)
    assert result.chain.shape == (n_steps, n_chains, 2)
    assert result.log_posterior.shape == (n_steps, n_chains)
    assert result.acceptance.shape == (n_chains,)
    for array in (result.chain, result.log_posterior, result.acceptance):
        assert array.dtype == np.float64
        assert np.all(np.isfinite(array))
    json.dumps(dict(result.info), allow_nan=False)
    assert result.info["package"] == package
    assert isinstance(result.info["version"], str)


@pytest.mark.parametrize("package", PACKAGES)
def test_progress_false_is_quiet(
    package: str, capfd: pytest.CaptureFixture[str]
) -> None:
    """With ``progress=False`` a run writes nothing to stdout or stderr."""
    # capfd also replaces sys.stdout and sys.stderr, so it covers capsys
    capfd.readouterr()
    run_small(package)
    out, err = capfd.readouterr()
    assert out == ""
    assert err == ""


def test_reddemcee_keeps_cold_chain() -> None:
    """The stored log posterior equals the target at every step, as only at beta = 1."""
    result = run_small("reddemcee")
    values = np.array(
        [[TARGET(theta) for theta in step] for step in result.chain], dtype=np.float64
    )
    np.testing.assert_allclose(result.log_posterior, values, rtol=1e-12, atol=1e-12)
    assert result.info["betas"][0] == 1.0


def test_reddemcee_acceptance_excludes_swaps(monkeypatch: pytest.MonkeyPatch) -> None:
    """The acceptance is reddemcee's cold rate; the move fraction adds swaps."""
    monkeypatch.setattr(RecordingPTSampler, "records", [])
    monkeypatch.setattr(reddemcee_sampler.reddemcee, "PTSampler", RecordingPTSampler)
    result = run_small("reddemcee")
    (record,) = RecordingPTSampler.records
    _, n_steps = SMALL["reddemcee"]
    np.testing.assert_array_equal(
        result.acceptance, record["sampler"].backend.accepted[0] / n_steps
    )
    move_fraction = np.array(result.info["move_fraction"])
    assert move_fraction.shape == result.acceptance.shape
    assert move_fraction.mean() > result.acceptance.mean()


@pytest.mark.parametrize("package", ["emcee", "pints"])
def test_acceptance_is_package_rate(package: str) -> None:
    """Without swaps, the package's rate counts the steps from the start that moved."""
    config, n_steps = SMALL[package]
    result = run_small(package, seed=2)
    chain = result.chain
    if isinstance(config, EmceeConfig):
        # emcee's chain starts after the first step from the starting points
        start = TARGET.initial_points(config.n_walkers, 2)
        chain = np.concatenate([start[None], chain])
    moved = np.any(chain[1:] != chain[:-1], axis=2).sum(axis=0)
    np.testing.assert_allclose(result.acceptance, moved / n_steps, rtol=1e-12)


def test_pints_without_rate_counts_moves() -> None:
    """A PINTS method without an acceptance rate reports the chain's moves."""
    config = PintsConfig(method="PopulationMCMC", n_chains=2)
    result = run_sampler(TARGET, config, 50, seed=0, progress=False)
    np.testing.assert_array_equal(result.acceptance, acceptance_fraction(result.chain))


def test_package_seeds_are_distinct_and_reproducible() -> None:
    """``package_seeds`` gives distinct, reproducible seeds, stable first entry."""
    pair = package_seeds(7, 2)
    assert len(pair) == 2
    assert pair[0] != pair[1]
    assert package_seeds(7, 2) == pair
    assert package_seeds(7, 1) == (pair[0],)
    assert package_seeds(8, 2) != pair
    with pytest.raises(ValueError, match="n must be at least 1"):
        package_seeds(7, 0)


def test_reddemcee_streams_differ(monkeypatch: pytest.MonkeyPatch) -> None:
    """The streams reddemcee's moves and swaps draw from are seeded differently."""
    monkeypatch.setattr(RecordingPTSampler, "records", [])
    monkeypatch.setattr(reddemcee_sampler.reddemcee, "PTSampler", RecordingPTSampler)
    run_small("reddemcee", seed=5)
    (record,) = RecordingPTSampler.records
    s_moves, s_global = package_seeds(5, 2)
    assert_same_state(record["move_state"], np.random.RandomState(s_moves).get_state())
    assert_same_state(
        record["global_state"], np.random.RandomState(s_global).get_state()
    )
    moves_draws = first_draws(record["move_state"])
    global_draws = first_draws(record["global_state"])
    assert not np.any(moves_draws == global_draws)


def test_reddemcee_gets_likelihood_and_prior(monkeypatch: pytest.MonkeyPatch) -> None:
    """reddemcee's ``log_like`` and ``log_prior`` get the target's own functions."""
    monkeypatch.setattr(RecordingPTSampler, "records", [])
    monkeypatch.setattr(reddemcee_sampler.reddemcee, "PTSampler", RecordingPTSampler)
    run_small("reddemcee")
    (record,) = RecordingPTSampler.records
    assert record["log_like"] == TARGET.log_likelihood
    assert record["log_prior"] == TARGET.log_prior


def test_seeded_global_numpy_restores_on_error() -> None:
    """``seeded_global_numpy`` restores the global state when its body raises."""
    np.random.seed(321)
    before = np.random.get_state()
    with pytest.raises(RuntimeError, match="inside"):
        with seeded_global_numpy(1):
            np.random.uniform(size=3)
            raise RuntimeError("inside")
    assert_same_state(np.random.get_state(), before)


def test_reddemcee_rejects_hot_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ladder whose index 0 does not end at ``beta = 1`` raises ``RuntimeError``."""
    monkeypatch.setattr(reddemcee.PTSampler, "get_betas", hot_betas)
    with pytest.raises(RuntimeError, match="not the cold chain"):
        run_small("reddemcee")


def test_invalid_configs_raise() -> None:
    """Unknown names, small counts, and mismatched dimensions or steps raise."""
    with pytest.raises(ValueError, match="unknown move 'walk'"):
        EmceeConfig(move="walk")
    with pytest.raises(ValueError, match="'NoSuchMCMC'"):
        PintsConfig(method="NoSuchMCMC")
    with pytest.raises(ValueError, match="'SliceRankShrinkingMCMC'"):
        PintsConfig(method="SliceRankShrinkingMCMC")
    with pytest.raises(ValueError, match="n_walkers must be at least 2, got 1"):
        EmceeConfig(n_walkers=1)
    with pytest.raises(ValueError, match="n_walkers must be at least 2, got 1"):
        ReddemceeConfig(n_walkers=1)
    with pytest.raises(ValueError, match="n_temps must be at least 2, got 1"):
        ReddemceeConfig(n_temps=1)
    with pytest.raises(ValueError, match="steps_per_sweep must be at least 1, got 0"):
        ReddemceeConfig(steps_per_sweep=0)
    with pytest.raises(ValueError, match="n_chains must be at least 1, got 0"):
        PintsConfig(n_chains=0)
    with pytest.raises(
        ValueError, match="sampled values, 2 \\* 2 = 4, for emcee; got 3"
    ):
        run_sampler(TARGET, EmceeConfig(n_walkers=3), 10, seed=0, progress=False)
    with pytest.raises(ValueError, match="not a multiple of steps_per_sweep 3"):
        run_sampler(
            TARGET, ReddemceeConfig(steps_per_sweep=3), 10, seed=0, progress=False
        )
    with pytest.raises(ValueError, match="n_steps must be at least 1, got 0"):
        run_sampler(TARGET, EmceeConfig(), 0, seed=0, progress=False)
    with pytest.raises(ValueError, match="n_processes must be at least 1, got 0"):
        run_sampler(TARGET, EmceeConfig(), 10, seed=0, n_processes=0, progress=False)


def test_configs_name_their_package() -> None:
    """The registry keys are the packages, and a non-config is rejected."""
    assert list(SAMPLER_CONFIGS) == ["emcee", "reddemcee", "pints"]
    for package, cls in SAMPLER_CONFIGS.items():
        assert cls.package == package
        assert issubclass(cls, SamplerConfig)
    with pytest.raises(TypeError, match="unknown sampler config dict"):
        run_sampler(
            TARGET, {"n_walkers": 4}, 10, seed=0, progress=False  # pyright: ignore
        )


def test_missing_package_names_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing package raises ``ImportError`` naming the extra."""
    monkeypatch.setitem(sys.modules, "emcee", None)
    with pytest.raises(ImportError) as excinfo:
        run_sampler(TARGET, EmceeConfig(), 10, seed=0, progress=False)
    message = str(excinfo.value)
    assert "emcee" in message
    assert "uv sync --extra mcmc" in message
    assert "pip install scientific-data-factory[mcmc]" in message


def test_acceptance_fraction_counts_moves() -> None:
    """The acceptance fraction counts the steps in which any coordinate changed."""
    chain = np.zeros((5, 3, 2))
    # chain 0 never moves, chain 1 moves in every step, chain 2 in one coordinate twice
    chain[:, 1, 0] = np.arange(5)
    chain[2:, 2, 1] = 1.0
    chain[4:, 2, 1] = 2.0
    np.testing.assert_array_equal(acceptance_fraction(chain), [0.0, 1.0, 0.5])
    assert acceptance_fraction(chain).dtype == np.float64
