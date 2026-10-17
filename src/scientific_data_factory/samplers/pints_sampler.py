# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Adapter of PINTS's MCMC methods to ``run_sampler``.

PINTS draws from NumPy's global state only, so a run is seeded inside
``seeded_global_numpy``. A parallel run seeds its workers from the global
state, so it gives another (still reproducible) chain than a serial run.
"""

from typing import Any

import numpy as np
import pints

from scientific_data_factory.samplers.base import (
    PintsConfig,
    SamplerResult,
    Target,
    acceptance_fraction,
    package_seeds,
    seeded_global_numpy,
)


class _PintsLogPDF(pints.LogPDF):
    """Module-level, so PINTS can pickle it into its worker processes."""

    def __init__(self, target: Target) -> None:
        """Wrap a target as a PINTS log density.

        Args:
            target: Log posterior to sample.
        """
        super().__init__()
        self._target = target

    def n_parameters(self) -> int:
        """Return the number of parameters.

        Returns:
            ``target.n_params``.
        """
        return self._target.n_params

    def __call__(self, x: np.ndarray) -> float:
        """Return the log posterior.

        Args:
            x: Parameter vector of shape ``(n_params,)``.

        Returns:
            ``target(np.asarray(x))``.
        """
        return self._target(np.asarray(x))


def run(
    target: Target,
    config: PintsConfig,
    n_steps: int,
    seed: int,
    n_processes: int,
    progress: bool,
) -> SamplerResult:
    """Run a PINTS MCMC method on a target.

    Args:
        target: Log posterior to sample.
        config: PINTS settings.
        n_steps: Number of iterations per chain.
        seed: Seed of the initial points and of NumPy's global state.
        n_processes: Number of processes; above 1, PINTS's ``set_parallel``.
        progress: Show PINTS's screen log.

    Returns:
        The result with one chain per PINTS chain.
    """
    method = getattr(pints, config.method)
    initial = target.initial_points(config.n_chains, seed)
    (s,) = package_seeds(seed, 1)
    # PINTS takes a process count or False; its inferred signature says bool
    parallel: Any = n_processes if n_processes > 1 else False
    with seeded_global_numpy(s):
        controller = pints.MCMCController(
            _PintsLogPDF(target), config.n_chains, initial, method=method
        )
        controller.set_max_iterations(n_steps)
        controller.set_log_pdf_storage(True)
        controller.set_parallel(parallel)
        controller.set_log_to_screen(progress)
        chains = controller.run()
    # transpose (n_chains, n_steps, ...) to the common (n_steps, n_chains, ...)
    chain = np.asarray(chains, dtype=np.float64).transpose(1, 0, 2)
    log_posterior = np.asarray(controller.log_pdfs(), dtype=np.float64).T
    info: dict[str, Any] = {
        "package": "pints",
        "version": pints.__version__,
        "method": config.method,
        "parallel": n_processes > 1,
    }
    initial_phase = controller.initial_phase_iterations()
    if controller.method_needs_initial_phase() and initial_phase is not None:
        info["initial_phase_iterations"] = int(initial_phase)
    return SamplerResult(
        chain=chain,
        log_posterior=log_posterior,
        acceptance=acceptance_fraction(chain),
        info=info,
    )
