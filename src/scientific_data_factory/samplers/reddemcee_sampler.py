# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Adapter of reddemcee's parallel tempering sampler to ``run_sampler``.

reddemcee draws its moves from the private ``sampler._random`` and its
temperature swaps from NumPy's global state, so both streams are seeded, with
two seeds from ``package_seeds``. Only the cold chain, at ``beta = 1``, is
returned.
"""

import numpy as np
import reddemcee

from scientific_data_factory.pool import process_pool
from scientific_data_factory.samplers.base import (
    ReddemceeConfig,
    SamplerResult,
    Target,
    acceptance_fraction,
    package_seeds,
    seeded_global_numpy,
)


def run(
    target: Target,
    config: ReddemceeConfig,
    n_steps: int,
    seed: int,
    n_processes: int,
    progress: bool,
) -> SamplerResult:
    """Run reddemcee's parallel tempering sampler on a target.

    Args:
        target: Log posterior to sample; its prior and likelihood are passed
            separately.
        config: reddemcee settings, already validated against ``n_steps``.
        n_steps: Number of steps per walker, a multiple of ``steps_per_sweep``.
        seed: Seed of the initial points and of the sampler's random draws.
        n_processes: Number of processes; above 1, a spawned process pool.
        progress: Show reddemcee's progress bar.

    Returns:
        The result of the cold chain, with one chain per walker.

    Raises:
        RuntimeError: If index 0 of the temperature ladder is not ``beta = 1``.
    """
    d = target.n_params
    n_temps, n_walkers = config.n_temps, config.n_walkers
    n_sweeps = n_steps // config.steps_per_sweep
    initial = target.initial_points(n_temps * n_walkers, seed)
    s_moves, s_global = package_seeds(seed, 2)
    with process_pool(n_processes) as pool, seeded_global_numpy(s_global):
        sampler = reddemcee.PTSampler(
            n_walkers,
            d,
            target.log_likelihood,
            target.log_prior,
            ntemps=n_temps,
            pool=pool,
        )
        # seed the private move stream, PTSampler has no public setter
        sampler._random = np.random.RandomState(s_moves)
        sampler.run_mcmc(
            initial.reshape(n_temps, n_walkers, d),
            nsweeps=n_sweeps,
            nsteps=config.steps_per_sweep,
            progress=progress,
        )
    betas = np.asarray(sampler.get_betas(), dtype=np.float64)[:, -1]
    if betas[0] != 1.0:
        raise RuntimeError(
            f"reddemcee's temperature ladder starts at beta {betas[0]}, not 1; "
            "index 0 is not the cold chain"
        )
    chain = np.asarray(sampler.get_chain()[0], dtype=np.float64)
    log_posterior = np.asarray(sampler.get_log_prob()[0], dtype=np.float64)
    swap_acceptance = np.asarray(sampler.get_tsw(), dtype=np.float64).mean(axis=0)
    info = {
        "package": "reddemcee",
        "version": reddemcee.__version__,
        "n_temps": n_temps,
        "steps_per_sweep": config.steps_per_sweep,
        "betas": [float(b) for b in betas],
        "swap_acceptance": [float(a) for a in swap_acceptance],
    }
    return SamplerResult(
        chain=chain,
        log_posterior=log_posterior,
        acceptance=acceptance_fraction(chain),
        info=info,
    )
