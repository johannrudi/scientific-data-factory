# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Adapter of emcee's ensemble sampler to ``run_sampler``."""

import emcee
import numpy as np

from scientific_data_factory.pool import process_pool
from scientific_data_factory.samplers.base import (
    EmceeConfig,
    SamplerResult,
    Target,
    package_seeds,
)

_MOVES = {
    "de": emcee.moves.DEMove,
    "stretch": emcee.moves.StretchMove,
    "desnooker": emcee.moves.DESnookerMove,
}


def run(
    target: Target,
    config: EmceeConfig,
    n_steps: int,
    seed: int,
    n_processes: int,
    progress: bool,
) -> SamplerResult:
    """Run emcee's ensemble sampler on a target.

    Args:
        target: Log posterior to sample.
        config: emcee settings, already validated against the target.
        n_steps: Number of steps per walker.
        seed: Seed of the initial points and of the sampler's random state.
        n_processes: Number of processes; above 1, a spawned process pool.
        progress: Show emcee's progress bar.

    Returns:
        The result with one chain per walker; the pool gives the serial chain.
        Its ``acceptance`` is emcee's ``acceptance_fraction``: the fraction of
        the ``n_steps`` proposals of each walker that were accepted. Its
        ``info`` holds:

        - ``package``: ``"emcee"``.
        - ``version``: Version of emcee.
        - ``move``: Name of the move, one of ``EMCEE_MOVES``.
    """
    d = target.n_sampled_params
    initial = target.initial_points(config.n_walkers, seed)
    (s,) = package_seeds(seed, 1)
    with process_pool(n_processes) as pool:
        sampler = emcee.EnsembleSampler(
            config.n_walkers, d, target, pool=pool, moves=_MOVES[config.move]()
        )
        sampler.random_state = np.random.RandomState(s).get_state()
        sampler.run_mcmc(initial, n_steps, progress=progress)
    chain = np.asarray(sampler.get_chain(), dtype=np.float64)
    log_posterior = np.asarray(sampler.get_log_prob(), dtype=np.float64)
    info = {"package": "emcee", "version": emcee.__version__, "move": config.move}
    return SamplerResult(
        chain=chain,
        log_posterior=log_posterior,
        acceptance=np.asarray(sampler.acceptance_fraction, dtype=np.float64),
        info=info,
    )
