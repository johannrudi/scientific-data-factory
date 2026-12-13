# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""MCMC sampling using the FHN spec and the Emcee sampler for MCMC.

- the FHN model uses the defaul spec
- the noise model is AR1
- the observation operator takes only the first state variable, with stride=10 in time
- the observational data is manufactured from a "true" parameter
- the MCMC sampler, Emcee uses differential evolution move (`DEMove`)

Run from the root directory:

    uv run python examples/mcmc_sampling_fhn.py
"""

import numpy as np

from scientific_data_factory.diagnostics import summarize
from scientific_data_factory.factories.fhn.factory import SPEC as FHN_SPEC
from scientific_data_factory.noise import AR1Noise
from scientific_data_factory.posterior import (
    LogPosterior,
    ObservationOperator,
    manufacture_observation,
)
from scientific_data_factory.samplers.base import EmceeConfig, run_sampler

FHN_TRUE_SAMPLED_PARAMS = np.array([0.4, 0.4])
MCMC_N_STEPS = 200
MCMC_DISCARD = 100

if __name__ == "__main__":
    # set up spec, observation operator, and noise
    spec = FHN_SPEC
    observation_operator = ObservationOperator(
        state_names=("x",), strides=(("timesteps", 10),)
    )
    noise = AR1Noise(noise_level=0.05, rho=0.7)

    # manufacture observational data
    true_sampled_params = FHN_TRUE_SAMPLED_PARAMS
    obs = manufacture_observation(
        spec, observation_operator, noise, true_sampled_params, seed=0
    )

    # create the log-posterior
    log_post = LogPosterior(spec, observation_operator, noise, obs)
    print("Log-posterior parameters:")
    print(" ", [v.name for v in log_post.parameters])
    print(f"Log-posterior at the true sampled params {true_sampled_params}:")
    print(" ", log_post(true_sampled_params))

    # run the MCMC sampler with multiple walkers and parallel proccesses
    result = run_sampler(
        log_post,
        EmceeConfig(n_walkers=16, move="de"),
        n_steps=MCMC_N_STEPS,
        seed=1,
        n_processes=4,
    )

    # get the MCMC chain
    chain = result.chain[MCMC_DISCARD:].reshape(-1, len(true_sampled_params))

    # print the results: mean, std, and summary
    print(f"MCMC mean and std (discard={MCMC_DISCARD}):")
    print(" ", chain.mean(axis=0), chain.std(axis=0), true_sampled_params)
    print(f"MCMC summary (discard={MCMC_DISCARD}):")
    print(" ", summarize(result.chain, discard=MCMC_DISCARD))
