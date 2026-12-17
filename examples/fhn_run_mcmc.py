# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""MCMC sampling of the FHN spec through the Python API, without a config file.

- the FHN model and prior come from the packaged spec
- the likelihood observes the first state variable, with stride 10 in time,
  under AR(1) noise
- the observational data is manufactured from "true" prior params and saved
  in a temporary directory, from which the likelihood reads it
- the likelihood's sigma is set to the manufactured one
- the Emcee sampler uses the differential evolution move (`DEMove`); the
  chain stays in memory

For the command line with a config file, see `examples/fhn_mcmc_config.toml`.

Run from the root directory:

    uv run python examples/fhn_run_mcmc.py
"""

import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from scientific_data_factory.diagnostics import summarize
from scientific_data_factory.factories.fhn.factory import SPEC as FHN_SPEC
from scientific_data_factory.likelihoods import (
    AdditiveNoiseLikelihood,
    ObservationOperator,
)
from scientific_data_factory.manufacture import manufacture_observation
from scientific_data_factory.noise import AR1Noise
from scientific_data_factory.posterior import LogPosterior
from scientific_data_factory.samplers.base import EmceeConfig, run_sampler

FHN_TRUE_PRIOR_PARAMS = np.array([0.4, 0.4])
NOISE_LEVEL = 0.05
MCMC_N_STEPS = 200
MCMC_DISCARD = 100

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp_dir:
        # set up the likelihood: observation operator, noise, and data file
        likelihood = AdditiveNoiseLikelihood(
            ObservationOperator(state_names=("x",), strides=(("timesteps", 10),)),
            AR1Noise(rho=0.7),
            sigma={"x": 1.0},  # replaced by the manufactured sigma below
            observation_file=str(Path(tmp_dir) / "fhn_observation.npy"),
        )
        spec = replace(FHN_SPEC, likelihood=likelihood)

        # manufacture observational data and save it for the likelihood
        true_prior_params = FHN_TRUE_PRIOR_PARAMS
        obs = manufacture_observation(spec, true_prior_params, NOISE_LEVEL, seed=0)
        np.save(likelihood.observation_path, obs.data[None])
        likelihood = replace(likelihood, sigma={"x": float(obs.sigma[0])})
        spec = replace(spec, likelihood=likelihood)
        print(f"Manufactured sigma: {likelihood.sigma}")

        # create the log-posterior
        log_post = LogPosterior(spec)
        print("Log-posterior parameters:")
        print(" ", [v.name for v in log_post.parameters])
        print(f"Log-posterior at the true prior params {true_prior_params}:")
        print(" ", log_post(true_prior_params))

        # run the MCMC sampler with multiple walkers and parallel processes
        result = run_sampler(
            log_post,
            EmceeConfig(n_walkers=16, move="de"),
            n_steps=MCMC_N_STEPS,
            seed=1,
            n_processes=4,
        )

    # get the MCMC chain
    chain = result.chain[MCMC_DISCARD:].reshape(-1, len(true_prior_params))

    # print the results: mean, std, and summary
    print(f"MCMC mean and std (discard={MCMC_DISCARD}):")
    print(" ", chain.mean(axis=0), chain.std(axis=0), true_prior_params)
    print(f"MCMC summary (discard={MCMC_DISCARD}):")
    print(" ", summarize(result.chain, discard=MCMC_DISCARD))
