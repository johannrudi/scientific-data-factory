---
# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

title: Sampling a posterior from the command line
author: Johann Rudi
co-authored-by: Claude Opus 5.6
date: 2026-12-26
tags:
  - mcmc
---

# Sampling a posterior from the command line

`data-factory <factory> manufacture` simulates a **synthetic observation** at known parameters and adds noise. `data-factory <factory> mcmc` then samples the posterior of the parameters given that observation, so you can compare the chain with the truth. Both commands need a factory with a likelihood, which the factory's README describes.

The samplers come with the `mcmc` extra: `pip install "scientific-data-factory[mcmc]"`.

## Step 1: Write a config file

Both commands take their settings from one TOML file instead of flags. This is a shortened version of [`fhn_mcmc_config.toml`](../../examples/fhn_mcmc_config.toml):

```toml
[spec]
nt = 1000
dt = 0.2
observation_file = "runs/fhn/fhn_observation.npy"

[manufacture]
true_prior_params = { alpha = 0.4, beta = 0.4 }
noise_level = 0.1
seed = 0

[manufacture.spec]
rtol = 1e-8
atol = 1e-10

[mcmc]
n_steps = 10000
seed = 1

[mcmc.sampler]
name = "reddemcee"
n_walkers = 16
n_temps = 4
```

- `[spec]`: settings of the factory for both commands
- `[manufacture]`: the true parameters, the noise level relative to the standard deviation of each clean observed variable, and the seed of the noise
- `[manufacture.spec]` (optional): settings for `manufacture` only, such as tighter solver tolerances
- `[mcmc]`: the number of steps and the seed of the sampler
- `[mcmc.sampler]`: `name` is `emcee`, `reddemcee`, or `pints`; the other keys depend on the sampler

## Step 2: Manufacture the observation

```sh
data-factory fhn manufacture --config fhn_mcmc_config.toml
```

This writes `observation_file`, relative to the working directory, and refuses to overwrite it. The sidecar next to it records the `sigma` of the noise. The likelihood has its own `sigma`, and matching the two is up to you.

## Step 3: Sample the posterior

```sh
data-factory fhn mcmc --config fhn_mcmc_config.toml --run-name first --save-dir runs --n-processes 8
```

This reads the observation, and fails if it is missing. It writes the arrays `fhn_mcmc_first_logpost.npy` and `fhn_mcmc_first_chain.npy` to `runs/fhn/`. A run name whose files exist is refused, so pick a new `--run-name` for each run. The chain is the same for every `--n-processes`.

Add `--dry-run` to either command to check the config first; it writes nothing.

## Learn more

- [Working with the generated files](outputs.md): shapes of the observation, `logpost`, and `chain`, and the contents of the sidecars
- [`fhn_run_mcmc.py`](../../examples/fhn_run_mcmc.py): the same posterior through the Python API, without a config file
- [`mcmc_custom_likelihood.py`](../../examples/mcmc_custom_likelihood.py): a custom likelihood
