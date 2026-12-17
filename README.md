<!--
SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: GPL-3.0-only
-->

# Scientific Data Factory

Generate synthetic datasets for dynamical systems and stochastic processes. The main use case is creating training and test data for inverse problems and machine learning.

## Repository layout

- `src/scientific_data_factory/`: the package and the `data-factory` command
- `src/scientific_data_factory/factories/`: the factories, one directory per model
- `docs/`: notes and plans
- `examples/`: examples and notebooks
- `tests/`: unit tests
- `AGENTS.md`: contribution guidelines for humans and AI agents

## Factories

<!-- TODO: replace table by list -->

| Factory    | Model                                                                                                  | Parameters                                                | Statistics                     |
| ---------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------- | ------------------------------ |
| `ar1`      | AR(1) autoregressive time series, `--n-vars` variables (default 1)                                     | `rho`, `sigma` (Gaussian prior)                           | none                           |
| `fhn`      | FitzHugh-Nagumo neuron spiking model                                                                   | `alpha`, `beta` (truncated Gaussian prior; `gamma` fixed) | `spike_rate`, `spike_duration` |
| `lorenz63` | Lorenz-63 system                                                                                       | `sigma`, `rho`, `beta` (truncated Gaussian prior)         | none                           |

Each of `ar1`, `fhn`, and `lorenz63` defines the splits `test` (2000 samples) and `train` (20000 samples); `--splits` replaces them, for example with `--splits check=10`.

## Quick start

```bash
uv sync                                   # install the package and dev tools
uv run data-factory                       # list the factories
uv run data-factory fhn                   # list the stages of a factory
uv run data-factory fhn all               # full pipeline (2000 test + 20000 train samples)
# small run of two splits, then finalize
uv run data-factory fhn all --splits train=20,test=20 --save-dir <tmp dir>
# small run of one split (finalize is skipped without a train split)
uv run data-factory fhn all --splits check=10 --save-dir <tmp dir>
# the states stage in 2 processes; the files are the same as with 1 process
uv run data-factory fhn all --splits check=10 --n-processes 2 --save-dir <tmp dir>
uv run data-factory fhn --help            # show all options and defaults
# manufacture a synthetic observation, then sample the posterior with emcee, reddemcee, or PINTS
uv run data-factory fhn manufacture --config examples/fhn_mcmc_config.toml
uv run data-factory fhn mcmc --config examples/fhn_mcmc_config.toml --run-name <name> --save-dir <tmp dir>
```

The `mcmc` command needs the sampler packages. `uv sync` installs them with the `dev` group; outside the development environment, run `uv sync --extra mcmc` (or `pip install "scientific-data-factory[mcmc]"`). The config file and the two commands are described below and in `docs/dev/features/2026.013__likelihood_component__1-plan.md`, with a custom likelihood in `examples/mcmc_custom_likelihood.py`; the samplers and the diagnostics in `docs/dev/features/2026.002__mcmc_sampling__3-usage.md`, whose config tables predate plan 2026.013; factories on other grids and with array parameters in `docs/dev/features/2026.005__grid_variables__2-usage.md`.

## Command line

```
data-factory                                  # lists factories
data-factory <factory>                        # lists stages, manufacture, and mcmc
data-factory <factory> <stage> [options]      # stage: params | states | stats | finalize | all
data-factory <factory> manufacture --config <file> [options]   # synthetic observation (fhn, lorenz63)
data-factory <factory> mcmc --config <file> [options]          # posterior sampling (fhn, lorenz63)
```

| Option                       | Default                           | Notes                                                                                                                                                |
| ---------------------------- | --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--split`                    | none                              | selects one of the splits, changes no data; required for `params`, `states`, `stats`; for `all`, omitted means every split; `finalize` takes none   |
| `--splits`                   | factory splits                    | replaces the splits and their sizes (distinct parameter samples), as `name=n` joined by commas, e.g. `train=200,test=50`                            |
| `--n-replicas`               | factory value (1)                 | replicas per sample; above 1 only for stochastic models (`ar1`)                                                                                      |
| `--seed`                     | factory seed (0)                  | base seed                                                                                                                                            |
| `--dtype`                    | factory value (`float32`)         | dtype of the arrays except the axis files: `float32` or `float64`                                                                                   |
| `--save-dir`                 | `generated_data`                  | base directory; files go to `<save-dir>/<factory>/`                                                                                                  |
| `--n-processes`              | 1                                 | processes of the `states` stage, or of the sampler for `mcmc`; above 1 only for `states`, `all`, and `mcmc`; the files are identical for every value |
| `--dry-run`                  | off                               | prints the config and paths, computes nothing; skips the dirty-tree check; for `manufacture`, solves once and writes nothing; for `mcmc`, checks the config and the data, samples nothing, and writes nothing |
| `--allow-dirty`              | off                               | run on a dirty git tree without the prompt of `all`, `manufacture`, and `mcmc`; the warning still prints                                                       |
| `DATA_FACTORY_ALLOW_DIRTY=1` | unset                             | same as `--allow-dirty`; only `1` counts; set it per command (`DATA_FACTORY_ALLOW_DIRTY=1 uv run data-factory …`) or per job, not in a shell profile |
| settings                     | factory value                     | one flag per setting of the spec (`--splits`, `--seed`, `--n-replicas`, `--dtype` above) and of its components (prior, maps, model, statistics, likelihood): `--nt` and `--dt` (number of time points and time step) for a model on a time grid (all four factories), `--rtol` and `--atol` (solver tolerances) for `fhn`, `fhnsg`, and `lorenz63`, `--n-vars` for `ar1`, `--observation-file` for the likelihood of `fhn` and `lorenz63` |

Stages run in order, each one loads the output of the previous one. `all` runs `params`, `states`, and `stats` for each split and then `finalize` once, only when it covered every split, so `all --split test` does not run `finalize`. `finalize` reads every split, takes no `--split`, and needs a `train` split for the scales and the validation subset: `all` skips it without one and says so, and `finalize` alone fails naming the splits.

`manufacture` and `mcmc` take their settings from a TOML config file instead of flags, and need a spec with a likelihood: `fhn` and `lorenz63` have an `AdditiveNoiseLikelihood` (AR(1) noise on every 10th time point, with a fixed `sigma` per observed state). The config has the blocks `[spec]` (settings for both commands, such as `nt`, `dt`, and `observation_file`), `[manufacture]` (`true_prior_params`, `noise_level`, `seed`) with an optional `[manufacture.spec]` (settings for `manufacture` only, such as tighter `rtol` and `atol`), and `[mcmc]` (`n_steps`, `seed`) with `[mcmc.sampler]` (`name` and the sampler's keys); see `examples/fhn_mcmc_config.toml`. `examples/fhn_run_mcmc.py` samples the same posterior through the Python API, without a config file. `manufacture` writes the likelihood's `observation_file`, relative to the working directory, and refuses to overwrite it; `mcmc` reads it and fails if it is missing. Matching the likelihood's `sigma` to the `sigma` that `manufacture` records is up to the user. `mcmc` also takes `--run-name` (default: the config file's stem) and `--save-dir`.

On a dirty git tree, single stages print a warning, and `all`, `manufacture`, and `mcmc` print the warning and ask whether to continue; without a terminal, they abort. The dirty state is also recorded in the sidecars and the manifest.

## Outputs

Files are written to `<save-dir>/<factory>/`, by default `./generated_data/<factory>/`. Names follow:

```
{name}_{split}_N{N}[_R{R}]_{datatype}_{hash}.npy
{name}_{axis}_{hash}.npy
{name}_manifest_{hash}.json
```

`datatype` is one of `prior_params` (written by the `params` stage), `states`, `stats`. `N` is the number of distinct parameter samples; `_R{R}` appears only when `R > 1` replicas are used. The hash is the first 8 hex digits of the sha256 of the file's spec view, the part of the factory spec the file depends on, which its sidecar holds under `spec_view`: for a per-split file, the spec fields its stage reads (the prior, the maps, the seed, the replicas, and the dtype for `prior_params`, plus the model for `states`, plus the statistics for `stats`) and the split's number of samples; any change of these, such as `--nt` or `--seed`, gives another name. The second form holds the points of one grid axis, `timesteps` for a time grid, shared by all splits; its view holds only the grid, and it is written for the model's grid and for each grid of an array parameter of the prior. The manifest's view is every spec field except the likelihood, which no stage reads. Examples:

- `fhn_train_N20000_prior_params_39bd75bb.npy`
- `fhn_train_N20000_states_e2476e5d.npy`
- `fhn_timesteps_94b23bf9.npy`
- `fhn_train_N20000_stats_8206410d.npy`
- `fhn_manifest_c387a8fe.json`
- `ar1_train_N2000_R10_states_6d3d402b.npy`

`manufacture` and `mcmc` write other names:

```
{observation_file}                     # e.g. runs/fhn/fhn_observation.npy, from the config
{observation_file stem}_{axis}.npy     # the points of each observed axis, next to it
{name}_mcmc_{run_name}_{datatype}.npy  # datatype: logpost | chain, in <save-dir>/<factory>/
```

Shapes, with `rows = n_samples * n_replicas`:

- `prior_params`: `(rows, flat_size)`, the values of the prior's parameters concatenated, each array parameter flattened in C order (`flat_size` is the number of the prior's parameters when all are scalars); the spec's `prior_to_model_maps` map them to the model params, which are not stored, and the model's other parameters keep their defaults
- `states`: `(rows, n_state_vars, n_points)`, the grid points flattened in C order (`n_points = nt` for a time grid)
- `stats`: `(rows, n_stats)`
- axis files such as `timesteps`: `(n_axis_points,)`, float64
- observation: `(1, n_obs_vars, n_obs_points)`, float64, the observed grid points flattened in C order
- `logpost`: `(n_steps, n_chains)`, float32; `chain`: `(n_steps, n_chains, flat_size)`, float32, in the layout of `prior_params`

Arrays are float32, or float64 with `--dtype float64`, except the axis files and the observation. The sidecar's `artifact.columns` lists the record `{"name", "grid"}` of each parameter, state variable, or statistic; a column's shape is its grid's number of points per axis (`n` of a uniform axis, else the length of `points`), and a scalar has a grid without axes; see `docs/dev/features/2026.005__grid_variables__2-usage.md`. The same factory, split, and spec view give the same files, for any `--n-processes`.

Besides the arrays, each `.npy` has a JSON sidecar, and `finalize` writes one manifest per spec with the subsets, scales, and index sets; to use the data you only need the manifest (snippet below).

- Sidecars: every `.npy` has a `.json` with the same name, with `kind` (`scientific-data-factory/artifact`), `schema_version` (1), and the blocks:
  - `artifact`: the file name, sha256, format, shape, dtype, columns, and a dataset summary (`mean`, `std`, `min`, `max`, `count_nan` per column or state variable; `count_nan` counts non-finite values; `null` for an axis file)
  - `activity`: the stage, command, start time, duration, software and git state, and, for a per-split file, the observation, and the MCMC files, the seed and the inputs with their sha256 (a loaded parameter file with its absolute path; for the MCMC files, the observation and its axis files)
  - `spec_view`: `{scope, split, fields}`, the spec fields the file depends on, each as its record (e.g. the prior, the list of `prior_to_model_maps`, and the model with its grid); `scope` is the stage, `posterior` for the observation and the MCMC files (`factory.POSTERIOR_FIELDS`: the name, the prior, the maps, `accept`, the model, and the likelihood), or `null` for an axis file
  - `spec_view_sha256`: the sha256 of `spec_view` as compact JSON with sorted keys; its first 8 hex digits end the file name of a stage or axis file
  - `manufacture` (the observation only): the config file with its sha256 and content, `true_prior_params`, `noise_level`, and the `sigma` per observed state
  - `mcmc` (the MCMC files only): the config file with its sha256 and content, the run name, the sampler, and `n_steps`

  `states`, `stats`, and `finalize` refuse inputs whose file sha256 or recorded view does not match, naming the differing view keys.
- Manifest: `{name}_manifest_{hash}.json`, written by `finalize`, for example `fhn_manifest_c387a8fe.json`. Its top-level keys:
  - `kind` (`scientific-data-factory/manifest`) and `schema_version` (1)
  - `activity`: the stage, command, start time, duration, and software and git state
  - `spec_view` and `spec_view_sha256`: the spec fields of every stage, with the splits, seed, replicas, dtype, and settings
  - `artifacts`: file name and sha256 per split and datatype (`prior_params`, `states`, `stats`), and under `axes` a list of `{axis, file, sha256}`
  - `subsets`: sample and row ranges per subset
  - `scales`: scaling per datatype (`prior_params`, `states`, `stats`)
  - `index_sets`: index sets per subset
- Subsets: `train` and `validation` split the samples of the `train` split: `validation` takes the last 20% by default (`validation_fraction` of the factory spec) and `train` the rest, with all replicas of a sample in the same subset; every other split is one subset of its own.
- Scales: computed from the `train` subset only, per datatype, with `x_scaled = (x + add) * mult`, one `add` and `mult` per parameter, state variable, or statistic, pooled over its elements. Columns without spread have `constant = true` and `mult = 1`.
- Index sets: per subset, chosen by the factory. `ar1`, `fhn`, and `lorenz63` give `representative`, the samples nearest to target parameters: points on shells of the Gaussian prior for `ar1` and `lorenz63`, a scaled grid in `(alpha, beta)` for `fhn` (see the README in each factory's directory).

Read the files, subsets, scales, and index sets from the manifest:

```python
import json
from pathlib import Path

import numpy as np

files = Path("generated_data/fhn")
manifest = json.loads((files / "fhn_manifest_c387a8fe.json").read_text())
prior_params = np.load(files / manifest["artifacts"]["train"]["prior_params"]["file"])
lo, hi = manifest["subsets"]["validation"]["rows"]
prior_params_val = prior_params[lo:hi]
s = manifest["scales"]["prior_params"]
prior_params_val_scaled = (prior_params_val + np.array(s["add"])) * np.array(s["mult"])
rep = manifest["index_sets"]["validation"]["representative"]["rows"]  # absolute rows

# with replicas, the same fields are row ranges and absolute rows; to group replicas, reshape
# (the manifest of ar1 all --n-vars 2 --n-replicas 10 --splits train=2000,test=200)
files = Path("generated_data/ar1")
manifest = json.loads((files / "ar1_manifest_5e9adb09.json").read_text())
R = manifest["spec_view"]["fields"]["n_replicas"]
state = np.load(files / manifest["artifacts"]["train"]["states"]["file"])
state_by_sample = state.reshape(-1, R, *state.shape[1:])  # (n_samples, R, n_vars, nt)
```

`finalize` can be rerun alone without regenerating the arrays, with the same options as the run that wrote them (`--splits`, `--n-replicas`, `--seed`, `--dtype`, settings such as `--nt`/`--dt`, `--save-dir`). Each stage's view holds only the spec fields its output depends on (see `factory.STAGE_FIELDS`), with the settings applied, so changing the selector, validation fraction, or scaling needs only a `finalize` rerun, and changing the statistics only `stats` and `finalize`. Since every name carries the hash of its view, a check run with other splits or settings writes other files and leaves the real ones in place.

---

## Development

### Set up a development environment

Obtain a clone of the [Scientific Data Factory git repository]. This project is managed with [uv]. The development dependencies are declared as a *dependency group*, so they are installed by `uv` instead of `pip`:

```sh
uv sync
```

### Commands for development

This creates `.venv` from the pinned versions in `uv.lock` and installs the default `dev` group, which covers formatting, linting, and testing.


See `AGENTS.md` for the checks to run after changing code. All make targets run their tools through `uv run`; `make help` lists them:

- `make format`: run `isort` and `black` on `src/scientific_data_factory/`, `tests/`, `benchmarks/`, and `examples/`
- `make format-check`: check `isort` and `black` formatting without modifying files
- `make lint`: run `basedpyright` on the same directories
- `make compile`: run `python -m compileall -q` on the same directories
- `make license-check`: check the SPDX copyright and license headers with `reuse lint`
- `make test`: run `pytest`
- `make testq`: run `pytest --quiet`
- `make testv`: run `pytest --verbose`
- `make testvv`: run `pytest --verbose --capture=no`
- `make bench`: run the benchmarks in `benchmarks/`

Select tests with `TESTS="<files or node ids>"` and pass extra `pytest` options with `PYTEST_FLAGS`, for example `make test TESTS=tests/test_grids.py PYTEST_FLAGS=-x`.

### Building a distribution

```sh
make build
```

### Style

This project uses the conventions of the [Google Python Style Guide].

<!--
---

## Releases

TODO

---

## Citing

TODO
-->

---

## License

Licensed under the [GPL-3.0-only](LICENSE). Images are licensed under CC-BY-4.0. Examples adapted from other projects keep the license of their source. The license texts are in [`LICENSES/`](LICENSES/).

Every file carries its copyright and license as an SPDX header, a `.license` file, or an entry in `REUSE.toml`, following the [REUSE specification].

<!-- REFERENCES -->

[Google Python Style Guide]: https://google.github.io/styleguide/pyguide.html
[REUSE specification]: https://reuse.software/spec/
[Scientific Data Factory git repository]: https://github.com/johannrudi/scientific-data-factory/
[uv]: https://docs.astral.sh/uv/
