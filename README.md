<!--
SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: GPL-3.0-only
-->

# Scientific Data Factory

<!-- NOTE: shields.io badges work *only* with public repos -->
[![CI](https://img.shields.io/github/actions/workflow/status/johannrudi/scientific-data-factory/ci.yml?style=for-the-badge&label=CI)](https://github.com/johannrudi/scientific-data-factory/actions/workflows/ci.yml)

Generate datasets from scientific simulations with reproducibility and provenance metadata. The primary use case that motivated creating this package is generation of training and testing data for machine learning. Packaged simulators create data for inverse problems with dynamical systems and stochastic processes (with the `data-factory` CLI command).

## Installing the `scientific-data-factory`

```sh
# if using uv for package management
uv add scientific-data-factory

# if using pip for package management
pip install scientific-data-factory
```

If you intend to use the Markov Chain Monte Carlo sampler features:

```sh
# if using uv for package management
uv add "scientific-data-factory[mcmc]"

# if using pip for package management
pip install "scientific-data-factory[mcmc]"
```

## Quick start

The `data-factory` CLI command is available after installation. In a project managed with uv, prefix the commands with `uv run`, or activate the virtual environment first. Show all options and defaults:

```sh
data-factory fhn --help
```

These example commands use the [packaged factory](#packaged-factories) `fhn`:

```sh
data-factory          # list the factories
data-factory fhn      # list the stages of a factory
data-factory fhn all  # full pipeline (2000 test + 20000 train samples)
```

A factory generates data in a pipeline of four stages, each reading the files of the previous ones: `params` samples the prior, `states` runs the simulator, `stats` computes summary statistics, and `finalize` writes a manifest with subsets, scales, and index sets. `all` runs the whole pipeline.

Each packaged factory defines its splits (typically 2,000 test samples and 20,000 train samples). The optional argument `--splits` replaces them, for example with `--splits check=10`.

```sh
# small run of two splits, then finalize
data-factory fhn all --splits train=20,test=20 --save-dir <tmp dir>

# small run of one split (finalize is skipped without a train split)
data-factory fhn all --splits check=10 --save-dir <tmp dir>

# the states stage in 2 processes; the files are the same as with 1 process
data-factory fhn all --splits check=10 --n-processes 2 --save-dir <tmp dir>
```

The `mcmc` command needs the sampler packages (`pip install "scientific-data-factory[mcmc]"`). The next commands read a config file; download the example [`fhn_mcmc_config.toml`] to the working directory.

```sh
# manufacture a synthetic observation
data-factory fhn manufacture --config fhn_mcmc_config.toml

# sample the posterior with emcee, reddemcee, or PINTS
data-factory fhn mcmc --config fhn_mcmc_config.toml --run-name <name> --save-dir <tmp dir>
```

## Packaged factories

The README in each factory's directory describes its prior, model, statistics, likelihood, and index selector:

- [`ar1`]: AR(1) autoregressive time series
- [`fhn`]: FitzHugh-Nagumo neuron spiking model
- [`lorenz63`]: Lorenz-63 system
- [`lorenz96`]: Lorenz-96 system

## Command line

### Generating datasets

```sh
data-factory                              # lists factories
data-factory <factory>                    # lists stages, manufacture, and mcmc
data-factory <factory> <stage> [options]  # stage: params | states | stats | finalize | all
```

| Option          | Default                   | Notes                                                                                                                            |
| --------------- | ------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `--split`       | none                      | the split to run; required for `params`, `states`, `stats`; `all` runs every split without it; not allowed for `finalize`        |
| `--splits`      | factory splits            | replaces the splits and their sizes (distinct parameter samples), e.g. `train=200,test=50`                                       |
| `--n-replicas`  | factory value (1)         | replicas per sample; above 1 only for stochastic models (`ar1`)                                                                  |
| `--seed`        | factory seed (0)          | base seed                                                                                                                        |
| `--dtype`       | factory value (`float32`) | dtype of the arrays except the axis files: `float32` or `float64`                                                                |
| `--save-dir`    | `generated_data`          | base directory; files go to `<save-dir>/<factory>/`                                                                              |
| `--n-processes` | 1                         | processes of the `states` stage; the files are identical for every value                                                         |
| `--dry-run`     | off                       | prints the config and paths, computes nothing                                                                                    |
| `--allow-dirty` | off                       | runs without asking if the git tree has uncommitted changes, see [Uncommitted changes](#uncommitted-changes)                     |
| settings        | factory value             | settings of the factory's components, such as `--nt` and `--dt` for a time grid; `data-factory <factory> --help` lists them       |

`finalize` reads every split and needs a `train` split for the scales and the validation subset. `all` therefore skips it without a `train` split, or if `--split` selects a single split.

### Sampling posteriors

```sh
data-factory <factory> manufacture --config <file> [options]  # synthetic observation (factories with a likelihood)
data-factory <factory> mcmc --config <file> [options]         # posterior sampling (factories with a likelihood)
```

| Option          | Commands              | Default            | Notes                                                                        |
| --------------- | --------------------- | ------------------ | ---------------------------------------------------------------------------- |
| `--config`      | `manufacture`, `mcmc` | required           | TOML config file                                                             |
| `--run-name`    | `mcmc`                | config file's stem | name of the run in the file names                                            |
| `--save-dir`    | `mcmc`                | `generated_data`   | base directory; files go to `<save-dir>/<factory>/`                          |
| `--n-processes` | `mcmc`                | 1                  | processes of the sampler; the chain is identical for every value             |
| `--dry-run`     | `manufacture`, `mcmc` | off                | checks the config and prints the paths, writes nothing                       |
| `--allow-dirty` | `manufacture`, `mcmc` | off                | runs without asking if the git tree has uncommitted changes                  |

Settings such as the seed and `nt` come from the config file. The [MCMC guide] describes its blocks.

## Outputs

Files are written to `<save-dir>/<factory>/`. The hash in a name identifies the settings that the file depends on, so runs with other settings write other files. With `rows = n_samples * n_replicas`, a run of `fhn` writes:

| Example file                                | Shape                            | Content                             |
| ------------------------------------------- | -------------------------------- | ----------------------------------- |
| `fhn_train_N20000_prior_params_39bd75bb.npy` | `(rows, flat_size)`              | parameters sampled from the prior   |
| `fhn_train_N20000_states_e2476e5d.npy`       | `(rows, n_state_vars, n_points)` | simulated states                    |
| `fhn_train_N20000_stats_8206410d.npy`        | `(rows, n_stats)`                | summary statistics                  |
| `fhn_timesteps_94b23bf9.npy`                 | `(n_axis_points,)`               | time points, shared by all splits   |
| `fhn_manifest_c387a8fe.json`                 |                                  | manifest, written by `finalize`     |

Each `.npy` file has a JSON sidecar of the same name with its provenance. The manifest lists the files, the rows of the subsets (`train`, `validation`, `test`), the scales, and the index sets, and is all you need to use the data:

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
```

The [outputs guide] describes the file names, shapes, manifest, and sidecars in full, and how to rerun single stages.

---

## Development

### Set up a development environment

Obtain a clone of the [Scientific Data Factory git repository]. This project is managed with [uv]. The development dependencies are declared as a *dependency group*, so they are installed by `uv` instead of `pip`:

```sh
uv sync
```

This creates `.venv` from the pinned versions in `uv.lock` and installs the default `dev` group, which covers formatting, linting, type checking, and testing.

### Commands for development

- `make format-fix`: format the code
- `make lint-fix`: fix lint errors and import order, then format
- `make check`: check types, lint, and formatting without modifying files
- `make test`: run the tests; select some with `TESTS="<files or node ids>"`

`make help` lists all targets, and `AGENTS.md` describes the checks to run after changing code.

### Uncommitted changes

The sidecars and the manifest record the state of the git repository that contains the package: a clone of this repository, or your own project if its virtual environment is inside a git repository. If tracked files there have uncommitted changes, every command that writes files prints a warning, and `all`, `manufacture`, and `mcmc` also ask whether to continue; without a terminal, they abort. To skip the question, pass `--allow-dirty` or set `DATA_FACTORY_ALLOW_DIRTY=1` for that one command.

### Building a distribution

```sh
make build
```

### Layout

- `src/scientific_data_factory/`: the package and the `data-factory` command
- `src/scientific_data_factory/factories/`: the packaged factories, one directory per model
- `docs/`: guides, notes, and plans
- `examples/`: examples and notebooks
- `tests/`: unit tests

### Style

This project uses the conventions of the [Google Python Style Guide].

---

<!--
## Releases

TODO
-->

## Citing

Citation metadata is provided in [`CITATION.cff`], which GitHub renders under "Cite this repository". Releases are archived on [Zenodo], which mints a DOI for each version.

## License

Licensed under the [GPL-3.0-only]. Images are licensed under CC-BY-4.0. Examples adapted from other projects keep the license of their source. The license texts are in [`LICENSES/`].

Every file carries its copyright and license as an SPDX header, a `.license` file, or an entry in `REUSE.toml`, following the [REUSE specification].

<!-- REFERENCES -->

[Scientific Data Factory git repository]: https://github.com/johannrudi/scientific-data-factory/
[`ar1`]: https://github.com/johannrudi/scientific-data-factory/blob/main/src/scientific_data_factory/factories/ar1/README.md
[`fhn_mcmc_config.toml`]: https://github.com/johannrudi/scientific-data-factory/blob/main/examples/fhn_mcmc_config.toml
[`fhn`]: https://github.com/johannrudi/scientific-data-factory/blob/main/src/scientific_data_factory/factories/fhn/README.md
[`lorenz63`]: https://github.com/johannrudi/scientific-data-factory/blob/main/src/scientific_data_factory/factories/lorenz63/README.md
[`lorenz96`]: https://github.com/johannrudi/scientific-data-factory/blob/main/src/scientific_data_factory/factories/lorenz96/README.md
[`CITATION.cff`]: https://github.com/johannrudi/scientific-data-factory/blob/main/CITATION.cff
[GPL-3.0-only]: https://github.com/johannrudi/scientific-data-factory/blob/main/LICENSE
[`LICENSES/`]: https://github.com/johannrudi/scientific-data-factory/tree/main/LICENSES
[MCMC guide]: https://github.com/johannrudi/scientific-data-factory/blob/main/docs/guides/mcmc.md
[outputs guide]: https://github.com/johannrudi/scientific-data-factory/blob/main/docs/guides/outputs.md

[Google Python Style Guide]: https://google.github.io/styleguide/pyguide.html
[REUSE specification]: https://reuse.software/spec/
[uv]: https://docs.astral.sh/uv/
[Zenodo]: https://doi.org/10.5281/zenodo.25689632
