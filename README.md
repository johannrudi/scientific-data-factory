<!--
SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: GPL-3.0-only
-->

# Scientific Data Factory

Generate synthetic datasets for dynamical systems and stochastic processes. The main use case is creating training and test data for inverse problems and machine learning.

## Repository layout

- `src/scientific_data_factory/`: the package and the `data-factory` command
- `src/scientific_data_factory/factories/`: the factories, one directory per model (`fhnsg` shares `fhn/`)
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
| `fhnsg`    | FitzHugh-Nagumo model with parameters loaded from a file via `--load-params` | `alpha`, `beta` (loaded)                                  | `spike_rate`, `spike_duration` |
| `lorenz63` | Lorenz-63 system                                                                                       | `sigma`, `rho`, `beta` (truncated Gaussian prior)         | none                           |

Each of `ar1`, `fhn`, and `lorenz63` defines the splits `test` (2000 samples) and `train` (20000 samples), and `fhnsg` defines `test` (210) and `train` (20100); any other split name, such as `check`, needs `--n-samples`. The default parameter files of `fhnsg`, `params/sg_2d_l20_n210.npy` and `params/sg_2d_l200_n20100.npy`, are not shipped, so pass `--load-params`.

## Quick start

```bash
uv sync                                   # install the package and dev tools
uv run data-factory                       # list the factories
uv run data-factory fhn                   # list the stages of a factory
uv run data-factory fhn all               # full pipeline (2000 test + 20000 train samples)
# small run of every split, then finalize
uv run data-factory fhn all --n-samples 20 --save-dir <tmp dir>
# small run of one split (no finalize)
uv run data-factory fhn all --split check --n-samples 10 --save-dir <tmp dir>
# the states stage in 2 processes; the files are the same as with 1 process
uv run data-factory fhn all --split check --n-samples 10 --n-processes 2 --save-dir <tmp dir>
uv run data-factory fhn --help            # show all options and defaults
# sample the posterior of a factory with emcee, reddemcee, or PINTS
uv run data-factory fhn mcmc --config <config file> --run-name <name> --save-dir <tmp dir>
```

The `mcmc` command needs the sampler packages. `uv sync` installs them with the `dev` group; outside the development environment, run `uv sync --extra mcmc` (or `pip install "scientific-data-factory[mcmc]"`). The config file, the output files, and the diagnostics are described in `docs/dev/features/2026.002__mcmc_sampling__3-usage.md`; factories on other grids and with array parameters in `docs/dev/features/2026.005__grid_variables__2-usage.md`.

## Command line

```
data-factory                                  # lists factories
data-factory <factory>                        # lists stages and mcmc
data-factory <factory> <stage> [options]      # stage: params | states | stats | finalize | all
data-factory <factory> mcmc --config <file> [options]   # posterior sampling (fhn, lorenz63)
```

| Option                       | Default                           | Notes                                                                                                                                                |
| ---------------------------- | --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--split`                    | none                              | required for `params`, `states`, `stats`; for `all`, omitted means every split of the factory; `finalize` takes none                                 |
| `--n-samples`                | size of the split                 | distinct parameter samples; required if the split is not defined by the factory                                                                      |
| `--n-replicas`               | factory value (1)                 | replicas per sample; above 1 only for stochastic models (`ar1`)                                                                                      |
| `--seed`                     | factory seed (0)                  | base seed                                                                                                                                            |
| `--save-dir`                 | `generated_data`                  | base directory; files go to `<save-dir>/<factory>/`                                                                                                  |
| `--n-processes`              | 1                                 | processes of the `states` stage; above 1 only for `states` and `all`; the files are identical for every value                                        |
| `--load-params`              | file of the factory for the split | only for `fhnsg`, and only with `params` and `all`; parameter file for the given split                                                               |
| `--dry-run`                  | off                               | prints the config and paths, computes nothing; skips the dirty-tree check; for `mcmc`, validates the config with one solve (the observation), samples nothing, and writes nothing |
| `--allow-dirty`              | off                               | run on a dirty git tree without the prompt of `all` and `mcmc`; the warning still prints                                                                        |
| `DATA_FACTORY_ALLOW_DIRTY=1` | unset                             | same as `--allow-dirty`; only `1` counts; set it per command (`DATA_FACTORY_ALLOW_DIRTY=1 uv run data-factory …`) or per job, not in a shell profile |
| model settings               | factory value                     | one flag per model setting: `--nt` and `--dt` (number of time points and time step) for a model on a time grid (all four factories), `--n-vars` for `ar1` |

Stages run in order, each one loads the output of the previous one. `all` runs `params`, `states`, and `stats` for each split and then `finalize` once, only when it covered every split of the factory, so `all --split check` does not run `finalize`. `finalize` reads every split and takes no `--split`.

On a dirty git tree, single stages print a warning, and `all` and `mcmc` print the warning and ask whether to continue; without a terminal, they abort. The dirty state is also recorded in the sidecars and the record.

## Outputs

Files are written to `<save-dir>/<factory>/`, by default `./generated_data/<factory>/`. Names follow:

```
{name}[_{split}_N{N}[_R{R}]]_{datatype}[_{tag}].npy
{name}_{axis}_{grid tag}.npy
```

`datatype` is one of `params`, `states`, `stats`. `N` is the number of distinct parameter samples; `_R{R}` appears only when `R > 1` replicas are used. The tag joins the tags of the components the file depends on: the prior's (empty for the four factories) for `params`, and also the model's for `states` and `stats`. The model's tag has one `{setting}{value}` per model setting, such as `nvars2` or `nt2000_dt0.2`, then its grid tag. The grid tag is `g` plus 8 hex digits of the sha256 of the grid's record, e.g. `g8d4e389d` for 2000 points with step 0.2. The second form holds the points of one grid axis, `timesteps` for a time grid, shared by all splits; it is written for the model's grid and for each grid of an array parameter. Examples:

- `fhn_train_N20000_params.npy`
- `fhn_train_N20000_states_nt2000_dt0.2_g8d4e389d.npy`
- `fhn_timesteps_g8d4e389d.npy`
- `fhn_train_N20000_stats_nt2000_dt0.2_g8d4e389d.npy`
- `ar1_train_N20000_states_nvars2_nt2000_dt0.2_g8d4e389d.npy`
- `ar1_train_N2000_R10_params.npy`

Shapes, with `rows = n_samples * n_replicas`:

- `params`: `(rows, flat_size)`, the sampled params: the values of the prior's parameters concatenated, each array parameter flattened in C order (`flat_size` is the number of sampled parameters when all are scalars); the model's other parameters keep their defaults and are not stored
- `states`: `(rows, n_state_vars, n_points)`, the grid points flattened in C order (`n_points = nt` for a time grid)
- `stats`: `(rows, n_stats)`
- axis files such as `timesteps`: `(n_axis_points,)`, float64

Arrays are float32 except the axis files. The sidecar's `columns` lists the record `{"name", "grid"}` of each parameter, state variable, or statistic; a column's shape is its grid's number of points per axis (`n` of a uniform axis, else the length of `points`), and a scalar has a grid without axes; see `docs/dev/features/2026.005__grid_variables__2-usage.md`. The same factory, split, seed, and config give the same files, for any `--n-processes`.

Besides the arrays, each `.npy` has a JSON sidecar, and `finalize` writes one record per factory and run configuration (replicas, model settings) with the subsets, scales, and index sets; to use the data you only need the record (snippet below).

- Sidecars: every `.npy` has a `.json` with the same name. Contents: the sha256, shape, dtype, columns, and a dataset summary (`mean`, `std`, `min`, `max`, `count_nan` per column or state variable; `count_nan` counts non-finite values). Provenance: the command, seed, config (with the records of the stage's components under `components`, e.g. the prior and the model with its grid), and inputs with their sha256 of the stage, the spec hash of that stage, and the software and git state. `states`, `stats`, and `finalize` refuse inputs whose file or recorded config does not match.
- Record: `{name}_record[_R{R}][_{tag}].json`, written by `finalize`, for example `fhn_record_nt2000_dt0.2_g8d4e389d.json` and `ar1_record_R10_nvars2_nt2000_dt0.2_g8d4e389d.json`. Its top-level keys include:
  - `spec`: the factory spec, serialized
  - `config`: seed, replicas, the records of the components under `components`, and the number of samples per split
  - `software`: software and git state
  - `artifacts`: file name and sha256 per split and datatype, and per axis file under `axes`, keyed by file name
  - `subsets`: sample and row ranges per subset
  - `scales`: scaling per datatype
  - `index_sets`: index sets per subset
- Subsets: `train` and `validation` split the samples of the `train` split: `validation` takes the last 20% by default (`validation_fraction` of the factory spec) and `train` the rest, with all replicas of a sample in the same subset; every other split is one subset of its own.
- Scales: computed from the `train` subset only, per datatype, with `x_scaled = (x + add) * mult`, one `add` and `mult` per parameter, state variable, or statistic, pooled over its elements. Columns without spread have `constant = true` and `mult = 1`.
- Index sets: per subset, chosen by the factory. `ar1`, `fhn`, `fhnsg`, and `lorenz63` give `representative`, the samples nearest to target parameters: points on shells of the Gaussian prior for `ar1` and `lorenz63`, a scaled grid in `(alpha, beta)` for `fhn` and `fhnsg` (see the README in each factory's directory).

Read the subsets, scales, and index sets from the record:

```python
import json
from pathlib import Path

import numpy as np

files = Path("generated_data/fhn")
sampled_params = np.load(files / "fhn_train_N20000_params.npy")
record = json.loads((files / "fhn_record_nt2000_dt0.2_g8d4e389d.json").read_text())
lo, hi = record["subsets"]["validation"]["rows"]
sampled_params_val = sampled_params[lo:hi]
s = record["scales"]["params"]
sampled_params_val_scaled = (sampled_params_val + np.array(s["add"])) * np.array(
    s["mult"]
)
rep = record["index_sets"]["validation"]["representative"]["rows"]  # absolute rows

# with replicas, the same fields are row ranges and absolute rows; to group replicas, reshape
files = Path("generated_data/ar1")
tag = "nvars2_nt2000_dt0.2_g8d4e389d"
record = json.loads((files / f"ar1_record_R10_{tag}.json").read_text())
R = record["config"]["n_replicas"]
state = np.load(files / f"ar1_train_N2000_R10_states_{tag}.npy")
state_by_sample = state.reshape(-1, R, *state.shape[1:])  # (n_samples, R, n_vars, nt)
```

`finalize` can be rerun alone without regenerating the arrays, with the same options as the run that wrote them (`--n-samples`, `--n-replicas`, model settings such as `--nt`/`--dt`, `--seed`, `--save-dir`). Each stage hashes only the spec fields its output depends on (see `provenance.STAGE_SPEC_FIELDS`), with the model settings applied, so changing the selector, validation fraction, or scaling needs only a `finalize` rerun, and changing the statistics only `stats` and `finalize`. The record name has no split sizes, so a check run into the default directory would overwrite the real record: run checks with `--save-dir`.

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

Select tests with `TESTS="<files or node ids>"` and pass extra `pytest` options with `PYTEST_FLAGS`, for example `make test TESTS=tests/test_grid.py PYTEST_FLAGS=-x`.

### Building a distribution

```sh
make build
```

### Style

This project uses the conventions of the [Google Python Style Guide].

<!--
---

## Releases

Every released version is listed in [`CHANGELOG.md`](CHANGELOG.md), each entry summarizing what changed and linking to its full notes in [`docs/releases/`](docs/releases/). Those notes add the per-commit changelog and the changed files of the release.

---

## Citing

Citation metadata is provided in [`CITATION.cff`](CITATION.cff), which GitHub renders under "Cite this repository". Releases are archived on [Zenodo], which mints a DOI for each version.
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
