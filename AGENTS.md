# AGENTS.md

## Overview

One installable package `scientific_data_factory` with the command `data-factory` generates synthetic training and test data (`.npy` files) for inverse problems and machine learning. Each factory is one `FactorySpec` in `src/scientific_data_factory/factories/<model>/factory.py` (`fhn/` holds both `fhn` and `fhnsg`), registered in `factories/__init__.py`; the factories are `ar1`, `fhn`, `fhnsg`, and `lorenz63`. `src/scientific_data_factory/pool.py` provides the process pool of the `states` stage and the emcee and reddemcee samplers. `src/scientific_data_factory/noise.py` and `posterior.py` provide the noise models and the log posterior for sampling posteriors of the factory models. `samplers/` (emcee, reddemcee, and PINTS adapters behind `run_sampler`) and `diagnostics.py` (split R-hat, autocorrelation time, effective sample size) sample the posterior and judge the chains. `mcmc.py` runs a posterior from a TOML config and writes the chain, log posterior, and observation (`data-factory <factory> mcmc`). See `docs/features/2026.002__mcmc_sampling__3-usage.md`. `SparseGridPoints/` is separate and unchanged. `FitzhughNagumo/generated_data_*/` are untracked archives; never delete them.

## Environment

The project is managed with uv (`pyproject.toml`, `uv.lock`); `uv sync` installs the package in editable mode from `src/`.

- Set up or update the environment: `uv sync` (creates `.venv/`, includes the `dev` group, which includes the sampler packages emcee, reddemcee, and PINTS).
- Run every Python command through `uv run`; do not use bare `python3` or `pip install`.
- Add dependencies with `uv add <pkg>` (runtime) or `uv add --dev <pkg>` (tooling); do not edit `uv.lock` by hand.

## Running the code

Run `data-factory` commands from the repository root; files go to `<save-dir>/<factory>/`, by default `./generated_data/<factory>/`.

```bash
# full pipeline (2000 test + 20000 train samples; slow)
uv run data-factory fhn all
uv run data-factory ar1 all
uv run data-factory lorenz63 all

# small checks
uv run data-factory fhn all --split check --n-samples 10 --save-dir <tmp dir>
uv run data-factory lorenz63 all --split check --n-samples 10 --save-dir <tmp dir>
uv run data-factory lorenz63 all --split check --n-samples 10 --n-processes 2 --save-dir <tmp dir>
uv run data-factory ar1 all --split check --n-samples 10 --n-vars 2 --save-dir <tmp dir>
uv run data-factory fhn mcmc --config <tmp config> --run-name check --save-dir <tmp dir>

# small end-to-end run including finalize
uv run data-factory fhn all --n-samples 20 --save-dir <tmp dir>

# fhnsg with a parameter file
uv run data-factory fhnsg all --split test --load-params <params file> --save-dir <tmp dir>

# print the config and paths without computing anything
uv run data-factory fhn all --dry-run

# sparse grid points (edit config/config.py first)
cd SparseGridPoints && uv run python get_SG_points.py
```

- Stages (`params`, `states`, `stats`, `finalize`) run in order, each loading the previous stage's output; `all` runs every stage, and runs `finalize` only when no `--split` is given.
- Output names follow `{name}[_{split}_N{N}[_R{R}]]_{datatype}[_{option}{value}…][_Nt{Nt}_dt{dt}].npy`, with `datatype` one of `params`, `states`, `timesteps`, `stats`; each `.npy` has a `.json` sidecar with the same name, and `finalize` writes the record `{name}_record[_R{R}][_{option}{value}…]_Nt{Nt}_dt{dt}.json`; `mcmc` writes `{name}_mcmc_{run}_{timesteps|observation|logpost|chain}.npy`, each with a `.json` sidecar.
- `all` and `mcmc` on a dirty git tree ask for confirmation; for a check, pass `--allow-dirty` or set `DATA_FACTORY_ALLOW_DIRTY=1` for that one command.
- Always use `--save-dir` to a scratch or temp directory for checks, and delete it immediately or as the last step in a session.
- Delete any scratch output you create under `./generated_data/`.
- The `states` stage takes `--n-processes N` (default 1); the files are byte-identical for every N.
- Commands may run in zsh, not bash. zsh does not split a quoted string or an unquoted `$var` into several arguments, and a glob without a match is an error. Write multi-word arguments out in full or as arrays (`args=(--n-vars 2)`, then `"${args[@]}"`), quote globs meant for the program (`--include='*.py'`), and put longer loops in a script run with `bash <script>`.

## Quality checks

After changing code, run:

- `uv run python -m compileall -q src tests benchmarks` (do not compile `.`, which includes `.venv/`).
- `uv run pytest`.
- One small `data-factory` run of the affected factory into a scratch `--save-dir`, as shown above.
- `uv run black <files>` and `uv run isort <files>` on the files you changed only.
- `uv run basedpyright src tests benchmarks` for type checks.
- When you add, rename, move, or delete a test or a test file, update `tests/README.md` (one section per test file, naming the code under test and listing each test); `tests/test_readme.py` fails until it matches, and `uv run python tests/test_readme.py --list` prints every test with its docstring.

## Benchmarks

`benchmarks/bench_states.py` times the `states` stage (`generate_states`) of `fhn` and `lorenz63` with 1, 4, and 8 processes, 32 rows on the full time grid, in about 2 minutes. `uv run pytest` does not run it. Run it only for work on the speed of the `states` stage, such as the process pool (`pool.py`), the row loop of `generate_states`, or a model's `simulate`: save a run on the unchanged code with `uv run pytest benchmarks --benchmark-autosave` (in `.benchmarks/`, untracked), then compare the changed code with `uv run pytest benchmarks --benchmark-compare`. Times depend on the machine and vary by about 10 % between runs, so compare runs of the same machine only.

## Coding rules

- Never commit or push.
- Do not print environment variables, API keys, tokens, or credentials.
- Add Google style docstrings to public functions, scripts, and modules, defining inputs and outputs (`Args:`, `Returns:`, `Raises:` sections).
- Add type annotations to all function parameters and return values when writing new or editing code.
- Keep comments short and start them with a lowercase verb (for example, `# solve the ode`).
- Use `pathlib.Path` with relative paths or CLI arguments; never hard-code absolute paths.
- Create output directories before writing (`mkdir(parents=True, exist_ok=True)`).
- Write arrays only through the stages or `mcmc.execute_mcmc`, each using an `ArrayStore` (`NpyStore` saves without pickling); default dtype `np.float32`; metadata (sidecars, record) is JSON written by them through `sidecar.write_sidecar` or `sidecar.write_json`, never by the store. MCMC time points and observations are float64.
- Keep array shapes: parameters `(rows, n_params)`, states `(rows, n_state_vars, n_timesteps)`, statistics `(rows, n_stats)`, with `rows = n_samples * n_replicas`; chain `(n_steps, n_chains, n_params)`, log posterior `(n_steps, n_chains)`, and observation `(1, n_obs_vars, Nt_obs)`.
- A new factory is one spec file, one model file (plus a statistics file if it has statistics), and one registry line; do not add per-factory argparse, file names, sample loops, seeding, or save code.
- Models, statistics, and selectors must be frozen dataclasses or module-level functions (static methods are fine; no lambdas, nested functions, or functions defined in `factory.py`), so the spec stays serializable.
- Run work in several processes only through `pool.process_pool`; the functions it runs are module-level functions with picklable arguments and results, and only the main process writes files.
- Add a new `FactorySpec` field to the right stage in `provenance.STAGE_SPEC_FIELDS` (and every later stage), or to `RUN_DEFAULT_FIELDS` if the CLI can override it and the sidecar `config` records it; a test fails until it is assigned.
- Import from submodules inside the package (e.g. `scientific_data_factory.spec`), never from the package root.

## Documentation rules

- Do not hard-wrap prose in Markdown files: write each paragraph and each list item on a single line. Code blocks and tables keep their own line structure.
