# AGENTS.md

This codebase changes quickly: learn it from the source, the tests, and the plans in `docs/dev/features/`, not from this file. Favor clarity and simplicity over existing patterns; backward compatibility is not a concern.

<!-- <only-project> -->
Read `README.md` for the CLI and stages, `docs/guides/outputs.md` for output names, shapes, dtypes, sidecars, and the manifest, and `docs/guides/mcmc.md` for the manufacture and mcmc config. `tests/README.md` lists the tests; the `*usage.md` docs in `docs/dev/features/` describe mcmc, grids and variables, and the process pool.
<!-- </only-project> -->

## Commands

- run `make help` to list the targets; prefer them over calling tools directly
- before finishing, run the checks that fit the change; report what you ran and what failed or was skipped:
  - code: `make lint-fix`, `make check`, and the affected tests with `make test TESTS="<files or node ids>"`; `make testq` for broad changes
  - new files: `make license-check`
  - docs: `make test TESTS=tests/test_doc_links.py`
- **always** ask before running `make bench` or other long jobs

<!-- <only-project> -->
- after changing code, also run one small `data-factory` run of the affected factory, from the repository root with a scratch `--save-dir`:
  - one split, no finalize: `uv run --no-sync data-factory <factory> all --splits check=10 --save-dir <tmp dir>`
  - every split, with finalize: `uv run --no-sync data-factory <factory> all --splits train=20,test=20 --save-dir <tmp dir>`
  - manufacture and mcmc, with a config written from `TINY_MCMC_CONFIG` in `tests/helpers.py` (its `observation_file` in the tmp dir): `uv run --no-sync data-factory fhn manufacture --config <tmp config>`, then `uv run --no-sync data-factory fhn mcmc --config <tmp config> --run-name check --save-dir <tmp dir>`
  - config and paths only: `uv run --no-sync data-factory <factory> all --dry-run`
- delete the scratch dir, and any scratch under `./generated_data/`, when done
- on a dirty tree, pass `--allow-dirty` (or set `DATA_FACTORY_ALLOW_DIRTY=1`) for that one command; never set it in a profile
- after adding, renaming, moving, or deleting a test, update `tests/README.md`; `tests/test_readme.py` checks it
- when a change touches what `README.md` or `docs/guides/` documents (options, config keys, file names, shapes, dtypes, sidecar or record contents), update it in the same change
- run `benchmarks/bench_states.py` only for work on `states` speed (`pool.py`, `generate_states`, a model's `simulate`): `make bench PYTEST_FLAGS=--benchmark-autosave` on the unchanged code, then `make bench PYTEST_FLAGS=--benchmark-compare` on the change, on the same machine
<!-- </only-project> -->

<!-- <only-python> -->

### Python environment

- **never** run `uv sync`, `uv add`, `uv remove`, `uv lock`, or `pip`; `.venv` belongs to the user, so ask if a dependency must change
- run commands without a `make` target with `uv run --no-sync`; plain `uv run` re-syncs `.venv`

<!-- </only-python> -->

## Git

- **never** commit, stash, or use worktrees without the user's explicit permission

## Code rules

- name variables after the domain: math symbols in numerical code (e.g. `n1d`, `D`), descriptive names in APIs (e.g. `input_size`)
- label each block of code with a short phrase that starts with a lowercase verb and has no final period, e.g. `sweep over message sizes`; capitalize a comment that starts with a noun
- keep comments short: say what the code does and why, not how
- add an SPDX header to each new file as `docs/dev/guides/reuse.md` describes

<!-- <only-python> -->

### Python

- reject invalid arguments with `ValueError` or `TypeError`; name the bad value and the valid choices
- check expected properties (e.g. tensor shapes, positive values) with `assert` and a message `expected ..., got ...`
- write docstrings in Google style and Markdown: single backticks for code, never double
- write explanatory bullets in docstrings tersely: subject, colon, reason, in one line

<!-- </only-python> -->

<!-- <only-project> -->

### Architecture

- a new factory is one spec file, one model file (plus a statistics file if needed), and one registry line in `factories/__init__.py`; no per-factory argparse, file names, sample loops, seeding, or save code
- models, statistics, priors, grids, noise models, and sampler configs subclass their interface (`Model`, `Statistics`, ...) and are frozen dataclasses; selectors are components (e.g. `subsets.RepresentativeShellSelector`) or module-level functions (static methods are fine); no lambdas, nested functions, or functions defined in `factory.py`
- models and statistics address grid axes by name (`grid.points("timesteps")`), never by grid class; `simulate(param, grid, rng)` takes the full flat parameter vector and returns `(n_state_vars, *grid.shape)`; `compute(state, grid)` gets states of that shape
- specs hold plain `tuple[Variable, ...]`; wrap them in `VariableLayout` where needed and name it `variable_layout` (`layout` means the sampler result layout in `samplers/base.py`)
- run multiprocess work only through `pool.process_pool`, with module-level functions and picklable arguments and results; only the main process writes files
- assign a new `FactorySpec` field to the first stage in `factory.STAGE_FIELDS` that reads it, and to every later stage, or to `factory.POSTERIOR_FIELDS` if only manufacture and mcmc read it; a test fails until finalize and `POSTERIOR_FIELDS` together hold every field

### Output files

- write arrays only through the stages, `manufacture.execute_manufacture`, or `mcmc.execute_mcmc`, using an `ArrayStore` (`NpyStore`); write metadata as JSON through `sidecar.write_sidecar` or `sidecar.write_json`, never from the store
- keep the array shapes, dtypes, and flat C-order layout documented in `docs/guides/outputs.md`; change them only on request
- **never** change `sidecar.SCHEMA_VERSION` or `finalize.MANIFEST_SCHEMA_VERSION` without the user's explicit permission, even when the sidecar or manifest contents change; ask first

<!-- </only-project> -->

## Docs

- **never** wrap lines in `.md` files
- follow `docs/AGENTS.md` when writing docs
