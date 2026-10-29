<!--
SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: CC-BY-4.0
-->

# AGENTS.md

Supplements `README.md`, which is the reference for the CLI, stages, output names, shapes, dtypes, and sidecars; read it first. This file holds only rules and agent-specific notes. Further references: `tests/README.md` (test inventory) and `docs/features/*usage.md` (mcmc, grids and variables, process pool). The other files in `docs/features/` are history; read them only when asked.

## Hard rules

- Never commit or push.
- Never print environment variables, keys, tokens, or credentials.
- Run Python only through `uv run` or a `make` target (no bare `python3` or `pip`). Add dependencies with `uv add [--dev]`; never edit `uv.lock`.
- Do not change `third_party/`.

## Running commands

Run from the repository root. Checks use a scratch `--save-dir`:

```bash
uv run data-factory <factory> all --split check --n-samples 10 --save-dir <tmp dir>   # one split, no finalize
uv run data-factory <factory> all --n-samples 20 --save-dir <tmp dir>                 # every split, with finalize
uv run data-factory fhn mcmc --config <tmp config> --run-name check --save-dir <tmp dir>
uv run data-factory <factory> all --dry-run                                           # prints config and paths only
```

- For the `mcmc` check, write the config from `TINY_MCMC_CONFIG` in `tests/helpers.py` into the scratch dir.
- Delete the scratch dir, and any scratch under `./generated_data/`, when done.
- For a check on a dirty tree, pass `--allow-dirty` (or set `DATA_FACTORY_ALLOW_DIRTY=1`) for that one command; never set it in a profile.
- Other options (`--n-processes`, `--n-vars`, `--load-params`): README or `--help`.
- The shell may be zsh: it does not split quoted or unquoted `$var` strings and errors on unmatched globs. Write arguments out in full or as arrays, quote globs meant for the program, and put loops in a script run with `bash <script>`.

## After changing code

1. `make test` (or `make test TESTS="<files or node ids>"` for specific tests)
2. `make lint`
3. `make format`
4. One small `data-factory` run of the affected factory (Running commands).
5. After adding, renaming, moving, or deleting a test, update `tests/README.md` (`tests/test_readme.py` checks it).
6. If you changed anything the README documents (options, file names, shapes, dtypes, sidecar or record contents), update `README.md` in the same change.

Benchmarks (`benchmarks/bench_states.py`) are not part of `pytest`. Run them only for work on `states` speed (`pool.py`, `generate_states`, a model's `simulate`): `make bench PYTEST_FLAGS=--benchmark-autosave` on the unchanged code, then `make bench PYTEST_FLAGS=--benchmark-compare` on the change, on the same machine.

Run `make help` for the other targets (`format-check`, `compile`, `license-check`, versioning, building, cleaning).

## Code rules

### Style

- Google style docstrings (`Args:`, `Returns:`, `Raises:`) on public functions, scripts, and modules.
- Type annotations on all parameters and return values you write or edit.
- Comments are short and start with a lowercase verb (`# solve the ode`).
- Use `pathlib.Path` with relative paths or CLI arguments; no absolute paths.
- Import from submodules (`scientific_data_factory.factory`), never from the package root.
- Every new file starts with the SPDX copyright and license header (`uv run reuse annotate ...`, see `docs/guides/dev/reuse.md`); `tests/test_license.py` fails until it does.

### Architecture

- A new factory is one spec file, one model file (plus a statistics file if needed), and one registry line in `factories/__init__.py`. No per-factory argparse, file names, sample loops, seeding, or save code.
- Models, statistics, priors, grids, noise models, and sampler configs subclass their interface (`Model`, `Statistics`, ...) and are frozen dataclasses; selectors are module-level functions (static methods are fine). No lambdas, nested functions, or functions defined in `factory.py`.
- Models and statistics address grid axes by name (`grid.points("timesteps")`), never by grid class. `simulate(param, grid, rng)` takes the full flat parameter vector and returns `(n_state_vars, *grid.shape)`; `compute(state, grid)` gets states of that shape.
- Specs hold plain `tuple[Variable, ...]`; wrap them in `VariableLayout` where needed and name it `variable_layout` (`layout` means the sampler result layout in `samplers/base.py`).
- Run multiprocess work only through `pool.process_pool`, with module-level functions and picklable arguments and results. Only the main process writes files.
- Assign a new `FactorySpec` field to a stage in `provenance.STAGE_SPEC_FIELDS` (and every later stage) or to `RUN_DEFAULT_FIELDS`; a test fails until you do.

### Output files

- Write arrays only through the stages or `mcmc.execute_mcmc`, using an `ArrayStore` (`NpyStore`). Write metadata as JSON through `sidecar.write_sidecar` or `sidecar.write_json`, never from the store.
- Keep the array shapes, dtypes, and flat C-order layout documented in the README ("Outputs"); change them only on request.

## Docs

Do not hard-wrap prose in Markdown: one paragraph or list item per line. Code blocks and tables keep their own line structure.
