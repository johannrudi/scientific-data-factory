# AGENTS.md

## Overview

Scripts that generate synthetic training and test data (`.npy` files) for inverse problems and machine learning. Each model lives in its own directory: (currently)

- `AR1/`
- `FitzhughNagumo/`
- `Lorenz/`
- `SparseGridPoints/`

## Environment

The project is managed with uv (`pyproject.toml`, `uv.lock`); it is a virtual project, nothing is installed as a package.

- Set up or update the environment: `uv sync` (creates `.venv/`, includes the `dev` group).
- Run every Python command through `uv run`; do not use bare `python3` or `pip install`.
- Add dependencies with `uv add <pkg>` (runtime) or `uv add --dev <pkg>` (tooling); do not edit `uv.lock` by hand.

## Running the code

Run scripts from inside their model directory: they import sibling modules by bare name and write to `./generated_data/`.

```bash
# full pipeline (2000 test + 20000 train samples; slow)
cd FitzhughNagumo && uv run ./generate_all.sh
cd AR1 && uv run ./generate_all.sh

# single stages with a small sample count (use these for checks)
cd FitzhughNagumo
uv run python generate_1_parameters.py --n_samples 10 --fileSubStr=check
uv run python generate_2_states.py --n_samples 10 --fileSubStr=check
uv run python generate_3_state_statistics.py --n_samples 10 --fileSubStr=check

cd AR1
uv run python generate_1_parameters.py --n_samples 10 --fileSubStr=check
uv run python generate_2_states.py --n_samples 10 --n_repeat 1 --n_vars 2 --Nt 2000 --dt 0.2 --fileSubStr=check

# sparse grid points (edit config/config.py first)
cd SparseGridPoints && uv run python get_SG_points.py
```

- Stages must run in order; each stage loads the previous stage's output.
- `Lorenz/` scripts take no CLI arguments (settings are currently hard-coded).
- Output names follow `{model}_{fileSubStr}{n_samples}_{datatype}_Nt{Nt}_dt{dt}.npy`, with `datatype` one of `param`, `state`, `stats`.
- Delete any test outputs you create (for example, `generated_data/*check*` and timesteps files with non-default `Nt`/`dt`).

## Quality checks

After changing code, run:
- `uv run python -m compileall -q AR1 FitzhughNagumo Lorenz SparseGridPoints` (do not compile `.`, which includes `.venv/`).
- One affected stage with a small `--n_samples`, as shown above.
- `uv run black <files>` and `uv run isort <files>` on the files you changed only.
- `uv run basedpyright <files>` for type checks.

## Coding rules

- Never commit or push.
- Do not print environment variables, API keys, tokens, or credentials.
- Add Google style docstrings to public functions, scripts, and modules, defining inputs and outputs (`Args:`, `Returns:`, `Raises:` sections).
- Add type annotations to all function parameters and return values when writing new or editing code.
- Keep comments short and start them with a lowercase verb (for example, `# solve the ode`).
- Use `pathlib.Path` with relative paths or CLI arguments; never hard-code absolute paths.
- Create output directories before writing (`mkdir(parents=True, exist_ok=True)`).
- Save arrays with `np.save(..., allow_pickle=False)`, default dtype `np.float32`.
- Keep array shapes: parameters `(n_samples, n_params)`, states `(n_samples, n_state_vars, n_timesteps)`, statistics `(n_samples, n_stats)`.

## Documentation rules

- Do not hard-wrap prose in Markdown files: write each paragraph and each list item on a single line. Code blocks and tables keep their own line structure.
