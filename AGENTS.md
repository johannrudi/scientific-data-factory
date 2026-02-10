# AGENTS.md

This file provides guidance to AI agents when working with code in this repository.

## Overview
This repository generates synthetic data for dynamical systems and stochastic processes. The main use case is producing training and test datasets for inverse problems and machine learning.
Supported models and utilities:
- **FitzhughNagumo**: neuron spiking model (2D ODE system)
- **AR1**: autoregressive time series model
- **Lorenz**: chaotic dynamical system (currently empty / stub)
- **generate_SG_points**: sparse grid (SG) point generation using weighted Leja sequences

## Agent guidelines
Follow these rules when modifying or adding code in this repository.
- Avoid leaking secrets: do not print environment variables, API keys, tokens, or credentials.
- Document what you write: add clear docstrings for public functions, scripts, and modules; define inputs and outputs.
- Use concise comments: most comments should start with a lowercase verb (for example, `# solve the ode`), and act like short section headings.
- Keep outputs reproducible: avoid hard-coded absolute paths; prefer `pathlib.Path` and explicit CLI arguments.
- Keep array files safe and portable: do not rely on pickling; prefer `numpy.save(..., allow_pickle=False)`.

## Architecture

### Data Generation Pipeline

Each model follows a three-stage pipeline:

1. **Parameter generation** (`generate_1_parameters.py`): sample parameters from priors and save to `.npy` files
2. **State generation** (`generate_2_states.py`): solve the system for each parameter set and save time series
3. **Statistics computation** (`generate_3_state_statistics.py`, FHN only): compute summary statistics like spike rate and duration

### Key Components

#### FitzhughNagumo Model
- **`FitzhughNagumo.py`**: core ODE solver using `scipy.integrate.solve_ivp` with BDF method
  - Parameters: alpha, beta, gamma (with stability constraints)
  - Computes spike indicators, rates, and durations from voltage traces
- **`Prior.py`**: Gaussian prior with bounds, rejection sampling, gradient computation for inverse problems
- Default configuration: 400ms simulation, dt=0.2ms, produces ~2000 time points

#### AR1 Model
- Generates auto-correlated noise: `noise_t = rho * noise_{t-1} + eps`
- Parameters: correlation factor (rho) and noise standard deviation
- Supports multiple state variables (`n_vars`) and repeating samples (`n_repeat`)

#### Sparse Grid Library (`generate_SG_points/sg_lib`)
- **`grid/grid.py`**: constructs weighted Leja sequences for sparse grid nodes
- **`algebraic/multiindex.py`**: manages multi-index sets for tensor product grids
  - Generates standard total degree multi-index sets
  - Checks admissibility of indices
  - Computes successors for adaptive refinement
- **`adaptivity/`**: various adaptivity criteria (spectral error, dimension priority, error-work ratio)
- **`operation/`**: interpolation, quadrature, and spectral projection operations
- Configuration in `config/config.py` specifies dimension, level, bounds, and weight functions

### File Naming Convention
Generated files follow the pattern:
```
{model}_{fileSubStr}{n_samples}_{datatype}_Nt{Nt}_dt{dt}.npy
```
Example: `fhn_Ntrain20000_state_Nt2000_dt0.2.npy`
Notes:
- `fileSubStr` is a user-provided tag (for example, `Ntrain`, `Ntest`, or `custom`).
- `datatype` is usually `param`, `state`, or `stats`.

Output files are stored in `generated_data/` subdirectories within each model folder.

## Commands

### Running Data Generation

Each model directory contains a `generate_all.sh` script that runs the full pipeline:

```bash
# FitzhughNagumo
cd FitzhughNagumo
./generate_all.sh  # generates 2000 test + 20000 train samples

# AR1
cd AR1
./generate_all.sh  # generates 2000 test + 20000 train samples
```

### Running Individual Stages

```bash
# generate parameters
python3 generate_1_parameters.py --n_samples 1000 --fileSubStr="custom"

# generate states (FitzhughNagumo)
python3 generate_2_states.py --n_samples 1000 --fileSubStr="custom"

# generate states (AR1)
python3 generate_2_states.py --n_samples 1000 --n_repeat 1 --n_vars 2 --Nt 2000 --dt 0.2 --fileSubStr="custom"

# compute statistics (FitzhughNagumo only)
python3 generate_3_state_statistics.py --n_samples 1000 --fileSubStr="custom"
```

### Sparse Grid Points

```bash
cd generate_SG_points
# edit config/config.py to set dimension, level, and bounds
python3 get_SG_points.py
```

### Dependencies
Install requirements per model:
```bash
pip install -r AR1/requirements.txt
pip install -r FitzhughNagumo/requirements.txt
```

## Code Patterns

### Parameter Sampling

All models use rejection sampling with Gaussian priors. The FitzhughNagumo model enforces stability constraints:
- `1 - 2/3*beta < alpha < 1`
- `0 < beta < 1`
- `beta < gamma^2`

### Numerical Integration
The FitzhughNagumo solver uses `scipy.integrate.solve_ivp` with:
- BDF (Backward Differentiation Formula) method for stiff ODEs
- Time evaluation points specified via `t_eval`
- Initial condition at the origin: `[0.0, 0.0]`

### Array Storage
All data is stored using `numpy.save()` with:
- `allow_pickle=False` for security and portability
- Default dtype: `np.float32` (configurable)
- Shape conventions:
  - Parameters: `(n_samples, n_params)`
  - States: `(n_samples, n_state_vars, n_timesteps)`
  - Statistics: `(n_samples, n_stats)`

### Sparse Grid Construction
The sparse grid library uses:
- Weighted Leja sequences for 1D node selection (optimizes the Lebesgue constant)
- Multi-index sets with admissibility constraints for tensor products
- Linear growth factor controls grid density (1, 2, or `sym`)
- Support for arbitrary weight functions and variable bounds

## Quality checks
If you change scripts or core logic, run at least one quick check.
- `python -m compileall .` to catch syntax errors.
- Run the relevant `generate_all.sh` (or an individual stage with a small `--n_samples`) to ensure end-to-end execution still works.
