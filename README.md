# Generator for Scientific Datasets

Generate synthetic datasets for dynamical systems and stochastic processes.
The main use case is creating training and test data for inverse problems and machine learning.

## Repository layout

- `FitzhughNagumo/`: FitzHugh–Nagumo neuron spiking model (ODE solver + summary statistics)
- `AR1/`: AR(1) autoregressive time series model
- `Lorenz/`: Lorenz-63 dataset generator (work-in-progress)
- `SparseGridPoints/`: sparse grid point generation using weighted Leja sequences
- `docs/`: notes and experiments
- `AGENTS.md`: contribution guidelines for humans and AI agents

## Quick start

Each model folder contains scripts that follow a small pipeline:
1. `generate_1_parameters.py`: sample parameters from a prior and save them
2. `generate_2_states.py`: simulate the model for each parameter set and save states
3. `generate_3_state_statistics.py`: compute summary statistics (FitzhughNagumo only)

### FitzhughNagumo

```bash
pip install -r FitzhughNagumo/requirements.txt
cd FitzhughNagumo
./generate_all.sh
```

### AR1

```bash
pip install -r AR1/requirements.txt
cd AR1
./generate_all.sh
```

### Sparse grid points

See `SparseGridPoints/README.md`.

## Outputs

Generated arrays are written to a model-local `generated_data/` directory.
Files typically follow:
```
{model}_{fileSubStr}{n_samples}_{datatype}_Nt{Nt}_dt{dt}.npy
```

Common conventions:

- parameters: `(n_samples, n_params)`
- states: `(n_samples, n_state_vars, n_timesteps)`
- statistics: `(n_samples, n_stats)`

## Development notes

- Prefer `pathlib.Path` and CLI arguments over hard-coded paths.
- Save numpy arrays without pickling (`numpy.save(..., allow_pickle=False)`).
- After changing scripts, run at least:
  - `python -m compileall .`
  - a small end-to-end generation run (for example `--n_samples 10`).

## License

See `LICENSE`.
