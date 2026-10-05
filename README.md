# Scientific Data Factory

Generate synthetic datasets for dynamical systems and stochastic processes. The main use case is creating training and test data for inverse problems and machine learning.

## Repository layout

- `src/scientific_data_factory/`: the package and the `data-factory` command
- `src/scientific_data_factory/factories/`: the factories, one directory per model (`fhnsg` shares `fhn/`)
- `tests/`: unit tests
- `notebooks/`: example and viewer notebooks for the Lorenz-63 factory
- `SparseGridPoints/`: sparse grid point generation using weighted Leja sequences (unchanged)
- `docs/`: notes and plans
- `AGENTS.md`: contribution guidelines for humans and AI agents

## Factories

| Factory | Model | Parameters | Statistics |
|---|---|---|---|
| `ar1` | AR(1) autoregressive time series, `--n-vars` variables (default 1) | `rho`, `stddev` (Gaussian prior) | none |
| `fhn` | FitzHugh-Nagumo neuron spiking model | `alpha`, `beta` (truncated Gaussian prior; `gamma` fixed) | `spike_rate`, `spike_duration` |
| `fhnsg` | FitzHugh-Nagumo model with parameters loaded from a file via `--load-params` (e.g. sparse grid points) | `alpha`, `beta` (loaded) | `spike_rate`, `spike_duration` |
| `lorenz63` | Lorenz-63 system | `sigma`, `rho`, `beta` (truncated Gaussian prior) | none |

Each of `ar1`, `fhn`, and `lorenz63` defines the splits `test` (2000 samples) and `train` (20000 samples), and `fhnsg` defines `test` (210) and `train` (20100); any other split name, such as `check`, needs `--n-samples`. The default parameter files of `fhnsg`, `params/sg_2d_l20_n210.npy` and `params/sg_2d_l200_n20100.npy`, are not shipped, so pass `--load-params`.

## Quick start

```bash
uv sync                                   # install the package and dev tools
uv run data-factory                       # list the factories
uv run data-factory fhn                   # list the stages of a factory
uv run data-factory fhn all               # full pipeline (2000 test + 20000 train samples; slow)
# small check run
uv run data-factory fhn all --split check --n-samples 10 --save-dir <tmp dir>
uv run data-factory fhn --help            # show all options and defaults
```

For sparse grid points, see `SparseGridPoints/README.md`.

## Command line

```
data-factory                                  # lists factories
data-factory <factory>                        # lists stages
data-factory <factory> <stage> [options]      # stage: params | states | stats | all
```

| Option | Default | Notes |
|---|---|---|
| `--split` | none | required for `params`, `states`, `stats`; for `all`, omitted means every split of the factory |
| `--n-samples` | size of the split | distinct parameter samples; required if the split is not defined by the factory |
| `--n-replicas` | factory value (1) | replicas per sample; above 1 only for stochastic models (`ar1`) |
| `--Nt`, `--dt` | factory time grid | number of time points and time step |
| `--seed` | factory seed (0) | base seed |
| `--save-dir` | `generated_data` | base directory; files go to `<save-dir>/<factory>/` |
| `--load-params` | file of the factory for the split | only for `fhnsg`; parameter file for the given split |
| `--dry-run` | off | prints the config and paths, computes nothing |
| model options | factory value | one flag per model option, e.g. `--n-vars` for `ar1` |

Stages run in order, each one loads the output of the previous one, and `all` runs every stage.

## Outputs

Files are written to `<save-dir>/<factory>/`, by default `./generated_data/<factory>/`. Names follow:

```
{name}[_{split}_N{N}[_R{R}]]_{datatype}[_{option}{value}…][_Nt{Nt}_dt{dt}].npy
```

`datatype` is one of `params`, `states`, `timesteps`, `stats`. `N` is the number of distinct parameter samples; `_R{R}` appears only when `R > 1` replicas are used. Model options such as `nvars2` appear in the names of `states` and `stats` files. Examples:

- `fhn_train_N20000_params.npy`
- `fhn_train_N20000_states_Nt2000_dt0.2.npy`
- `fhn_timesteps_Nt2000_dt0.2.npy`
- `fhn_train_N20000_stats_Nt2000_dt0.2.npy`
- `ar1_train_N20000_states_nvars2_Nt2000_dt0.2.npy`
- `ar1_train_N2000_R10_params.npy`

Shapes, with `rows = n_samples * n_replicas`:

- `params`: `(rows, n_params)`
- `states`: `(rows, n_state_vars, Nt)`
- `stats`: `(rows, n_stats)`
- `timesteps`: `(Nt,)`, float64

Arrays are float32 except `timesteps`. The same factory, split, seed, and config give the same files.

## Migrating from the old scripts

```diff
-cd FitzhughNagumo && uv run python generate_1_parameters.py --n_samples 10 --fileSubStr=check
-uv run python generate_2_states.py --n_samples 10 --fileSubStr=check
-uv run python generate_3_state_statistics.py --n_samples 10 --fileSubStr=check
+uv run data-factory fhn all --split check --n-samples 10
-cd AR1 && uv run ./generate_all.sh
+uv run data-factory ar1 all --n-vars 2                # legacy shape; the new default is 1 variable
+uv run data-factory ar1 states --split train --n-vars 3   # writes ar1_train_N20000_states_nvars3_Nt2000_dt0.2.npy
-cd AR1 && uv run python generate_1_parameters.py --n_samples 2000 --n_repeat 10 --fileSubStr=Ntrain
+uv run data-factory ar1 all --split train --n-samples 2000 --n-replicas 10   # writes ar1_train_N2000_R10_*.npy, 20000 rows
```

```diff
-files = Path("FitzhughNagumo/generated_data")
-param = np.load(files / "fhn_Ntrain20000_param.npy")
-state = np.load(files / "fhn_Ntrain20000_state_Nt2000_dt0.2.npy")
-stats = np.load(files / "fhn_Ntrain20000_state_stats.npy")
+files = Path("generated_data/fhn")
+param = np.load(files / "fhn_train_N20000_params.npy")
+state = np.load(files / "fhn_train_N20000_states_Nt2000_dt0.2.npy")
+stats = np.load(files / "fhn_train_N20000_stats_Nt2000_dt0.2.npy")
```

## Development

See `AGENTS.md` for the checks to run after changing code. Run the tests with:

```bash
uv run pytest
```

## License

See `LICENSE`.
