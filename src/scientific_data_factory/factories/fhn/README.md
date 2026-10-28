<!--
SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: GPL-3.0-only
-->

# Factories `fhn` and `fhnsg`

The FitzHugh-Nagumo neuron model, a two-variable reduction of the Hodgkin-Huxley model that produces spike trains. Both factories in this directory use the same model, time grid, statistics, and index selector; they differ only in where the parameters come from:

- `fhn` draws `alpha` and `beta` from a truncated Gaussian prior.
- `fhnsg` loads `alpha` and `beta` from a `.npy` file per split, for example sparse grid points from `third_party/SparseGridPoints/`.

| File            | Content                                                                                          |
| --------------- | ------------------------------------------------------------------------------------------------ |
| `factory.py`    | the specs `SPEC` (`fhn`) and `SG_SPEC` (`fhnsg`, derived from `SPEC` with `dataclasses.replace`) |
| `model.py`      | the model `FitzhughNagumo`                                                                       |
| `statistics.py` | the statistics `SpikeStatistics` and their helper functions                                      |
| `selectors.py`  | the index selector `select_indices`                                                              |

## Prior

### `fhn`: truncated Gaussian

`TruncatedGaussianPrior`, independent Gaussians truncated to a box; draws outside the box are rejected and redrawn.

| Parameter | Meaning              | Mean | Std | Bounds        |
| --------- | -------------------- | ---: | --: | ------------- |
| `alpha`   | excitation threshold |  0.4 | 0.3 | `[-0.2, 1.0]` |
| `beta`    | recovery rate        |  0.4 | 0.4 | `[-0.4, 1.2]` |

Each bound lies two standard deviations from the mean, so about 95% of the draws per parameter fall inside the box. The box is the same as the domain of the sparse grid in `third_party/SparseGridPoints/config/config.py`. The third model parameter, `gamma`, is not sampled and keeps its nominal value 3.0.

The spec sets no acceptance filter. `FitzhughNagumo.parameters_valid` exists and checks the equilibrium conditions listed under [Model](#model), but it is not wired into `accept`, so the samples cover the whole box, including parameters that violate these conditions.

### `fhnsg`: loaded parameters

`LoadedParams` reads the rows of a split, in file order, from one `.npy` file of shape `(n_samples, 2)` with columns `(alpha, beta)`. The spec defines the splits `test` (210 rows) and `train` (20100 rows), sizes of sparse grids at levels 20 and 200, with the default files `params/sg_2d_l20_n210.npy` and `params/sg_2d_l200_n20100.npy`. These files are placeholders and are not shipped, so pass the file with `--load-params` (only with `params` or `all`, and only together with `--split`). The `params` sidecar records the path and sha256 of the loaded file.

`LoadedParams` also carries `stddev = (0.3, 0.4)`, the standard deviations of the `fhn` prior. It does not affect the parameters; the index selector uses it as the scale of parameter distances (see [Index selector](#index-selector)).

## Model

`FitzhughNagumo` in `model.py`, with voltage `x` and recovery variable `y`:

```math
\begin{aligned}
\frac{dx}{dt} &= \gamma \left( x - \frac{x^3}{3} + y + \zeta \right), \\
\frac{dy}{dt} &= -\frac{1}{\gamma} \left( x - \alpha + \beta y \right).
\end{aligned}
```

| Symbol  | Name in code       | Meaning               | Value                 |
| ------- | ------------------ | --------------------- | --------------------- |
| `alpha` | `nominal["alpha"]` | excitation threshold  | sampled (nominal 0.7) |
| `beta`  | `nominal["beta"]`  | recovery rate         | sampled (nominal 0.8) |
| `gamma` | `nominal["gamma"]` | time-scale separation | fixed, 3.0            |
| `zeta`  | `stimulus`         | external stimulus     | fixed, -0.4           |

`parameters_valid` checks the conditions on the equilibrium point stated in the model docstring: `1 - 2/3 * beta < alpha < 1`, `0 < beta < 1`, and `beta < gamma^2`. As noted above, neither factory applies this check.

| Property | Value |
|---|---|
| Full parameter vector | `(alpha, beta, gamma)`; the sampled `(alpha, beta)` are embedded into the nominal vector, so `gamma = 3.0` |
| State variables | `x` (voltage), `y` (recovery) |
| Initial condition | `(x, y) = (0, 0)` |
| Solver | `scipy.integrate.solve_ivp` with `method="BDF"`, `rtol=1e-6`, `atol=1e-9`, through `ode.solve_ode`; data sets generated before plan 2026.002 M2 (October 2026) used `rtol=1e-3`, `atol=1e-6`, which only the spec hash in their sidecars shows, not their file names |
| Model options | none |
| Stochastic | no, so `n_replicas` must be 1 |
| Time grid | `Nt = 2000`, `dt = 0.2`, so `t` runs from 0 to 399.8 |
| States shape | `(n_samples, 2, 2000)` |

`solve_ode` raises `SimulationError` if the solver fails or the right-hand side is not finite. The `states` stage simulates every row, collects the failed ones, and then aborts with the list of failed rows; it does not write a states file with gaps.

## Statistics

`SpikeStatistics` in `statistics.py` computes two statistics from the voltage `x` (`state[0]`) of each trajectory; `y` is not used.

| Statistic        | Meaning                                                | Value without enough spikes    |
| ---------------- | ------------------------------------------------------ | ------------------------------ |
| `spike_rate`     | number of spikes divided by the final time, times 1000 | `NaN` with fewer than 2 spikes |
| `spike_duration` | mean time per spike that `x` stays above the threshold | `0.0` without spikes           |

| Setting           | Default | Meaning                                             |
| ----------------- | ------: | --------------------------------------------------- |
| `threshold`       |     1.5 | voltage above which a time point belongs to a spike |
| `delta_threshold` |     1.0 | minimum peak-to-trough difference of a spike        |

How a trajectory is processed (`compute_spike_indicator`, `compute_spike_rate_and_duration`):

1. The indicator is 1 where `x > threshold` and 0 elsewhere; its discrete gradient is +1 at a spike onset and -1 at a spike end.
2. For each pair of consecutive onsets, if `max(x) - min(x)` between them is below `delta_threshold`, the indicator between them is set to 0, which removes small oscillations around the threshold. The part after the last onset is not checked.
3. The number of spikes is the number of onsets left. The rate is `n_spikes / t[-1] * 1000`, and the duration is the trapezoidal integral of the indicator over `t`, divided by `n_spikes`.

The code treats the time points as milliseconds, so the rate reads as spikes per second; the model itself is dimensionless, so the rate is spikes per 1000 time units. With the default grid, `t[-1] = 399.8`. The statistics have shape `(n_samples, 2)`. `NaN` statistics are allowed, and the summaries and the scales of `finalize` skip non-finite values.

## Index selector

`select_indices` in `selectors.py` gives each of the subsets `train`, `validation`, and `test` one index set, `representative`: for each target parameter, the sample nearest to it.

The targets come from a base grid of 4 × 5 = 20 points in `(alpha, beta)`:

| Parameter | Base values              |
| --------- | ------------------------ |
| `alpha`   | 0, 0.25, 0.5, 0.75       |
| `beta`    | -0.2, 0.1, 0.4, 0.6, 1.0 |

Each subset scales the grid about the prior mean `(0.4, 0.4)`, `target = s * (base - mean) + mean`, so the three subsets get 20 targets each that differ slightly from one another (`REPRESENTATIVE_PARAMS`):

| Subset       | Scale `s` | `alpha` range   | `beta` range  |
| ------------ | --------: | --------------- | ------------- |
| `train`      |      1.05 | -0.02 to 0.7675 | -0.23 to 1.03 |
| `validation` |       0.9 | 0.04 to 0.715   | -0.14 to 0.94 |
| `test`       |      0.95 | 0.02 to 0.7325  | -0.17 to 0.97 |

All targets lie inside the prior box. The targets are ordered row by row, from the largest `beta` down to the smallest, with `alpha` increasing within a row. Running the module, `uv run python -m scientific_data_factory.factories.fhn.selectors`, prints the base grid and the targets of each subset.

Distances are Euclidean after dividing each parameter by the prior's `stddev`, `(0.3, 0.4)` in both factories (`subsets.nearest_param_index_set`). The record stores, per subset, the selected samples and rows, the targets, the selected parameters, and the distances, so a poor match is visible. A subset without targets (an extra split such as `check`) gets no index sets. If two targets select the same sample, which is common in small runs, the selector prints a warning and that subset gets no `representative` set.

## Examples

```bash
# small checks
uv run data-factory fhn all --split check --n-samples 10 --save-dir <tmp dir>
uv run data-factory fhn all --n-samples 20 --save-dir <tmp dir>

# fhnsg with a parameter file of the test split (210 rows)
uv run data-factory fhnsg all --split test --load-params <params file> --save-dir <tmp dir>
```
