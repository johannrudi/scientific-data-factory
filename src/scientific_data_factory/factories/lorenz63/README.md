<!--
SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: GPL-3.0-only
-->

# Factory `lorenz63`

The Lorenz-63 system, a three-variable ODE that is chaotic near its classical parameters. The factory samples all three parameters around the classical values `(sigma, rho, beta) = (10, 28, 8/3)`.

| File           | Content                                                          |
|:-------------- |:---------------------------------------------------------------- |
| `factory.py`   | the spec `SPEC`: prior, model, acceptance filter, index selector |
| `model.py`     | the model `Lorenz63`                                             |
| `selectors.py` | the index selector `select_indices` and its settings             |

The factory has no statistics.

## Prior

`TruncatedGaussianPrior`, independent Gaussians truncated to a box, filtered by `Lorenz63.parameters_valid`:

| Parameter | Meaning          | Mean | Std | Bounds     |
| --------- | ---------------- | ---: | --: | ---------- |
| `sigma`   | Prandtl number   |   10 | 3.0 | `[0, 20]`  |
| `rho`     | Rayleigh number  |   28 | 8.4 | `[0, 56]`  |
| `beta`    | geometric factor |  8/3 | 0.8 | `[0, 5.4]` |

The standard deviations are 30% of the means. Each box reaches about 3.3 standard deviations to either side of the mean, so about 99.9% of the draws fall inside it. Draws outside the box are rejected and redrawn.

The acceptance filter (`accept` in the spec) then keeps only rows with all parameters strictly positive. Since the box already has lower bounds 0, this only removes draws of exactly 0.

## Model

`Lorenz63` in `model.py`:

```math
\begin{aligned}
\frac{dx}{dt} &= \sigma (y - x), \\
\frac{dy}{dt} &= x (\rho - z) - y, \\
\frac{dz}{dt} &= x y - \beta z.
\end{aligned}
```

| Property              | Value                                                                                           |
| --------------------- | ----------------------------------------------------------------------------------------------- |
| Full parameter vector | `(sigma, rho, beta)`, defaults `(10, 28, 8/3)`; all three are sampled                           |
| State variables       | `x`, `y`, `z`                                                                                   |
| Initial condition     | `(x, y, z) = (0, 1, 1)`                                                                         |
| Solver                | `scipy.integrate.solve_ivp` with `method="BDF"`, `rtol=1e-6`, `atol=1e-9`, through `ode.solve_ode`; data sets generated before plan 2026.002 M2 (October 2026) used `rtol=1e-3`, `atol=1e-6`, which only the spec hash in their sidecars shows, not their file names |
| Model options         | none                                                                                            |
| Stochastic            | no, so `n_replicas` must be 1                                                                   |
| Time grid             | `nt = 4000`, `dt = 0.025`, so `t` runs from 0 to 99.975                                         |
| States shape          | `(n_samples, 3, 4000)`                                                                          |

All trajectories start from the same initial condition, so the initial transient is part of every trajectory. In the chaotic regime, the trajectories are sensitive to the solver and its tolerances: the solver error grows to order one after about `ln(1/rtol) / 0.9` time units (about 15 at `rtol=1e-6`), so over `t ∈ [0, 100)` they are reproducible on the same software stack but not a reference solution, whatever the tolerance.

`solve_ode` raises `SimulationError` if the solver fails or the right-hand side is not finite. The `states` stage simulates every row, collects the failed ones, and then aborts with the list of failed rows; it does not write a states file with gaps.

## Index selector

`select_indices` in `selectors.py` gives each of the subsets `train`, `validation`, and `test` one index set, `representative`: for each target parameter, the sample nearest to it. The targets cover the prior with points on shells of the Gaussian (`subsets.representative_gaussian_quantile_shell_points`):

1. The first target is the prior mean.
2. For each quantile `q`, a shell at the radius `sqrt(chi2.ppf(q, 3))` in units of the prior standard deviation, which encloses the probability mass `q` of the untruncated Gaussian. For the quantiles 0.25, 0.5, and 0.75 the radii are 1.10, 1.54, and 2.03.
3. Each shell carries `n_shell` near-uniform directions from a Fibonacci lattice on the sphere, scaled per parameter by the prior standard deviation.
4. Shell `k` is rotated by the angle `offset + k * pi/9` in the `(sigma, rho)` plane, so the points of neighboring shells do not line up; `beta` is the unpaired coordinate and is not rotated.

The settings per subset (`REPRESENTATIVE_PARAMS_SETTINGS`):

| Subset       | Quantiles       | `n_shell` | `offset`    | Targets |
| ------------ | --------------- | --------: | ----------- | ------: |
| `train`      | 0.25, 0.5, 0.75 |        13 | 0           |      40 |
| `validation` | 0.25, 0.5, 0.75 |         5 | pi/36 (5°)  |      16 |
| `test`       | 0.25, 0.5, 0.75 |         5 | pi/18 (10°) |      16 |

The different offsets give `validation` and `test` targets that differ from each other and from those of `train`.

Distances are Euclidean after dividing each parameter by the prior's `stddev` (`subsets.nearest_param_index_set`). The manifest stores, per subset, the selected samples and rows, the targets, the selected parameters, and the distances. A subset without settings (an extra split such as `check`) gets no index sets. If two targets select the same sample, the selector prints a warning and that subset gets no `representative` set. This is common in small runs: with `--splits train=200,test=200` (160 `train` and 40 `validation` samples), both `train` and `validation` get no `representative` set.

## Examples

```bash
# small checks
uv run data-factory lorenz63 all --splits check=10 --save-dir <tmp dir>
uv run data-factory lorenz63 all --splits train=20,test=20 --save-dir <tmp dir>
```
