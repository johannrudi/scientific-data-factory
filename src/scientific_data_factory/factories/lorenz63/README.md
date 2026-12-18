<!--
SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: GPL-3.0-only
-->

# Factory `lorenz63`

The Lorenz-63 system, a three-variable ODE that is chaotic near its classical parameters. The factory samples the three coefficients around the classical values $(\sigma, \rho, \beta) = (10, 28, 8/3)$.

## Layout

- `factory.py`: prior, model, likelihood, acceptance filter, index selector `INDEX_SELECTOR`
- `model.py`: the model `Lorenz63`

## Prior

`TruncatedGaussianPrior`, independent Gaussians truncated to a box, filtered by `Lorenz63.parameters_valid`:

| Parameter | Meaning          | Mean | Std | Bounds     |
| --------- | ---------------- | ---: | --: | ---------- |
| $\sigma$  | Prandtl number   |   10 | 3.0 | $[0, 20]$  |
| $\rho$    | Rayleigh number  |   28 | 8.4 | $[0, 56]$  |
| $\beta$   | geometric factor |  8/3 | 0.8 | $[0, 5.4]$ |

The standard deviations are 30% of the means. Each box reaches about 3.3 standard deviations to either side of the mean, so about 99.9% of the draws fall inside it. Draws outside the box are rejected and redrawn.

The acceptance filter (`accept` in the spec) then keeps only rows with $\sigma$, $\rho$, and $\beta$ strictly positive. Since the box already has lower bounds 0, this only removes draws of exactly 0. The filter reads the coefficients by name, so it does not check the initial state.

## Model

`Lorenz63` in `model.py`:

$$
\begin{aligned}
  \frac{dx}{dt} &= \sigma (y - x), \\
  \frac{dy}{dt} &= x (\rho - z) - y, \\
  \frac{dz}{dt} &= x y - \beta z.
\end{aligned}
$$

| Property              | Value                                                                                           |
| --------------------- | ----------------------------------------------------------------------------------------------- |
| Full parameter vector | `(sigma, rho, beta, x_init, y_init, z_init)`, defaults `(10, 28, 8/3, 0, 1, 1)`; the prior samples `sigma`, `rho`, `beta` |
| Initial state         | `(x_init, y_init, z_init)`, the state where the integration starts, default $(0, 1, 1)$        |
| State variables       | `x`, `y`, `z`                                                                                   |
| Solver                | `scipy.integrate.solve_ivp` with `method="BDF"`, `rtol=1e-6`, `atol=1e-9`, through `ode.solve_ode`; data sets generated before plan 2026.002 M2 (October 2026) used `rtol=1e-3`, `atol=1e-6`, which only the spec hash in their sidecars shows, not their file names |
| Model settings        | `t_spinup` (default 0), `rtol`, `atol`, and `nt`, `dt` of the time grid                         |
| Stochastic            | no, so `n_replicas` must be 1                                                                   |
| Time grid             | `nt = 4000`, `dt = 0.025`, so $t$ runs from 0 to 99.975                                         |
| States shape          | `(n_samples, 3, 4000)`                                                                          |

`solve_ode` raises `SimulationError` if the solver fails or the right-hand side is not finite. The `states` stage simulates every row, collects the failed ones, and then aborts with the list of failed rows; it does not write a states file with gaps.

## Dynamics

Terms: the _e-folding time_ $\tau$ is the time over which a small difference between two trajectories grows by a factor $e$, $\tau = 1/\lambda$ with $\lambda$ the largest Lyapunov exponent; the _predictability horizon_ is the time after which two trajectories that start a relative distance $\delta$ apart differ by order one, about $\tau \ln(1/\delta)$; the _transient_ is the part of a trajectory before it reaches the attractor; the _spin-up_ is the integration over $t_\mathrm{spinup}$ time units (setting `t_spinup`) before the first time point, whose states are not returned; the _observation window_ is the time span $N_t\, dt$ of the time grid (settings `nt` and `dt`); the _integration time_ is $t_\mathrm{spinup} + N_t\, dt$.

- Time units: dimensionless; Lorenz (1963) scales time by the thermal diffusion time of the convecting layer, and no physical unit is conventional.
- E-folding time: $\tau \approx 1.1$ time units at the classical parameters ($\lambda \approx 0.91$); it changes with the parameters, and trajectories that settle on a stable fixed point (small $\rho$) do not diverge.
- Spin-up: none by default, so the transient from the initial state $(0, 1, 1)$ is part of every trajectory; `--t-spinup` starts the trajectories on the attractor instead.
- Tolerances: the solver error acts as a difference $\delta \approx$ `rtol` between trajectories, so trajectories solved with different tolerances agree only within the predictability horizon, about 15 time units at `rtol = 1e-6`; over $t \in [0, 100)$ the states are reproducible on the same software stack but not a reference solution, whatever the tolerance.
- Observation window for `mcmc`: the integration time must stay well below the predictability horizon, since `manufacture` solves with tighter tolerances than `mcmc`, and since the likelihood becomes very rough in the parameters after a few e-folding times; a suggested start is 10 time units (`nt = 400` at `dt = 0.025`), as in `examples/lorenz63_mcmc_config.toml`.

## Likelihood

`AdditiveNoiseLikelihood` for `manufacture` and `mcmc`: AR(1) noise (`AR1Noise(rho=0.7)`) on every 10th time point of $x$, $y$, and $z$, with `sigma = (0.79, 0.87, 0.80)`, 0.1 times the standard deviation of each variable at the classical parameters. `manufacture` writes the observation to `generated_data/lorenz63/lorenz63_observation.npy` unless the config sets `observation_file`.

## Index selector

`INDEX_SELECTOR` in `factory.py`, a `subsets.RepresentativeShellSelector`, gives each of the subsets `train`, `validation`, and `test` one index set, `representative`: for each target parameter, the sample nearest to it. The targets cover the prior with points on shells of the Gaussian (`subsets.representative_gaussian_quantile_shell_points`):

1. The first target is the prior mean.
2. For each quantile $q$, a shell at the radius $\sqrt{F^{-1}_{\chi^2_3}(q)}$, with $F^{-1}_{\chi^2_3}$ the inverse CDF of the chi-squared distribution with 3 degrees of freedom (`chi2.ppf(q, 3)` in SciPy), in units of the prior standard deviation, which encloses the probability mass $q$ of the untruncated Gaussian. For the quantiles 0.25, 0.5, and 0.75 the radii are 1.10, 1.54, and 2.03.
3. Each shell carries `n_shell` near-uniform directions from a Fibonacci lattice on the sphere, scaled per parameter by the prior standard deviation.
4. Shell $k$ is rotated by the angle $\varphi + k\pi/9$ in the $(\sigma, \rho)$ plane, with $\varphi$ the `offset`, so the points of neighboring shells do not line up; $\beta$ is the unpaired coordinate and is not rotated.

The shell targets per subset (`ShellTargets`):

| Subset       | Quantiles       | `n_shell` | `offset`       | Targets |
| ------------ | --------------- | --------: | -------------- | ------: |
| `train`      | 0.25, 0.5, 0.75 |        13 | 0              |      40 |
| `validation` | 0.25, 0.5, 0.75 |         5 | $\pi/36$ (5°)  |      16 |
| `test`       | 0.25, 0.5, 0.75 |         5 | $\pi/18$ (10°) |      16 |

The different offsets give `validation` and `test` targets that differ from each other and from those of `train`.

Distances are Euclidean after dividing each parameter by the prior's `stddev` (`subsets.nearest_param_index_set`). The manifest stores, per subset, the selected samples and rows, the targets, the selected parameters, and the distances. A subset without targets (an extra split such as `check`) gets no index sets. If two targets select the same sample, the selector prints a warning and that subset gets no `representative` set. This is common in small runs: with `--splits train=200,test=200` (160 `train` and 40 `validation` samples), both `train` and `validation` get no `representative` set.

## Examples

```bash
# small checks
uv run data-factory lorenz63 all --splits check=10 --save-dir <tmp dir>
uv run data-factory lorenz63 all --splits train=20,test=20 --save-dir <tmp dir>

# manufactured observation and posterior sampling
uv run data-factory lorenz63 manufacture --config examples/lorenz63_mcmc_config.toml
uv run data-factory lorenz63 mcmc --config examples/lorenz63_mcmc_config.toml --run-name <name> --save-dir <tmp dir>
```
