<!--
SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: GPL-3.0-only
-->

# Factory `ar1`

Auto-correlated Gaussian noise from a first-order autoregressive process, AR(1). The factory samples the correlation factor and the noise level, and produces one noise series per state variable. It is the only stochastic factory, so it is also the only one that supports replicas (`--n-replicas`).

## Layout

- `factory.py` contains the spec `SPEC`: prior, model, acceptance filter, index selector `INDEX_SELECTOR`
- `model.py`: the model `AR1`

## Prior

`GaussianPrior`, independent Gaussians over both model parameters, filtered by `AR1.parameters_valid`:

| Parameter | Meaning                                            | Mean |  Std |
| --------- | -------------------------------------------------- | ---: | ---: |
| $\rho$    | correlation factor between consecutive time steps  |  0.7 | 0.05 |
| $\sigma$  | noise level, before division by the time step $dt$ | 0.07 | 0.01 |

The acceptance filter (`accept` in the spec) keeps only rows with $\lvert\rho\rvert < 1$ and $\sigma > 0$; rejected rows are redrawn until the split is full (`prior.rejection_sample`). Both limits are more than six standard deviations from the mean, so in practice the filter almost never rejects a draw.

## Model

`AR1` in `model.py`. For each state variable $v$ (`v0`, `v1`, … in code) independently, with $v_i$ its value at the time point $t_i$, $N_t$ = `nt` the number of time points, and $dt$ the spacing of the time grid:

$$
\begin{aligned}
  v_0 &\sim \mathcal{N}\!\left(0,\ \frac{\sigma^2}{dt^2}\right), \\
  v_i &= \rho\, v_{i-1} + \varepsilon_i,
  \qquad \varepsilon_i \sim \mathcal{N}\!\left(0,\ \frac{\sigma^2}{dt^2}\,(1 - \rho^2)\right),
  \quad i = 1, \dots, N_t - 1.
\end{aligned}
$$

The innovation variance $(1 - \rho^2)$ keeps the process stationary: every $v_i$ has marginal standard deviation $\sigma / dt$ (0.35 with the default values and $dt = 0.2$), and the lag-$\ell$ correlation is $\rho^\ell$. The model needs at least two time points to infer $dt$.

| Property              | Value                                                                                                                     |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Full parameter vector | `(rho, sigma)`, defaults `(0.7, 0.07)`; both are sampled                                                                  |
| State variables       | `v0, …, v{n_vars-1}`, all independent with the same parameters                                                            |
| Model settings        | `n_vars` (CLI `--n-vars`), default 1, at least 1, in file names as `nvars{n}`; and `nt`, `dt` of the time grid           |
| Stochastic            | yes; each row (sample $j$, replica $r$) draws its noise from its own generator `rng_for(seed, split, STATES_STAGE, j, r)` |
| Time grid             | `nt = 2000`, `dt = 0.2`, so $t$ runs from 0 to 399.8                                                                      |
| States shape          | `(rows, n_vars, 2000)` with `rows = n_samples * n_replicas`                                                               |

Replicas of one sample share the parameter row (rows are repeated contiguously in the `prior_params` file) and differ only in their noise. The default of `n_replicas` is 1.

## Index selector

`INDEX_SELECTOR` in `factory.py`, a `subsets.RepresentativeShellSelector`, gives each of the subsets `train`, `validation`, and `test` one index set, `representative`: for each target parameter, the sample nearest to it. The targets cover the prior with points on shells of the Gaussian (`subsets.representative_gaussian_quantile_shell_points`):

1. The first target is the prior mean $(\rho, \sigma) = (0.7, 0.07)$.
2. For each quantile $q$, a shell at the radius $\sqrt{F^{-1}_{\chi^2_2}(q)}$, with $F^{-1}_{\chi^2_2}$ the inverse CDF of the chi-squared distribution with 2 degrees of freedom (`chi2.ppf(q, 2)` in SciPy), in units of the prior standard deviation, which encloses the probability mass $q$ of the Gaussian. For the quantiles 0.25, 0.5, and 0.75 the radii are 0.76, 1.18, and 1.67.
3. Each shell carries `n_shell` equispaced directions on the circle, scaled per parameter by the prior standard deviation $(0.05, 0.01)$, so the shells are ellipses in $(\rho, \sigma)$.
4. Shell $k$ is rotated by the angle $\varphi + k\pi/9$ in the $(\rho, \sigma)$ plane, with $\varphi$ the `offset`, so the points of neighboring shells do not line up.

The shell targets per subset (`ShellTargets`):

| Subset       | Quantiles       | `n_shell` | `offset`       | Targets |
| ------------ | --------------- | --------: | -------------- | ------: |
| `train`      | 0.25, 0.5, 0.75 |        13 | 0              |      40 |
| `validation` | 0.25, 0.5, 0.75 |         5 | $\pi/36$ (5°)  |      16 |
| `test`       | 0.25, 0.5, 0.75 |         5 | $\pi/18$ (10°) |      16 |

The different offsets give `validation` and `test` targets that differ from each other and from those of `train`. All targets lie well inside the acceptance region $\lvert\rho\rvert < 1$, $\sigma > 0$.

Distances are Euclidean after dividing each parameter by the prior's `stddev` (`subsets.nearest_param_index_set`). The selector picks distinct samples; with replicas, the manifest lists each selected sample and all of its `n_replicas` rows. The manifest also stores the targets, the selected parameters, and the distances. A subset without targets (an extra split such as `check`) gets no index sets. If two targets select the same sample, which is common in small runs, the selector prints a warning and that subset gets no `representative` set.

## Examples

```sh
# small check with two variables
uv run data-factory ar1 all --splits check=10 --n-vars 2 --save-dir <tmp dir>

# 2000 distinct samples with 10 replicas each: ar1_train_N2000_R10_*.npy, 20000 rows
uv run data-factory ar1 all --splits train=2000,test=200 --n-replicas 10 --save-dir <tmp dir>
```
