<!--
SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: GPL-3.0-only
-->

# Factory `lorenz96`

The Lorenz-96 system (Lorenz 1996), `n_vars = 40` variables on a periodic ring, a standard benchmark for data assimilation, parameter estimation, and learned surrogates. It is chaotic at the classical forcing 8. The factory samples the forcing from a log-normal prior with median 8.

## Layout

- `factory.py` contains the spec `SPEC`: prior, map to the forcing, model, likelihood, index selector `INDEX_SELECTOR`
- `model.py`: the model `Lorenz96` and its default initial state `X_INIT_DEFAULT`

`examples/lorenz96_initial_state.ipynb` computes the default initial state.

## Prior

`GaussianPrior` on `log_forcing`, mapped by `variable_maps.elementwise.Exp` to the model parameter `forcing`, so the forcing $F$ is log-normal and always positive; the spec needs no acceptance filter.

| Prior parameter          | Model parameter | Mean     | Std |
| ------------------------ | --------------- | -------- | --: |
| $\log F$ (`log_forcing`) | $F$ (`forcing`) | $\log 8$ | 0.2 |

The forcing has median 8, and 95% of the draws fall in $[5.4, 11.8]$. The prior covers mostly the chaotic regime; its low end approaches the forcings where the dynamics are only weakly chaotic. Prior params are in log space, so `true_prior_params` of a config sets `log_forcing`.

## Model

`Lorenz96` in `model.py`, with $K$ = `n_vars` variables and the indices taken modulo $K$:

$$
  \frac{dx_k}{dt} = (x_{k+1} - x_{k-2})\, x_{k-1} - x_k + F, \qquad k = 0, \dots, K - 1.
$$

The literature also writes $N$ for $K$ and calls the variables sites or sectors of a latitude circle. The quadratic term moves energy between sites and conserves it, $-x_k$ damps, and the forcing $F$ drives the system.

| Property              | Value                                                                                           |
| --------------------- | ----------------------------------------------------------------------------------------------- |
| Full parameter vector | `forcing`, then `x_init` on the axis `sites` (40 values); defaults `8` and `X_INIT_DEFAULT`; the prior samples `forcing` |
| Initial state         | `x_init`, the state where the integration starts; default `X_INIT_DEFAULT`, a state on the attractor at forcing 8 |
| State variables       | `x0, ..., x39`, one per site                                                                    |
| Solver                | `scipy.integrate.solve_ivp` with `method="DOP853"`, `rtol=1e-6`, `atol=1e-9`, through `ode.solve_ode`; the system is not stiff |
| Model options         | `n_vars`, default 40, a field and no setting, since only 40 has a default initial state        |
| Model settings        | `t_spinup` (default 10), `rtol`, `atol`, and `nt`, `dt` of the time grid                        |
| Stochastic            | no, so `n_replicas` must be 1                                                                   |
| Time grid             | `nt = 2000`, `dt = 0.05`, so $t$ runs from 0 to 99.95                                           |
| States shape          | `(n_samples, 40, 2000)`, 320 KB per sample in float32                                           |

`X_INIT_DEFAULT` is the state after a spin-up of 100 time units at forcing 8 from the equilibrium $x_k = 8$ with a kick of 0.01 at site 0, rounded to 6 decimals. It is stored, since the result of such a long chaotic integration differs between machines.

## Dynamics

Terms: the _e-folding time_ $\tau$ is the time over which a small difference between two trajectories grows by a factor $e$, $\tau = 1/\lambda$ with $\lambda$ the largest Lyapunov exponent; the _predictability horizon_ is the time after which two trajectories that start a relative distance $\delta$ apart differ by order one, about $\tau \ln(1/\delta)$; the _transient_ is the part of a trajectory before it reaches the attractor; the _spin-up_ is the integration over $t_\mathrm{spinup}$ time units (setting `t_spinup`) before the first time point, whose states are not returned; the _observation window_ is the time span $N_t\, dt$ of the time grid (settings `nt` and `dt`); the _integration time_ is $t_\mathrm{spinup} + N_t\, dt$.

- Time units: by Lorenz's convention, 1 time unit is about 5 days, so `dt = 0.05` is about 6 hours.
- E-folding time: $\tau \approx 0.6$ time units at forcing 8 ($\lambda \approx 1.7$), shorter for larger forcing.
- Spin-up: `X_INIT_DEFAULT` lies on the attractor of forcing 8, and the attractor changes with the forcing; the default spin-up of 10 time units (about 17 e-folding times) puts every trajectory on the attractor of its own forcing before the first time point. From the kicked equilibrium, the transient lasts about 3 time units.
- Tolerances: the solver error acts as a difference $\delta \approx$ `rtol` between trajectories, so trajectories solved with different tolerances agree only within the predictability horizon, about 8 time units at `rtol = 1e-6` and forcing 8.
- Observation window for `mcmc`: the integration time must stay well below the predictability horizon, since `manufacture` solves with tighter tolerances than `mcmc`, and since the likelihood becomes very rough in the parameters after a few e-folding times. The forcing acts on the observations through the spin-up too, so `mcmc` needs `t_spinup = 0`, and the observations start at the initial state. A suggested start is 5 time units (`nt = 100` at `dt = 0.05`), as in `examples/lorenz96_mcmc_config.toml`.

## Likelihood

`AdditiveNoiseLikelihood` for `manufacture` and `mcmc`: white Gaussian noise on the 20 even sites $x_0, x_2, \ldots, x_{38}$ at every time point, the common data-assimilation setup, with `sigma = 0.36` per site, 0.1 times the standard deviation of a site at forcing 8. `manufacture` writes the observation to `generated_data/lorenz96/lorenz96_observation.npy` unless the config sets `observation_file`.

## Index selector

`INDEX_SELECTOR` in `factory.py`, a `subsets.RepresentativeShellSelector`, gives each of the subsets `train`, `validation`, and `test` one index set, `representative`: for each target parameter, the sample nearest to it in units of the prior standard deviation of `log_forcing`. The targets are the prior mean and, per quantile $q$, the two points at $\pm\sqrt{F^{-1}_{\chi^2_1}(q)}$ standard deviations, with $F^{-1}_{\chi^2_1}$ the inverse CDF of the chi-squared distribution with 1 degree of freedom (`chi2.ppf(q, 1)` in SciPy). The prior has one dimension, so a shell has at most 2 points and rotation offsets have no effect; the subsets differ by their quantiles:

| Subset       | Quantiles                | Targets | Forcing of the targets besides 8                              |
| ------------ | ------------------------ | ------: | ------------------------------------------------------------- |
| `train`      | 0.1, 0.3, 0.5, 0.7, 0.9  |      11 | 7.80, 8.20, 7.41, 8.64, 6.99, 9.16, 6.50, 9.84, 5.76, 11.12   |
| `validation` | 0.2, 0.6                 |       5 | 7.60, 8.42, 6.76, 9.47                                        |
| `test`       | 0.4, 0.8                 |       5 | 7.20, 8.88, 6.19, 10.34                                       |

A subset without targets (an extra split such as `check`) gets no index sets. If two targets select the same sample, which is common in small runs, the selector prints a warning and that subset gets no `representative` set.

## Examples

```bash
# small checks
uv run data-factory lorenz96 all --splits check=10 --save-dir <tmp dir>
uv run data-factory lorenz96 all --splits train=20,test=20 --save-dir <tmp dir>

# manufactured observation and posterior sampling
uv run data-factory lorenz96 manufacture --config examples/lorenz96_mcmc_config.toml
uv run data-factory lorenz96 mcmc --config examples/lorenz96_mcmc_config.toml --run-name <name> --save-dir <tmp dir>
```
