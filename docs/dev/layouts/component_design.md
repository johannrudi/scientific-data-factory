---
# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

title: Components, grids, and variables
author: Johann Rudi
co-authored-by: Claude Opus 5.5
date: 2026-12-15
tags:
  - design
  - grid
  - variable
  - interface
---

## Ownership

- **A model owns the grid of its states:** a model without spatial or temporal structure owns the empty grid, of shape `()`. A model parameter on a grid of its own, such as a stimulus, carries that grid in its `Variable`.
- **A prior owns zero or one grid:** the grid of its parameters, e.g. the points of a Gaussian field; a prior over variables on grids, such as RBF weights on a lattice of centers, carries them in its variables.
- **A variable map owns no grid:** its input and output variables carry the grids, e.g. the centers and the output points of an RBF expansion.
- **No other component owns a grid:** statistics, noise, and the likelihood receive the grid or the model they need as an argument; the spec, the execution options, and the config file hold none.
- **The observation operator derives the observed grid:** `ObservationOperator.observed_grid(model)` strides `model.grid`; the manufactured `Observation` carries that grid, and its axis files lie next to the observation file.

## Grids and variables

- **`Axis`:** a name and a read-only `float64` array of strictly increasing points. An axis is either uniform, given by `(start, step, n)`, or explicit, given by its points.
- **`Grid`:** the tensor product of zero or more axes. Its shape is the sizes of the axes; the points of a state or a parameter are flattened in C order.
- **`Variable(name, grid)`:** a named quantity with one value per point of its grid; its shape and number of values are `grid.shape` and `grid.n_points`. A scalar has the empty grid; a vector without coordinates has an index axis `0..n-1`. Its `record()` is `{"name", "grid"}`, the column entry of a sidecar.
- **`VariableLayout`:** the flat layout of several variables, as in the `prior_params` and `states` files, of length `flat_size`. `flatten` and `broadcast` take values by variable name: `flatten` an array per variable, `broadcast` one value per variable for all its elements.
- **`VariableMap`:** a deterministic map that consumes its `inputs` and adds its `outputs` under new names; the other variables pass through. `chain_variables` checks a chain of maps on variables, and `apply_maps` applies it to values by name.
- **Per-variable values by name:** a prior's `mean`, `stddev`, and `bounds` are mappings by variable name; `Prior.variable_layout` is derived from `parameters` and not recorded.
- **Constructors:** `time_grid(nt, dt, t0)` gives one uniform axis `timesteps`; `index_grid(axis, n)` gives one index axis; `lattice_grid(axis_names, lower, upper, n_centers)` gives uniform axes in a box.
- **Record, not points:** a uniform axis records `(start, step, n)`, an explicit axis its points. Equality and hashing come from the record, and so does the hash of the grid's axis view, which names its axis files.

## Interfaces

Components are abstract base classes with shared code; capabilities are Protocols named after their method.

| Component | Main method | Capabilities |
|---|---|---|
| `Model` | `simulate(model_params, rng)` | `Recorder`, `Settable` |
| `Prior` | `sample(n_samples, rng, split)` | `Recorder`, `Settable` |
| `DensityPrior` | `log_density(prior_params)` | as `Prior` |
| `VariableMap` | `apply(values)` | `Recorder`, `Settable` |
| `Statistics` | `summarize(state, grid)` | `Recorder`, `Settable` |
| `Noise` | `sample(clean, sigma, grid, rng)`, `log_likelihood(predicted, observed, sigma)` | `Recorder` |
| `Likelihood` | `log_likelihood(state, model)`, `check_model_output(model)` | `Recorder`, `Settable` |
| `SamplerConfig` | `validate()` | `Recorder` |
| `FactorySpec` | `view(stage, split)`, `posterior_view()` | `Recorder`, `Settable` |
| `SpecView` | `sha256()` | `Recorder`, `Tagger` |

| Capability | Methods | Used for |
|---|---|---|
| `Recorder` | `record() -> dict` | spec views and their hashes, equality, sidecars, the manifest |
| `Tagger` | `tag() -> tuple[str, ...]` | file name tokens of a spec view: the split, `N{n}`, and `R{r}` above 1 |
| `Settable` | `settings()`, `with_settings(values) -> Self` | command line flags and the `[spec]` and `[manufacture.spec]` blocks of a config file |

- **`Component`:** the base of the components; its `record()` records the init fields, and a field that is a `Recorder` through its own `record()`. Its `settings()` describes the fields named in `setting_fields`, and `with_settings` replaces them.
- **Frozen:** every component is a frozen dataclass; `check_frozen` walks a spec and its nested members, and `FactorySpec` calls it.
- **Prior to model:** `FactorySpec` runs the prior's parameters through `chain_variables(prior_to_model_maps, ...)` and raises unless each result is a model parameter with the same grid; `map_to_model_params` applies the maps and fills the other model parameters with their defaults.
- **One settings namespace:** `FactorySpec.settings()` collects its own settings `splits`, `seed`, `n_replicas`, and `dtype` and the settings of the prior, the maps, the model, the statistics, and the likelihood, and rejects a name declared twice; `FactorySpec.with_settings` routes each value to its owner.
- **Spec views:** `FactorySpec.view(stage, split)` is a `SpecView(scope, split, fields)` with the fields of `STAGE_FIELDS[stage]` from `record()`, plus the split's `n_samples`; the finalize view has no split. `posterior_view()` holds the fields of `POSTERIOR_FIELDS` under the scope `posterior`, for the observation and the MCMC files; finalize and `POSTERIOR_FIELDS` together cover every field. `axis_view(grid)` holds only the grid.
- **`TimeModel`:** a model on `time_grid`; its settings `nt` and `dt` (flags `--nt` and `--dt`) rebuild the grid.
- **`Likelihood`:** the spec's optional `likelihood` compares the model's states with data; `FactorySpec` calls `check_model_output(model)`, and `check_data(model)` and `data_files(model)` serve mcmc. `AdditiveNoiseLikelihood(operator, noise, sigma, observation_file)` observes the states, loads the observation lazily, and asks the noise for the log density of the residual.

## Diagram

```
 FactorySpec ──▶ Prior, prior_to_model_maps, Model, Statistics?, Likelihood?
 prior.sample ──▶ prior_params ──▶ map_to_model_params ──▶ model_params ──▶ model.simulate

     Model ──▶ Grid (states)                 Prior ──▶ parameters ──▶ Variable ──▶ Grid
     simulate(model_params, rng)             sample()                             axes ──▶ Axis
     │                                       ├─ GaussianPrior, TruncatedGaussianPrior, LoadedPriorParams
     └─ TimeModel  (nt, dt)                  └─ DensityPrior  log_density()
        ├─ AR1                                   └─ GaussianFieldPrior ──▶ Grid (field points)
        ├─ FitzhughNagumo
        └─ Lorenz63                          VariableMap ──▶ inputs, outputs ──▶ Variable
                                             apply(values)
                                             ├─ ElementwiseMap  Exp, Abs, Affine
                                             └─ RBFExpansion  (weights on centers ──▶ field)

     Statistics.summarize(state, grid)   Noise.sample(clean, sigma, grid, rng)
     Likelihood.log_likelihood(state, model)
     └─ AdditiveNoiseLikelihood ──▶ ObservationOperator.observe(model, state) ──▶ data
                                    Noise.log_likelihood(predicted, observed, sigma)
```

<!--
Render PlantUML with the command:
  plantuml -tsvg docs/dev/layouts/component_design.md
-->

```plantuml
@startuml
hide empty members
skinparam classAttributeIconSize 0
skinparam packageStyle rectangle

package "components" {
  interface Recorder <<Protocol>> {
    + record() : dict[str, Any]
  }
  interface Tagger <<Protocol>> {
    + tag() : tuple[str, ...]
  }
  interface Settable <<Protocol>> {
    + settings() : Mapping[str, Setting]
    + with_settings(values: Mapping[str, Any]) : Self
  }
  class Setting <<dc>> {
    + type : type
    + default : Any
    + help : str
  }
  abstract class Component <<ABC>> {
    {static} setting_fields : tuple[str, ...] = ()
    + record() : dict[str, Any]
    + settings() : Mapping[str, Setting]
    + with_settings(values: Mapping[str, Any]) : Self
  }
}

package "grids" {
  class Axis <<dc>> {
    + name : str
    + points : ndarray {read-only}
    + uniform : tuple[float, float, int] | None
    + {static} uniform(name, start, step, n) : Axis
    + record() : dict[str, Any]
  }
  class Grid <<dc>> {
    + axes : tuple[Axis, ...] = ()
    + /shape : tuple[int, ...]
    + /n_points : int
    + /axis_names : tuple[str, ...]
    + points(name: str) : ndarray
    + subgrid(strides: Mapping[str, int]) : Grid
    + record() : dict[str, Any]
    + describe() : str
  }
}

package "variables" {
  class Variable <<dc>> {
    + name : str
    + grid : Grid = Grid()
    + record() : dict[str, Any]
  }
  class VariableLayout <<dc>> {
    + variables : tuple[Variable, ...]
    + /names, /flat_size, /slices
    + check_keys(values: Mapping[str, Any], label: str)
    + flatten(values: Mapping[str, ArrayLike]) : ndarray
    + unflatten(flat: ndarray) : dict[str, ndarray]
    + broadcast(values: Mapping[str, ArrayLike]) : ndarray
  }
  abstract class VariableMap <<dc>> {
    + {abstract} /inputs : tuple[Variable, ...]
    + {abstract} /outputs : tuple[Variable, ...]
    + {abstract} apply(values: Mapping[str, ndarray]) : dict[str, ndarray]
  }
}

package "variable_maps" {
  abstract class ElementwiseMap <<dc>> {
    + input : Variable
    + output : str
    + {abstract} function(values: ndarray) : ndarray
  }
  class "Exp, Abs, Affine" as Elementwise <<dc>>
  class RBFExpansion <<dc>> {
    + input : Variable
    + output : Variable
    + output_axes : tuple[str, ...]
    + kernel : str
    + length_scale : float
    + normalize : bool
    + /design : ndarray {cached}
  }
}

package "models" {
  abstract class Model <<dc>> {
    {static} stochastic : bool = False
    + grid : Grid {kw_only}
    + {abstract} /parameters : tuple[Variable, ...]
    + {abstract} /defaults : Mapping[str, ArrayLike]
    + {abstract} /states : tuple[Variable, ...]
    + default_model_params() : ndarray
    + {abstract} simulate(model_params: ndarray, rng: Generator) : ndarray
  }
  abstract class TimeModel <<dc>> {
    + __post_init__()
    + settings() : Mapping[str, Setting]
    + with_settings(values: Mapping[str, Any]) : Self
  }
}

package "priors" {
  abstract class Prior <<dc>> {
    + parameters : tuple[Variable, ...]
    + /variable_layout : VariableLayout {cached}
    + {abstract} sample(n_samples: int, rng: Generator, split: str) : ndarray
  }
  abstract class DensityPrior <<ABC>> {
    + {abstract} log_density(prior_params: ndarray) : float
  }
  class GaussianFieldPrior <<dc>> {
    + name : str
    + grid : Grid
    + mean, stddev, length_scale, nu, jitter : float
    + parameters : tuple[Variable, ...] {init=False}
    + covariance() : ndarray
  }
}

package "other components" {
  abstract class Statistics <<dc>> {
    + {abstract} /names : tuple[str, ...]
    + /n_stats : int
    + {abstract} summarize(state: ndarray, grid: Grid) : ndarray
  }
  abstract class Noise <<dc>> {
    + check_grid(grid: Grid)
    + {abstract} sample(clean, sigma, grid: Grid, rng) : ndarray
    + {abstract} log_likelihood(predicted, observed, sigma) : float
  }
}

package "likelihoods" {
  abstract class Likelihood <<dc>> {
    + {abstract} check_model_output(model: Model)
    + {abstract} log_likelihood(state: ndarray, model: Model) : float
    + check_data(model: Model)
    + data_files(model: Model) : tuple[Path, ...]
  }
  class ObservationOperator <<dc>> {
    + state_names : tuple[str, ...]
    + strides : tuple[tuple[str, int], ...]
    + observed_grid(model: Model) : Grid
    + observe(model: Model, state: ndarray) : ndarray
  }
  class AdditiveNoiseLikelihood <<dc>> {
    {static} setting_fields = ("observation_file",)
    + operator : ObservationOperator
    + noise : Noise
    + sigma : Mapping[str, float]
    + observation_file : str
    + /observation : ndarray {cached}
  }
}

package "values" {
  class FactorySpec <<dc>> {
    + name : str
    + prior : Prior
    + prior_to_model_maps : tuple[VariableMap, ...] = ()
    + model : Model
    + statistics : Statistics | None
    + likelihood : Likelihood | None = None
    .. accept, splits, seed, n_replicas, dtype, validation_fraction, scaling, index_selector ..
    + __post_init__()
    + map_to_model_params(prior_params: ndarray) : ndarray
    + record() : dict[str, Any]
    + view(stage: str, split: str | None) : SpecView
    + posterior_view() : SpecView
    + settings() : dict[str, Setting]
    + with_settings(values: Mapping[str, Any]) : FactorySpec
  }
  class SpecView <<dc>> {
    + scope : str | None
    + split : str | None
    + fields : Mapping[str, Any]
    + record() : dict[str, Any]
    + sha256() : str
    + tag() : tuple[str, ...]
  }
  class Observation <<dc>> {
    + data : ndarray
    + sigma : ndarray
    + grid : Grid
  }
  class ConfigFile <<dc>> {
    + spec_settings : Mapping[str, Any]
    + manufacture : ManufactureConfig | None
    + mcmc : McmcConfig | None
    .. path, sha256, content ..
  }
}

Recorder <|.. Component
Settable <|.. Component
Recorder <|.. Grid
Recorder <|.. Axis
Recorder <|.. FactorySpec
Settable <|.. FactorySpec
Recorder <|.. SpecView
Tagger <|.. SpecView

Component <|-- Model
Component <|-- Prior
Component <|-- VariableMap
Component <|-- Statistics
Component <|-- Noise
Component <|-- Likelihood
Likelihood <|-- AdditiveNoiseLikelihood
Model <|-- TimeModel
Prior <|-- DensityPrior
DensityPrior <|-- GaussianFieldPrior
VariableMap <|-- ElementwiseMap
ElementwiseMap <|-- Elementwise
VariableMap <|-- RBFExpansion

FactorySpec *-- "1" Prior
FactorySpec *-- "*" VariableMap : prior_to_model_maps
FactorySpec *-- "1" Model
FactorySpec *-- "0..1" Statistics
FactorySpec *-- "0..1" Likelihood
AdditiveNoiseLikelihood *-- "1" ObservationOperator
AdditiveNoiseLikelihood *-- "1" Noise
Model *-- "1" Grid : states
GaussianFieldPrior *-- "1" Grid : field points
Grid *-- "0..*" Axis
Prior *-- "*" Variable
VariableMap ..> Variable : inputs, outputs
Variable *-- "1" Grid
VariableLayout *-- "*" Variable
Observation *-- "1" Grid : observed
ConfigFile ..> FactorySpec : with_settings(spec_settings)
FactorySpec ..> SpecView : view(stage, split), posterior_view()

Statistics ..> Grid : summarize(.., grid)
Noise ..> Grid : sample(.., grid, ..)
ObservationOperator ..> Model : observe(model, state)
@enduml
```

## Grid flow

- **Command line:** `cli.run` adds one flag per setting of `spec.settings()` and replaces the spec by `spec.with_settings(values)`.
- **Stages:** the `params` stage samples on the grids of the prior's parameters and writes the `prior_params` file; the `states` stage maps them with `spec.map_to_model_params` and calls `model.simulate(model_params, rng)` on `model.grid`; the `stats` stage calls `statistics.summarize(state, model.grid)`.
- **File names:** a per-split file is named by its view `spec.view(stage, split)`: the view's tags, the datatype, and the first 8 hex digits of the view's hash; the manifest by the finalize view, without tags.
- **Axis files:** a stage writes one coordinate file per axis of each distinct, non-empty grid of its variables, named by the hash of `axis_view(grid)`.
- **View hash:** the sha256 of the view's record as compact JSON with sorted keys, after the settings are applied; the sidecar holds the view and its hash, and the input checks compare them.
- **Manufacture and MCMC:** the `[spec]` block, and for manufacture also `[manufacture.spec]`, is applied with `spec.with_settings`; the model simulates on `model.grid`, and `ObservationOperator.observe` selects the observed states and strides them to `observed_grid(model)`, which the noise receives. Manufacture writes the observation and one file per observed axis; mcmc reads them through the likelihood.
