---
# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

title: Components, grids, and variables
author: Johann Rudi
co-authored-by: Claude Opus 5.5
date: 2026-12-11
tags:
  - design
  - grid
  - variable
  - interface
---

## Ownership

- **A model owns one grid:** the grid of its states. A model without spatial or temporal structure owns the empty grid, of shape `()`.
- **A prior owns zero or one grid:** the grid of its parameters, e.g. the points of a Gaussian field or the lattice of RBF centers.
- **No other component owns a grid:** statistics and noise receive the grid they need as an argument; the spec, the run config, and the mcmc config hold none.
- **An observation carries the observed grid:** the coordinates of its data, as returned by the observation operator; it is a value, not a component.

## Grids and variables

- **`Axis`:** a name and a read-only `float64` array of strictly increasing points. An axis is either uniform, given by `(start, step, n)`, or explicit, given by its points.
- **`Grid`:** the tensor product of zero or more axes. Its shape is the sizes of the axes; the points of a state or a parameter are flattened in C order.
- **`Variable(name, grid)`:** a named quantity with one value per point of its grid; its shape and number of values are `grid.shape` and `grid.n_points`. A scalar has the empty grid; a vector without coordinates has an index axis `0..n-1`. Its `record()` is `{"name", "grid"}`, the column entry of a sidecar.
- **`VariableLayout`:** the flat layout of several variables, as in the `params` and `states` files, of length `flat_size`. `flatten` and `broadcast` take values by variable name: `flatten` an array per variable, `broadcast` one value per variable for all its elements.
- **Per-variable values by name:** a prior's `mean`, `stddev`, and `bounds` are mappings by variable name; `Prior.variable_layout` is derived from `variables` and not recorded.
- **Constructors:** `time_grid(nt, dt, t0)` gives one uniform axis `timesteps`; `index_grid(axis, n)` gives one index axis; `lattice_grid(axis_names, lower, upper, n_centers)` gives uniform axes in a box.
- **Record, not points:** a uniform axis records `(start, step, n)`, an explicit axis its points. Equality, hashing, and the grid tag `g<sha256[:8]>` come from the record.

## Interfaces

Components are abstract base classes with shared code; capabilities are Protocols named after their method.

| Component | Main method | Capabilities |
|---|---|---|
| `Model` | `simulate(param, rng)` | `Recorder`, `Tagger`, `Settable` |
| `Prior` | `sample(n_samples, rng, split)` | `Recorder`; `Tagger` if it owns a grid |
| `DensityPrior` | `log_density(theta)` | as `Prior` |
| `Statistics` | `summarize(state, grid)` | `Recorder` |
| `Noise` | `sample(clean, sigma, grid, rng)` | `Recorder` |
| `SamplerConfig` | `validate()` | `Recorder` |

| Capability | Methods | Used for |
|---|---|---|
| `Recorder` | `record() -> dict` | spec hash, equality, sidecars, the finalize record |
| `Tagger` | `tag() -> tuple[str, ...]` | file name tokens |
| `Settable` | `settings()`, `with_settings(values) -> Self` | command line flags and the `[simulation]` table of an mcmc config |

- **`Component`:** the base of the components; its `record()` records the init fields, and a field that is a `Recorder` through its own `record()`.
- **Frozen:** every component is a frozen dataclass; `check_frozen` walks a spec and its nested members, and `FactorySpec` calls it.
- **`Model.check_sampled_variables(variables)`:** raises unless each variable of the prior is a model parameter with the same grid; `FactorySpec` calls it.
- **`TimeModel`:** a model on `time_grid`; its settings `nt` and `dt` (flags `--nt` and `--dt`) rebuild the grid.

## Diagram

```
 FactorySpec ──▶ Prior, Model, Statistics?

     Model ──▶ Grid (states)                 Prior ──▶ variables ──▶ Variable ──▶ Grid
     simulate(param, rng)                    sample()                            axes ──▶ Axis
     check_sampled_variables()               │
     │                                       ├─ GaussianPrior, TruncatedGaussianPrior, LoadedParams
     └─ TimeModel  (nt, dt)                  └─ DensityPrior  log_density()
        ├─ AR1                                   ├─ GaussianFieldPrior ──▶ Grid (field points)
        ├─ FitzhughNagumo                        └─ RBFFieldPrior      ──▶ Grid (lattice of centers)
        └─ Lorenz63

     Statistics.summarize(state, grid)   Noise.sample(clean, sigma, grid, rng)
     ObservationOperator.observe(model, state) ──▶ (data, observed grid)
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

package "component" {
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
    + record() : dict[str, Any]
  }
}

package "grid" {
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
    + tag() : tuple[str, ...]
    + describe() : str
  }
}

package "variable" {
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
}

package "model" {
  abstract class Model <<dc>> {
    {static} setting_fields : tuple[str, ...] = ()
    {static} stochastic : bool = False
    + grid : Grid {kw_only}
    + {abstract} /nominal : Mapping[str, float]
    + /parameters : tuple[Variable, ...]
    + {abstract} /state_names : tuple[str, ...]
    + /state_variables : tuple[Variable, ...]
    + /n_parameters : int
    + /n_states : int
    + {abstract} simulate(param: ndarray, rng: Generator) : ndarray
    + check_sampled_variables(variables: tuple[Variable, ...])
    + settings() : Mapping[str, Setting]
    + with_settings(values: Mapping[str, Any]) : Self
    + tag() : tuple[str, ...]
  }
  abstract class TimeModel <<dc>> {
    + __post_init__()
    + settings() : Mapping[str, Setting]
    + with_settings(values: Mapping[str, Any]) : Self
  }
}

package "prior" {
  abstract class Prior <<dc>> {
    + variables : tuple[Variable, ...]
    + /variable_layout : VariableLayout {cached}
    + {abstract} sample(n_samples: int, rng: Generator, split: str) : ndarray
  }
  abstract class DensityPrior <<ABC>> {
    + {abstract} log_density(theta: ndarray) : float
  }
  class GaussianFieldPrior <<dc>> {
    + name : str
    + grid : Grid
    + mean, stddev, length_scale, nu, jitter : float
    + variables : tuple[Variable, ...] {init=False}
    + covariance() : ndarray
    + tag() : tuple[str, ...]
  }
  class RBFFieldPrior <<dc>> {
    + name : str
    + grid : Grid
    + kernel : str
    + length_scale, stddev : float
    + weight_distribution : str
    + variables : tuple[Variable, ...] {init=False}
    + centers() : ndarray
    + design(grid: Grid) : ndarray
    + field(theta: ndarray, grid: Grid) : ndarray
    + tag() : tuple[str, ...]
  }
}

package "other components" {
  abstract class Statistics <<dc>> {
    + {abstract} /names : tuple[str, ...]
    + /n_stats : int
    + {abstract} summarize(state: ndarray, grid: Grid) : ndarray
  }
  abstract class Noise <<dc>> {
    + {abstract} sample(clean, sigma, grid: Grid, rng) : ndarray
  }
}

package "values" {
  class FactorySpec <<dc>> {
    + name : str
    + prior : Prior
    + model : Model
    + statistics : Statistics | None
    .. accept, splits, seed, n_replicas, validation_fraction, scaling, index_selector ..
    + __post_init__()
  }
  class ObservationOperator <<dc>> {
    + state_names : tuple[str, ...]
    + strides : tuple[tuple[str, int], ...]
    + observe(model: Model, state: ndarray) : tuple[ndarray, Grid]
  }
  class Observation <<dc>> {
    + data : ndarray
    + grid : Grid
    .. sigma, theta_true, operator, noise, seed, rtol, atol ..
  }
  class McmcConfig <<dc>> {
    + simulation : Mapping[str, Any]
    .. observation_operator, noise, theta_true, sampler, ... ..
  }
}

Recorder <|.. Component
Recorder <|.. Grid
Recorder <|.. Axis
Tagger <|.. Grid
Tagger <|.. Model
Settable <|.. Model
Tagger <|.. GaussianFieldPrior
Tagger <|.. RBFFieldPrior

Component <|-- Model
Component <|-- Prior
Component <|-- Statistics
Component <|-- Noise
Model <|-- TimeModel
Prior <|-- DensityPrior
DensityPrior <|-- GaussianFieldPrior
DensityPrior <|-- RBFFieldPrior

FactorySpec *-- "1" Prior
FactorySpec *-- "1" Model
FactorySpec *-- "0..1" Statistics
Model *-- "1" Grid : states
GaussianFieldPrior *-- "1" Grid : field points
RBFFieldPrior *-- "1" Grid : centers
Grid *-- "0..*" Axis
Prior *-- "*" Variable
Variable *-- "1" Grid
VariableLayout *-- "*" Variable
Observation *-- "1" Grid : observed
McmcConfig ..> Model : with_settings(simulation)

Statistics ..> Grid : summarize(.., grid)
Noise ..> Grid : sample(.., grid, ..)
ObservationOperator ..> Model : observe(model, state)
@enduml
```

## Grid flow

- **Command line:** `cli.run` adds one flag per setting of `spec.model.settings()` and replaces the model by `model.with_settings(values)`.
- **Stages:** the `params` stage samples on the grids of the prior's variables; the `states` stage calls `model.simulate(param, rng)` on `model.grid`; the `stats` stage calls `statistics.summarize(state, model.grid)`.
- **File names:** a file carries the tags of the `Tagger` members in `STAGE_SPEC_FIELDS[stage]`, in that order.
- **Axis files:** a stage writes one coordinate file per axis of each distinct, non-empty grid of its variables, named by the grid tag.
- **Spec hash:** the sha256 of the records of the stage's fields, after the settings are applied.
- **MCMC:** the `[simulation]` table is applied with `model.with_settings`; the posterior simulates on `model.grid`, and `ObservationOperator.observe` selects the observed states and strides them to the observed grid, which the noise receives.
