---
# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

title: Working with the generated files
author: Johann Rudi
co-authored-by: Claude Opus 5.6
date: 2026-12-26
tags:
  - outputs
  - provenance
---

# Working with the generated files

The stages of a factory write arrays as `.npy` files, a JSON **sidecar** with metadata next to each array, and one JSON **manifest** that ties the arrays of a run together. To use the data you only need the manifest; the rest of this guide explains names, shapes, and provenance records.

## Loading data through the manifest

The manifest holds the file names, the row ranges of the subsets, the scales, and the index sets:

```python
import json
from pathlib import Path

import numpy as np

files = Path("generated_data/fhn")
manifest = json.loads((files / "fhn_manifest_c387a8fe.json").read_text())
prior_params = np.load(files / manifest["artifacts"]["train"]["prior_params"]["file"])
lo, hi = manifest["subsets"]["validation"]["rows"]
prior_params_val = prior_params[lo:hi]
s = manifest["scales"]["prior_params"]
prior_params_val_scaled = (prior_params_val + np.array(s["add"])) * np.array(s["mult"])
rep = manifest["index_sets"]["validation"]["representative"]["rows"]  # absolute rows
```

With replicas, the same fields are row ranges and absolute rows. Reshape to group the replicas of a sample, here for `data-factory ar1 all --n-vars 2 --n-replicas 10 --splits train=2000,test=200`:

```python
files = Path("generated_data/ar1")
manifest = json.loads((files / "ar1_manifest_9e98e55a.json").read_text())
R = manifest["spec_view"]["fields"]["n_replicas"]
state = np.load(files / manifest["artifacts"]["train"]["states"]["file"])
state_by_sample = state.reshape(-1, R, *state.shape[1:])  # (n_samples, R, n_vars, nt)
```

## File names

Files are written to `<save-dir>/<factory>/`, by default `./generated_data/<factory>/`:

```text
{name}_{split}_N{N}[_R{R}]_{datatype}_{hash}.npy  # arrays of a split
{name}_{axis}_{hash}.npy                          # points of a grid axis
{name}_manifest_{hash}.json                       # manifest
```

- `datatype`: `prior_params` (written by the `params` stage), `states`, or `stats`
- `N`: the number of distinct parameter samples
- `_R{R}`: the number of replicas per sample, only when `R > 1`
- `axis`: `timesteps` for a time grid; the file is shared by all splits, and is written for the model's grid and for each grid of an array parameter of the prior
- `hash`: the first 8 hex digits of the sha256 of the file's spec view

The **spec view** is the part of the factory spec that a file depends on. Any change to it, such as another `--nt` or `--seed`, gives another file name, so a small check run leaves the files of a full run in place. The view holds:

- `prior_params`: the prior, the maps, the seed, the replicas, the dtype, and the split's number of samples
- `states`: the same and the model
- `stats`: the same as `states` and the statistics
- axis files: only the grid
- manifest: every spec field except the likelihood, which no stage reads

The same factory, split, and spec view give the same files, for any `--n-processes`.

`manufacture` and `mcmc` write names without a hash:

```text
{observation_file}                     # e.g. runs/fhn/fhn_observation.npy, from the config
{observation_file stem}_{axis}.npy     # the points of each observed axis, next to it
{name}_mcmc_{run_name}_{datatype}.npy  # datatype: logpost | chain, in <save-dir>/<factory>/
```

## Array shapes and dtypes

With `rows = n_samples * n_replicas`:

- `prior_params`: `(rows, flat_size)`, the values of the prior's parameters concatenated, each array parameter flattened in C order; `flat_size` is the number of parameters when all are scalars
- `states`: `(rows, n_state_vars, n_points)`, the grid points flattened in C order; `n_points = nt` for a time grid
- `stats`: `(rows, n_stats)`
- axis files such as `timesteps`: `(n_axis_points,)`, float64
- observation: `(1, n_obs_vars, n_obs_points)`, float64, the observed grid points flattened in C order
- `logpost`: `(n_steps, n_chains)`, float32
- `chain`: `(n_steps, n_chains, flat_size)`, float32, in the layout of `prior_params`

The arrays of the stages are float32, or float64 with `--dtype float64`, except the axis files.

The spec's `prior_to_model_maps` map the prior's parameters to the model's parameters, which are not stored. Model parameters that no map sets keep their defaults.

## Manifest

`finalize` writes one manifest per spec, with these top-level keys:

- `kind` (`scientific-data-factory/manifest`) and `schema_version` (1)
- `activity`: the stage, command, start time, duration, and software and git state
- `spec_view` and `spec_view_sha256`: the spec fields of every stage, with the splits, seed, replicas, dtype, and settings
- `artifacts`: file name and sha256 per split and datatype, and under `axes` a list of `{axis, file, sha256}`
- `subsets`: sample and row ranges per subset
- `scales`: scaling per datatype
- `index_sets`: index sets per subset

**Subsets.** `train` and `validation` split the samples of the `train` split: `validation` takes the last 20% by default (`validation_fraction` of the factory spec) and `train` the rest. All replicas of a sample are in the same subset. Every other split is one subset of its own.

**Scales.** They are computed from the `train` subset only, as $\tilde{x} = (x + a)\, m$. The shift $a$ (`add`) and the factor $m$ (`mult`) have one value per parameter, state variable, or statistic, pooled over its elements. Columns without spread have `constant = true` and $m = 1$.

**Index sets.** The factory's index selector chooses them per subset, for example `representative`, the samples nearest to target parameters. A subset can lack an index set, for example in a small run of `fhn`, where two targets select the same sample. The README in each factory's directory describes its selector.

## Sidecars

Every `.npy` has a `.json` with the same name, with `kind` (`scientific-data-factory/artifact`), `schema_version` (1), and these blocks:

- `artifact`: the file name, sha256, format, shape, dtype, columns, and a dataset summary
  - the summary holds `mean`, `std`, `min`, `max`, and `count_nan` (the number of non-finite values) per column or state variable, and is `null` for an axis file
  - `columns` lists the record `{"name", "grid"}` of each parameter, state variable, or statistic; the shape of a column is the number of points per axis of its grid (`n` of a uniform axis, else the length of `points`), and a scalar has a grid without axes
- `activity`: the stage, command, start time, duration, and software and git state; except for axis files of the stages, also the seed and the inputs with their sha256
- `spec_view`: `{scope, split, fields}`, the spec fields the file depends on; `scope` is the stage, `posterior` for the observation and the MCMC files, or `null` for an axis file
- `spec_view_sha256`: the sha256 of `spec_view` as compact JSON with sorted keys
- `manufacture` (the observation only): the config file with its sha256 and content, `true_prior_params`, `noise_level`, and the `sigma` per observed state
- `mcmc` (the MCMC files only): the config file with its sha256 and content, the run name, the sampler, and `n_steps`

`states`, `stats`, and `finalize` refuse inputs whose sha256 or recorded view does not match, and name the view keys that differ.

## Rerunning only some stages

Each stage depends only on part of the spec, so a change needs only the stages that read it:

- the index selector, validation fraction, or scaling: `finalize`
- the statistics: `stats` for each split, then `finalize`

Use the same options as the run that wrote the files (`--splits`, `--n-replicas`, `--seed`, `--dtype`, `--save-dir`, and settings such as `--nt`); other options give other file names, and the stage does not find its inputs.
