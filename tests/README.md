<!--
SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: GPL-3.0-only
-->

# Tests

This folder holds the pytest suite of `scientific_data_factory`. Each section below names a test file, the code it tests, and what each test checks. Run the suite from the repository root with `uv run pytest`, or one file with `uv run pytest tests/<file>`.

Keep this README in sync with the tests; `test_readme.py` fails while it is out of date. Run as a script, `uv run python tests/test_readme.py` reports every test file without a section or with more than one, and every test that is missing, listed twice, or listed but gone. A test method of a `Test*` class is listed as `TestClass.test_method`. Code blocks are ignored, and the order of the rows is not checked. `uv run python tests/test_readme.py --list` prints every test with the first line of its docstring, as a starting point for new rows.

Unit tests of a module in `src/scientific_data_factory/` live in `test_<module>.py`. Tests of a factory's own code live in `test_<factory>_<module>.py`, for example `test_lorenz63_model.py`. Tests that run the whole pipeline live in the files under [Pipeline and command line](#pipeline-and-command-line).

## Shared fixtures and helpers: `conftest.py`, `helpers.py`

`helpers.py` holds plain functions that test modules import with `from helpers import ...`. `dataset_slice(prior, prior_params, subset)` builds a `DatasetSlice` with the given prior params rows and zero states, for tests of selectors and of the selection helpers in `subsets.py`. `GaussianTarget` is an analytic 2-D Gaussian posterior (mean `(1, -2)`, standard deviations `(0.5, 2)`, correlation 0.8) with a wide box prior and the members of `samplers.base.Target`, a module-level frozen dataclass so it pickles into process pools, for the sampler tests. `ToyModel`, `ToyStatistics`, and `TOY_SPEC` are a deterministic model without solver tolerances, its statistics (the mean of `u` and the slope along `q`, which equals `a`), and its factory, the model on `TOY_GRID`, a `Grid` with the irregular axes `q` (4 points) and `x` (5 points), with a `GaussianPrior` over the scalar `a` and the array `w` of shape `(2, 3)`, for `test_likelihoods.py`, `test_manufacture.py`, `test_mcmc.py`, and `test_grid_end_to_end.py`; they are module-level, so spawned pool workers import them. `TOY_SPEC` has no likelihood; tests that need one replace it. `TINY_MCMC_CONFIG` is the text of a tiny `fhn` config (`[spec]` with `nt = 200, dt = 0.2` and the placeholder `OBSERVATION_FILE`, `[manufacture]` with `true_prior_params` `alpha = 0.7, beta = 0.8` and noise level 0.05, `[mcmc]` with emcee, 4 walkers, and 20 steps), and `write_mcmc_config(directory, text, name, observation)` writes a config file whose observation file is `observation` in `directory`, for `test_config.py`, `test_manufacture.py`, `test_mcmc.py`, and `test_cli.py`. `with_observation(spec, directory, true_prior_params)` manufactures and saves an observation and returns the spec that reads it, with the likelihood's `sigma` set to the manufactured one. `shaped(name, *shape)` builds a variable on index axes `i0`, `i1`, ..., and `with_nt(spec, nt)` gives a spec whose model has `nt` time points. `fail_if_called` raises `AssertionError`; those two files patch it over `run_sampler` or `confirm_clean_tree` to show that a step is not reached.

`conftest.py` defines three small factories that run in milliseconds, so tests can go through the CLI without the real models:

| Fixture | Factory |
|---|---|
| `toy_spec` | `toy`: a stochastic noisy line with statistics `ToyStats` and an option `n_vars`. |
| `det_spec` | `det`: a deterministic line without statistics and without options. |
| `loaded_spec` | `toyloaded`: the toy model with parameters loaded from a file (`LoadedPriorParams`). |
| `toy_registry` | Replaces the factory registry with the three factories above. |
| `allow_dirty_tree` | Sets `DATA_FACTORY_ALLOW_DIRTY=1` for every test (autouse), as stdin is no terminal under pytest. |

## Core modules

### `test_diagnostics.py`

Code under test: `diagnostics.py` (`integrated_autocorr_time`, `effective_sample_size`, `split_rhat`, `frozen_chains`, `summarize`).

| Test | Checks that |
|---|---|
| `test_autocorr_time_matches_emcee` | One AR(1) chain gives emcee's `tau` and is within 15 % of the exact 19. |
| `test_ess_of_independent_draws` | Independent draws have an ESS near `n_steps * n_chains`. |
| `test_split_rhat_near_one_for_agreeing_chains` | Chains from the same distribution give R-hat near 1. |
| `test_split_rhat_large_for_shifted_chains` | Chains with shifted means give R-hat above 1.1. |
| `test_frozen_chain_keeps_tau_finite` | One constant chain among moving ones keeps `tau`, ESS, and R-hat finite. |
| `test_all_frozen_gives_nan` | Constant chains give NaN or inf and do not raise. |
| `test_frozen_chains_counts_constant_chains` | `frozen_chains` counts the chains in which no coordinate changes. |
| `test_summarize_discards_and_is_json` | The summary is strict JSON with the right `discard`, `n_kept`, and `n_frozen_chains`. |
| `test_summarize_writes_null_with_note` | With 3 kept steps or all chains constant, the lists hold `None` and `note` names the reason. |
| `test_too_few_steps_raise` | The numerical functions raise `ValueError` below 4 steps. |

### `test_factory.py`

Code under test: `factory.py` (`FactorySpec`: `prior_to_model_maps`, `map_to_model_params`, `settings`, `with_settings`) and the registry in `factories/__init__.py`.

| Test | Checks that |
|---|---|
| `test_map_to_model_params_single_and_batch` | Without maps, `map_to_model_params` writes prior params, in any order, into the model's defaults by name, for one vector and a batch. |
| `test_map_to_model_params_array_parameter` | `map_to_model_params` fills an array parameter and keeps the defaults of the others. |
| `test_map_to_model_params_rejects_a_wrong_length` | `map_to_model_params` rejects a last axis that differs from the prior's layout. |
| `test_map_to_model_params_applies_the_maps` | `map_to_model_params` runs the maps in order, passes an unmapped prior parameter through, and keeps the defaults of the others; a list of maps becomes a tuple. |
| `test_spec_rejects_bad_maps` | A map with a missing input or an input on another grid, an output that reuses a name, and an output that is no model parameter raise. |
| `test_spec_rejects_a_map_that_is_no_variable_map` | An item of `prior_to_model_maps` that is no `VariableMap` raises `TypeError`. |
| `test_spec_settings_collect_and_route` | `settings` collects the spec's own settings (`splits`, `seed`, `n_replicas`, `dtype`) and those of the maps and the model, and `with_settings` routes each value to its owner and rejects unknown names. |
| `test_spec_rejects_a_setting_of_two_members` | Two members that declare a setting of the same name raise. |
| `test_spec_rejects` | An inconsistent spec raises, including empty splits, an unsupported dtype, a prior parameter that is no model parameter, and one on another grid. |
| `test_spec_rejects_components_without_interface` | A model with every member of `Model` that does not subclass it and statistics that are no `Statistics` raise `TypeError` naming the interface to subclass. |
| `test_spec_rejects_components_that_are_no_frozen_dataclass` | The spec runs `check_frozen` on its components and names the field of an undecorated model. |
| `test_spec_accepts` | Valid variants build a spec, including an array parameter. |
| `test_replicas_rejected_for_non_stochastic_model` | `n_replicas > 1` with the non-stochastic FHN model raises. |
| `test_registry_keys_equal_spec_names` | Every registry key is the name of its spec. |

### `test_components.py`

Code under test: `components.py` (`Component`, `check_frozen`, `record_fields`, `to_record`, the capabilities `Recorder`, `Tagger`, `Settable`), on module-level interfaces like `Shape`, with an abstract property `name`, an abstract method `area`, and a `ClassVar` default `kind`. Also the package's implementations of the interfaces.

| Test | Checks that |
|---|---|
| `test_property_implementations_and_class_defaults` | Implementations providing `name` as a property instantiate, `name` is no dataclass field, and a subclass overrides the `ClassVar`. |
| `test_intermediate_base_and_derived_field` | An implementation through an intermediate frozen base with fields instantiates, and an `init=False` field is derived. |
| `test_missing_abstract_member_raises` | An implementation missing an abstract method raises `TypeError`. |
| `test_rejects_non_frozen_implementation_of_a_dataclass_interface` | Python rejects a non-frozen dataclass derived from a frozen dataclass. |
| `test_check_frozen_rejects_classes_that_are_no_frozen_dataclass` | A class without the decorator, a non-frozen dataclass, and undecorated subclasses raise `TypeError` naming the class. |
| `test_check_frozen_walks_tuples_and_mappings` | An offender nested in a tuple or mapping is named with its field path. |
| `test_copies_and_replace_keep_type_and_equality` | `pickle` and `copy.deepcopy` round trips and `dataclasses.replace` keep type and equality, and the instance stays frozen. |
| `test_record_has_type_and_init_fields` | A record holds the type and the init fields, with nested components, tuples, and mappings converted. |
| `test_record_rejects_values` | A non-finite float, a type, and an unknown object raise, naming the field path. |
| `test_registered_components_subclass_their_interface` | Every registered factory's `model`, `prior`, and `statistics` (if any) are instances of `Model`, `Prior`, and `Statistics`. |
| `test_registered_models_have_the_capabilities` | Every registered model is a `Recorder` and `Settable`, and no `Tagger`: the file name tags come from the spec's views. |
| `test_noise_and_sampler_configs_subclass_their_interface` | `GaussianNoise` and `AR1Noise` are `Noise`s, and the three sampler configs are `SamplerConfig`s. |

### `test_config.py`

Code under test: `config.py` (`load_config`, `require_block`, `ConfigFile`, `ManufactureConfig`, `McmcConfig`), on `fhn` with the tiny config of `helpers.py`, and on the toy spec of `helpers.py` with a scalar `a` and an array `w` of shape `(2, 3)`.

| Test | Checks that |
|---|---|
| `test_load_config_reads_every_block` | The tiny config gives the `[spec]` settings, the `[manufacture]` and `[mcmc]` configs, `true_prior_params` in the prior's order, the path, the sha256, and the content, and `record()` gives the file reference. |
| `test_blocks_are_optional_until_a_command_needs_them` | A config of `[spec]` only loads, and `require_block` names a missing block and the file. |
| `test_manufacture_spec_settings_apply_after_spec` | `[manufacture.spec]` holds its own settings and leaves those of `[spec]`. |
| `test_load_config_rejects_bad_keys` | An old or unknown block, an unknown or missing key, a negative seed, a zero noise level, a missing `[mcmc.sampler]`, `n_temps` with emcee, other `true_prior_params` names, a NaN, an integer for a float (suggesting `1.0`), a boolean for an integer, too few emcee walkers, steps not a multiple of `steps_per_sweep`, and an unknown, mistyped, or rejected setting in `[spec]` or `[manufacture.spec]` raise `ValueError` naming the file and the dotted key. |
| `test_missing_sampler_block_is_named` | `[mcmc]` without `[mcmc.sampler]` names the missing block. |
| `test_load_toy_config_true_prior_params_inline_and_file` | An inline nested array and a `.npy` file give the same flat `true_prior_params`; the file is recorded with its path and sha256. |
| `test_load_toy_config_rejects` | A short row, an integer in an array, an array for a scalar, a missing file, a file of the wrong shape, an extra key next to `file`, and a setting the toy spec does not have raise `ValueError` naming the file and the dotted key. |

### `test_grids.py`

Code under test: `grids.py` (`Axis`, `Grid`, `time_grid`, `time_settings`, `uniform_axis`, `index_grid`, `lattice_grid`), on a grid with the irregular axes `q` (4 points) and `x` (5 points).

| Test | Checks that |
|---|---|
| `test_time_grid_has_exactly_nt_points` | A time grid has exactly `nt` float64 points from `t0`. |
| `test_time_grid_rejects` | An invalid `nt` or `dt` raises. |
| `test_time_settings` | `time_settings` gives `nt`, `dt`, and `t0` of a time grid and rejects other grids. |
| `test_axis_points_are_read_only_float64` | An axis stores a read-only float64 copy of its points. |
| `test_axis_rejects` | A name that is no name token, starts with a digit, or is reserved, and points that are empty, not 1-D, not finite, or not strictly increasing raise. |
| `test_uniform_axis_records_its_config` | A uniform axis records `start`, `step`, and `n` instead of its points. |
| `test_axis_equality_and_hash_from_record` | Axes with equal records are equal and hash alike, and copies round trip. |
| `test_grid_shape_and_points` | `shape`, `n_points`, `axis_names`, and `points` are right; an unknown axis raises `KeyError` naming the known axes. |
| `test_empty_grid` | The empty grid has shape `()` and one point. |
| `test_grid_rejects_duplicate_axis_names` | Two axes of the same name raise. |
| `test_record_survives_json` | A record survives a JSON round trip and rebuilds an equal grid. |
| `test_subgrid_copies_points_bit_for_bit` | A subgrid holds `points[::k]` per axis bit for bit. |
| `test_subgrid_rejects` | `subgrid` rejects an unknown axis and a stride below 1. |
| `test_describe` | `describe` gives one entry per axis with its size and range. |
| `test_index_and_lattice_grids` | `index_grid` and `lattice_grid` give the expected axes, including a one-point axis. |

### `test_io.py`

Code under test: `io.py` (`NpyStore`, `writing`, `ArrayInfo`, `sha256_file`), with `summary.SummaryAccumulator` as the summary passed to the writer.

| Test | Checks that |
|---|---|
| `test_blocks_equal_single_write` | Blocks of different sizes give the same file as one write. |
| `test_close_returns_info_and_hides_tmp` | The file appears under its final name only on close. |
| `test_incomplete_write_leaves_nothing` | Abort and an exception inside `writing` leave no file. |
| `test_failing_close_leaves_nothing` | A failing close in `writing` removes the temporary file. |
| `test_write_rejects_wrong_block_shape` | `write` rejects a block that does not match the slice. |
| `test_open_checks_rows_and_existence` | `open` validates existence and the number of rows. |
| `test_summary_sees_every_block` | The accumulator passed as summary sees every written block. |
| `test_summary_sees_stored_values` | The summary describes the values after the cast to the file dtype. |
| `test_info_has_sha256_of_final_file` | `writer.info` after writing describes and hashes the final file. |
| `test_info_raises_before_close_and_after_abort` | `writer.info` raises inside the block and after an aborted write. |
| `test_failing_hash_leaves_nothing` | A hash failing inside close leaves neither file nor temporary file. |

### `test_likelihoods.py`

Code under test: `likelihoods.py` (`ObservationOperator`, `AdditiveNoiseLikelihood`, `observation_axis_path`) and the likelihood checks of `FactorySpec`, on an `fhn` spec with `nt = 200`, the toy spec of `helpers.py` on two axes, `fhnsg`, and `ar1`.

| Test | Checks that |
|---|---|
| `test_observation_operator_selects_and_strides` | The operator selects the named rows in order, strides the time axis, and rejects empty or duplicate names, a stride below 1, and an axis listed twice. |
| `test_observation_operator_strides_per_axis` | On two axes the observed grid copies the points bit for bit, `observe` flattens the grid points, and an unknown axis raises. |
| `test_observed_grid_rejects` | A stride leaving one point and an unknown state name raise `ValueError`, the latter naming the known names. |
| `test_additive_noise_likelihood_rejects` | `sigma` keys other than the observed names, a zero or infinite `sigma`, and an observation file that is no `.npy` path raise `ValueError`. |
| `test_observation_file_is_the_only_setting` | `observation_file` is the likelihood's one setting, and the spec exposes and applies it. |
| `test_data_files_are_the_observation_and_its_axes` | `data_files` gives the observation file and `<stem>_<axis>.npy` next to it. |
| `test_log_likelihood_reads_the_observation` | `check_data` accepts a manufactured observation, and the log-likelihood is the noise model's on the observed output and the float64 data. |
| `test_check_data_rejects_mismatched_files` | Another number of points, other axis points, an observation of the wrong shape, and a missing file are rejected. |
| `test_spec_checks_the_model_output` | The spec rejects an unknown observed state, and AR(1) noise on two axes, naming the factory; Gaussian noise on two axes is accepted. |
| `test_spec_rejects_loaded_prior_and_stochastic_model` | `fhnsg` has no likelihood, and a likelihood on `fhnsg` or `ar1` raises `TypeError` naming `log_density` or `stochastic`. |

### `test_manufacture.py`

Code under test: `manufacture.py` (`manufacture_observation`, `relative_sigma`, `prepare_manufacture`, `manufacture_paths`, `print_manufacture_config`, `execute_manufacture`), on an `fhn` spec with `nt = 200`, the tiny config of `helpers.py`, and the toy spec of `helpers.py` with a Gaussian likelihood on two axes.

| Test | Checks that |
|---|---|
| `test_observation_is_reproducible` | The same seed gives identical data and another seed different data. |
| `test_observation_has_relative_sigma_on_the_observed_grid` | The data are float64 on the observed grid, and `sigma` is the noise level times the std of the clean observed output. |
| `test_relative_sigma_rejects_a_constant_variable` | `sigma` is float64, and a constant variable raises naming its index. |
| `test_tolerances_are_the_model_settings` | The model's `rtol` and `atol` settings change the data within the solver error. |
| `test_observation_on_a_grid_of_two_axes` | A model without tolerances on two axes gives an observation on the `(4, 3)` subgrid with the relative `sigma`. |
| `test_outside_support_raises_before_any_solve` | `true_prior_params` outside the support raises `ValueError` without solving. |
| `test_requires_an_additive_noise_likelihood` | A spec without a likelihood raises `ValueError` and another likelihood type `TypeError`. |
| `test_manufacture_writes_observation_and_axis_files` | `[manufacture.spec]` applies on top of `[spec]`, the dry run writes nothing, and the run writes the float64 observation `(1, 1, 20)` with the posterior view, the seed, and `manufacture` (config, `true_prior_params`, `noise_level`, `sigma`) in its sidecar, and the axis file with the axis view; the mcmc spec's `check_data` accepts them. |
| `test_manufacture_refuses_to_overwrite` | An existing sidecar raises `FileExistsError` naming it, and nothing is written. |
| `test_manufacture_records_true_prior_params_files` | A toy run writes the `q` and `x` axis files bit for bit and records `true_prior_params.w` as file and sha256, also as the activity's input. |

### `test_mcmc.py`

Code under test: `mcmc.py` (`prepare_mcmc`, `mcmc_paths`, `print_mcmc_config`, `execute_mcmc`), on `fhn` with the tiny config of `helpers.py`, its observation manufactured first, and on the toy spec of `helpers.py` with a scalar `a`, an array `w` of shape `(2, 3)`, and two axes; tests that do not need a real run replace `run_sampler`.

| Test | Checks that |
|---|---|
| `test_prepare_reads_and_checks_the_data` | A prepared run has the data files with their resolved paths and sha256 as inputs, the `[spec]` settings in its spec, and the observation loaded. |
| `test_manufacture_settings_do_not_apply_to_mcmc` | `[manufacture.spec]` leaves the spec of the mcmc run unchanged. |
| `test_prepare_raises_usage_errors` | A spec without a likelihood, observation data on another grid, and a config without `[mcmc]` raise `ValueError`, a missing observation `FileNotFoundError`, and a missing package `ImportError`, all before any sampling. |
| `test_run_writes_two_arrays_with_sidecars` | `logpost` and `chain` have the shapes, dtypes, and columns of the plan, the `mcmc` stage, the data files with sha256 as inputs, the seed, the software, the posterior view and its hash, `mcmc` (config file, sha256, content, run name, sampler, `n_steps`), and diagnostics in the chain's sidecar; `logpost`'s `count_nan` matches its non-finite entries. |
| `test_sidecar_records_sampler_name` | For emcee, reddemcee, and pints, every sidecar's `mcmc.sampler` holds the package name and all keys of the sampler config, defaults included; the sampler is a stand-in. |
| `test_run_is_reproducible` | Another run name with the same config gives arrays with identical sha256. |
| `test_run_refuses_to_overwrite` | An existing run raises `FileExistsError` naming every existing file. |
| `test_dry_run_writes_nothing` | Preparing and printing a dry run prints the likelihood, the data files as inputs, and the paths, and writes nothing. |
| `test_invalid_sidecar_content_writes_nothing` | A NaN in the sampler's info raises `ValueError` before any file is written. |
| `test_run_with_frozen_walker_writes_sidecar` | A constant chain is written, counted in `n_frozen_chains`, and warned about, and `-inf` log posterior entries of one chain are counted in that chain's `count_nan` only; a config file rewritten during sampling leaves the recorded sha256 and content those of the original. |
| `test_toy_run_on_two_axes_writes_array_prior_params` | A toy run from a config built in code reads three data files, writes a chain with last axis 7 and per-element diagnostics, records a config without a file, and prints one diagnostics line per variable. |
| `test_chain_does_not_depend_on_n_processes` | Two processes write the chain of one process. |

### `test_models.py`

Code under test: `models.py` (`Model`, `TimeModel`: the declarations `parameters`, `defaults`, `states` and their checks, `default_model_params`, `settings`, `with_settings`) and `statistics.py` (`Statistics.n_stats`), on the factory models, the toy model of `helpers.py`, a model whose declarations are fields, and models with an int, a float, and a tuple setting.

| Test | Checks that |
|---|---|
| `test_class_level_defaults` | `Model` declares `setting_fields = ()` and `stochastic = False`, the toy model keeps them, the `fhn` model declares `rtol` and `atol`, the `lorenz63` and `lorenz96` models `t_spinup`, `rtol`, and `atol`, and `AR1` and the setting models override them. |
| `test_grid_is_required_and_owned` | A model needs its keyword-only `grid`, and its states are variables on it. |
| `test_time_model_rejects_other_grids` | A `TimeModel` rejects a grid not made by `time_grid`. |
| `test_declarations_of_the_factory_models` | The factory models and the toy model declare the expected parameters and states. |
| `test_default_model_params` | `default_model_params` broadcasts each default to its parameter's grid in the layout of the parameters, whatever the key order, as a read-only float64 vector. |
| `test_declarations_are_checked` | Defaults with missing keys or a shape that does not broadcast, duplicate parameters, no states, and a state off the model's grid raise `ValueError`. |
| `test_statistics_count` | `SpikeStatistics().n_stats` is 2, counted from its `names` property. |
| `test_settings_of_fields_and_time_grid` | `settings` describes the setting fields, plus `nt` and `dt` for a time model, with types and defaults. |
| `test_with_settings` | `with_settings` replaces fields and rebuilds the time grid with its `t0`, and rejects unknown names and bad values. |
| `test_settings_read_the_class` | An instance attribute named `setting_fields` is ignored. |

### `test_naming.py`

Code under test: `naming.py` (`file_name`, `check_axis_name`, `mcmc_file_name`).

| Test | Checks that |
|---|---|
| `test_file_name` | `file_name` builds the documented names of the per-split arrays, an axis file, and the manifest, each ending in the first 8 hex digits of the view hash. |
| `test_file_name_rejects` | `file_name` rejects a bad name, a datatype that is neither a datatype nor an axis name, a bad tag token, a hash that is no sha256, and a bad extension. |
| `test_reserved_axis_names_cover_every_datatype` | The reserved axis names are the datatypes (including `manifest`), `mcmc`, and the MCMC datatypes. |
| `test_mcmc_file_name` | `mcmc_file_name` builds the MCMC name for every datatype and an extension. |
| `test_mcmc_file_name_rejects_bad_tokens` | `mcmc_file_name` rejects a bad name, run name, or extension, and a datatype that is no MCMC datatype, such as `observation` or an axis name. |

### `test_noise.py`

Code under test: `noise.py` (`GaussianNoise`, `AR1Noise`).

| Test | Checks that |
|---|---|
| `test_ar1_log_likelihood_matches_multivariate_normal` | AR(1) log-likelihood differences equal the multivariate normal ones with covariance `sigma_k**2 * rho**abs(i-j)` (ship gate). |
| `test_gaussian_log_likelihood_matches_scipy` | Gaussian log-likelihood differences equal the `scipy.stats.norm` ones. |
| `test_sample_is_seeded` | The same rng gives the same noisy sample and another seed differs. |
| `test_ar1_sample_on_any_single_axis` | AR(1) noise on a one-axis grid named `x` equals that on a time grid with the same points. |
| `test_ar1_check_grid_rejects_grid` | `check_grid` of AR(1) noise, and its `sample`, reject a grid with two axes, with one point, or with unevenly spaced points; Gaussian noise accepts two axes. |
| `test_ar1_sample_has_target_std_and_correlation` | A long AR(1) series has its std within 5 % of `sigma` and its lag-1 correlation within 0.05 of `rho`. |
| `test_invalid_rho_raises` | `abs(rho) >= 1` raises `ValueError`. |

### `test_ode.py`

Code under test: `ode.py` (`solve_ode`, `SimulationError`).

| Test | Checks that |
|---|---|
| `test_nan_rhs_raises_simulation_error` | A NaN right-hand side under BDF raises `SimulationError`. |
| `test_finite_rhs_solves` | A finite right-hand side gives the decaying solution. |
| `test_args_are_passed_to_rhs` | `args` follow `t` and `y` in the right-hand side. |
| `test_tolerances_are_passed` | A tighter `rtol` brings the solution closer to the exact one. |
| `test_spinup_starts_before_the_time_points` | The integration starts `t_spinup` before the first time point, and only the time points are returned. |
| `test_negative_spinup_raises` | A negative `t_spinup` raises `ValueError`. |

### `test_pool.py`

Code under test: `pool.py` (`process_pool`); the pool tests spawn two worker processes and use module-level functions of the test file.

| Test | Checks that |
|---|---|
| `test_single_process_yields_none` | One process yields no pool. |
| `test_workers_are_spawned` | Two processes run the work in fresh worker processes that import the module anew. |
| `test_exit_terminates_workers` | An exception inside the block stops running workers at once. |

### `test_posterior.py`

Code under test: `posterior.py` (`LogPosterior`), on an `fhn` spec with `nt = 200, dt = 0.2` and a short `lorenz63` spec, each with a Gaussian likelihood of one observed state and an observation saved by `with_observation`.

| Test | Checks that |
|---|---|
| `test_log_posterior_peaks_near_true_prior_params` | The maximum on a 5x5 grid of step 0.02 around `true_prior_params` is within one grid step, and the grid is not flat. |
| `test_log_posterior_is_prior_plus_likelihood` | The log posterior is the sum of the log prior and the log-likelihood. |
| `test_minus_inf_outside_support` | Points outside the box (`fhn`, `lorenz63`) or rejected by `accept` (`lorenz63`) give `-inf`. |
| `test_simulation_error_gives_minus_inf` | A model raising `SimulationError` gives `-inf`, and a point outside the box gives `-inf` without evaluating the model. |
| `test_pickles_into_pool` | A process pool gives exactly the serial log posterior values. |
| `test_missing_observation_raises_on_first_use` | The log posterior builds without its observation file and raises `FileNotFoundError` at its first value. |
| `test_requires_a_likelihood` | A spec without a likelihood raises `ValueError` naming the factory. |
| `test_initial_points_in_support` | Initial points of `lorenz63` lie in the box and pass `accept`. |
| `test_initial_points_are_reproducible` | Initial points are seeded and differ from the observation noise stream. |

### `test_priors.py`

Code under test: `priors.py` (`GaussianPrior`, `TruncatedGaussianPrior`, `GaussianFieldPrior`, `LoadedPriorParams`, `rejection_sample`), with scalar and array variables.

| Test | Checks that |
|---|---|
| `test_density_priors` | `GaussianPrior`, `TruncatedGaussianPrior`, and `GaussianFieldPrior` are `DensityPrior`s; `LoadedPriorParams` is a `Prior` but no `DensityPrior`. |
| `test_variable_layout_is_cached_and_not_recorded` | `variable_layout` is built once from the variables and stays out of the record, which keys `mean` by variable name. |
| `test_gaussian_sample_shape_and_determinism` | Gaussian samples have the right shape and dtype and are reproducible. |
| `test_gaussian_scalar_draws_are_unchanged` | Scalar variables draw `rng.normal(mean, stddev, (n, d))`, as before array variables. |
| `test_gaussian_array_draws_repeat_mean_and_stddev` | An array variable draws every element from its variable's mean and stddev. |
| `test_gaussian_array_mean_and_std_per_variable` | The sample mean and std of every element match its variable. |
| `test_gaussian_array_log_density_matches_scipy` | Log density differences equal those of the sum of `scipy.stats.norm.logpdf`. |
| `test_truncated_respects_bounds_in_every_dimension` | Truncation applies to all three dimensions. |
| `test_truncated_array_bounds_apply_per_element` | The bounds of an array variable apply to each of its elements, in sampling and in the log density. |
| `test_truncated_low_acceptance_raises` | Bounds rejecting almost all draws raise instead of looping. |
| `test_prior_validation` | Inconsistent prior arguments raise, including no variables, duplicate names, keys that differ from the variable names, and values not keyed by name. |
| `test_rejection_sample_redraws_until_full` | `rejection_sample` redraws until `n_samples` rows are kept. |
| `test_rejection_sample_rejects_empty_request` | `rejection_sample` raises for `n_samples` below 1. |
| `test_objective_and_gradient_formulas` | Objective and gradient match the formulas. |
| `test_objective_rejects_wrong_shape` | Objective, gradient, and the truncated log density reject a wrong `prior_params` shape. |
| `test_log_density_is_negative_objective` | The Gaussian and truncated log density inside the box equal minus the objective. |
| `test_truncated_log_density_is_minus_inf_outside_box` | The truncated log density is `-inf` outside the box and finite on the boundary. |
| `test_field_variable_and_coordinates_in_c_order` | The field variable has the grid's shape and the coordinates run in C order. |
| `test_field_covariance_is_matern` | The covariance equals the closed-form Matérn kernel for `nu` 1/2, 3/2, and 5/2. |
| `test_field_sample_shape_and_covariance` | Field samples have the right shape, mean, and empirical covariance. |
| `test_field_log_density_matches_dense_solve` | The log density equals `-0.5 r C^{-1} r` from a dense solve; a wrong shape raises. |
| `test_field_on_time_grid` | A one-axis time grid carries a field of shape `(Nt,)`. |
| `test_field_rejects` | Invalid `nu`, `stddev`, `length_scale`, `jitter`, and name raise. |
| `test_loaded_params_keeps_file_order` | `LoadedPriorParams` returns the rows in file order as float64. |
| `test_loaded_params_array_variable_uses_flat_size` | The file of an array variable has `flat_size` columns. |
| `test_loaded_params_errors` | A missing split, a missing file, and a wrong shape raise. |
| `test_loaded_params_error_names_resolved_path` | A relative path is reported as its resolved absolute path. |
| `test_loaded_params_rejects_bad_stddev` | A `stddev` of wrong length or with a value `<= 0` raises. |

### `test_provenance.py`

Code under test: `provenance.py` (`git_state`, `confirm_clean_tree`).

| Test | Checks that |
|---|---|
| `test_git_state_clean_untracked_dirty` | The git fields are right for a clean, an untracked, and a dirty state. |
| `test_non_utf8_untracked_name` | A non-UTF-8 untracked file name is listed escaped, not raised. |
| `test_no_repo_gives_none` | A directory outside a repository gives null git fields. |
| `test_confirm_clean_tree_asks_for_mcmc` | `mcmc` on a dirty tree without a terminal and without the variable aborts. |

### `test_finalize.py`

Code under test: `finalize.py` (`generate_manifest`, `manifest_path`), including how it checks a selector's output and writes the index sets, through `cli.run` with the `det` and `toy` factories.

| Test | Checks that |
|---|---|
| `test_finalize_without_statistics` | A factory without statistics has no stats in its manifest, and its selector gets `stats=None`; the manifest has its blocks in order, the finalize view and its hash, and lists the axis files under `artifacts.axes` with axis, file, and sha256. |
| `test_out_of_range_samples_raise` | A selector returning a sample outside the slice raises. |
| `test_bare_array_is_wrapped` | A bare array becomes an index set without info, with absolute samples and rows. |
| `test_replicas_give_sample_level_slices` | Selectors see one row per sample with `R=3`, and the manifest lists the rows of all replicas. |
| `test_manifest_needs_a_train_split` | `generate_manifest` on splits without `train` raises naming the splits. |

### `test_samplers.py`

Code under test: `samplers/base.py` (the configs, `run_sampler`, `package_seeds`, `seeded_global_numpy`, `acceptance_fraction`) and the adapters `samplers/emcee_sampler.py`, `samplers/reddemcee_sampler.py`, and `samplers/pints_sampler.py`, run on `GaussianTarget`.

| Test | Checks that |
|---|---|
| `test_sampler_recovers_gaussian_target` | Each package recovers the Gaussian's mean within 0.1 sd and covariance within 10 % with an ESS of at least 1000 at seed 0 (ship gate). |
| `test_same_seed_gives_identical_result` | Two runs of each package with the same seed give identical results. |
| `test_other_seed_gives_other_result` | Another seed gives another chain for each package. |
| `test_pool_equals_serial` | emcee and reddemcee with a pool of 2 processes give exactly the serial result. |
| `test_pints_parallel_is_reproducible` | Two parallel PINTS runs give identical results. |
| `test_global_numpy_state_is_restored` | reddemcee and PINTS runs leave `np.random`'s global state unchanged. |
| `test_result_layout` | Each package gives the shapes `(n_steps, n_chains, d)`, `(n_steps, n_chains)`, `(n_chains,)`, finite float64 values, and JSON info. |
| `test_progress_false_is_quiet` | With `progress=False`, `capfd` captures no output for each package (it also replaces `sys.stdout` and `sys.stderr`). |
| `test_reddemcee_keeps_cold_chain` | reddemcee's stored log posterior equals the target at every step, as only at `beta = 1`. |
| `test_reddemcee_acceptance_excludes_swaps` | reddemcee's `acceptance` equals the accepted moves of its `beta = 1` row divided by `n_steps`, and the mean of `info["move_fraction"]`, which also counts swaps, is higher. |
| `test_acceptance_is_package_rate` | For emcee and PINTS's `HaarioBardenetACMC`, the `acceptance` equals the number of steps that moved, counted from the starting point, divided by `n_steps`. |
| `test_pints_without_rate_counts_moves` | A PINTS method without `acceptance_rate()` (`PopulationMCMC`) reports `acceptance_fraction(chain)`. |
| `test_package_seeds_are_distinct_and_reproducible` | `package_seeds` gives distinct, reproducible seeds whose first entry equals the single seed. |
| `test_reddemcee_streams_differ` | The stream reddemcee's moves draw from (recorded in `_create_model`) is seeded with the first package seed, the global state with the second, and their first draws differ. |
| `test_reddemcee_gets_likelihood_and_prior` | reddemcee's `log_like` slot gets `TARGET.log_likelihood` and its `log_prior` slot `TARGET.log_prior`. |
| `test_seeded_global_numpy_restores_on_error` | `seeded_global_numpy` restores the global state when its body raises. |
| `test_reddemcee_rejects_hot_chain` | A ladder whose index 0 does not end at `beta = 1` raises `RuntimeError`. |
| `test_invalid_configs_raise` | Unknown moves or methods, `SliceRankShrinkingMCMC`, too few walkers for emcee, steps not a multiple of `steps_per_sweep`, and small counts raise. |
| `test_registry_keys_are_the_packages` | Each key of `SAMPLER_CONFIGS` is its config's `package`. |
| `test_missing_package_names_extra` | A missing package raises `ImportError` naming the `mcmc` extra. |
| `test_acceptance_fraction_counts_moves` | The acceptance fraction, the fallback for PINTS methods without a rate, counts the steps in which any coordinate changed. |

### `test_sidecar.py`

Code under test: `sidecar.py` (`write_sidecar`, `read_sidecar`, `sidecar_path`, `check_input`, `Activity`), and the provenance checks in `stages.py`.

| Test | Checks that |
|---|---|
| `test_round_trip` | A written sidecar reads back with its blocks `artifact`, `activity`, `spec_view`, and `spec_view_sha256` in order, and another schema version raises. |
| `test_corrupt_sidecar_raises` | A sidecar that is not a JSON object raises naming its path. |
| `test_nan_statistics_are_counted` | `count_nan` is right for stats with known NaN rows and 0 for the states; the column entries are top-level only. |
| `test_states_rejects_other_view_and_edited_params` | `states` refuses params whose recorded view has another seed or other replicas, naming the view key, or another view hash, and an edited file. |
| `test_other_seed_names_other_files` | Another seed names other files, so `states` finds no params and names the command with `--seed`. |
| `test_missing_sidecar_names_command` | A missing sidecar names the command with the splits and the model option. |
| `test_other_git_commit_warns` | A params sidecar of another commit warns, not fails. |
| `test_loaded_params_recorded_and_not_rechecked` | The loaded file is in the inputs of the params sidecar's activity and not in its view, and later stages run without it. |
| `test_axis_sidecar_has_only_grid` | The axis file is named by the grid's view, its sidecar holds only that view and no columns; the states sidecar has the column entry `Variable("v0", model.grid).record()` and the model in its view. |
| `test_split_order_does_not_matter` | Rewriting the axis file from another split keeps stats valid. |
| `test_activity_records_seed_and_inputs_of_per_split_files` | An activity finished without inputs, as for an axis file, records neither seed nor inputs; one with inputs records both. |

### `test_spec_views.py`

Code under test: `factory.py` (`FactorySpec.record`, `FactorySpec.view`, `SpecView`, `axis_view`, `STAGE_FIELDS`, `parse_splits`, `format_splits`), and how the stages use the views, through `cli.run`.

| Test | Checks that |
|---|---|
| `test_spec_record_is_json` | Every registry spec records as strict JSON, one key per field, with the types of its members. |
| `test_fhn_record_and_fhnsg_param_files` | The recorded classes, the model's grid, and the run values are right, and `fhnsg` leaves its parameter files out of the record. |
| `test_numpy_values_and_mapping_keys` | Numpy scalars, arrays, and int keys convert; an unsupported type raises. |
| `test_equal_fields_different_class_differ` | Two classes with equal fields give different view hashes in every stage. |
| `test_stable_callables_are_named` | A static method and a function are recorded as `module:qualname`. |
| `test_unstable_callables_raise` | Callables without a stable name raise naming the field. |
| `test_view_hash_stable_and_sensitive` | The view hashes are stable, distinct per stage, and change with a prior value. |
| `test_non_finite_value_raises` | A NaN in the spec raises naming the field path. |
| `test_view_fields_and_tags` | A per-split view holds the fields of its stage plus `n_samples` and records its `scope`, its tags are split, `N`, and `R` above 1, the finalize view holds the record of the stage fields without tags, the posterior view holds `POSTERIOR_FIELDS` with the likelihood, and the axis view holds only the grid. |
| `test_view_rejects` | An unknown stage, a split for finalize, and a split not in the spec raise. |
| `test_stage_and_posterior_fields_cover_the_spec` | The finalize and posterior fields together cover every spec field, the posterior fields have no duplicates, and each stage's fields extend the previous stage's. |
| `test_likelihood_changes_only_the_posterior_view` | A likelihood setting changes the hash of the posterior view and of no stage view. |
| `test_split_views_follow_their_own_split` | Another size of another split changes only the finalize view; seed, the split's size, and dtype change every view; `nt` keeps the params view. |
| `test_splits_setting_parses_and_formats` | `parse_splits` reads `name=n` entries and rejects bad or repeated ones, and `format_splits` joins them. |
| `test_sidecar_view_follows_settings` | `--n-vars` and `--n-replicas` give the view of the spec with the settings, in the sidecar and in the file name. |
| `test_finalize_fields_change_only_finalize_view` | `finalize` reruns on the old data after a finalize-only change. |
| `test_changed_statistics_keep_earlier_views` | New statistics keep the params and states views and need new stats files. |

### `test_stages.py`

Code under test: `stages.py` (`generate_params`, `generate_states`, `generate_stats`, `ExecOptions`); the parallel tests spawn worker processes that import the test models from this file and from `conftest.py`.

| Test | Checks that |
|---|---|
| `test_accept_sees_the_defaults_of_unsampled_parameters` | `accept` receives full params, with the default of the parameter the prior does not sample, and filters the prior params. |
| `test_failed_rows_raise_and_leave_no_file` | NaN rows raise naming their indices and leave no file. |
| `test_params_write_the_axis_files_of_the_prior_grids` | `params` writes the axis files of the grid of an array variable of the prior. |
| `test_sidecar_has_the_view_of_its_stage` | Each sidecar records the view of its stage and split; the params view has no model. |
| `test_ode_nan_rhs_is_a_failed_row` | A NaN ODE right-hand side under BDF is a failed row. |
| `test_parallel_failed_rows_match_serial` | 2 processes raise the serial `SimulationError` with the same message and rows and leave no file. |
| `test_states_and_stats_on_rectilinear_grid` | For `TOY_SPEC` (two-axis grid, array parameter `w`), the states hold the exact model output flattened over the points, the axis files hold the points bit for bit under the grid view's hash, `summarize` gets `(n_state_vars, *grid.shape)` (its slope recovers `a`), and stats record the states and axis files as inputs. |
| `test_states_reject_flat_model_output` | A `TOY_SPEC` model output of the right size but flat shape raises before the reshape. |
| `test_stats_skipped_without_statistics` | `stats` is skipped with a message for a factory without statistics. |
| `test_params_replicas_contiguous_without_shuffle` | `n_replicas = 3` repeats each distinct row in 3 contiguous rows, in a file with the tag `R3`. |
| `test_dtype_setting_changes_the_arrays` | The `dtype` setting `float64` writes float64 arrays under another name. |
| `test_states_replicas` | Replica 0 equals the `R=1` row and the replicas differ. |
| `test_block_rows_do_not_change_states` | `block_rows` 2 and 256 give byte-identical states files. |
| `test_states_without_params_names_command` | A missing params file names the command that creates it. |
| `test_exec_options_reject` | `block_rows` or `n_processes` below 1 raise. |
| `test_unknown_split_is_rejected` | A stage rejects a split that is not in the spec's splits. |

### `test_subsets.py`

Code under test: `subsets.py` (`make_subsets`, `compute_scale`, `get_prior_stddev`, `nearest_param_indices`, `nearest_param_index_set`, `representative_gaussian_quantile_shell_points`, `RepresentativeShellSelector`).

| Test | Checks that |
|---|---|
| `test_subsets_without_replicas` | `N=10` and fraction 0.2 give rows `[0, 8)` and `[8, 10)`. |
| `test_subsets_with_replicas` | `N=10`, `R=3`, and fraction 0.2 give rows `[0, 24)` and `[24, 30)`. |
| `test_empty_validation_and_missing_train` | The validation subset can be empty, and a missing train split raises. |
| `test_standardize_over_training_rows` | `standardize` uses the given rows, read in blocks. |
| `test_constant_and_nan_columns` | A constant and an all-NaN column get `mult = 1` and `constant = True`. |
| `test_pooled_axes_of_states` | States with one `Variable(name, (Nt,))` each pool rows and time into one scale per variable. |
| `test_scaling_none_and_unknown` | `none` gives identity scales and an unknown method raises. |
| `test_get_prior_stddev_raises` | A prior without a stddev raises naming its class. |
| `test_get_prior_stddev` | `get_prior_stddev` returns the stddev of priors that have one. |
| `test_get_prior_stddev_repeats_per_element` | An array variable's stddev is repeated over its elements, for a Gaussian and a loaded prior. |
| `test_get_prior_stddev_rejects_field_prior` | The scalar `stddev` of a field prior raises `TypeError` naming its class. |
| `test_nearest_in_stddev_units` | Distances in prior stddevs pick another row than raw distances. |
| `test_duplicate_target_raises` | Two targets selecting the same sample raise `DuplicateSelectionError`. |
| `test_bad_shapes_raise` | Empty params and mismatching shapes raise. |
| `test_index_set_info` | The wrapped index set holds the targets, the selected params, and the distances. |
| `test_shell_points_shape_and_radii` | The points have the right shape, the mean row, and the chi2 radius per shell. |
| `test_shell_points_dim1` | `d = 1` gives the two points, and more than two raise. |
| `test_shell_points_dim2_equispaced` | The first shell of `d = 2` has equispaced angles. |
| `test_shell_points_dim3_matches_fibonacci_lattice` | `d = 3` matches the closed-form lattice with a per-shell azimuth. |
| `test_shell_points_high_dim_are_spread_out` | Directions for `d >= 4` have near-zero mean and covariance `I / d`. |
| `test_shell_points_rotation_per_shell` | Shell `k` is the base lattice rotated by `offset + k * shell_rotation`. |
| `test_shell_points_zero_rotation_keeps_directions` | `shell_rotation=0` gives the same directions in every shell. |
| `test_shell_points_invalid_inputs` | Infeasible means, stds, quantiles, or `n_shell` raise `ValueError`. |
| `test_shell_points_accept_truncated_gaussian_prior` | A truncated Gaussian prior gives the same points as a Gaussian. |
| `test_shell_points_repeat_array_variable` | An array variable gives one dimension per element, the same points as scalars with repeated moments. |
| `test_shell_points_reject_non_gaussian_prior` | A prior other than the two Gaussians raises `TypeError`. |
| `test_shell_selector_picks_rows_at_the_targets` | The selector finds shuffled target rows among distractors exactly, with their info. |
| `test_shell_selector_ignores_rng` | The selection does not depend on the random number generator. |
| `test_shell_selector_warns_on_duplicate_selection` | A slice too small for distinct samples warns and selects nothing. |
| `test_shell_selector_skips_unknown_subset` | A subset without targets gets no index sets. |
| `test_shell_selector_rejects_non_gaussian_prior` | A prior other than the two Gaussians raises `TypeError`. |
| `test_shell_selector_records_its_targets` | The selector's record holds its shell targets, so they enter the spec hash. |

### `test_summary.py`

Code under test: `summary.py` (`SummaryAccumulator`), fed with blocks of flat vectors of a `VariableLayout`.

| Test | Checks that |
|---|---|
| `test_blocks_equal_numpy_with_nan` | Block-wise results for scalar variables equal numpy on the full array with NaN, and `result` has no `columns` key. |
| `test_state_pooling_over_samples_and_time` | States with one `Variable(name, (Nt,))` each are pooled over samples and timesteps. |
| `test_variable_pools_its_elements` | Each variable, scalar or array, for `(rows, flat_size)` and `(steps, chains, flat_size)` blocks, has the summary of all its elements over the leading axes, with NaN and inf. |
| `test_column_without_finite_values_gives_none` | A variable of only NaN gives `None` and counts every value. |
| `test_block_without_trailing_flat_size_raises` | A block whose trailing axes do not hold exactly `flat_size` entries raises. |

### `test_variables.py`

Code under test: `variables.py` (`Variable`, `VariableLayout`, `chain_variables`, `apply_maps`), on the layout of the variables `a` (scalar), `w` (shape `(2, 3)`), and `b` (scalar), and on chains of elementwise maps.

| Test | Checks that |
|---|---|
| `test_variable_is_scalar_by_default` | A variable without a grid lives on the empty grid, with shape `()` and one point. |
| `test_variable_rejects_empty_name` | An empty name raises `ValueError`. |
| `test_variable_record` | The record of a scalar and of a variable on a grid holds the name and the grid record. |
| `test_variables_compare_by_name_and_grid` | Variables with equal names and grids are equal. |
| `test_variable_layout_rejects` | A variable layout with duplicate names or without variables raises. |
| `test_variable_layout_names_flat_size_and_slices` | `names`, `flat_size`, and `slices` are right. |
| `test_check_keys_names_the_label` | `check_keys` accepts the variable names in any order and otherwise raises naming the label. |
| `test_unflatten_single_row` | `unflatten` splits one row into views of each variable's shape. |
| `test_flatten_unflatten_round_trip_with_batch` | `flatten` inverts `unflatten` exactly on leading batch axes. |
| `test_flatten_from_nested_lists` | `flatten` takes floats and nested lists in any key order. |
| `test_unflatten_rejects_wrong_length` | `unflatten` rejects a last axis of the wrong length and a 0-d array. |
| `test_flatten_rejects` | `flatten` rejects missing or extra keys, a wrong shape, and differing leading axes. |
| `test_broadcast_gives_each_element_its_variables_value` | `broadcast` repeats a scalar per variable over the variable's elements. |
| `test_broadcast_keeps_leading_axes` | A pair per variable gives two flat vectors, one per entry of the pair. |
| `test_broadcast_rejects` | `broadcast` rejects wrong keys and differing leading axes. |
| `test_chain_passes_through_and_appends_outputs` | A chain consumes its inputs, passes the other variables through unchanged, and appends its outputs, in `chain_variables` and `apply_maps`; an empty chain keeps the variables. |
| `test_chain_rejects` | A chain rejects a missing or consumed input, an input on another grid, and an output that reuses a name. |

### `test_variable_maps.py`

Code under test: `variable_maps/elementwise.py` (`Exp`, `Abs`, `Affine`) and `variable_maps/rbf.py` (`RBFExpansion`, `rbf_profile`, `RBF_KERNELS`), on lattices of centers in one to three axes and on output grids with irregular axes.

| Test | Checks that |
|---|---|
| `test_elementwise_maps_keep_the_grid_and_rename` | `Exp`, `Abs`, and `Affine` declare their input and an output of the same grid under the new name, and compute their values. |
| `test_affine_defaults_to_identity` | `Affine` without scale and shift returns its input. |
| `test_elementwise_maps_reject` | An empty output name and a non-finite scale or shift raise. |
| `test_exp_and_abs_of_gaussian_give_lognormal_and_halfnormal` | `Exp` and `Abs` of Gaussian prior params have the moments of the log-normal and half-normal distributions. |
| `test_rbf_variables_and_record` | `RBFExpansion` declares its weights and its output, and its record holds no design matrix. |
| `test_rbf_kernel_profiles` | Each RBF profile equals its closed form in one to four axes; Wendland is 1 at `r = 0` and vanishes for `r >= 1`. |
| `test_rbf_positive_definite_interpolation` | The interpolation matrix of each kernel at random distinct centers in 1D, 2D, and 3D is positive definite. |
| `test_rbf_field_matches_brute_force_sum` | The field equals an explicit loop over points and centers for every kernel on grids of one, two, and three axes, with and without `normalize`. |
| `test_rbf_normalized_unit_weights_give_unit_field` | With `normalize`, unit weights give a unit field. |
| `test_rbf_normalize_rejects_vanishing_kernels` | With `normalize`, a Wendland support that misses an output point raises. |
| `test_rbf_field_follows_the_axis_order` | The field over `(x, t)` is the transpose of the field over `(t, x)`. |
| `test_rbf_pairs_center_axes_with_output_axes_by_output_axes` | Centers with other axis names, even paired with an output grid of another axis order, give the field of the paired axes. |
| `test_rbf_field_batches_rows` | A batch of weights gives the stacked fields. |
| `test_rbf_design_is_cached_and_read_only` | The design matrix is computed once and is read-only. |
| `test_rbf_rejects` | An output grid or `output_axes` that do not pair one output axis per center axis, centers without axes, a `length_scale <= 0`, and an unknown kernel raise. |
| `test_rbf_interior_variance_matches_constant` | The interior variance of the field of Gaussian weights equals `stddev**2 eps**d C / prod(h)` for `gaussian` and `wendland` in 1D to 3D and `imq` in 1D. |
| `test_rbf_interior_kernel_sum_matches_constant` | The interior sum of the kernels, the mean field of unit mean weights, equals `eps**d M / prod(h)` for `gaussian` and `wendland` in 1D to 3D. |
| `test_rbf_gaussian_covariance_is_squared_exponential` | The Gaussian kernel gives a squared-exponential field covariance inside the lattice box. |
| `test_rbf_positive_weights_give_positive_field` | Log-normal and half-normal weights, `Exp` and `Abs` of Gaussian ones, give positive fields for every kernel inside the box. |
| `test_rbf_lognormal_field_moments` | The empirical mean and covariance of fields of log-normal weights match `exp(s**2 / 2) A 1` and `(exp(s**2) - 1) exp(s**2) A A^T`. |
| `test_rbf_on_time_grid` | Centers over `timesteps` give a field of shape `(nt,)` on a time grid. |

## Factories

### `test_fhn_model.py`

Code under test: `factories/fhn/model.py` (`FitzhughNagumo`).

| Test | Checks that |
|---|---|
| `test_simulate_matches_frozen_trajectory` | The trajectory at the default params equals the frozen values. |
| `test_loose_tolerances_match_frozen_trajectory` | The former loose tolerances (`rtol=1e-3`, `atol=1e-6`) still give the frozen loose values. |
| `test_tight_tolerances_change_little` | Tight tolerances give a close but not identical trajectory. |
| `test_nonpositive_tolerance_raises` | A non-positive `rtol` or `atol` raises. |

### `test_lorenz63_model.py`

Code under test: `factories/lorenz63/model.py` (`Lorenz63`).

| Test | Checks that |
|---|---|
| `test_simulate_matches_frozen_trajectory` | The trajectory at the default params equals the frozen values. |
| `test_loose_tolerances_match_frozen_trajectory` | The former loose tolerances (`rtol=1e-3`, `atol=1e-6`) still give the frozen loose values. |
| `test_tight_tolerances_change_little` | Tight tolerances give a close but not identical trajectory. |
| `test_nonpositive_tolerance_raises` | A non-positive `rtol` or `atol` raises. |
| `test_negative_spinup_raises` | A negative `t_spinup` raises. |
| `test_parameters_valid_checks_coefficients_by_name` | Only `sigma`, `rho`, `beta` must be positive, not the initial state. |
| `test_initial_state_is_a_parameter` | The trajectory starts at the initial state of the parameters. |
| `test_spinup_shifts_the_trajectory` | A spin-up of `k` time steps shifts the trajectory by `k` points. |

### `test_lorenz96_model.py`

Code under test: `factories/lorenz96/model.py` (`Lorenz96`, `X_INIT_DEFAULT`).

| Test | Checks that |
|---|---|
| `test_rhs_matches_loop` | The vectorized right-hand side equals the loop over the periodic sites. |
| `test_simulate_starts_at_the_initial_state` | The trajectory has shape `(40, nt)` and starts at `x_init` without spin-up. |
| `test_equilibrium_stays_put` | The uniform state `x = forcing` is an equilibrium. |
| `test_spinup_shifts_the_trajectory` | A spin-up of `k` time steps shifts the trajectory by `k` points. |
| `test_default_initial_state_needs_40_variables` | Other `n_vars` have no default initial state, and `n_vars` below 4 raises. |
| `test_invalid_settings_raise` | A negative `t_spinup` or a non-positive tolerance raises. |

### `test_lorenz96_factory.py`

Code under test: the spec of `factories/lorenz96/factory.py` (`SPEC`, `LIKELIHOOD`, `INDEX_SELECTOR`).

| Test | Checks that |
|---|---|
| `test_prior_maps_to_positive_forcing` | The log-normal prior maps to the forcing and keeps the default initial state. |
| `test_likelihood_observes_even_sites_at_every_time_point` | The operator observes the 20 even sites without a time stride. |
| `test_selector_targets_differ_by_quantiles` | Each subset has its number of targets and shares only the prior mean with the others. |

### `test_fhn_selectors.py`

Code under test: `factories/fhn/selectors.py` (`select_indices`) and its use in `factories/fhn/factory.py`.

| Test | Checks that |
|---|---|
| `test_fhn_selector_wired_into_both_specs` | `fhn` and `fhnsg` use the FHN selector. |
| `test_fhn_selector_picks_nearest_samples` | Each target selects its nearest, distinct sample. |
| `test_fhn_selector_warns_on_duplicate_selection` | A one-sample slice warns and gets no representative set. |
| `test_fhn_selector_skips_unknown_subset` | A subset without targets gets no index sets. |

### `test_lorenz63_factory.py`

Code under test: the index selector `INDEX_SELECTOR` of `factories/lorenz63/factory.py`.

| Test | Checks that |
|---|---|
| `test_selector_wired_into_spec` | `lorenz63` uses its selector, with targets for train, validation, and test. |
| `test_targets_inside_prior_support` | Every target is a distinct, valid parameter inside the truncation bounds. |
| `test_subsets_share_only_the_mean` | The offsets give each subset its own shell points. |
| `test_selector_finds_distinct_samples_at_default_sizes` | Every subset gets a representative set from the parameters the `params` stage writes at the default split sizes and seed. |

## Pipeline and command line

### `test_cli.py`

Code under test: `cli.py` (argument parsing, stage dispatch, exit codes, the dirty-tree prompt, the `mcmc` command), run with the toy factories; the `mcmc` tests add `fhn`, `fhnsg`, and `ar1` to the registry and use the tiny config of `helpers.py`.

| Test | Checks that |
|---|---|
| `test_dry_run_writes_nothing_and_prints_paths` | `--dry-run` prints every path, the manifest `toy_manifest_<hash>.json` included, and writes nothing. |
| `test_model_option_names_states_and_reuses_params` | `--n-vars 3` writes states under another name and reuses the params, whose name does not change. |
| `test_help_shows_spec_defaults` | `--help` shows the defaults of the spec, `--splits` and `--dtype` included, and no `--n-samples`. |
| `test_load_params` | `toyloaded` runs with `--load-params` and needs `--split` for it. |
| `test_replicas_in_names_and_rejected_for_deterministic` | `toy` gets `_R2` names, and the error names the deterministic model. |
| `test_listings_exit_zero` | The bare command lists factories and a factory lists stages. |
| `test_user_errors_exit_2` | User errors exit with status 2 and a message, including a `--split` not in the splits, the removed `--n-samples`, bad `--splits` and `--dtype` values, `finalize` without a `train` split, `--n-processes 0`, and `--n-processes 2` with `params`, `stats`, or `finalize`. |
| `test_model_without_time_grid_has_no_time_options` | A model on two axes rejects `--nt` and `--dt`, also as prefixes of `--dtype`, and its dry run prints the grid and the axis and manifest names. |
| `test_splits_option_and_finalize_skip` | `--splits check=3` writes the files of split `check` and `all` skips finalize with a message; `--split` selects a split without changing its file names. |
| `test_n_processes_flag` | `--n-processes 2` writes the same states bytes as the default run, and a dry run prints `n_processes: 2`. |
| `test_unknown_factory` | An unknown factory returns status 2 and names the known ones. |
| `test_dirty_all` | `all` on a dirty tree runs only with the flag or the variable set to 1. |
| `test_dirty_single_stages_only_warn` | Single stages on a dirty tree run and warn without asking. |
| `test_load_params_rejected_outside_params` | `--load-params` with `states`, `stats`, or `finalize` exits with 2. |
| `test_load_params_accepted_with_params` | The `params` stage accepts `--load-params`. |
| `test_finalize_rejects_split` | `finalize` with `--split` exits with 2. |
| `test_manifest_lists_the_params_of_loaded_files` | The manifest lists the params files with their sha256, and their sidecars name the loaded files in the activity's inputs. |
| `test_finalize_rejects_changed_sidecar_seed` | An edited seed in a states sidecar's view makes `finalize` raise naming `fields.seed`. |
| `test_factory_lists_commands` | A factory lists the stages, `manufacture`, and `mcmc`. |
| `test_manufacture_then_mcmc_end_to_end` | The tiny config manufactures the observation and its axis file with sidecars next to the config, then samples in 2 processes and writes the two arrays with their sidecars. |
| `test_mcmc_without_observation_exits_2` | `mcmc` without the observation file exits with 2, naming the file and the `manufacture` command. |
| `test_n_processes_below_one_exits_2` | `--n-processes 0` exits with 2. |
| `test_mcmc_default_run_name_from_config_stem` | The run name defaults to the config file's stem. |
| `test_mcmc_invalid_run_name_exits_2` | An invalid `--run-name` or config stem exits with 2, the stem case suggesting `--run-name`. |
| `test_commands_reject_specs_without_likelihood` | `manufacture` and `mcmc` of `ar1` and `fhnsg` exit with 2 naming the missing likelihood, also with `--dry-run`, and write nothing. |
| `test_config_error_exits_2` | A config error exits with 2 naming the dotted key for both commands, an unknown or missing block exits with 2 naming it, and a missing config file exits with 2 naming the path. |
| `test_usage_error_comes_before_dirty_tree_check` | `true_prior_params` outside the support exits with 2 before the dirty-tree check. |
| `test_dry_runs_write_nothing` | `--dry-run` of `manufacture` prints the observation paths and writes nothing, and that of `mcmc` prints the run paths, samples nothing, and writes nothing; both skip the dirty-tree check. |
| `test_runtime_error_is_not_exit_2` | An existing observation or run raises `FileExistsError` instead of exiting with 2. |

### `test_seeding.py`

Code under test: `seeding.py`, tested directly (`rng_for`, the stage constants) and through the CLI with the real factories.

| Test | Checks that |
|---|---|
| `test_same_seed_is_bitwise_equal` | Two runs with the same seed give bitwise-equal files. |
| `test_variant_differs` | Another split or another `--seed` gives different rows. |
| `test_replicas` | Params rows and replica 0 match `R=1`, and the replicas differ. |
| `test_lorenz_params_positive` | `lorenz63` runs and saves only positive parameter rows. |
| `test_posterior_stage_differs_from_other_stages` | The posterior stage gives a stream different from the other stages. |

### `test_states_baseline.py`

Code under test: `generate_states` in `stages.py`, run serially for `fhn`, `lorenz63`, and every stochastic registry factory (split `check`, 4 samples, seed 0, `block_rows=3`, 50 time points). The frozen values were generated before the stage was parallelized; `uv run python tests/test_states_baseline.py` prints them for pasting.

| Test | Checks that |
|---|---|
| `test_deterministic_states_match_frozen` | The states of `fhn` and `lorenz63` equal the frozen values of rows 0 and 3. |
| `test_deterministic_summary_matches_frozen` | The sidecar summary means of `fhn` and `lorenz63` equal the frozen means. |
| `test_stochastic_states_match_frozen` | The states of every stochastic factory equal the frozen values of rows 0, 1, 5, and 7, which pins the generator key, and a factory without a frozen entry fails. |

### `test_outputs_baseline.py`

Code under test: `generate_params`, `generate_states`, and `generate_stats` in `stages.py` for `ar1` (2 replicas), `fhn`, and `lorenz63` (split `test`, 4 samples, seed 0, 100 time points), and `load_config`, `prepare_manufacture`, `execute_manufacture`, `prepare_mcmc`, and `mcmc_paths` for an `fhn` config with `x` at stride 3 of `nt = 200, dt = 0.2`, manufactured with `rtol = 1e-8, atol = 1e-10` and sampled with the manufactured `sigma`. The frozen values were generated before plan 2026.005 (grids and shaped variables) and guard that the time series factories keep their values; the frozen file names follow plan 2026.012, were regenerated for the view key `scope` of plan 2026.013, and change with any recorded spec field. `uv run python tests/test_outputs_baseline.py` prints them for pasting. Stride 3 makes the observed time points carry last-bit rounding, so a recomputed grid would fail the test.

| Test | Checks that |
|---|---|
| `test_file_names_match_frozen` | The stages write exactly the frozen file names, sidecars included, per factory. |
| `test_stats_only_for_fhn` | Only `fhn` writes a `stats` file. |
| `test_params_match_frozen` | Rows 0 and 3 of the float32 `params` file equal the frozen values exactly. |
| `test_timesteps_match_frozen` | The float64 `timesteps` file equals the frozen values exactly at four indices. |
| `test_stats_match_frozen` | Rows 0 and 3 of the `fhn` `stats` file equal the frozen values. |
| `test_mcmc_file_names_match_frozen` | `mcmc_paths` gives the frozen file names in order. |
| `test_observed_timesteps_match_frozen` | The 67 observed time points equal the frozen values bit for bit. |
| `test_observation_matches_frozen` | Five values of the observation equal the frozen values. |
| `test_log_posterior_matches_frozen` | The log posterior at `true_prior_params` and at one other point equals the frozen values. |

### `test_states_parallel.py`

Code under test: `generate_states` in `stages.py` with `n_processes` 1 and 2, for `fhn`, `lorenz63`, and every stochastic registry factory (38 rows, `block_rows=6`, 50 time points, so the last block is short), and the pickling of every registered model.

| Test | Checks that |
|---|---|
| `test_process_count_does_not_change_states` | 1 and 2 processes give identical states bytes, sidecar `artifact` block, and view hash (ship gate). |
| `test_every_registered_model_pickles` | The model of every registered factory pickles to an equal model. |

### `test_finalize_end_to_end.py`

Code under test: the whole pipeline of the `fhn` factory through `cli.main` (`stages.py`, `sidecar.py`, `subsets.py`, `finalize.py`), with a short time grid.

| Test | Checks that |
|---|---|
| `test_finalize_is_reproducible_and_detects_tampering` | Running the splits in another order gives the same files and manifest, the scales match the train rows, a validation subset too small for the representative set warns and gets none, and a changed states file makes `finalize` raise. |

### `test_grid_end_to_end.py`

Code under test: the whole pipeline, `manufacture`, and `mcmc` through `cli.run` (`stages.py`, `sidecar.py`, `finalize.py`, `manufacture.py`, `posterior.py`, `mcmc.py`) on the toy factory of `helpers.py` with a Gaussian likelihood of `u` at stride 2 along `x`: a `RectilinearGrid` with the irregular axes `q` (4 points) and `x` (5 points), a scalar `a` and an array `w` of shape `(2, 3)`, `states` in 2 processes, an observation with `true_prior_params.w` from a `.npy` file, and an emcee run (ship gate). The files are written once by a module fixture.

| Test | Checks that |
|---|---|
| `test_file_names` | The factory directory holds exactly the expected names: `prior_params`, `states`, and `stats` of both splits, each with its view hash (unchanged by the likelihood), the shared axis files with the hash of their grid's view, the manifest, and the MCMC arrays. |
| `test_params_columns_and_summary` | `params` is `(rows, 7)` with the column entries `a` `[]` and `w` `[2, 3]` and one summary entry per variable; the mean of `w` pools its six elements. |
| `test_states_are_the_model_output` | `states` is `(rows, 1, 20)` with the column entry `u` `[4, 5]`, and each row reshaped to `(1, 4, 5)` equals the model output exactly. |
| `test_stats_see_the_grid` | `stats` is `(rows, 2)` with scalar column entries, and the slope along `q` equals `a`, so the statistics got shaped states and the grid. |
| `test_axis_files_hold_the_points` | Each axis file holds the grid points bit for bit as float64, with no columns and the grid's view in its sidecar. |
| `test_manifest_scales_per_variable` | The manifest scales have one `add` and `mult` per variable for `params` and per state for `states`, the grid in its view, and one `axes` entry per axis. |
| `test_observation_and_mcmc_files_on_the_subgrid` | `manufacture` writes the axis files of the `(4, 3)` subgrid bit for bit and an observation `(1, 1, 12)` with the column `u` `[4, 3]` and `true_prior_params.w` as file and sha256; the MCMC run writes a chain `(20, 14, 7)` with the column entries of the prior, the three data files as inputs, and the likelihood's strides in its view. |

## Test documentation

### `test_readme.py`

Code under test: `tests/README.md` itself. The file also runs as a script that checks the README or lists the tests.

| Test | Checks that |
|---|---|
| `test_readme_lists_every_test` | This README has a section per test file and lists each of its tests exactly once. |

### `test_doc_links.py`

Code under test: the paths cited in `README.md`, the `AGENTS.md` files, the guides in `docs/`, and `src/`. Plans and release notes are snapshots and are not checked. The file is shared across repositories through the agent setup.

| Test | Checks that |
|---|---|
| `test_doc_links` | Each maintained doc cites only relative links and backticked `docs/` paths that exist; it runs once per doc. |
