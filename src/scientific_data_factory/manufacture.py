# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Manufactured observations: synthetic data for a spec's `AdditiveNoiseLikelihood`.

`manufacture_observation` simulates the model at true prior params, observes
the output with the likelihood's operator, and adds one draw of the
likelihood's noise model with `sigma = noise_level * std(clean)` per observed
variable. `execute_manufacture` writes the data to the likelihood's
`observation_file` and the points of each observed axis next to it, each with
a sidecar; it never overwrites a file.
"""

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scientific_data_factory.config import ConfigFile, ManufactureConfig, require_block
from scientific_data_factory.factory import FactorySpec, axis_view
from scientific_data_factory.grids import Grid
from scientific_data_factory.io import NpyStore, writing
from scientific_data_factory.likelihoods import AdditiveNoiseLikelihood
from scientific_data_factory.posterior import LogPosterior, require_likelihood
from scientific_data_factory.seeding import POSTERIOR_STAGE, rng_for
from scientific_data_factory.sidecar import Activity, sidecar_path, write_sidecar
from scientific_data_factory.stages import _print_block
from scientific_data_factory.summary import SummaryAccumulator
from scientific_data_factory.variables import Variable, VariableLayout

# --------------------------------------
# Observation
# --------------------------------------


@dataclass(frozen=True, eq=False)
class Observation:
    """A manufactured observation; eq=False, since the fields are arrays.

    Attributes:
        data: Noisy observation, float64, shape `(n_obs_vars, n_obs_points)`.
        sigma: Noise standard deviation per observed variable, float64, shape
            `(n_obs_vars,)`.
        grid: Observed grid, the coordinates of `data`.
    """

    data: np.ndarray
    sigma: np.ndarray
    grid: Grid


def additive_noise_likelihood(spec: FactorySpec) -> AdditiveNoiseLikelihood:
    """Return the likelihood of a spec that can be manufactured.

    Args:
        spec: Factory spec.

    Returns:
        `spec.likelihood`.

    Raises:
        ValueError: If the spec has no likelihood.
        TypeError: If the likelihood is no `AdditiveNoiseLikelihood`.
    """
    likelihood = require_likelihood(spec)
    if not isinstance(likelihood, AdditiveNoiseLikelihood):
        raise TypeError(
            f"factory {spec.name!r}: manufacture needs an AdditiveNoiseLikelihood, "
            f"got {type(likelihood).__name__}"
        )
    return likelihood


def relative_sigma(clean: np.ndarray, noise_level: float) -> np.ndarray:
    """Return `noise_level * clean.std(axis=1)`.

    Args:
        clean: Noise-free observation, shape `(n_obs_vars, n_obs_points)`.
        noise_level: Noise standard deviation relative to the std of each
            variable.

    Returns:
        Float64 standard deviations, shape `(n_obs_vars,)`.

    Raises:
        ValueError: If a variable is constant over the observed points, so
            its std is 0.
    """
    sigma = noise_level * np.asarray(clean, dtype=np.float64).std(axis=1)
    zero = np.flatnonzero(sigma == 0)
    if zero.size:
        raise ValueError(
            f"observed variables {zero.tolist()} are constant over the observed "
            "points; their noise standard deviation would be 0"
        )
    return sigma


def manufacture_observation(
    spec: FactorySpec, true_prior_params: np.ndarray, noise_level: float, seed: int
) -> Observation:
    """Simulate at true prior params, observe the output, and add noise.

    The solver tolerances are those of the spec's model; set them with the
    settings of `[manufacture.spec]`.

    Args:
        spec: Factory spec with an `AdditiveNoiseLikelihood`.
        true_prior_params: True prior params, shape `(n_prior_params,)`.
        noise_level: Noise standard deviation relative to the std of each
            clean observed variable.
        seed: Seed of the noise, `rng_for(seed, "observation", POSTERIOR_STAGE)`.

    Returns:
        The observation.

    Raises:
        ValueError: If the spec has no likelihood, `true_prior_params` is
            outside the support, the model output has a wrong shape, or an
            observed variable is constant.
        TypeError: If the likelihood is no `AdditiveNoiseLikelihood`.
        SimulationError: If the solver fails at `true_prior_params`.
    """
    likelihood = additive_noise_likelihood(spec)
    true_prior_params = np.array(true_prior_params, dtype=np.float64)
    if not np.isfinite(LogPosterior(spec).log_prior(true_prior_params)):
        raise ValueError(
            f"factory {spec.name!r}: true_prior_params {true_prior_params.tolist()} "
            "is outside the support of the prior"
        )
    model = spec.model
    model_params = spec.map_to_model_params(true_prior_params)
    state = np.asarray(model.simulate(model_params, np.random.default_rng(0)))
    expected = (len(model.states), *model.grid.shape)
    if state.shape != expected:
        raise ValueError(
            f"factory {spec.name!r}: model output has shape {state.shape}, "
            f"expected {expected} on the model's grid"
        )
    operator = likelihood.operator
    grid = operator.observed_grid(model)
    clean = np.asarray(operator.observe(model, state), dtype=np.float64)
    sigma = relative_sigma(clean, noise_level)
    data = likelihood.noise.sample(
        clean, sigma, grid, rng_for(seed, "observation", POSTERIOR_STAGE)
    )
    return Observation(data=np.asarray(data, dtype=np.float64), sigma=sigma, grid=grid)


# --------------------------------------
# Preparation
# --------------------------------------


@dataclass(frozen=True)
class ManufactureRun:
    """Everything the `manufacture` command writes, checked and computed.

    Attributes:
        spec: Factory spec with the settings of `[spec]` and
            `[manufacture.spec]` applied.
        config: Config with a `[manufacture]` config block.
        observation: Manufactured observation.
    """

    spec: FactorySpec
    config: ConfigFile
    observation: Observation

    @property
    def manufacture(self) -> ManufactureConfig:
        """The `[manufacture]` config block."""
        return require_block(self.config, "manufacture")


def prepare_manufacture(spec: FactorySpec, config: ConfigFile) -> ManufactureRun:
    """Check a run and manufacture its observation with one solve.

    Args:
        spec: Factory spec.
        config: Config with a `[manufacture]` config block.

    Returns:
        The run.

    Raises:
        ValueError: If the config has no `[manufacture]` config block, a
            setting is rejected, or `manufacture_observation` rejects the spec.
        TypeError: If the likelihood is no `AdditiveNoiseLikelihood`.
        SimulationError: If the solver fails at `true_prior_params`.
    """
    block: ManufactureConfig = require_block(config, "manufacture")
    spec = spec.with_settings({**config.spec_settings, **block.spec_settings})
    observation = manufacture_observation(
        spec,
        np.array(block.true_prior_params, dtype=np.float64),
        block.noise_level,
        block.seed,
    )
    return ManufactureRun(spec=spec, config=config, observation=observation)


def manufacture_paths(spec: FactorySpec) -> dict[str, Path]:
    """Return the path of each file of the `manufacture` command.

    Args:
        spec: Factory spec with an `AdditiveNoiseLikelihood`.

    Returns:
        The observation file under `observation`, then the points file of
        each observed axis, keyed by axis name.

    Raises:
        ValueError: If the spec has no likelihood.
        TypeError: If the likelihood is no `AdditiveNoiseLikelihood`.
    """
    likelihood = additive_noise_likelihood(spec)
    observation, *axis_paths = likelihood.data_files(spec.model)
    axes = likelihood.operator.observed_grid(spec.model).axis_names
    return {"observation": observation, **dict(zip(axes, axis_paths, strict=True))}


def print_manufacture_config(
    run: ManufactureRun, paths: Mapping[str, Path], dry_run: bool
) -> None:
    """Print the resolved config and the output paths, as the stages do.

    Args:
        run: Prepared run.
        paths: Output path per datatype or axis.
        dry_run: Print that nothing is written.
    """
    spec = run.spec
    block = run.manufacture
    likelihood = additive_noise_likelihood(spec)
    names = likelihood.operator.state_names
    lines = {
        "factory": spec.name,
        "true_prior_params": _format_true_prior_params(spec, block),
        "noise_level": block.noise_level,
        "seed": block.seed,
        "grid": spec.model.grid.describe(),
        "observed_grid": run.observation.grid.describe(),
        "sigma": ", ".join(
            f"{n}={s:.6g}" for n, s in zip(names, run.observation.sigma, strict=True)
        ),
    }
    _print_block(f"{spec.name} manufacture", lines, [], list(paths.values()), dry_run)


def _format_true_prior_params(spec: FactorySpec, block: ManufactureConfig) -> str:
    """Return the true prior params for printing, scalars by value and arrays by shape.

    Args:
        spec: Factory spec whose prior declares the variables.
        block: The `[manufacture]` config block.

    Returns:
        For example `alpha=0.4, w: shape (2, 3)`.
    """
    variable_layout = spec.prior.variable_layout
    values = variable_layout.unflatten(np.array(block.true_prior_params))
    return ", ".join(
        f"{v.name}={float(values[v.name])}"
        if not v.grid.shape
        else f"{v.name}: shape {v.grid.shape}"
        for v in variable_layout.variables
    )


# --------------------------------------
# Execution
# --------------------------------------


def _true_prior_params_entry(
    spec: FactorySpec, block: ManufactureConfig
) -> dict[str, Any]:
    """Return `true_prior_params` per variable as JSON values.

    Args:
        spec: Factory spec whose prior declares the variables.
        block: The `[manufacture]` config block.

    Returns:
        Per variable name: `{"file", "sha256"}` for a variable read from a
        `.npy` file, else a float for a scalar or nested lists of floats.
    """
    values = spec.prior.variable_layout.unflatten(
        np.array(block.true_prior_params, dtype=np.float64)
    )
    entry: dict[str, Any] = {}
    for name, value in values.items():
        file = block.true_prior_params_files.get(name)
        entry[name] = (
            value.tolist()
            if file is None
            else {"file": str(file.path), "sha256": file.sha256}
        )
    return entry


def execute_manufacture(run: ManufactureRun) -> dict[str, Path]:
    """Write the observation and its axis files with their sidecars.

    The observation's sidecar has the posterior view of the spec, and under
    `manufacture` the config, `true_prior_params`, `noise_level`, and `sigma`
    by state name; the axis files have the view of the observed grid.

    Args:
        run: Prepared run.

    Returns:
        The path of each written array, as `manufacture_paths`.

    Raises:
        FileExistsError: If an output array or sidecar exists; the message
            lists every existing file.
        ValueError: If the sidecar content is not strict JSON.
    """
    spec = run.spec
    block = run.manufacture
    obs = run.observation
    likelihood = additive_noise_likelihood(spec)
    paths = manufacture_paths(spec)
    existing = [
        p for path in paths.values() for p in (path, sidecar_path(path)) if p.exists()
    ]
    if existing:
        listing = "\n".join(f"  {p}" for p in existing)
        raise FileExistsError(
            f"manufacture would overwrite existing files:\n{listing}\ndelete them or "
            "set another observation_file"
        )

    # compute and check the sidecar content before writing
    activity = Activity.start("manufacture")
    names = likelihood.operator.state_names
    seed = {
        "observation": block.seed,
        "stage": POSTERIOR_STAGE,
        "keys": ["observation"],
    }
    inputs = [
        {"file": str(f.path.resolve()), "sha256": f.sha256}
        for f in block.true_prior_params_files.values()
    ]
    extra = {
        "manufacture": {
            "config": run.config.record(),
            "true_prior_params": _true_prior_params_entry(spec, block),
            "noise_level": block.noise_level,
            "sigma": {n: float(s) for n, s in zip(names, obs.sigma, strict=True)},
        }
    }
    try:
        json.dumps(extra, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise type(exc)(
            f"manufacture: the sidecar content is not strict JSON, nothing written: "
            f"{exc}"
        ) from exc

    # write the observation, then the points of each observed axis
    store = NpyStore()
    variable_layout = VariableLayout(tuple(Variable(n, obs.grid) for n in names))
    data = obs.data[None]
    acc = SummaryAccumulator(variable_layout)
    with writing(store, paths["observation"], data.shape, np.float64, summary=acc) as w:
        w.write(slice(0, 1), data)
    info = dataclasses.replace(
        w.info, columns=variable_layout.variables, summary=acc.result()
    )
    finished = activity.finish(seed=seed, inputs=inputs)
    write_sidecar(info, finished, spec.posterior_view(), extra=extra)
    shared = activity.finish(duration_s=finished.duration_s)
    for axis in obs.grid.axis_names:
        points = obs.grid.points(axis)
        with writing(store, paths[axis], points.shape, np.float64) as w:
            w.write(slice(0, points.shape[0]), points)
        write_sidecar(w.info, shared, axis_view(obs.grid))
    return paths
