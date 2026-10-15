"""MCMC runs of a factory's posterior: the run config, its checks, and the run.

A run is a pure function of the spec and one frozen ``McmcConfig``. The config
builds the ``LogPosterior`` of ``posterior.py``, ``run_sampler`` turns it into a
``SamplerResult``, and ``execute_mcmc`` writes the observed time points, the
observation, the log posterior, and the chain with their sidecars.

``prepare_mcmc`` runs every check that needs no sampling, so usage errors
surface before the sampler starts; ``execute_mcmc`` raises only runtime errors.

The config file is TOML with the tables ``[observation]``, ``[simulation]``
(optional), and ``[sampler]``::

    [observation]
    theta_true = { alpha = 0.4, beta = 0.4 }
    state_names = ["x"]
    stride = 10
    noise = "ar1"
    noise_level = 0.05
    rho = 0.7
    seed = 0

    [simulation]
    Nt = 2000
    dt = 0.2

    [sampler]
    name = "emcee"
    n_steps = 2000
    seed = 1
    n_processes = 8
    n_walkers = 32
    move = "de"
"""

import dataclasses
import hashlib
import json
import sys
import tomllib
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from scientific_data_factory.diagnostics import summarize
from scientific_data_factory.grid import TimeGrid
from scientific_data_factory.io import NpyStore, factory_dir, writing
from scientific_data_factory.naming import MCMC_DATATYPES, mcmc_file_name
from scientific_data_factory.noise import AR1Noise, GaussianNoise, Noise
from scientific_data_factory.posterior import (
    LogPosterior,
    Observation,
    ObservationOperator,
    manufacture_observation,
)
from scientific_data_factory.samplers.base import (
    SAMPLER_CONFIGS,
    SamplerConfig,
    require_package,
    run_sampler,
)
from scientific_data_factory.seeding import POSTERIOR_STAGE
from scientific_data_factory.sidecar import Provenance, sidecar_path
from scientific_data_factory.spec import FactorySpec, model_options
from scientific_data_factory.stages import _print_block
from scientific_data_factory.summary import SummaryAccumulator
from scientific_data_factory.variable import Variable, VariableLayout

NOISE_NAMES = ("gaussian", "ar1")
RHAT_WARN = 1.1

_TOP_KEYS = ("observation", "simulation", "sampler")
_OBSERVATION_KEYS = (
    "theta_true",
    "state_names",
    "stride",
    "noise",
    "noise_level",
    "rho",
    "seed",
)
_SIMULATION_KEYS = ("Nt", "dt")
_SAMPLER_KEYS = ("name", "n_steps", "seed", "n_processes")
_SAMPLER_REQUIRED = ("name", "n_steps", "seed")
_REPRODUCIBLE = "the observation seed with this config reproduces this file exactly"

# --------------------------------------
# Config
# --------------------------------------


@dataclass(frozen=True)
class McmcConfig:
    """Settings of one MCMC run.

    Attributes:
        observation_operator: Observed state variables and time stride.
        noise: Noise model of the manufactured observation.
        theta_true: True sampled parameters, in ``spec.prior.names`` order.
        observation_seed: Seed of the observation noise.
        time_grid: Time grid of the ``[simulation]`` table; ``None`` means
            ``spec.grid``.
        sampler: Sampler config; its type selects the package.
        n_steps: Number of steps per chain.
        sampler_seed: Seed of the initial points and of the sampler.
        n_processes: Number of processes of the sampler.
    """

    observation_operator: ObservationOperator
    noise: Noise
    theta_true: tuple[float, ...]
    observation_seed: int
    time_grid: TimeGrid | None
    sampler: SamplerConfig
    n_steps: int
    sampler_seed: int
    n_processes: int = 1


def _describe(value: Any) -> str:
    """Return a short description of a TOML value for an error message.

    Args:
        value: Parsed TOML value.

    Returns:
        For example ``the integer 1`` or ``the boolean true``.
    """
    if isinstance(value, bool):
        return f"the boolean {'true' if value else 'false'}"
    if isinstance(value, int):
        return f"the integer {value}"
    if isinstance(value, float):
        return f"the float {value!r}"
    if isinstance(value, str):
        return f"the string {value!r}"
    if isinstance(value, list):
        return "an array"
    if isinstance(value, dict):
        return "a table"
    return f"a value of type {type(value).__name__}"


class _ConfigReader:
    """Strict reader of a parsed config file that names the file and key on errors.

    Attributes:
        path: Path of the config file, for the messages.
    """

    def __init__(self, path: Path) -> None:
        """Create a reader.

        Args:
            path: Path of the config file, for the messages.
        """
        self.path = path

    def error(self, key: str, problem: str) -> ValueError:
        """Return an error ``{path}: {key}: {problem}``.

        Args:
            key: Dotted key.
            problem: Description of the problem.

        Returns:
            The error, to be raised by the caller.
        """
        return ValueError(f"{self.path}: {key}: {problem}")

    def keys(
        self,
        table: Mapping[str, Any],
        prefix: str,
        allowed: tuple[str, ...],
        required: tuple[str, ...],
    ) -> None:
        """Check that a table has no unknown and no missing keys.

        Args:
            table: Parsed table.
            prefix: Dotted key of the table, empty for the top level.
            allowed: Keys allowed in the table.
            required: Keys required in the table.

        Raises:
            ValueError: If a key is unknown or missing.
        """
        for key in table:
            if key not in allowed:
                raise self.error(_dotted(prefix, key), "unknown key")
        for key in required:
            if key not in table:
                raise self.error(_dotted(prefix, key), "missing key")

    def table(self, value: Any, key: str) -> dict[str, Any]:
        """Return a value that must be a table.

        Args:
            value: Parsed value.
            key: Dotted key.

        Returns:
            The table.

        Raises:
            ValueError: If the value is no table.
        """
        if not isinstance(value, dict):
            raise self.error(key, f"expected a table, got {_describe(value)}")
        return value

    def float_(self, value: Any, key: str) -> float:
        """Return a value that must be a TOML float.

        Args:
            value: Parsed value.
            key: Dotted key.

        Returns:
            The float.

        Raises:
            ValueError: If the value is no float; for an integer the message
                suggests the float form.
        """
        if type(value) is float:
            return value
        if type(value) is int:
            raise self.error(
                key, f"expected a float, got the integer {value}; write {value}.0"
            )
        raise self.error(key, f"expected a float, got {_describe(value)}")

    def int_(self, value: Any, key: str) -> int:
        """Return a value that must be a TOML integer, not a boolean.

        Args:
            value: Parsed value.
            key: Dotted key.

        Returns:
            The integer.

        Raises:
            ValueError: If the value is no integer.
        """
        if type(value) is int:
            return value
        raise self.error(key, f"expected an integer, got {_describe(value)}")

    def seed(self, value: Any, key: str) -> int:
        """Return a value that must be a non-negative TOML integer.

        Args:
            value: Parsed value.
            key: Dotted key.

        Returns:
            The seed.

        Raises:
            ValueError: If the value is no integer or is negative.
        """
        seed = self.int_(value, key)
        if seed < 0:
            raise self.error(key, f"must be non-negative, got {seed}")
        return seed

    def str_(self, value: Any, key: str) -> str:
        """Return a value that must be a TOML string.

        Args:
            value: Parsed value.
            key: Dotted key.

        Returns:
            The string.

        Raises:
            ValueError: If the value is no string.
        """
        if type(value) is str:
            return value
        raise self.error(key, f"expected a string, got {_describe(value)}")


def _dotted(prefix: str, key: str) -> str:
    """Return the dotted key of a key in a table.

    Args:
        prefix: Dotted key of the table, empty for the top level.
        key: Key in the table.

    Returns:
        ``prefix.key``, or ``key`` at the top level.
    """
    return f"{prefix}.{key}" if prefix else key


def _read_observation(
    reader: _ConfigReader, table: dict[str, Any], spec: FactorySpec
) -> tuple[ObservationOperator, Noise, tuple[float, ...], int]:
    """Read the ``[observation]`` table.

    Args:
        reader: Reader of the config file.
        table: Parsed ``[observation]`` table.
        spec: Factory spec whose prior names the parameters.

    Returns:
        The observation operator, the noise model, ``theta_true`` in
        ``spec.prior.names`` order, and the observation seed.

    Raises:
        ValueError: If a key is unknown, missing, or has a wrong value.
    """
    required = tuple(k for k in _OBSERVATION_KEYS if k != "rho")
    reader.keys(table, "observation", _OBSERVATION_KEYS, required)

    # read theta_true in the order of the prior names
    theta = reader.table(table["theta_true"], "observation.theta_true")
    names = VariableLayout(spec.prior.variables).names
    missing = [n for n in names if n not in theta]
    extra = [n for n in theta if n not in names]
    if missing or extra:
        raise reader.error(
            "observation.theta_true",
            f"names differ from the prior names {list(names)}: missing {missing}, "
            f"extra {extra}",
        )
    theta_true = tuple(
        reader.float_(theta[n], f"observation.theta_true.{n}") for n in names
    )

    # read the observation operator
    state_names = table["state_names"]
    if not isinstance(state_names, list) or not state_names:
        raise reader.error(
            "observation.state_names",
            f"expected a non-empty array of strings, got {_describe(state_names)}",
        )
    names_read = tuple(
        reader.str_(n, f"observation.state_names[{i}]")
        for i, n in enumerate(state_names)
    )
    stride = reader.int_(table["stride"], "observation.stride")
    try:
        operator = ObservationOperator(names_read, stride)
    except ValueError as exc:
        raise reader.error("observation", str(exc)) from exc

    # read the noise model
    noise_name = reader.str_(table["noise"], "observation.noise")
    if noise_name not in NOISE_NAMES:
        raise reader.error(
            "observation.noise",
            f"unknown noise {noise_name!r}; known: {', '.join(NOISE_NAMES)}",
        )
    noise_level = reader.float_(table["noise_level"], "observation.noise_level")
    if noise_name == "gaussian" and "rho" in table:
        raise reader.error("observation.rho", 'not allowed for noise "gaussian"')
    if noise_name == "ar1" and "rho" not in table:
        raise reader.error("observation.rho", 'missing key, required for noise "ar1"')
    rho = reader.float_(table["rho"], "observation.rho") if "rho" in table else None
    try:
        noise: Noise = (
            GaussianNoise(noise_level) if rho is None else AR1Noise(noise_level, rho)
        )
    except ValueError as exc:
        raise reader.error("observation", str(exc)) from exc

    seed = reader.seed(table["seed"], "observation.seed")
    return operator, noise, theta_true, seed


def _read_simulation(
    reader: _ConfigReader, table: dict[str, Any], spec: FactorySpec
) -> TimeGrid:
    """Read the ``[simulation]`` table.

    Args:
        reader: Reader of the config file.
        table: Parsed ``[simulation]`` table.
        spec: Factory spec whose ``t0`` the grid keeps.

    Returns:
        The time grid.

    Raises:
        ValueError: If the spec has no time grid, or a key is unknown, missing,
            or has a wrong value.
    """
    if not isinstance(spec.grid, TimeGrid):
        raise reader.error(
            "simulation",
            f"applies only to a factory on a time grid; {spec.name!r} has a "
            f"{type(spec.grid).__name__}",
        )
    reader.keys(table, "simulation", _SIMULATION_KEYS, _SIMULATION_KEYS)
    nt = reader.int_(table["Nt"], "simulation.Nt")
    dt = reader.float_(table["dt"], "simulation.dt")
    try:
        return TimeGrid(Nt=nt, dt=dt, t0=spec.grid.t0)
    except ValueError as exc:
        raise reader.error("simulation", str(exc)) from exc


def _read_sampler(
    reader: _ConfigReader, table: dict[str, Any]
) -> tuple[SamplerConfig, int, int, int]:
    """Read the ``[sampler]`` table.

    Args:
        reader: Reader of the config file.
        table: Parsed ``[sampler]`` table.

    Returns:
        The sampler config, ``n_steps``, the sampler seed, and ``n_processes``.

    Raises:
        ValueError: If a key is unknown, missing, belongs to another package,
            or has a wrong value.
        TypeError: If a field of the package's config is annotated with a
            type other than ``int``, ``float``, or ``str`` (a programming error).
    """
    for key in _SAMPLER_REQUIRED:
        if key not in table:
            raise reader.error(f"sampler.{key}", "missing key")
    name = reader.str_(table["name"], "sampler.name")
    if name not in SAMPLER_CONFIGS:
        raise reader.error(
            "sampler.name",
            f"unknown sampler {name!r}; known: {', '.join(SAMPLER_CONFIGS)}",
        )
    cls = SAMPLER_CONFIGS[name]
    field_types = typing.get_type_hints(cls)

    # reject keys of other packages and unknown keys
    for key in table:
        if key in _SAMPLER_KEYS or key in field_types:
            continue
        owners = [
            other
            for other, other_cls in SAMPLER_CONFIGS.items()
            if key in typing.get_type_hints(other_cls)
        ]
        if owners:
            raise reader.error(
                f"sampler.{key}",
                f"unknown key for {name}; it is a key of {', '.join(owners)}",
            )
        raise reader.error(f"sampler.{key}", "unknown key")

    n_steps = reader.int_(table["n_steps"], "sampler.n_steps")
    seed = reader.seed(table["seed"], "sampler.seed")
    n_processes = reader.int_(table.get("n_processes", 1), "sampler.n_processes")

    # read the package keys by their annotation; absent keys keep the defaults
    readers = {int: reader.int_, float: reader.float_, str: reader.str_}
    kwargs: dict[str, Any] = {}
    for key, kind in field_types.items():
        read = readers.get(kind)
        if read is None:
            raise TypeError(
                f"{cls.__name__}.{key}: unsupported annotation {kind!r}; sampler "
                "config fields must be int, float, or str"
            )
        if key in table:
            kwargs[key] = read(table[key], f"sampler.{key}")
    try:
        sampler = cls(**kwargs)
    except ValueError as exc:
        raise reader.error("sampler", str(exc)) from exc
    return sampler, n_steps, seed, n_processes


def load_mcmc_config(path: Path, spec: FactorySpec) -> McmcConfig:
    """Read and check an MCMC config file.

    Types are checked strictly: float keys need TOML floats, integer keys TOML
    integers (not booleans), and string keys TOML strings.

    Args:
        path: Path of the TOML file.
        spec: Factory spec whose prior names the parameters of ``theta_true``.

    Returns:
        The config of the run.

    Raises:
        ValueError: If the file is no valid TOML, or a key is unknown, missing,
            or of a wrong type, the ``theta_true`` names differ from
            ``spec.prior.names``, ``rho`` is given for gaussian noise, a sampler
            key belongs to another package, or the sampler config does not
            validate. The message has the form ``{path}: {dotted key}: {problem}``.
        OSError: If the file cannot be read.
        TypeError: If a field of the sampler's config class has an annotation
            other than ``int``, ``float``, or ``str``.
    """
    reader = _ConfigReader(path)
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: invalid TOML: {exc}") from exc
    reader.keys(data, "", _TOP_KEYS, ("observation", "sampler"))

    operator, noise, theta_true, observation_seed = _read_observation(
        reader, reader.table(data["observation"], "observation"), spec
    )
    time_grid = (
        _read_simulation(reader, reader.table(data["simulation"], "simulation"), spec)
        if "simulation" in data
        else None
    )
    sampler, n_steps, sampler_seed, n_processes = _read_sampler(
        reader, reader.table(data["sampler"], "sampler")
    )

    # check the counts and the config against the number of parameters
    if n_steps < 1:
        raise reader.error("sampler", f"n_steps must be at least 1, got {n_steps}")
    if n_processes < 1:
        raise reader.error(
            "sampler", f"n_processes must be at least 1, got {n_processes}"
        )
    try:
        sampler.validate(VariableLayout(spec.prior.variables).n_values, n_steps)
    except ValueError as exc:
        raise reader.error("sampler", str(exc)) from exc

    return McmcConfig(
        observation_operator=operator,
        noise=noise,
        theta_true=theta_true,
        observation_seed=observation_seed,
        time_grid=time_grid,
        sampler=sampler,
        n_steps=n_steps,
        sampler_seed=sampler_seed,
        n_processes=n_processes,
    )


# --------------------------------------
# Preparation
# --------------------------------------


@dataclass(frozen=True)
class McmcRun:
    """Everything a run needs before sampling, checked.

    Attributes:
        spec: Factory spec with ``config.time_grid`` applied.
        config: Config of the run.
        observation: Manufactured observation.
        log_posterior: Log posterior of the observation.
    """

    spec: FactorySpec
    config: McmcConfig
    observation: Observation
    log_posterior: LogPosterior


def prepare_mcmc(spec: FactorySpec, config: McmcConfig) -> McmcRun:
    """Check a run and build its observation and log posterior.

    Applies the time grid, checks that the sampler package is installed,
    manufactures the observation (one solve), and builds the log posterior.

    Args:
        spec: Factory spec.
        config: Config of the run.

    Returns:
        The checked run.

    Raises:
        TypeError: If the spec has no prior density or a stochastic model
            (``ar1``, ``fhnsg``).
        ValueError: If a state name is unknown, the stride leaves fewer than 2
            time points, ``theta_true`` is outside the support, or an observed
            variable is constant.
        SimulationError: If the solver fails at ``theta_true``.
        ImportError: If the sampler package is not installed.
    """
    if config.time_grid is not None:
        spec = dataclasses.replace(spec, grid=config.time_grid)
    require_package(config.sampler)
    observation = manufacture_observation(
        spec,
        config.observation_operator,
        config.noise,
        np.array(config.theta_true, dtype=np.float64),
        config.observation_seed,
    )
    log_posterior = LogPosterior(
        spec, config.observation_operator, config.noise, observation
    )
    return McmcRun(
        spec=spec, config=config, observation=observation, log_posterior=log_posterior
    )


def mcmc_paths(spec: FactorySpec, run_name: str, save_dir: Path) -> dict[str, Path]:
    """Return the path of each output file of a run.

    Args:
        spec: Factory spec.
        run_name: Name of the run.
        save_dir: Root output directory.

    Returns:
        The path of the ``timesteps`` file, then of each ``MCMC_DATATYPES``
        entry, in that order, under
        ``factory_dir(save_dir, spec)``.

    Raises:
        ValueError: If the run name is not a valid name token.
    """
    directory = factory_dir(save_dir, spec)
    return {
        datatype: directory / mcmc_file_name(spec.name, run_name, datatype)
        for datatype in ("timesteps", *MCMC_DATATYPES)
    }


def print_mcmc_config(run: McmcRun, paths: Mapping[str, Path], dry_run: bool) -> None:
    """Print the resolved config and the output paths, as the stages do.

    Args:
        run: Checked run.
        paths: Output path per datatype.
        dry_run: Print that nothing is written.
    """
    spec = run.spec
    config = run.config
    operator = config.observation_operator
    names = VariableLayout(spec.prior.variables).names
    lines = {
        "factory": spec.name,
        "theta_true": ", ".join(
            f"{n}={v}" for n, v in zip(names, config.theta_true, strict=True)
        ),
        "observation": (
            f"state_names={list(operator.state_names)}, stride={operator.stride}"
        ),
        "noise": config.noise,
        "observation_seed": config.observation_seed,
        "grid": spec.grid.describe(),
        "sampler": config.sampler,
        "n_steps": config.n_steps,
        "sampler_seed": config.sampler_seed,
        "n_processes": config.n_processes,
    }
    _print_block(f"{spec.name} mcmc", lines, [], list(paths.values()), dry_run)


# --------------------------------------
# Execution
# --------------------------------------


def _noise_entry(noise: Noise) -> dict[str, Any]:
    """Return the noise model as JSON values.

    Args:
        noise: Noise model.

    Returns:
        ``noise`` (``"gaussian"`` or ``"ar1"``), ``noise_level``, and ``rho``
        for ``"ar1"``.

    Raises:
        TypeError: If the noise model is neither ``GaussianNoise`` nor
            ``AR1Noise``.
    """
    if isinstance(noise, AR1Noise):
        return {"noise": "ar1", "noise_level": noise.noise_level, "rho": noise.rho}
    if isinstance(noise, GaussianNoise):
        return {"noise": "gaussian", "noise_level": noise.noise_level}
    raise TypeError(
        f"unknown noise model {type(noise).__name__}; known: GaussianNoise, AR1Noise"
    )


def _sidecar_config(
    run: McmcRun, run_name: str, config_path: Path | None
) -> dict[str, Any]:
    """Return the ``config`` dict of the sidecars of a run.

    The config file is read once; its sha256 and parsed content come from the
    same bytes.

    Args:
        run: Checked run.
        run_name: Name of the run.
        config_path: Path of the config file, or ``None``.

    Returns:
        The config dict, in JSON values.

    Raises:
        OSError: If the config file cannot be read.
        ValueError: If the config file is no valid TOML.
        TypeError: If the noise model is unknown.
    """
    spec = run.spec
    config = run.config
    obs = run.observation
    sampler_names = {cls: name for name, cls in SAMPLER_CONFIGS.items()}
    model_rtol = getattr(spec.model, "rtol", None)
    model_atol = getattr(spec.model, "atol", None)
    toml_data = None
    config_sha256 = None
    if config_path is not None:
        data = config_path.read_bytes()
        config_sha256 = hashlib.sha256(data).hexdigest()
        toml_data = tomllib.loads(data.decode())
    return {
        "toml": toml_data,
        "config_file": None if config_path is None else str(config_path),
        "config_sha256": config_sha256,
        "run_name": run_name,
        "grid": spec.grid.to_dict(),
        "model_options": model_options(spec.model),
        "model_rtol": None if model_rtol is None else float(model_rtol),
        "model_atol": None if model_atol is None else float(model_atol),
        "observation": {
            "state_names": list(config.observation_operator.state_names),
            "stride": config.observation_operator.stride,
            **_noise_entry(config.noise),
            "sigma": obs.sigma.tolist(),
            "theta_true": {
                n: float(v)
                for n, v in zip(
                    VariableLayout(spec.prior.variables).names,
                    obs.theta_true,
                    strict=True,
                )
            },
            "rtol": float(obs.rtol),
            "atol": float(obs.atol),
        },
        "sampler": {
            "name": sampler_names[type(config.sampler)],
            **dataclasses.asdict(config.sampler),
        },
        "n_steps": config.n_steps,
        "n_processes": config.n_processes,
        "spec_hash_stage": "states",
    }


class _Block(NamedTuple):
    """One output array of a run and the extra content of its sidecar.

    Attributes:
        data: Rows-first array written in one block.
        dtype: Dtype of the file.
        variable_layout: Layout of the flat vectors in ``data``, one column
            and one summary entry per variable; ``None`` for no columns and no
            summary.
        summary_extra: Entries added to the summary.
        config_extra: Entries added to the sidecar's config.
    """

    data: np.ndarray
    dtype: type[np.floating]
    variable_layout: VariableLayout | None
    summary_extra: Mapping[str, Any] = MappingProxyType({})
    config_extra: Mapping[str, Any] = MappingProxyType({})


def _format_value(value: float | None) -> str:
    """Return a diagnostic value for printing.

    Args:
        value: Value, or ``None`` if it is not computable.

    Returns:
        ``null`` or the value with 4 significant digits.
    """
    return "null" if value is None else f"{value:.4g}"


def _report_diagnostics(
    names: tuple[str, ...],
    diagnostics: Mapping[str, Any],
    acceptance: list[float | None],
) -> None:
    """Print the diagnostics to stdout and warnings to stderr.

    Args:
        names: Parameter names.
        diagnostics: Output of ``summarize``.
        acceptance: Acceptance fraction per chain, ``None`` where not finite.
    """
    print(
        f"diagnostics (discard {diagnostics['discard']}, kept "
        f"{diagnostics['n_kept']}):"
    )
    rhat = diagnostics["split_rhat"]
    tau = diagnostics["autocorr_time"]
    ess = diagnostics["ess"]
    for j, name in enumerate(names):
        print(
            f"  {name}: split R-hat {_format_value(rhat[j])}, tau "
            f"{_format_value(tau[j])}, ESS {_format_value(ess[j])}"
        )
    print(f"  acceptance: {', '.join(_format_value(a) for a in acceptance)}")

    # warn on a run that has not mixed
    if any(v is None for v in (*rhat, *tau, *ess)):
        print(
            f"warning: some diagnostics are null: {diagnostics['note']}",
            file=sys.stderr,
        )
    if diagnostics["n_frozen_chains"] > 0:
        print(
            f"warning: {diagnostics['n_frozen_chains']} chains did not move in the "
            "kept steps",
            file=sys.stderr,
        )
    high = [
        n for n, r in zip(names, rhat, strict=True) if r is not None and r > RHAT_WARN
    ]
    if high:
        print(
            f"warning: split R-hat above {RHAT_WARN} for {', '.join(high)}; the "
            "chains have not mixed",
            file=sys.stderr,
        )


def execute_mcmc(
    run: McmcRun,
    run_name: str,
    save_dir: Path,
    *,
    config_path: Path | None = None,
    progress: bool = True,
) -> dict[str, Path]:
    """Sample the posterior of a checked run and write its four arrays.

    All sidecar content except the summaries fed by the writers is computed
    and checked as strict JSON before the first file is written. The arrays
    are written in the order of ``mcmc_paths``, each followed by its
    sidecar, so the chain's sidecar, written last, marks a complete run.

    Args:
        run: Checked run from ``prepare_mcmc``.
        run_name: Name of the run, a valid name token.
        save_dir: Root output directory.
        config_path: Path of the config file, recorded with its sha256 and
            content; ``None`` for a config built in code.
        progress: Show the sampler's progress output.

    Returns:
        The path per datatype of the written arrays.

    Raises:
        FileExistsError: If an output array or sidecar exists; the message
            lists every existing file.
        OSError: If the config file cannot be read; raised before sampling.
        ValueError: If the config file is no valid TOML (before sampling), or
            the sidecar content is not strict JSON, for example a NaN in the
            sampler's info.
        TypeError: If the noise model is unknown (before sampling), or the
            sidecar content cannot be written as JSON.
    """
    spec = run.spec
    config = run.config
    paths = mcmc_paths(spec, run_name, save_dir)
    existing = [
        p for path in paths.values() for p in (path, sidecar_path(path)) if p.exists()
    ]
    if existing:
        listing = "\n".join(f"  {p}" for p in existing)
        raise FileExistsError(
            f"MCMC run {run_name!r} has existing files:\n{listing}\ndelete them or "
            "choose another --run-name"
        )
    # read the config file before sampling, so its errors surface first
    sidecar_config = _sidecar_config(run, run_name, config_path)

    # sample
    prov = Provenance.start(spec)
    result = run_sampler(
        run.log_posterior,
        config.sampler,
        config.n_steps,
        config.sampler_seed,
        config.n_processes,
        progress,
    )
    chain = np.asarray(result.chain, dtype=np.float64)
    log_post = np.asarray(result.log_posterior, dtype=np.float64)
    n_steps, n_chains = chain.shape[:2]

    # compute and check every sidecar part that can fail before writing
    diagnostics = summarize(chain, n_steps // 2)
    acceptance = [
        float(a) if np.isfinite(a) else None
        for a in np.asarray(result.acceptance, dtype=np.float64)
    ]
    info = dict(result.info)
    seed = {
        "observation": config.observation_seed,
        "sampler": config.sampler_seed,
        "stage": POSTERIOR_STAGE,
        "keys": ["observation", "initial_points", "sampler"],
    }
    try:
        json.dumps(
            {
                "diagnostics": diagnostics,
                "acceptance": acceptance,
                "info": info,
                "config": sidecar_config,
                "seed": seed,
                "started": prov.started,
                "software": prov.software,
            },
            allow_nan=False,
        )
    except (ValueError, TypeError) as exc:
        raise type(exc)(
            f"MCMC run {run_name!r}: the sidecar content is not strict JSON, "
            f"nothing written: {exc}"
        ) from exc

    store = NpyStore()
    obs = run.observation
    names = VariableLayout(spec.prior.variables).names
    blocks = {
        "timesteps": _Block(obs.timesteps, np.float64, None),
        "observation": _Block(
            obs.data[None],
            np.float64,
            VariableLayout(
                tuple(
                    Variable(n, obs.timesteps.shape)
                    for n in config.observation_operator.state_names
                )
            ),
            config_extra={"reproducible": _REPRODUCIBLE},
        ),
        "logpost": _Block(
            log_post,
            np.float32,
            VariableLayout(tuple(Variable(f"chain{i}") for i in range(n_chains))),
        ),
        "chain": _Block(
            chain,
            np.float32,
            VariableLayout(spec.prior.variables),
            summary_extra={
                "diagnostics": diagnostics,
                "acceptance": acceptance,
                "info": info,
            },
        ),
    }
    for datatype in paths:
        b = blocks[datatype]
        variable_layout = b.variable_layout
        acc = None if variable_layout is None else SummaryAccumulator(variable_layout)
        with writing(store, paths[datatype], b.data.shape, b.dtype, summary=acc) as w:
            w.write(slice(0, b.data.shape[0]), b.data)
        summary = None if acc is None else {**acc.result(), **b.summary_extra}
        prov.sidecar(
            w.info,
            store_format=store.format,
            stage="mcmc",
            hash_stage="states",
            columns=() if variable_layout is None else variable_layout.variables,
            summary=summary,
            inputs=[],
            config={**sidecar_config, **b.config_extra},
            seed=seed,
            shared=False,
        )

    _report_diagnostics(names, diagnostics, acceptance)
    return paths
