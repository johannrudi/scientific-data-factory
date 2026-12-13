# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""MCMC runs of a factory's posterior: the run config, its checks, and the run.

A run is a pure function of the spec and one frozen ``McmcConfig``. The config
builds the ``LogPosterior`` of ``posterior.py``, ``run_sampler`` turns it into a
``SamplerResult``, and ``execute_mcmc`` writes the points of each observed
axis, the observation, the log posterior, and the chain with their sidecars.

``prepare_mcmc`` runs every check that needs no sampling, so usage errors
surface before the sampler starts; ``execute_mcmc`` raises only runtime errors.

The config file is TOML with the tables ``[observation]``, ``[simulation]``
(optional, any subset of the model's settings, the ``--`` flags of the stages),
and ``[sampler]``::

    [observation]
    true_sampled_params = { alpha = 0.4, beta = 0.4 }
    state_names = ["x"]
    stride = 10
    noise = "ar1"
    noise_level = 0.05
    rho = 0.7
    seed = 0

    [simulation]
    nt = 2000
    dt = 0.2

    [sampler]
    name = "emcee"
    n_steps = 2000
    seed = 1
    n_processes = 8
    n_walkers = 32
    move = "de"

``stride`` is an integer for a grid with one axis, or a table of strides per
axis, for example ``stride = { qt = 2 }``; an axis not listed has stride 1.
Each ``true_sampled_params`` entry is a float for a scalar parameter, a nested
array of floats of the parameter's shape, or ``{ file = "<path>" }``, a ``.npy``
file relative to the config file, for example
``true_sampled_params = { a = 0.4, f = { file = "f.npy" } }``.
"""

import dataclasses
import hashlib
import io
import json
import sys
import tomllib
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from scientific_data_factory.diagnostics import summarize
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.io import NpyStore, factory_dir, writing
from scientific_data_factory.naming import MCMC_DATATYPES, mcmc_file_name
from scientific_data_factory.noise import AR1Noise, GaussianNoise, Noise
from scientific_data_factory.posterior import (
    LogPosterior,
    Observation,
    ObservationOperator,
    manufacture_observation,
)
from scientific_data_factory.provenance import stage_records
from scientific_data_factory.samplers.base import (
    SAMPLER_CONFIGS,
    SamplerConfig,
    require_package,
    run_sampler,
)
from scientific_data_factory.seeding import POSTERIOR_STAGE
from scientific_data_factory.sidecar import Provenance, sidecar_path
from scientific_data_factory.stages import _print_block
from scientific_data_factory.summary import SummaryAccumulator
from scientific_data_factory.variable import Variable, VariableLayout

NOISE_NAMES = ("gaussian", "ar1")
RHAT_WARN = 1.1

_TOP_KEYS = ("observation", "simulation", "sampler")
_OBSERVATION_KEYS = (
    "true_sampled_params",
    "state_names",
    "stride",
    "noise",
    "noise_level",
    "rho",
    "seed",
)
_SAMPLER_KEYS = ("name", "n_steps", "seed", "n_processes")
_SAMPLER_REQUIRED = ("name", "n_steps", "seed")
_REPRODUCIBLE = "the observation seed with this config reproduces this file exactly"

# --------------------------------------
# Config
# --------------------------------------


class TrueSampledParamsFile(NamedTuple):
    """The ``.npy`` file a ``true_sampled_params`` entry was read from.

    Attributes:
        path: Path of the file, relative to the working directory.
        sha256: Hex digest of the bytes the values were loaded from.
    """

    path: Path
    sha256: str


@dataclass(frozen=True)
class McmcConfig:
    """Settings of one MCMC run.

    Attributes:
        observation_operator: Observed state variables and strides.
        noise: Noise model of the manufactured observation.
        true_sampled_params: True sampled params in the flat layout of
            `spec.prior.parameters`.
        observation_seed: Seed of the observation noise.
        sampler: Sampler config; its type selects the package.
        n_steps: Number of steps per chain.
        sampler_seed: Seed of the initial points and of the sampler.
        n_processes: Number of processes of the sampler.
        true_sampled_params_files: The file of each `true_sampled_params`
            entry read from a `.npy` file, by parameter name.
        simulation: Model settings of the ``[simulation]`` table, applied with
            ``spec.model.with_settings``; empty keeps the model of the spec.
    """

    observation_operator: ObservationOperator
    noise: Noise
    true_sampled_params: tuple[float, ...]
    observation_seed: int
    sampler: SamplerConfig
    n_steps: int
    sampler_seed: int
    n_processes: int = 1
    true_sampled_params_files: Mapping[str, TrueSampledParamsFile] = dataclasses.field(
        default_factory=dict
    )
    simulation: Mapping[str, int | float | str] = dataclasses.field(
        default_factory=dict
    )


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


def _read_nested_floats(
    reader: _ConfigReader, value: Any, key: str, shape: tuple[int, ...]
) -> Any:
    """Return a TOML value that must be nested arrays of floats of a shape.

    Args:
        reader: Reader of the config file.
        value: Parsed value.
        key: Dotted key, extended by ``[i]`` per nesting level.
        shape: Expected shape; ``()`` means a single float.

    Returns:
        The float, or the nested lists of floats.

    Raises:
        ValueError: If a level is no array or has the wrong length, or an
            entry is no float.
    """
    if not shape:
        return reader.float_(value, key)
    if not isinstance(value, list):
        raise reader.error(
            key, f"expected an array of {shape[0]} entries, got {_describe(value)}"
        )
    if len(value) != shape[0]:
        raise reader.error(
            key, f"expected an array of {shape[0]} entries, got {len(value)}"
        )
    return [
        _read_nested_floats(reader, v, f"{key}[{i}]", shape[1:])
        for i, v in enumerate(value)
    ]


def _read_true_sampled_params_file(
    reader: _ConfigReader, table: dict[str, Any], key: str, variable: Variable
) -> tuple[np.ndarray, TrueSampledParamsFile]:
    """Read the ``.npy`` file of a ``{ file = "<path>" }`` entry of ``true_sampled_params``.

    The file is read once; the values and the sha256 come from the same bytes.

    Args:
        reader: Reader of the config file.
        table: Parsed entry, ``{ file = "<path>" }``.
        key: Dotted key of the entry.
        variable: Variable the file holds.

    Returns:
        The float64 values of the variable's shape and the file with its sha256.

    Raises:
        ValueError: If the entry has other keys, the file cannot be read, is no
            ``.npy`` file without pickles, or holds no real numbers of the
            variable's shape.
    """
    reader.keys(table, key, ("file",), ("file",))
    path = reader.path.parent / reader.str_(table["file"], f"{key}.file")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise reader.error(f"{key}.file", f"cannot read {path}: {exc}") from exc
    try:
        array = np.load(io.BytesIO(data), allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise reader.error(f"{key}.file", f"{path} is no .npy file: {exc}") from exc
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "fiu":
        raise reader.error(f"{key}.file", f"{path} holds no array of real numbers")
    if array.shape != variable.grid.shape:
        raise reader.error(
            f"{key}.file",
            f"{path} has shape {array.shape}, expected {variable.grid.shape} of variable "
            f"{variable.name!r}",
        )
    return array.astype(np.float64), TrueSampledParamsFile(
        path, hashlib.sha256(data).hexdigest()
    )


def _read_true_sampled_params(
    reader: _ConfigReader, value: Any, spec: FactorySpec
) -> tuple[tuple[float, ...], dict[str, TrueSampledParamsFile]]:
    """Read ``observation.true_sampled_params``, one entry per prior parameter.

    Args:
        reader: Reader of the config file.
        value: Parsed ``true_sampled_params`` table.
        spec: Factory spec whose prior declares the parameters.

    Returns:
        ``true_sampled_params`` in the flat layout of `spec.prior.parameters`,
        and the file of each parameter read from a ``.npy`` file.

    Raises:
        ValueError: If the names differ from the prior's parameters, or an
            entry is not a float, nested arrays of floats of the parameter's
            shape, or a valid ``{ file = "<path>" }``, or a value is not finite.
    """
    entries = reader.table(value, "observation.true_sampled_params")
    variable_layout = spec.prior.variable_layout
    names = variable_layout.names
    missing = [n for n in names if n not in entries]
    extra = [n for n in entries if n not in names]
    if missing or extra:
        raise reader.error(
            "observation.true_sampled_params",
            f"names differ from the prior names {list(names)}: missing {missing}, "
            f"extra {extra}",
        )
    values: dict[str, np.ndarray] = {}
    files: dict[str, TrueSampledParamsFile] = {}
    for variable in variable_layout.variables:
        key = f"observation.true_sampled_params.{variable.name}"
        entry = entries[variable.name]
        if isinstance(entry, dict):
            values[variable.name], files[variable.name] = (
                _read_true_sampled_params_file(reader, entry, key, variable)
            )
        else:
            values[variable.name] = np.array(
                _read_nested_floats(reader, entry, key, variable.grid.shape),
                dtype=np.float64,
            )
        if not np.all(np.isfinite(values[variable.name])):
            raise reader.error(key, "values must be finite")
    return tuple(variable_layout.flatten(values).tolist()), files


def _read_strides(
    reader: _ConfigReader, value: Any, spec: FactorySpec
) -> tuple[tuple[str, int], ...]:
    """Read ``observation.stride``, an integer or a table of axis strides.

    Args:
        reader: Reader of the config file.
        value: Parsed ``stride`` value.
        spec: Factory spec whose model's grid names the axes.

    Returns:
        The ``(axis, stride)`` pairs, in the axis order of the grid; an
        integer gives the single axis of a one-axis grid.

    Raises:
        ValueError: If the value is neither an integer nor a table, an integer
            is given for a grid with several axes, or the table names an
            unknown axis or has a non-integer stride.
    """
    axis_names = spec.model.grid.axis_names
    if isinstance(value, dict):
        unknown = [a for a in value if a not in axis_names]
        if unknown:
            raise reader.error(
                "observation.stride",
                f"unknown axes {unknown}; the grid has the axes {list(axis_names)}",
            )
        return tuple(
            (a, reader.int_(value[a], f"observation.stride.{a}"))
            for a in axis_names
            if a in value
        )
    if type(value) is not int:
        raise reader.error(
            "observation.stride",
            f"expected an integer or a table of axis strides, got {_describe(value)}",
        )
    if len(axis_names) != 1:
        raise reader.error(
            "observation.stride",
            f"an integer applies only to a grid with one axis; {spec.name!r} has "
            f"the axes {list(axis_names)}, write a table such as "
            f"{{ {axis_names[0]} = {value} }}",
        )
    return ((axis_names[0], value),)


def _read_observation(
    reader: _ConfigReader, table: dict[str, Any], spec: FactorySpec
) -> tuple[
    ObservationOperator, Noise, tuple[float, ...], dict[str, TrueSampledParamsFile], int
]:
    """Read the ``[observation]`` table.

    Args:
        reader: Reader of the config file.
        table: Parsed ``[observation]`` table.
        spec: Factory spec whose prior declares the parameters and whose
            model's grid names the axes.

    Returns:
        The observation operator, the noise model, ``true_sampled_params`` in
        the flat layout of `spec.prior.parameters`, the ``true_sampled_params``
        files by parameter name, and the observation seed.

    Raises:
        ValueError: If a key is unknown, missing, or has a wrong value.
    """
    required = tuple(k for k in _OBSERVATION_KEYS if k != "rho")
    reader.keys(table, "observation", _OBSERVATION_KEYS, required)
    true_sampled_params, true_sampled_params_files = _read_true_sampled_params(
        reader, table["true_sampled_params"], spec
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
    strides = _read_strides(reader, table["stride"], spec)
    try:
        operator = ObservationOperator(names_read, strides)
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
    return operator, noise, true_sampled_params, true_sampled_params_files, seed


def _read_simulation(
    reader: _ConfigReader, table: dict[str, Any], spec: FactorySpec
) -> dict[str, int | float | str]:
    """Read the ``[simulation]`` table, a subset of the model's settings.

    Args:
        reader: Reader of the config file.
        table: Parsed ``[simulation]`` table.
        spec: Factory spec whose model's ``settings()`` name the keys.

    Returns:
        The setting values, in table order.

    Raises:
        ValueError: If a key is no setting of the model, a value has the
            wrong type, or the model rejects the values.
    """
    settings = spec.model.settings()
    reader.keys(table, "simulation", tuple(settings), ())
    readers: dict[type, Callable[[Any, str], int | float | str]] = {
        int: reader.int_,
        float: reader.float_,
        str: reader.str_,
    }
    values = {
        name: readers[settings[name].type](value, f"simulation.{name}")
        for name, value in table.items()
    }
    try:
        spec.model.with_settings(values)
    except ValueError as exc:
        raise reader.error("simulation", str(exc)) from exc
    return values


def _field_types(cls: type[SamplerConfig]) -> dict[str, Any]:
    """Return the resolved annotation of each dataclass field of a sampler config.

    Args:
        cls: Sampler config class.

    Returns:
        Annotation per field name, in field order; class-level declarations
        such as ``package`` are no fields.
    """
    hints = typing.get_type_hints(cls)
    return {f.name: hints[f.name] for f in dataclasses.fields(cls)}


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
    field_types = _field_types(cls)

    # reject keys of other packages and unknown keys
    for key in table:
        if key in _SAMPLER_KEYS or key in field_types:
            continue
        owners = [
            other
            for other, other_cls in SAMPLER_CONFIGS.items()
            if key in _field_types(other_cls)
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


def _validates(sampler: SamplerConfig, n_sampled_params: int, n_steps: int) -> bool:
    """Return whether `sampler.validate(n_sampled_params, n_steps)` passes."""
    try:
        sampler.validate(n_sampled_params, n_steps)
    except ValueError:
        return False
    return True


def _describe_layout(variable_layout: VariableLayout) -> str:
    """Return the prior's flat length and its parameters, for an error message.

    Args:
        variable_layout: Layout of the prior's parameters.

    Returns:
        For example ``the prior's flat layout has 7 values: a, w of shape (2, 3)``.
    """
    parts = [
        f"{v.name} of shape {v.grid.shape}" if v.grid.shape else v.name
        for v in variable_layout.variables
    ]
    return (
        f"the prior's flat layout has {variable_layout.flat_size} values: "
        + ", ".join(parts)
    )


def load_mcmc_config(path: Path, spec: FactorySpec) -> McmcConfig:
    """Read and check an MCMC config file.

    Types are checked strictly: float keys need TOML floats, integer keys TOML
    integers (not booleans), and string keys TOML strings.

    Args:
        path: Path of the TOML file.
        spec: Factory spec whose prior declares the parameters of
            ``true_sampled_params`` and whose model's grid names the axes of
            ``stride``.

    Returns:
        The config of the run.

    Raises:
        ValueError: If the file is no valid TOML, or a key is unknown, missing,
            or of a wrong type, the ``true_sampled_params`` names differ from the
            prior's parameters, a ``true_sampled_params`` value has a wrong shape or its file
            cannot be read, ``stride`` names an unknown axis, ``rho`` is given
            for gaussian noise, a sampler key belongs to another package, or the
            sampler config does not validate. The message has the form
            ``{path}: {dotted key}: {problem}``.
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

    (
        operator,
        noise,
        true_sampled_params,
        true_sampled_params_files,
        observation_seed,
    ) = _read_observation(
        reader, reader.table(data["observation"], "observation"), spec
    )
    simulation = (
        _read_simulation(reader, reader.table(data["simulation"], "simulation"), spec)
        if "simulation" in data
        else {}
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
    variable_layout = spec.prior.variable_layout
    try:
        sampler.validate(variable_layout.flat_size, n_steps)
    except ValueError as exc:
        message = str(exc)
        if _validates(sampler, 0, n_steps):
            # name the parameters only when the count of values caused the error
            message += f" ({_describe_layout(variable_layout)})"
        raise reader.error("sampler", message) from exc

    return McmcConfig(
        observation_operator=operator,
        noise=noise,
        true_sampled_params=true_sampled_params,
        observation_seed=observation_seed,
        sampler=sampler,
        n_steps=n_steps,
        sampler_seed=sampler_seed,
        n_processes=n_processes,
        true_sampled_params_files=true_sampled_params_files,
        simulation=simulation,
    )


# --------------------------------------
# Preparation
# --------------------------------------


@dataclass(frozen=True)
class McmcRun:
    """Everything a run needs before sampling, checked.

    Attributes:
        spec: Factory spec with ``config.simulation`` applied to its model.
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

    Applies the config's model settings, checks that the sampler package is
    installed, manufactures the observation (one solve), and builds the log
    posterior.

    Args:
        spec: Factory spec.
        config: Config of the run.

    Returns:
        The checked run.

    Raises:
        TypeError: If the spec has no prior density or a stochastic model
            (``ar1``, ``fhnsg``).
        ValueError: If a state name is unknown, a stride names an unknown axis,
            the strides leave fewer than 2 points, ``true_sampled_params`` is outside
            the support, or an observed variable is constant.
        SimulationError: If the solver fails at ``true_sampled_params``.
        ImportError: If the sampler package is not installed.
    """
    if config.simulation:
        spec = dataclasses.replace(
            spec, model=spec.model.with_settings(config.simulation)
        )
    require_package(config.sampler)
    observation = manufacture_observation(
        spec,
        config.observation_operator,
        config.noise,
        np.array(config.true_sampled_params, dtype=np.float64),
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
        The path of the points file of each axis of ``spec.model.grid`` (the
        observed grid has the same axes), keyed by axis name, then of each
        ``MCMC_DATATYPES`` entry, in that order, under
        ``factory_dir(save_dir, spec)``.

    Raises:
        ValueError: If the run name is not a valid name token.
    """
    directory = factory_dir(save_dir, spec)
    return {
        datatype: directory / mcmc_file_name(spec.name, run_name, datatype)
        for datatype in (*spec.model.grid.axis_names, *MCMC_DATATYPES)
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
    variable_layout = spec.prior.variable_layout
    values = variable_layout.unflatten(np.array(config.true_sampled_params))
    lines = {
        "factory": spec.name,
        "true_sampled_params": ", ".join(
            (
                f"{v.name}={float(values[v.name])}"
                if not v.grid.shape
                else f"{v.name}: shape {v.grid.shape}"
            )
            for v in variable_layout.variables
        ),
        "observation": (
            f"state_names={list(operator.state_names)}, "
            f"strides={dict(operator.strides)}"
        ),
        "noise": config.noise,
        "observation_seed": config.observation_seed,
        "grid": spec.model.grid.describe(),
        "observed_grid": run.observation.grid.describe(),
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


def _true_sampled_params_entry(config: McmcConfig, spec: FactorySpec) -> dict[str, Any]:
    """Return ``true_sampled_params`` per variable as JSON values.

    Args:
        config: Config of the run.
        spec: Factory spec whose prior declares the variables.

    Returns:
        Per variable name: ``{"file", "sha256"}`` for a variable read from a
        ``.npy`` file, else a float for a scalar or nested lists of floats.
    """
    values = spec.prior.variable_layout.unflatten(
        np.array(config.true_sampled_params, dtype=np.float64)
    )
    entry: dict[str, Any] = {}
    for name, value in values.items():
        file = config.true_sampled_params_files.get(name)
        entry[name] = (
            value.tolist()
            if file is None
            else {"file": str(file.path), "sha256": file.sha256}
        )
    return entry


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
        "components": stage_records(spec, "states"),
        "observation": {
            "state_names": list(config.observation_operator.state_names),
            "strides": dict(config.observation_operator.strides),
            **_noise_entry(config.noise),
            "sigma": obs.sigma.tolist(),
            "true_sampled_params": _true_sampled_params_entry(config, spec),
            "rtol": None if obs.rtol is None else float(obs.rtol),
            "atol": None if obs.atol is None else float(obs.atol),
        },
        "sampler": {
            "name": type(config.sampler).package,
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


def _pool(
    values: list[float | None], pick: Callable[[list[float]], float]
) -> float | None:
    """Return one value of the elements of a variable, skipping ``None``.

    Args:
        values: Diagnostic per element, ``None`` where not computable.
        pick: ``max`` or ``min``.

    Returns:
        ``pick`` of the computable values, ``None`` if there is none.
    """
    computable = [v for v in values if v is not None]
    return pick(computable) if computable else None


def _report_diagnostics(
    variable_layout: VariableLayout,
    diagnostics: Mapping[str, Any],
    acceptance: list[float | None],
) -> None:
    """Print the diagnostics to stdout and warnings to stderr.

    One line per variable; an array variable shows the maximum split R-hat
    and autocorrelation time and the minimum ESS over its elements.

    Args:
        variable_layout: Layout of the sampled variables.
        diagnostics: Output of ``summarize``, one entry per element.
        acceptance: Acceptance fraction per chain, ``None`` where not finite.
    """
    print(
        f"diagnostics (discard {diagnostics['discard']}, kept {diagnostics['n_kept']}):"
    )
    rhat = diagnostics["split_rhat"]
    tau = diagnostics["autocorr_time"]
    ess = diagnostics["ess"]
    high: list[str] = []
    for v in variable_layout.variables:
        part = variable_layout.slices[v.name]
        max_rhat = _pool(rhat[part], max)
        max_tau = _pool(tau[part], max)
        min_ess = _pool(ess[part], min)
        if max_rhat is not None and max_rhat > RHAT_WARN:
            high.append(v.name)
        if v.grid.shape:
            print(
                f"  {v.name} (shape {v.grid.shape}): max split R-hat "
                f"{_format_value(max_rhat)}, max tau {_format_value(max_tau)}, "
                f"min ESS {_format_value(min_ess)}"
            )
        else:
            print(
                f"  {v.name}: split R-hat {_format_value(max_rhat)}, tau "
                f"{_format_value(max_tau)}, ESS {_format_value(min_ess)}"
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
    """Sample the posterior of a checked run and write its arrays.

    The arrays are the points of each observed axis, the observation, the
    log posterior, and the chain.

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
    variable_layout = spec.prior.variable_layout
    blocks = {
        **{
            axis: _Block(obs.grid.points(axis), np.float64, None)
            for axis in obs.grid.axis_names
        },
        "observation": _Block(
            obs.data[None],
            np.float64,
            VariableLayout(
                tuple(
                    Variable(n, obs.grid)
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
            variable_layout,
            summary_extra={
                "diagnostics": diagnostics,
                "acceptance": acceptance,
                "info": info,
            },
        ),
    }
    for datatype in paths:
        b = blocks[datatype]
        block_layout = b.variable_layout
        acc = None if block_layout is None else SummaryAccumulator(block_layout)
        with writing(store, paths[datatype], b.data.shape, b.dtype, summary=acc) as w:
            w.write(slice(0, b.data.shape[0]), b.data)
        summary = None if acc is None else {**acc.result(), **b.summary_extra}
        prov.sidecar(
            w.info,
            store_format=store.format,
            stage="mcmc",
            hash_stage="states",
            columns=() if block_layout is None else block_layout.variables,
            summary=summary,
            inputs=[],
            config={**sidecar_config, **b.config_extra},
            seed=seed,
            shared=False,
        )

    _report_diagnostics(variable_layout, diagnostics, acceptance)
    return paths
