# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Config files of the `manufacture` and `mcmc` commands.

A config is a TOML file; each of its config blocks configures one thing, and
both commands read the same file::

    [spec]                  # settings of the spec, for every command
    nt = 1000
    dt = 0.2
    observation_file = "fhn_observation.npy"

    [manufacture]           # the manufacture command
    true_prior_params = { alpha = 0.4, beta = 0.4 }
    noise_level = 0.1
    seed = 0

    [manufacture.spec]      # settings for the manufacture command only
    rtol = 1e-8
    atol = 1e-10

    [mcmc]                  # the mcmc command
    n_steps = 2000
    seed = 1

    [mcmc.sampler]          # the sampler package and its fields
    name = "emcee"
    n_walkers = 32
    move = "de"

The keys of `[spec]` and `[manufacture.spec]` are settings of the spec. The
other keys are fields of `ManufactureConfig`, `McmcConfig`, and the sampler
config, read by their annotations: float keys need TOML floats, integer keys
TOML integers (not booleans), and string keys TOML strings. Each
`true_prior_params` entry is a float for a scalar parameter, a nested array of
floats of the parameter's shape, or `{ file = "<path>" }`, a `.npy` file
relative to the config file.
"""

import dataclasses
import hashlib
import io
import tomllib
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.samplers.base import SAMPLER_CONFIGS, SamplerConfig
from scientific_data_factory.variables import Variable, VariableLayout

CONFIG_BLOCKS = ("spec", "manufacture", "mcmc")
SETTING_VALUE = int | float | str

# --------------------------------------
# Configs
# --------------------------------------


class TruePriorParamsFile(NamedTuple):
    """The `.npy` file a `true_prior_params` entry was read from.

    Attributes:
        path: Path of the file, relative to the working directory.
        sha256: Hex digest of the bytes the values were loaded from.
    """

    path: Path
    sha256: str


@dataclass(frozen=True)
class ManufactureConfig:
    """Config of the `manufacture` command, the `[manufacture]` config block.

    Attributes:
        true_prior_params: True prior params in the flat layout of
            `spec.prior.parameters`.
        noise_level: Noise standard deviation relative to the standard
            deviation of each clean observed variable over the observed
            points.
        seed: Seed of the noise.
        spec_settings: Settings of the `[manufacture.spec]` config block,
            applied after those of `[spec]`, for this command only.
        true_prior_params_files: The file of each `true_prior_params`
            entry read from a `.npy` file, by parameter name.
    """

    true_prior_params: tuple[float, ...]
    noise_level: float
    seed: int
    spec_settings: Mapping[str, SETTING_VALUE] = field(default_factory=dict)
    true_prior_params_files: Mapping[str, TruePriorParamsFile] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate the noise level and the seed.

        Raises:
            ValueError: If `noise_level` is not positive and finite or `seed`
                is negative.
        """
        if not 0 < self.noise_level < np.inf:
            raise ValueError(
                f"noise_level must be positive and finite, got {self.noise_level}"
            )
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")


@dataclass(frozen=True)
class McmcConfig:
    """Config of the `mcmc` command, the `[mcmc]` config block.

    Attributes:
        sampler: Sampler config, the `[mcmc.sampler]` config block; its type
            selects the package.
        n_steps: Number of steps per chain.
        seed: Seed of the initial points and of the sampler.
    """

    sampler: SamplerConfig
    n_steps: int
    seed: int

    def __post_init__(self) -> None:
        """Validate the number of steps and the seed.

        Raises:
            ValueError: If `n_steps < 1` or `seed` is negative.
        """
        if self.n_steps < 1:
            raise ValueError(f"n_steps must be at least 1, got {self.n_steps}")
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")


@dataclass(frozen=True)
class ConfigFile:
    """A config, read from a TOML file or built in code.

    Attributes:
        spec_settings: Settings of the `[spec]` config block, applied with
            `spec.with_settings`; empty keeps the spec.
        manufacture: The `[manufacture]` config block, `None` if absent.
        mcmc: The `[mcmc]` config block, `None` if absent.
        path: Path of the file; `None` for a config built in code.
        sha256: Hex digest of the file's bytes; `None` without a file.
        content: Parsed content of the file; empty without a file.
    """

    spec_settings: Mapping[str, SETTING_VALUE] = field(default_factory=dict)
    manufacture: ManufactureConfig | None = None
    mcmc: McmcConfig | None = None
    path: Path | None = None
    sha256: str | None = None
    content: Mapping[str, Any] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        """Return the file reference and its content as JSON data.

        Returns:
            `file`, `sha256`, and `toml`, the parsed content.
        """
        return {
            "file": None if self.path is None else str(self.path),
            "sha256": self.sha256,
            "toml": dict(self.content),
        }


# --------------------------------------
# Reader
# --------------------------------------


def _describe(value: Any) -> str:
    """Return a short description of a TOML value for an error message.

    Args:
        value: Parsed TOML value.

    Returns:
        For example `the integer 1` or `the boolean true`.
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
        return "a config block"
    return f"a value of type {type(value).__name__}"


def _dotted(prefix: str, key: str) -> str:
    """Return the dotted key of a key in a config block.

    Args:
        prefix: Dotted key of the config block, empty for the top level.
        key: Key in the config block.

    Returns:
        `prefix.key`, or `key` at the top level.
    """
    return f"{prefix}.{key}" if prefix else key


class _ConfigReader:
    """Strict reader of a parsed config that names the file and key on errors.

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
        """Return an error `{path}: {key}: {problem}`.

        Args:
            key: Dotted key.
            problem: Description of the problem.

        Returns:
            The error, to be raised by the caller.
        """
        return ValueError(f"{self.path}: {key}: {problem}")

    def keys(
        self,
        block: Mapping[str, Any],
        prefix: str,
        allowed: tuple[str, ...],
        required: tuple[str, ...],
    ) -> None:
        """Check that a config block has no unknown and no missing keys.

        Args:
            block: Parsed config block.
            prefix: Dotted key of the config block, empty for the top level.
            allowed: Keys allowed in the config block.
            required: Keys required in the config block.

        Raises:
            ValueError: If a key is unknown or missing.
        """
        for key in block:
            if key not in allowed:
                raise self.error(_dotted(prefix, key), "unknown key")
        for key in required:
            if key not in block:
                raise self.error(_dotted(prefix, key), "missing key")

    def block(self, value: Any, key: str) -> dict[str, Any]:
        """Return a value that must be a config block (a TOML table).

        Args:
            value: Parsed value.
            key: Dotted key.

        Returns:
            The config block.

        Raises:
            ValueError: If the value is no config block.
        """
        if not isinstance(value, dict):
            raise self.error(key, f"expected a config block, got {_describe(value)}")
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

    def typed(self, kind: type, value: Any, key: str) -> SETTING_VALUE:
        """Return a value that must be of the TOML type of `int`, `float`, or `str`.

        Args:
            kind: `int`, `float`, or `str`.
            value: Parsed value.
            key: Dotted key.

        Returns:
            The value.

        Raises:
            ValueError: If the value has another type.
            TypeError: If `kind` is none of the three (a programming error).
        """
        readers: dict[type, Callable[[Any, str], SETTING_VALUE]] = {
            int: self.int_,
            float: self.float_,
            str: self.str_,
        }
        if kind not in readers:
            raise TypeError(
                f"{key}: unsupported annotation {kind!r}; config fields must be "
                "int, float, or str"
            )
        return readers[kind](value, key)


def _scalar_fields(cls: type[Any]) -> dict[str, type]:
    """Return the `int`, `float`, and `str` fields of a dataclass with their type.

    Args:
        cls: Dataclass.

    Returns:
        Annotation per field name, in field order; class-level declarations
        such as `package` are no fields.
    """
    hints = typing.get_type_hints(cls)
    return {
        f.name: hints[f.name]
        for f in dataclasses.fields(cls)
        if hints[f.name] in (int, float, str)
    }


def _read_fields(
    reader: _ConfigReader,
    block: Mapping[str, Any],
    prefix: str,
    cls: type[Any],
    other_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Read the `int`, `float`, and `str` fields of a dataclass from a config block.

    Args:
        reader: Reader of the config file.
        block: Parsed config block.
        prefix: Dotted key of the config block.
        cls: Dataclass whose fields the keys name.
        other_keys: Further keys the caller reads.

    Returns:
        The value per field present in the config block.

    Raises:
        ValueError: If a key is unknown, a field without default is missing,
            or a value has the wrong type.
    """
    kinds = _scalar_fields(cls)
    required = tuple(
        f.name
        for f in dataclasses.fields(cls)
        if f.name in kinds
        and f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    )
    reader.keys(block, prefix, (*kinds, *other_keys), required)
    return {
        name: reader.typed(kind, block[name], _dotted(prefix, name))
        for name, kind in kinds.items()
        if name in block
    }


def _read_nested_floats(
    reader: _ConfigReader, value: Any, key: str, shape: tuple[int, ...]
) -> Any:
    """Return a TOML value that must be nested arrays of floats of a shape.

    Args:
        reader: Reader of the config file.
        value: Parsed value.
        key: Dotted key, extended by `[i]` per nesting level.
        shape: Expected shape; `()` means a single float.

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


def _read_true_prior_params_file(
    reader: _ConfigReader, block: dict[str, Any], key: str, variable: Variable
) -> tuple[np.ndarray, TruePriorParamsFile]:
    """Read the `.npy` file of a `{ file = "<path>" }` entry of `true_prior_params`.

    The file is read once; the values and the sha256 come from the same bytes.

    Args:
        reader: Reader of the config file.
        block: Parsed entry, `{ file = "<path>" }`.
        key: Dotted key of the entry.
        variable: Variable the file holds.

    Returns:
        The float64 values of the variable's shape and the file with its sha256.

    Raises:
        ValueError: If the entry has other keys, the file cannot be read, is no
            `.npy` file without pickles, or holds no real numbers of the
            variable's shape.
    """
    reader.keys(block, key, ("file",), ("file",))
    path = reader.path.parent / reader.str_(block["file"], f"{key}.file")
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
    return array.astype(np.float64), TruePriorParamsFile(
        path, hashlib.sha256(data).hexdigest()
    )


def _read_true_prior_params(
    reader: _ConfigReader, value: Any, key: str, spec: FactorySpec
) -> tuple[tuple[float, ...], dict[str, TruePriorParamsFile]]:
    """Read `true_prior_params`, one entry per prior parameter.

    Args:
        reader: Reader of the config file.
        value: Parsed `true_prior_params` config block.
        key: Dotted key of `true_prior_params`.
        spec: Factory spec whose prior declares the parameters.

    Returns:
        `true_prior_params` in the flat layout of `spec.prior.parameters`,
        and the file of each parameter read from a `.npy` file.

    Raises:
        ValueError: If the names differ from the prior's parameters, or an
            entry is not a float, nested arrays of floats of the parameter's
            shape, or a valid `{ file = "<path>" }`, or a value is not finite.
    """
    entries = reader.block(value, key)
    variable_layout = spec.prior.variable_layout
    names = variable_layout.names
    missing = [n for n in names if n not in entries]
    extra = [n for n in entries if n not in names]
    if missing or extra:
        raise reader.error(
            key,
            f"names differ from the prior names {list(names)}: missing {missing}, "
            f"extra {extra}",
        )
    values: dict[str, np.ndarray] = {}
    files: dict[str, TruePriorParamsFile] = {}
    for variable in variable_layout.variables:
        entry_key = f"{key}.{variable.name}"
        entry = entries[variable.name]
        if isinstance(entry, dict):
            values[variable.name], files[variable.name] = _read_true_prior_params_file(
                reader, entry, entry_key, variable
            )
        else:
            values[variable.name] = np.array(
                _read_nested_floats(reader, entry, entry_key, variable.grid.shape),
                dtype=np.float64,
            )
        if not np.all(np.isfinite(values[variable.name])):
            raise reader.error(entry_key, "values must be finite")
    return tuple(variable_layout.flatten(values).tolist()), files


def _read_settings(
    reader: _ConfigReader,
    block: Mapping[str, Any],
    prefix: str,
    spec: FactorySpec,
    applied: Mapping[str, SETTING_VALUE],
) -> dict[str, SETTING_VALUE]:
    """Read a config block of settings, a subset of the spec's settings.

    Args:
        reader: Reader of the config file.
        block: Parsed config block.
        prefix: Dotted key of the config block.
        spec: Factory spec whose `settings()` name the keys.
        applied: Settings applied before this block, for the check.

    Returns:
        The setting values, in the order of the config block.

    Raises:
        ValueError: If a key is no setting of the spec, a value has the
            wrong type, or the spec or a component rejects the values.
    """
    settings = spec.settings()
    reader.keys(block, prefix, tuple(settings), ())
    values = {
        name: reader.typed(settings[name].type, value, _dotted(prefix, name))
        for name, value in block.items()
    }
    try:
        spec.with_settings({**applied, **values})
    except ValueError as exc:
        raise reader.error(prefix, str(exc)) from exc
    return values


def _read_manufacture(
    reader: _ConfigReader,
    block: Mapping[str, Any],
    spec: FactorySpec,
    spec_settings: Mapping[str, SETTING_VALUE],
) -> ManufactureConfig:
    """Read the `[manufacture]` config block.

    Args:
        reader: Reader of the config file.
        block: Parsed `[manufacture]` config block.
        spec: Factory spec whose prior declares the parameters.
        spec_settings: Settings of the `[spec]` config block.

    Returns:
        The manufacture config.

    Raises:
        ValueError: If a key is unknown, missing, or has a wrong value.
    """
    kwargs = _read_fields(
        reader,
        block,
        "manufacture",
        ManufactureConfig,
        ("true_prior_params", "spec"),
    )
    if "true_prior_params" not in block:
        raise reader.error("manufacture.true_prior_params", "missing key")
    true_prior_params, files = _read_true_prior_params(
        reader, block["true_prior_params"], "manufacture.true_prior_params", spec
    )
    own_settings = (
        _read_settings(
            reader,
            reader.block(block["spec"], "manufacture.spec"),
            "manufacture.spec",
            spec,
            spec_settings,
        )
        if "spec" in block
        else {}
    )
    try:
        return ManufactureConfig(
            true_prior_params=true_prior_params,
            spec_settings=own_settings,
            true_prior_params_files=files,
            **kwargs,
        )
    except ValueError as exc:
        raise reader.error("manufacture", str(exc)) from exc


def _read_sampler(reader: _ConfigReader, block: Mapping[str, Any]) -> SamplerConfig:
    """Read the `[mcmc.sampler]` config block.

    Args:
        reader: Reader of the config file.
        block: Parsed `[mcmc.sampler]` config block.

    Returns:
        The sampler config.

    Raises:
        ValueError: If a key is unknown, missing, belongs to another package,
            or has a wrong value.
    """
    prefix = "mcmc.sampler"
    if "name" not in block:
        raise reader.error(f"{prefix}.name", "missing key")
    name = reader.str_(block["name"], f"{prefix}.name")
    if name not in SAMPLER_CONFIGS:
        raise reader.error(
            f"{prefix}.name",
            f"unknown sampler {name!r}; known: {', '.join(SAMPLER_CONFIGS)}",
        )
    cls = SAMPLER_CONFIGS[name]

    # name the package that owns a key of another package
    own = _scalar_fields(cls)
    for key in block:
        if key == "name" or key in own:
            continue
        owners = [
            other
            for other, other_cls in SAMPLER_CONFIGS.items()
            if key in _scalar_fields(other_cls)
        ]
        if owners:
            raise reader.error(
                f"{prefix}.{key}",
                f"unknown key for {name}; it is a key of {', '.join(owners)}",
            )
    kwargs = _read_fields(reader, block, prefix, cls, ("name",))
    try:
        return cls(**kwargs)
    except ValueError as exc:
        raise reader.error(prefix, str(exc)) from exc


def _describe_layout(variable_layout: VariableLayout) -> str:
    """Return the prior's flat length and its parameters, for an error message.

    Args:
        variable_layout: Layout of the prior's parameters.

    Returns:
        For example `the prior's flat layout has 7 values: a, w of shape (2, 3)`.
    """
    parts = [
        f"{v.name} of shape {v.grid.shape}" if v.grid.shape else v.name
        for v in variable_layout.variables
    ]
    return (
        f"the prior's flat layout has {variable_layout.flat_size} values: "
        + ", ".join(parts)
    )


def _validates(sampler: SamplerConfig, n_prior_params: int, n_steps: int) -> bool:
    """Return whether `sampler.validate(n_prior_params, n_steps)` passes."""
    try:
        sampler.validate(n_prior_params, n_steps)
    except ValueError:
        return False
    return True


def _read_mcmc(
    reader: _ConfigReader, block: Mapping[str, Any], spec: FactorySpec
) -> McmcConfig:
    """Read the `[mcmc]` config block and check the sampler against the prior.

    Args:
        reader: Reader of the config file.
        block: Parsed `[mcmc]` config block.
        spec: Factory spec whose prior gives the number of sampled values.

    Returns:
        The mcmc config.

    Raises:
        ValueError: If a key is unknown, missing, or has a wrong value, or the
            sampler config does not fit the prior or `n_steps`.
    """
    kwargs = _read_fields(reader, block, "mcmc", McmcConfig, ("sampler",))
    if "sampler" not in block:
        raise reader.error("mcmc.sampler", "missing config block")
    sampler = _read_sampler(reader, reader.block(block["sampler"], "mcmc.sampler"))
    try:
        config = McmcConfig(sampler=sampler, **kwargs)
    except ValueError as exc:
        raise reader.error("mcmc", str(exc)) from exc

    # check the sampler against the number of sampled values
    variable_layout = spec.prior.variable_layout
    try:
        sampler.validate(variable_layout.flat_size, config.n_steps)
    except ValueError as exc:
        message = str(exc)
        if _validates(sampler, 0, config.n_steps):
            # name the parameters only when the count of values caused the error
            message += f" ({_describe_layout(variable_layout)})"
        raise reader.error("mcmc.sampler", message) from exc
    return config


def load_config(path: Path, spec: FactorySpec) -> ConfigFile:
    """Read and check a config file.

    The file is read once; its sha256 and its content come from the same
    bytes.

    Args:
        path: Path of the TOML file.
        spec: Factory spec whose settings name the keys of `[spec]`, and whose
            prior declares the parameters of `true_prior_params`.

    Returns:
        The config.

    Raises:
        ValueError: If the file is no valid TOML, or a key is unknown, missing,
            or of a wrong type, the `true_prior_params` names differ from the
            prior's parameters, a `true_prior_params` value has a wrong shape
            or its file cannot be read, a sampler key belongs to another
            package, or the sampler config does not validate. The message
            has the form `{path}: {dotted key}: {problem}`.
        OSError: If the file cannot be read.
        TypeError: If a field of a config class has an annotation other than
            `int`, `float`, or `str`.
    """
    reader = _ConfigReader(path)
    data = path.read_bytes()
    try:
        content = tomllib.loads(data.decode())
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path}: invalid TOML: {exc}") from exc
    reader.keys(content, "", CONFIG_BLOCKS, ())
    spec_settings = (
        _read_settings(reader, reader.block(content["spec"], "spec"), "spec", spec, {})
        if "spec" in content
        else {}
    )
    manufacture = (
        _read_manufacture(
            reader,
            reader.block(content["manufacture"], "manufacture"),
            spec,
            spec_settings,
        )
        if "manufacture" in content
        else None
    )
    mcmc = (
        _read_mcmc(reader, reader.block(content["mcmc"], "mcmc"), spec)
        if "mcmc" in content
        else None
    )
    return ConfigFile(
        spec_settings=spec_settings,
        manufacture=manufacture,
        mcmc=mcmc,
        path=path,
        sha256=hashlib.sha256(data).hexdigest(),
        content=content,
    )


def require_block(config: ConfigFile, block: str) -> Any:
    """Return a config block that a command needs.

    Args:
        config: Config.
        block: `"manufacture"` or `"mcmc"`.

    Returns:
        `config.manufacture` or `config.mcmc`.

    Raises:
        ValueError: If the config block is absent.
    """
    value = getattr(config, block)
    if value is None:
        where = "config" if config.path is None else str(config.path)
        raise ValueError(
            f"{where}: {block}: missing config block; the {block} command needs it"
        )
    return value
