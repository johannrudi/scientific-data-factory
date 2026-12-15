# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Base of the components and the capabilities they implement.

A component is a part of a spec that the spec chooses (e.g., `Model`,
`Prior`). Each is a frozen dataclass that derives from `Component`:

- frozen: a spec must not change after it has been hashed, and worker
  processes receive it as a copy;
- recorded: `record()` gives the JSON data that the spec hash, equality checks,
  and the sidecars read;
- settable: the fields named in `setting_fields` are settings, which the
  command line and an mcmc config change and `tag()` writes into file names.

The capabilities are Protocols named after their method: `Recorder`,
`Tagger`, and `Settable`.
"""

# TODO: one of the central concepts here is recording to dict; this somewhat is
# close-but-different from what record.py does; this seems like a flaw in the design or
# not good naming conventions

import dataclasses
import inspect
import math
from abc import ABC
from collections.abc import Mapping
from dataclasses import Field, dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol, Self, runtime_checkable

import numpy as np


@runtime_checkable
class Recorder(Protocol):
    """Value that records itself as JSON data."""

    def record(self) -> dict[str, Any]:
        """Return the value as JSON-serializable data."""
        ...


@runtime_checkable
class Tagger(Protocol):
    """Value that adds tokens to file names."""

    def tag(self) -> tuple[str, ...]:
        """Return the file name tokens."""
        ...


@dataclass(frozen=True)
class Setting:
    """One setting of a `Settable`, as the command line adds it as a flag.

    Attributes:
        type: Type of the value: `int`, `float`, or `str`.
        default: Current value.
        help: Help text of the flag.
    """

    type: type
    default: Any
    help: str


@runtime_checkable
class Settable(Protocol):
    """Value whose settings the command line or an mcmc config can change."""

    def settings(self) -> Mapping[str, Setting]:
        """Return the settings by name."""
        ...

    def with_settings(self, values: Mapping[str, Any]) -> Self:
        """Return a copy with some settings changed."""
        ...


SETTING_TYPES = (int, float, str)  # TODO: consider including bool


def setting_token(name: str, value: Any) -> str:
    """Return the file name token of one setting.

    Args:
        name: Setting name.
        value: Setting value.

    Returns:
        `{name without underscores}{value}`, a float written with `{:g}`.

    Raises:
        ValueError: If a float has more than 6 significant digits and would
            collide with another value under `{:g}`.
    """
    if isinstance(value, float):
        text = f"{value:g}"
        if abs(float(text) - value) > 1e-9 * abs(value):
            raise ValueError(
                f"setting {name}={value!r} would collide with another value in the "
                "file name; use a value with at most 6 significant digits"
            )
    else:
        text = str(value)
    return f"{name.replace('_', '')}{text}"


def _callable_name(value: Any, path: str) -> str:
    """Return `"module:qualname"` of a callable with a stable name.

    Args:
        value: Callable to name.
        path: Field path for error messages.

    Returns:
        The module and qualified name of the function.

    Raises:
        TypeError: If the callable is a bound method, not a plain function, a
            lambda, a nested function, or defined in `__main__`.
    """
    if inspect.ismethod(value):
        raise TypeError(f"field {path!r}: bound method {value!r} has no stable name")
    if not inspect.isfunction(value):
        raise TypeError(
            f"field {path!r}: callable of type {type(value).__name__} has no stable "
            "name; use a module-level function or a static method"
        )
    qualname = value.__qualname__
    if "<lambda>" in qualname or "<locals>" in qualname:
        raise TypeError(
            f"field {path!r}: {qualname} is a lambda or nested function without a "
            "stable name"
        )
    if value.__module__ == "__main__":
        raise TypeError(
            f"field {path!r}: {qualname} is defined in __main__ and has no stable "
            "module name"
        )
    return f"{value.__module__}:{qualname}"


def _child(path: str, name: str) -> str:
    """Return the dotted path of a field.

    Args:
        path: Path of the parent value, empty at the top level.
        name: Field name.

    Returns:
        `name` at the top level, else `path.name`.
    """
    return f"{path}.{name}" if path else name


def to_record(value: Any, path: str = "") -> Any:
    """Convert a value to JSON-serializable data.

    A `Recorder` gives its own `record()`; any other dataclass instance becomes
    `{"type": "module:qualname", **init fields}`; tuples and lists become
    lists, mappings dicts with string keys, paths strings, numpy values Python
    values, and callables `"module:qualname"`.

    Args:
        value: Value to convert.
        path: Field path for error messages.

    Returns:
        The converted value.

    Raises:
        ValueError: If a float is not finite.
        TypeError: If a callable has no stable name or the type is unsupported.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (np.bool_, np.integer)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"field {path!r}: non-finite value {number}")
        return number
    if isinstance(value, type):
        raise TypeError(f"field {path!r}: unsupported type {value.__name__}")
    if isinstance(value, Recorder):
        # record the default way here, so error messages keep the field path
        if type(value).record is Component.record:
            return record_fields(value, path)
        return value.record()
    if dataclasses.is_dataclass(value):
        return record_fields(value, path)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): to_record(v, f"{path}[{k}]") for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_record(v, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, np.ndarray):
        return to_record(value.tolist(), path)
    if callable(value):
        return _callable_name(value, path)
    raise TypeError(f"field {path!r}: unsupported type {type(value).__name__}")


def record_fields(value: Any, path: str = "") -> dict[str, Any]:
    """Record a dataclass instance by its class and its init fields.

    Fields with `init=False` are skipped: the other fields determine them.

    Args:
        value: Dataclass instance.
        path: Field path for error messages.

    Returns:
        `{"type": "module:qualname", **converted init fields}`.

    Raises:
        ValueError: If a float is not finite.
        TypeError: If a field cannot be converted.
    """
    cls = type(value)
    result: dict[str, Any] = {"type": f"{cls.__module__}:{cls.__qualname__}"}
    for f in dataclasses.fields(value):
        if f.init:
            result[f.name] = to_record(getattr(value, f.name), _child(path, f.name))
    return result


class Component(ABC):
    """Base of the components of a spec.

    Every concrete component is a frozen dataclass; `check_frozen` checks this
    for a spec and its nested members. `setting_fields` is adjusted by
    subclasses.

    Attributes:
        setting_fields: Fields that are settings: command-line flags, file name
            tokens, and keys of the `[settings]` table of an mcmc config.
    """

    setting_fields: ClassVar[tuple[str, ...]] = ()

    # declared for the type checker: components are dataclass instances
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    def record(self) -> dict[str, Any]:
        """Return the class and the init fields as JSON-serializable data.

        Returns:
            `record_fields(self)`.
        """
        return record_fields(self)

    # --------------------------------------
    # Component: Settable interface
    # --------------------------------------

    def settings(self) -> Mapping[str, Setting]:
        """Return one setting per name in `setting_fields`.

        Returns:
            The setting per field name, with the field's value as default.

        Raises:
            TypeError: If a value is no int, float, or str.
        """
        result: dict[str, Setting] = {}
        for name in type(self).setting_fields:
            value = getattr(self, name)
            kind = type(value)
            if kind not in SETTING_TYPES:
                raise TypeError(
                    f"setting {name!r} of {type(self).__name__} has type "
                    f"{kind.__name__}, expected int, float, or str"
                )  # TODO: use SETTING_TYPES for printing expected types
            result[name] = Setting(
                kind, value, f"setting {name} of {type(self).__name__}"
            )
        return result

    def with_settings(self, values: Mapping[str, Any]) -> Self:
        """Return a copy with some settings changed.

        Args:
            values: New value per setting name.

        Returns:
            The component with the fields replaced.

        Raises:
            ValueError: If a name is no setting of the component.
        """
        self._check_setting_names(values)
        return dataclasses.replace(self, **values)

    def _check_setting_names(self, values: Mapping[str, Any]) -> None:
        """Check that every name is a setting of the component.

        Args:
            values: New value per setting name.

        Raises:
            ValueError: If a name is no setting; the message lists the known
                settings.
        """
        unknown = sorted(set(values) - set(self.settings()))
        if unknown:
            raise ValueError(
                f"unknown settings {unknown} of {type(self).__name__}; "
                f"known: {list(self.settings())}"
            )

    # --------------------------------------
    # Component: Tagger interface
    # --------------------------------------

    def tag(self) -> tuple[str, ...]:
        """Return one file name token per setting.

        Returns:
            The tokens `{name without underscores}{value}`.

        Raises:
            ValueError: If a float setting would collide under `{:g}`.
        """
        return tuple(setting_token(n, s.default) for n, s in self.settings().items())


def check_frozen(value: Any, path: str = "") -> None:
    """Check that a value and its nested members are frozen dataclasses.

    Walks dataclass fields, tuples, lists, and mapping values. A component and
    every dataclass met on the way must carry its own
    `@dataclass(frozen=True)`; a subclass without the decorator would treat
    its new annotations as class attributes and leave them out of the record.

    Args:
        value: Value to check.
        path: Field path for error messages.

    Raises:
        TypeError: If a component or a nested dataclass is not decorated with
            `@dataclass(frozen=True)` itself.
    """
    if isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            check_frozen(item, f"{path}[{i}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            check_frozen(item, f"{path}[{key}]")
        return
    if isinstance(value, type) or not (
        isinstance(value, Component) or dataclasses.is_dataclass(value)
    ):
        return
    params = type(value).__dict__.get("__dataclass_params__")
    if params is None or not params.frozen:
        where = f"field {path!r}: " if path else ""
        raise TypeError(
            f"{where}{type(value).__qualname__} must be decorated with "
            "@dataclass(frozen=True)"
        )
    for f in dataclasses.fields(value):
        check_frozen(getattr(value, f.name), _child(path, f.name))
