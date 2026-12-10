# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Provenance of generated data: spec hash, software versions, and git state."""

import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from scientific_data_factory.factory import FactorySpec

_COMPARED_GIT_KEYS = ("git_commit", "git_dirty", "git_diff_sha256")
_SOURCE_DIR = Path(__file__).resolve().parent
_DIFF_ARGS = (
    "diff",
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
    "--binary",
    "--no-relative",
    "--src-prefix=a/",
    "--dst-prefix=b/",
    "HEAD",
)


def _child(path: str, name: str) -> str:
    """Return the dotted path of a dataclass field.

    Args:
        path: Path of the parent value, empty for the spec itself.
        name: Field name.

    Returns:
        ``name`` at the top level, else ``path.name``.
    """
    return f"{path}.{name}" if path else name


def _callable_name(value: Any, path: str) -> str:
    """Return ``"module:qualname"`` of a callable with a stable name.

    Args:
        value: Callable to name.
        path: Field path for error messages.

    Returns:
        The module and qualified name of the function.

    Raises:
        TypeError: If the callable is a bound method, not a plain function, a
            lambda, a nested function, or defined in ``__main__``.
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


def _convert(value: Any, path: str) -> Any:
    """Convert a value of a spec to JSON-serializable data.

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
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        cls = type(value)
        result: dict[str, Any] = {"type": f"{cls.__module__}:{cls.__qualname__}"}
        # skip fields derived in __post_init__: the other fields determine them
        for f in dataclasses.fields(value):
            if not f.init:
                continue
            result[f.name] = _convert(getattr(value, f.name), _child(path, f.name))
        return result
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _convert(v, f"{path}[{k}]") for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_convert(v, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, np.ndarray):
        return _convert(value.tolist(), path)
    if callable(value):
        return _callable_name(value, path)
    raise TypeError(f"field {path!r}: unsupported type {type(value).__name__}")


def spec_to_dict(spec: FactorySpec) -> dict[str, Any]:
    """Convert a spec to JSON-serializable data that records every class.

    Every dataclass instance becomes ``{"type": "module:qualname", **fields}``
    without its `init=False` fields, tuples and lists become lists, mappings dicts with string keys, paths
    strings as written, numpy values Python values, and callables
    ``"module:qualname"``. ``dataclasses.asdict`` is not used, as it drops the
    classes of nested dataclasses.

    Args:
        spec: Factory spec.

    Returns:
        The spec as nested dicts, lists, and scalars.

    Raises:
        ValueError: If a float is not finite; the message names the field.
        TypeError: If a callable has no stable name or a value has an
            unsupported type; the message names the field.
    """
    return _convert(spec, "")


# spec fields hashed per stage, cumulative: each stage adds the fields it uses
STAGE_SPEC_FIELDS: dict[str, tuple[str, ...]] = {
    "params": ("name", "prior", "accept"),
    "states": ("name", "prior", "accept", "model"),
    "stats": ("name", "prior", "accept", "model", "statistics"),
    "finalize": (
        "name",
        "prior",
        "accept",
        "model",
        "statistics",
        "validation_fraction",
        "scaling",
        "index_selector",
    ),
}

# spec fields never hashed: the command line can override them, and the values
# actually used are written to each sidecar's config and checked there
RUN_DEFAULT_FIELDS = ("splits", "seed", "n_replicas", "grid")


def stage_spec_sha256(spec: FactorySpec, stage: str) -> str:
    """Return the sha256 of the spec fields a stage depends on.

    The whole spec is converted first, so every field is still validated.

    Args:
        spec: Factory spec.
        stage: Stage name, a key of ``STAGE_SPEC_FIELDS``.

    Returns:
        Hex digest of the sorted, compact JSON of the spec type and the
        stage's fields of ``spec_to_dict(spec)``.

    Raises:
        ValueError: If the stage is unknown or a float is not finite.
        TypeError: If the spec cannot be converted.
    """
    if stage not in STAGE_SPEC_FIELDS:
        raise ValueError(
            f"unknown stage {stage!r}, known: {', '.join(STAGE_SPEC_FIELDS)}"
        )
    full = spec_to_dict(spec)
    data = {"type": full["type"], **{f: full[f] for f in STAGE_SPEC_FIELDS[stage]}}
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def stage_spec_hashes(spec: FactorySpec) -> dict[str, str]:
    """Return the spec hash of every stage.

    Args:
        spec: Factory spec.

    Returns:
        ``stage_spec_sha256(spec, stage)`` per stage of ``STAGE_SPEC_FIELDS``.

    Raises:
        ValueError: If a float is not finite.
        TypeError: If the spec cannot be converted.
    """
    return {stage: stage_spec_sha256(spec, stage) for stage in STAGE_SPEC_FIELDS}


def _git(directory: Path, *args: str) -> bytes:
    """Run a git command in a directory.

    Args:
        directory: Directory passed as ``git -C``.
        *args: Git arguments.

    Returns:
        The raw standard output.

    Raises:
        FileNotFoundError: If git is not installed.
        subprocess.CalledProcessError: If the command fails.
    """
    return subprocess.run(
        ["git", "-C", str(directory), *args], capture_output=True, check=True
    ).stdout


def git_state(directory: Path) -> dict[str, Any]:
    """Return the git state of the repository containing a directory.

    Args:
        directory: Directory inside the repository.

    Returns:
        Dict with ``git_commit`` (full hash), ``git_dirty`` (uncommitted changes
        in tracked files), ``git_diff_sha256`` (sha256 of a binary
        ``git diff HEAD`` that does not depend on color, external diff,
        textconv, prefix, or relative settings, if dirty, else ``None``), and
        ``git_untracked`` (untracked paths, unquoted, non-UTF-8 bytes
        backslash-escaped); all ``None`` if git or the repository is unavailable, with
        a warning on stderr.
    """
    try:
        commit = _git(directory, "rev-parse", "HEAD").decode().strip()
        dirty = bool(_git(directory, "status", "--porcelain", "--untracked-files=no"))
        diff = (
            hashlib.sha256(_git(directory, *_DIFF_ARGS)).hexdigest() if dirty else None
        )
        status = _git(
            directory, "status", "--porcelain", "-z", "--untracked-files=normal"
        ).decode(errors="backslashreplace")
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        stderr = getattr(error, "stderr", None)
        reason = stderr.decode(errors="replace").strip() if stderr else str(error)
        print(
            f"warning: git state unavailable in {directory}: {reason}", file=sys.stderr
        )
        return {
            "git_commit": None,
            "git_dirty": None,
            "git_diff_sha256": None,
            "git_untracked": None,
        }
    # split on nul so paths are not quoted
    untracked = [entry[3:] for entry in status.split("\0") if entry.startswith("?? ")]
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "git_diff_sha256": diff,
        "git_untracked": untracked,
    }


def _uv_lock_sha256() -> str | None:
    """Return the sha256 of the first ``uv.lock`` above this module.

    Returns:
        Hex digest, or ``None`` if no ``uv.lock`` is found.
    """
    for parent in (_SOURCE_DIR, *_SOURCE_DIR.parents):
        lock = parent / "uv.lock"
        if lock.is_file():
            return hashlib.sha256(lock.read_bytes()).hexdigest()
    return None


def software_info() -> dict[str, Any]:
    """Return the git state, lock file hash, and versions of the software.

    Returns:
        Dict with the four keys of ``git_state`` followed by ``uv_lock_sha256``,
        ``scientific-data-factory``, ``python``, ``numpy``, ``scipy``, and
        ``platform``.
    """
    return {
        **git_state(_SOURCE_DIR),
        "uv_lock_sha256": _uv_lock_sha256(),
        "scientific-data-factory": importlib.metadata.version(
            "scientific-data-factory"
        ),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
    }


def git_state_differs(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Return whether two software records have a different git state.

    Args:
        a: First ``software`` dict.
        b: Second ``software`` dict.

    Returns:
        ``True`` if ``git_commit``, ``git_dirty``, or ``git_diff_sha256`` differ.
    """
    return any(a.get(key) != b.get(key) for key in _COMPARED_GIT_KEYS)


def confirm_clean_tree(stage: str, allow_dirty: bool) -> None:
    """Warn on a dirty tree and, for ``all`` and ``mcmc``, ask for confirmation.

    Args:
        stage: Stage or command name; only ``all`` and ``mcmc`` ask.
        allow_dirty: Skip the question; the warning still prints. The variable
            ``DATA_FACTORY_ALLOW_DIRTY=1`` has the same effect.

    Raises:
        SystemExit: If the question cannot be asked without a terminal or the
            answer is not yes.
    """
    if git_state(_SOURCE_DIR)["git_dirty"] is not True:
        return
    print(
        "warning: uncommitted changes in tracked files; the run records git_dirty "
        "and git_diff_sha256",
        file=sys.stderr,
    )
    if (
        stage not in ("all", "mcmc")
        or allow_dirty
        or os.environ.get("DATA_FACTORY_ALLOW_DIRTY") == "1"
    ):
        return
    if not sys.stdin.isatty():
        raise SystemExit(
            "aborted: uncommitted changes and no terminal to confirm; rerun with "
            "--allow-dirty or set DATA_FACTORY_ALLOW_DIRTY=1"
        )
    answer = input("Continue? [y/N] ")
    if answer.strip().lower() not in ("y", "yes"):
        raise SystemExit(
            "aborted: uncommitted changes; rerun with --allow-dirty or set "
            "DATA_FACTORY_ALLOW_DIRTY=1"
        )
