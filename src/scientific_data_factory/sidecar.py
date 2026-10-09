"""JSON sidecars next to each array: provenance and dataset summary of one file."""

import json
import os
import shlex
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from scientific_data_factory.io import ArrayInfo, sha256_file
from scientific_data_factory.provenance import (
    git_state_differs,
    software_info,
    stage_spec_hashes,
)
from scientific_data_factory.spec import FactorySpec

ARTIFACT_KIND = "scientific-data-factory/artifact"
SCHEMA_VERSION = 1


class ProvenanceError(ValueError):
    """An input does not match its sidecar or the current run, or has none."""


def sidecar_path(npy_path: Path) -> Path:
    """Return the path of the sidecar of an array.

    Args:
        npy_path: Path of the array.

    Returns:
        The same path with the suffix ``.json`` in place of ``.npy``.
    """
    return npy_path.with_suffix(".json")


def write_sidecar(
    info: ArrayInfo,
    *,
    stage: str,
    columns: Sequence[str],
    summary: Mapping[str, Any] | None,
    inputs: Sequence[Mapping[str, str]],
    store_format: str,
    config: Mapping[str, Any],
    seed: Mapping[str, Any] | None,
    spec_sha256: str,
    software: Mapping[str, Any],
    started: str,
    duration_s: float,
    shared: bool = False,
    activity_extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write the sidecar of a finished array atomically.

    Args:
        info: Description of the finished array, with its sha256.
        stage: Stage that wrote the array.
        columns: Column names of the array.
        summary: Dataset summary, ``None`` if there is none.
        inputs: File name and sha256 of every input.
        store_format: Format of the store that wrote the array.
        config: Config the array depends on.
        seed: Seed description of the generator; ``None`` if none is used.
        spec_sha256: Hash of the spec fields this artifact's stage depends on
            (``provenance.stage_spec_sha256``), of the spec as defined in code.
        software: Git state and software versions.
        started: UTC start time of the stage, ``YYYY-MM-DDTHH:MM:SSZ``.
        duration_s: Duration of the stage in seconds.
        shared: The file is shared by all splits; ``activity`` then has no
            ``seed`` and no ``inputs``.
        activity_extra: Further facts about the run that are not inputs to the
            data; merged into ``activity`` after ``duration_s``.

    Returns:
        The path of the sidecar.

    Raises:
        ValueError: If a value is not finite.
    """
    activity: dict[str, Any] = {
        "stage": stage,
        "command": shlex.join(sys.argv),
        "started": started,
        "duration_s": duration_s,
    }
    activity.update(activity_extra or {})
    if not shared:
        activity["seed"] = None if seed is None else dict(seed)
        activity["inputs"] = [dict(entry) for entry in inputs]
    obj = {
        "kind": ARTIFACT_KIND,
        "schema_version": SCHEMA_VERSION,
        "file": info.path.name,
        "sha256": info.sha256,
        "format": store_format,
        "shape": list(info.shape),
        "dtype": info.dtype,
        "columns": list(columns),
        "summary": None if summary is None else dict(summary),
        "activity": activity,
        "config": dict(config),
        "spec_sha256": spec_sha256,
        "software": dict(software),
    }
    path = sidecar_path(info.path)
    write_json(path, obj)
    return path


@dataclass(frozen=True)
class Provenance:
    """Provenance of one run, shared by its input checks and sidecars.

    Attributes:
        started: UTC start time, ``YYYY-MM-DDTHH:MM:SSZ``.
        t0: ``time.perf_counter()`` at the start.
        spec_hashes: Per-stage hashes of the spec as defined in code.
        software: Git state and software versions of the current run.
    """

    started: str
    t0: float
    spec_hashes: Mapping[str, str]
    software: dict[str, Any]

    @classmethod
    def start(
        cls, spec: FactorySpec, spec_hashes: Mapping[str, str] | None = None
    ) -> Self:
        """Record the start of a run.

        Args:
            spec: Factory spec.
            spec_hashes: Per-stage spec hashes to use; ``None`` means hashing
                ``spec`` with ``stage_spec_hashes``.

        Returns:
            The provenance of the run.
        """
        return cls(
            started=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            t0=time.perf_counter(),
            spec_hashes=(
                dict(spec_hashes)
                if spec_hashes is not None
                else stage_spec_hashes(spec)
            ),
            software=software_info(),
        )

    def elapsed(self) -> float:
        """Return the seconds since the start, rounded to milliseconds.

        Returns:
            The duration.
        """
        return round(time.perf_counter() - self.t0, 3)

    def sidecar(
        self,
        info: ArrayInfo,
        *,
        store_format: str,
        stage: str,
        hash_stage: str | None = None,
        columns: Sequence[str],
        summary: Mapping[str, Any] | None,
        inputs: Sequence[Mapping[str, str]],
        config: Mapping[str, Any],
        seed: Mapping[str, Any] | None,
        shared: bool = False,
        duration_s: float | None = None,
        activity_extra: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write the sidecar of a finished array with this run's provenance.

        The sidecar's ``spec_sha256`` is the spec hash of ``hash_stage``, or of
        ``stage`` if ``hash_stage`` is ``None``.

        Args:
            info: Description of the finished array, with its sha256.
            store_format: Format of the store that wrote the array.
            stage: Stage that wrote the array.
            hash_stage: Key of ``spec_hashes`` to record; ``None`` means ``stage``.
            columns: Column names of the array.
            summary: Dataset summary, ``None`` if there is none.
            inputs: File name and sha256 of every input.
            config: Config the array depends on.
            seed: Seed description of the generator; ``None`` if none is used.
            shared: The file is shared by all splits.
            duration_s: Duration to record; ``None`` means the time elapsed now.
            activity_extra: Further facts about the run that are not inputs to
                the data; merged into ``activity`` after ``duration_s``.

        Returns:
            The path of the sidecar.
        """
        return write_sidecar(
            info,
            stage=stage,
            columns=columns,
            summary=summary,
            inputs=inputs,
            store_format=store_format,
            config=config,
            seed=seed,
            spec_sha256=self.spec_hashes[hash_stage or stage],
            software=self.software,
            started=self.started,
            duration_s=self.elapsed() if duration_s is None else duration_s,
            shared=shared,
            activity_extra=activity_extra,
        )


def write_json(path: Path, obj: Mapping[str, Any]) -> None:
    """Write a JSON object atomically through a temporary file.

    Args:
        path: Final path of the file.
        obj: JSON-serializable object.

    Raises:
        ValueError: If a value is not finite.
        TypeError: If a value cannot be written as JSON.
    """
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def read_sidecar(npy_path: Path) -> dict[str, Any]:
    """Read the sidecar of an array and check its kind and version.

    Args:
        npy_path: Path of the array.

    Returns:
        The sidecar content.

    Raises:
        FileNotFoundError: If the sidecar does not exist.
        ProvenanceError: If the sidecar is not a JSON object, or the kind or the
            schema version is not the expected one.
    """
    path = sidecar_path(npy_path)
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProvenanceError(f"sidecar {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ProvenanceError(f"sidecar {path} is not a JSON object")
    if (
        data.get("kind") != ARTIFACT_KIND
        or data.get("schema_version") != SCHEMA_VERSION
    ):
        raise ProvenanceError(
            f"sidecar {path} has kind {data.get('kind')!r} and schema_version "
            f"{data.get('schema_version')!r}, expected {ARTIFACT_KIND!r} and "
            f"{SCHEMA_VERSION}"
        )
    return data


_MISSING = object()


def _lookup(data: Mapping[str, Any], key: str) -> Any:
    """Return the value at a dotted key, or a sentinel if a part is missing.

    Args:
        data: Nested mappings.
        key: Dotted key, e.g. ``"config.seed"``.

    Returns:
        The value, or ``_MISSING``.
    """
    value: Any = data
    for part in key.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return _MISSING
        value = value[part]
    return value


def check_input(
    npy_path: Path, sidecar: Mapping[str, Any], expected: Mapping[str, Any]
) -> None:
    """Check an input's bytes against its sidecar and its fields against the run.

    Args:
        npy_path: Path of the input array.
        sidecar: Its sidecar.
        expected: Expected value per dotted sidecar key.

    Raises:
        ProvenanceError: If the file's sha256 differs from the sidecar, or a
            field is missing or differs from the expected value.
    """
    if sha256_file(npy_path) != sidecar.get("sha256"):
        raise ProvenanceError(
            f"{npy_path} changed after it was written: its sha256 does not match "
            f"its sidecar {sidecar_path(npy_path)}"
        )
    for key, value in expected.items():
        recorded = _lookup(sidecar, key)
        if recorded is _MISSING:
            raise ProvenanceError(
                f"{npy_path}: sidecar has no {key!r}, the current value is {value!r}"
            )
        if recorded != value:
            raise ProvenanceError(
                f"{npy_path}: {key} is {recorded!r} in its sidecar, the current "
                f"value is {value!r}"
            )


def _format_git_state(software: Mapping[str, Any]) -> str:
    """Return a short description of a git state.

    Args:
        software: ``software`` dict of a sidecar or the current run.

    Returns:
        ``unknown``, the commit prefix, or the commit prefix with the diff hash.
    """
    commit = software.get("git_commit")
    if commit is None:
        return "unknown"
    text = str(commit)[:12]
    if software.get("git_dirty"):
        text += f" dirty {str(software.get('git_diff_sha256'))[:12]}"
    return text


def warn_git_state(
    npy_path: Path, sidecar: Mapping[str, Any], software: Mapping[str, Any]
) -> None:
    """Print a warning if an input was written at another git state.

    Args:
        npy_path: Path of the input array.
        sidecar: Its sidecar.
        software: ``software`` dict of the current run.
    """
    recorded = sidecar.get("software", {})
    if git_state_differs(recorded, software):
        print(
            f"warning: {npy_path.name} was written at git state "
            f"{_format_git_state(recorded)}, the current state is "
            f"{_format_git_state(software)}",
            file=sys.stderr,
        )
