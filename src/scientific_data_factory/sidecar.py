# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""JSON sidecars next to each array: the array, the activity, and the spec view.

A sidecar holds `kind`, `schema_version`, `artifact` (`ArrayInfo.record()`),
`activity` (`Activity.record()`), `spec_view` (`SpecView.record()`), and
`spec_view_sha256`; each block is the record of the object that owns it.
"""

import dataclasses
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

from scientific_data_factory.factory import SpecView
from scientific_data_factory.io import ArrayInfo, sha256_file
from scientific_data_factory.provenance import git_state_differs, software_info

ARTIFACT_KIND = "scientific-data-factory/artifact"
SCHEMA_VERSION = 1


class ProvenanceError(ValueError):
    """An input does not match its sidecar or the current run, or has none."""


def sidecar_path(npy_path: Path) -> Path:
    """Return the path of the sidecar of an array.

    Args:
        npy_path: Path of the array.

    Returns:
        The same path with the suffix `.json` in place of `.npy`.
    """
    return npy_path.with_suffix(".json")


@dataclass(frozen=True)
class Activity:
    """One run of a stage or command: what ran, when, and with which software.

    `start` records the start; `finish` adds what one output file needs.

    Attributes:
        stage: Stage or command that ran.
        command: Command line of the process.
        started: UTC start time, `YYYY-MM-DDTHH:MM:SSZ`.
        t0: `time.perf_counter()` at the start.
        software: Git state and software versions.
        duration_s: Duration in seconds; `None` means the time elapsed when
            recorded.
        seed: Seed description of the generator of a per-split file; `None`
            if none is used.
        inputs: File name and sha256 of every input of a per-split file;
            `None` for a file of every split, which then records neither
            `seed` nor `inputs`.
    """

    stage: str
    command: str
    started: str
    t0: float
    software: Mapping[str, Any]
    duration_s: float | None = None
    seed: Mapping[str, Any] | None = None
    inputs: tuple[Mapping[str, str], ...] | None = None

    @classmethod
    def start(cls, stage: str) -> Self:
        """Record the start of a run.

        Args:
            stage: Stage or command that runs.

        Returns:
            The activity, with the command line and the software of this
            process.
        """
        return cls(
            stage=stage,
            command=shlex.join(sys.argv),
            started=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            t0=time.perf_counter(),
            software=software_info(),
        )

    def elapsed(self) -> float:
        """Return the seconds since the start, rounded to milliseconds.

        Returns:
            The duration.
        """
        return round(time.perf_counter() - self.t0, 3)

    def finish(
        self,
        *,
        duration_s: float | None = None,
        seed: Mapping[str, Any] | None = None,
        inputs: Sequence[Mapping[str, str]] | None = None,
    ) -> Self:
        """Return the activity of one output file.

        Args:
            duration_s: Duration to record; `None` means the time elapsed now.
            seed: Seed description of the generator; `None` if none is used.
            inputs: Inputs of a per-split file; `None` for a file of every
                split.

        Returns:
            A copy with the duration, seed, and inputs.
        """
        return dataclasses.replace(
            self,
            duration_s=self.elapsed() if duration_s is None else duration_s,
            seed=None if seed is None else dict(seed),
            inputs=None if inputs is None else tuple(dict(e) for e in inputs),
        )

    # --------------------------------------
    # Activity: Recorder interface
    # --------------------------------------

    def record(self) -> dict[str, Any]:
        """Return the activity as JSON data, the `activity` of a sidecar.

        Returns:
            Dict with `stage`, `command`, `started`, `duration_s`, and
            `software`; with `inputs`, also `seed` and `inputs`.
        """
        result: dict[str, Any] = {
            "stage": self.stage,
            "command": self.command,
            "started": self.started,
            "duration_s": self.elapsed()
            if self.duration_s is None
            else self.duration_s,
            "software": dict(self.software),
        }
        if self.inputs is not None:
            result["seed"] = None if self.seed is None else dict(self.seed)
            result["inputs"] = [dict(entry) for entry in self.inputs]
        return result


def write_sidecar(
    info: ArrayInfo,
    activity: Activity,
    view: SpecView,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write the sidecar of a finished array atomically.

    Args:
        info: Description of the finished array, with its columns and summary.
        activity: Activity of the file, from `Activity.finish`.
        view: Spec view of the file.
        extra: Further top-level blocks, e.g. the `mcmc` block of an mcmc run.

    Returns:
        The path of the sidecar.

    Raises:
        ValueError: If a value is not finite.
    """
    obj = {
        "kind": ARTIFACT_KIND,
        "schema_version": SCHEMA_VERSION,
        "artifact": info.record(),
        "activity": activity.record(),
        "spec_view": view.record(),
        "spec_view_sha256": view.sha256(),
        **(extra or {}),
    }
    path = sidecar_path(info.path)
    write_json(path, obj)
    return path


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


def _view_differences(recorded: Any, expected: Mapping[str, Any]) -> list[str]:
    """Return the keys in which a recorded spec view differs from the expected one.

    Args:
        recorded: `spec_view` of a sidecar.
        expected: Record of the expected view.

    Returns:
        `scope`, `split`, and `fields.<name>` per differing entry.
    """
    if not isinstance(recorded, Mapping):
        return ["spec_view"]
    keys = [k for k in ("scope", "split") if recorded.get(k, _MISSING) != expected[k]]
    fields = recorded.get("fields")
    fields = fields if isinstance(fields, Mapping) else {}
    for name in [
        *expected["fields"],
        *(f for f in fields if f not in expected["fields"]),
    ]:
        if fields.get(name, _MISSING) != expected["fields"].get(name, _MISSING):
            keys.append(f"fields.{name}")
    return keys


def check_input(npy_path: Path, sidecar: Mapping[str, Any], view: SpecView) -> None:
    """Check an input's bytes against its sidecar and its spec view against the run.

    Args:
        npy_path: Path of the input array.
        sidecar: Its sidecar.
        view: Spec view of the input under the current run.

    Raises:
        ProvenanceError: If the file's sha256 differs from the sidecar, or the
            sidecar's `spec_view` or `spec_view_sha256` differs from the view's;
            the message names the differing entries of the view.
    """
    artifact = sidecar.get("artifact")
    recorded_sha256 = artifact.get("sha256") if isinstance(artifact, Mapping) else None
    if sha256_file(npy_path) != recorded_sha256:
        raise ProvenanceError(
            f"{npy_path} changed after it was written: its sha256 does not match "
            f"its sidecar {sidecar_path(npy_path)}"
        )
    differences = _view_differences(sidecar.get("spec_view"), view.record())
    if sidecar.get("spec_view_sha256") != view.sha256():
        differences.append("spec_view_sha256")
    if differences:
        which = ", ".join(differences)
        raise ProvenanceError(
            f"{npy_path}: its sidecar's spec view differs from the current run in: "
            f"{which}"
        )


def _format_git_state(software: Mapping[str, Any]) -> str:
    """Return a short description of a git state.

    Args:
        software: `software` dict of a sidecar or the current run.

    Returns:
        `unknown`, the commit prefix, or the commit prefix with the diff hash.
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
        software: `software` dict of the current run.
    """
    activity = sidecar.get("activity")
    recorded = activity.get("software", {}) if isinstance(activity, Mapping) else {}
    if git_state_differs(recorded, software):
        print(
            f"warning: {npy_path.name} was written at git state "
            f"{_format_git_state(recorded)}, the current state is "
            f"{_format_git_state(software)}",
            file=sys.stderr,
        )
