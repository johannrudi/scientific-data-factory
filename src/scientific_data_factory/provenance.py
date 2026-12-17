# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Provenance of generated data: software versions and git state."""

import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import scipy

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


def _git(directory: Path, *args: str) -> bytes:
    """Run a git command in a directory.

    Args:
        directory: Directory passed as `git -C`.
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
        Dict with `git_commit` (full hash), `git_dirty` (uncommitted changes
        in tracked files), `git_diff_sha256` (sha256 of a binary
        `git diff HEAD` that does not depend on color, external diff,
        textconv, prefix, or relative settings, if dirty, else `None`), and
        `git_untracked` (untracked paths, unquoted, non-UTF-8 bytes
        backslash-escaped); all `None` if git or the repository is unavailable, with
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
    """Return the sha256 of the first `uv.lock` above this module.

    Returns:
        Hex digest, or `None` if no `uv.lock` is found.
    """
    for parent in (_SOURCE_DIR, *_SOURCE_DIR.parents):
        lock = parent / "uv.lock"
        if lock.is_file():
            return hashlib.sha256(lock.read_bytes()).hexdigest()
    return None


def software_info() -> dict[str, Any]:
    """Return the git state, lock file hash, and versions of the software.

    Returns:
        Dict with the four keys of `git_state` followed by `uv_lock_sha256`,
        `scientific-data-factory`, `python`, `numpy`, `scipy`, and
        `platform`.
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
        a: First `software` dict.
        b: Second `software` dict.

    Returns:
        `True` if `git_commit`, `git_dirty`, or `git_diff_sha256` differ.
    """
    return any(a.get(key) != b.get(key) for key in _COMPARED_GIT_KEYS)


def confirm_clean_tree(stage: str, allow_dirty: bool) -> None:
    """Warn on a dirty tree and, for `all`, `manufacture`, and `mcmc`, ask for confirmation.

    Args:
        stage: Stage or command name; only `all`, `manufacture`, and `mcmc`
            ask.
        allow_dirty: Skip the question; the warning still prints. The variable
            `DATA_FACTORY_ALLOW_DIRTY=1` has the same effect.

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
        stage not in ("all", "manufacture", "mcmc")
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
