# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the git state and the dirty-tree confirmation."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scientific_data_factory import provenance
from scientific_data_factory.provenance import confirm_clean_tree, git_state


def git(repo: Path, *args: str) -> None:
    """Run a git command in a repository.

    Args:
        repo: Repository directory.
        *args: Git arguments.
    """
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)


def init_repo(repo: Path) -> Path:
    """Create a git repository with one committed file `a.txt`.

    Args:
        repo: Directory to create.

    Returns:
        The repository directory.
    """
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "commit.gpgsign", "false")
    (repo / "a.txt").write_text("a\n")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-m", "init")
    return repo


def test_git_state_clean_untracked_dirty(tmp_path: Path) -> None:
    """Check the git fields of a clean, an untracked, and a dirty state."""
    repo = init_repo(tmp_path / "repo")
    clean = git_state(repo)
    assert isinstance(clean["git_commit"], str) and len(clean["git_commit"]) == 40
    assert clean["git_dirty"] is False
    assert clean["git_diff_sha256"] is None
    assert clean["git_untracked"] == []
    (repo / "new file.txt").write_text("n\n")
    untracked = git_state(repo)
    assert untracked["git_untracked"] == ["new file.txt"]
    assert untracked["git_dirty"] is False
    assert untracked["git_diff_sha256"] is None
    (repo / "a.txt").write_text("b\n")
    dirty = git_state(repo)
    assert dirty["git_dirty"] is True
    assert len(dirty["git_diff_sha256"]) == 64
    assert dirty["git_commit"] == clean["git_commit"]
    assert dirty["git_untracked"] == ["new file.txt"]


def test_non_utf8_untracked_name(tmp_path: Path) -> None:
    """Check that a non-UTF-8 untracked file name is listed escaped, not raised."""
    repo = init_repo(tmp_path / "repo")
    try:
        # create a file whose name is not valid utf-8
        fd = os.open(os.path.join(os.fsencode(repo), b"bad\xff.txt"), os.O_CREAT)
        os.close(fd)
    except (OSError, ValueError):
        pytest.skip("filesystem does not accept non-UTF-8 file names")
    state = git_state(repo)
    assert state["git_untracked"] == ["bad\\xff.txt"]
    assert state["git_dirty"] is False


def test_no_repo_gives_none(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Check that a directory outside a repository gives null git fields."""
    directory = tmp_path / "norepo"
    directory.mkdir()
    state = git_state(directory)
    assert state == {
        "git_commit": None,
        "git_dirty": None,
        "git_diff_sha256": None,
        "git_untracked": None,
    }
    assert "warning: git state unavailable" in capsys.readouterr().err


def test_confirm_clean_tree_asks_for_mcmc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that mcmc on a dirty tree without a terminal aborts."""
    dirty = {
        "git_commit": "0" * 40,
        "git_dirty": True,
        "git_diff_sha256": "f" * 64,
        "git_untracked": [],
    }
    monkeypatch.setattr(provenance, "git_state", lambda directory: dict(dirty))
    monkeypatch.delenv("DATA_FACTORY_ALLOW_DIRTY", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit, match="--allow-dirty"):
        confirm_clean_tree("mcmc", allow_dirty=False)
