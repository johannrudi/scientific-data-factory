"""Tests for the spec hash and the git state."""

import dataclasses
import functools
import json
import os
import subprocess
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scientific_data_factory import cli
from scientific_data_factory.factories import FACTORIES
from scientific_data_factory.factories.ar1.model import AR1
from scientific_data_factory.prior import GaussianPrior, TruncatedGaussianPrior
from scientific_data_factory.provenance import git_state, spec_sha256, spec_to_dict
from scientific_data_factory.sidecar import read_sidecar
from scientific_data_factory.spec import FactorySpec


def module_level_accept(param: np.ndarray) -> np.ndarray:
    """Accept every row."""
    return np.ones(len(param), dtype=bool)


def main_copy() -> types.FunctionType:
    """Return a copy of ``module_level_accept`` that claims to live in ``__main__``.

    Returns:
        The copied function with ``__module__ == "__main__"``.
    """
    f = module_level_accept
    copy = types.FunctionType(f.__code__, f.__globals__, name=f.__name__)
    copy.__module__ = "__main__"
    copy.__qualname__ = f.__qualname__
    return copy


def nested() -> types.FunctionType:
    """Return a nested function.

    Returns:
        A function whose qualified name contains ``<locals>``.
    """

    def inner(param: np.ndarray) -> np.ndarray:
        """Accept every row."""
        return np.ones(len(param), dtype=bool)

    return inner


class Holder:
    """Class with an instance method."""

    def accept(self, param: np.ndarray) -> np.ndarray:
        """Accept every row."""
        return np.ones(len(param), dtype=bool)


@dataclasses.dataclass(frozen=True)
class ExtraStats:
    """Statistics with numpy and mapping fields, to test the conversion."""

    scale: Any = None
    weights: Any = None
    table: Any = None
    tags: Any = None
    names: tuple[str, ...] = ("s",)

    def compute(self, state: np.ndarray, timesteps: np.ndarray) -> np.ndarray:
        """Return one zero."""
        return np.zeros(1)


def with_prior_mean(mean: tuple[float, float]) -> FactorySpec:
    """Return the fhn spec with a different prior mean.

    Args:
        mean: New prior mean.

    Returns:
        The changed spec.
    """
    spec = FACTORIES["fhn"]
    prior = spec.prior
    assert isinstance(prior, TruncatedGaussianPrior)
    return dataclasses.replace(spec, prior=dataclasses.replace(prior, mean=mean))


@pytest.mark.parametrize("name", sorted(FACTORIES))
def test_spec_to_dict_is_json(name: str) -> None:
    """Check that every registry spec converts to strict JSON with types."""
    data = spec_to_dict(FACTORIES[name])
    json.dumps(data, allow_nan=False)
    assert data["type"] == "scientific_data_factory.spec:FactorySpec"
    for key in ("prior", "model", "time_grid"):
        assert "type" in data[key]
    if FACTORIES[name].statistics is not None:
        assert "type" in data["statistics"]


def test_fhn_types_and_fhnsg_relative_paths() -> None:
    """Check recorded classes and that fhnsg keeps its relative paths."""
    fhn = spec_to_dict(FACTORIES["fhn"])
    assert fhn["prior"]["type"] == (
        "scientific_data_factory.prior:TruncatedGaussianPrior"
    )
    assert fhn["prior"]["bounds"] == [[-0.2, 1.0], [-0.4, 1.2]]
    assert fhn["time_grid"]["type"] == "scientific_data_factory.spec:TimeGrid"
    assert fhn["statistics"]["type"].endswith(":SpikeStatistics")
    fhnsg = spec_to_dict(FACTORIES["fhnsg"])
    assert fhnsg["prior"]["param_files"] == {
        "test": "params/sg_2d_l20_n210.npy",
        "train": "params/sg_2d_l200_n20100.npy",
    }


def test_numpy_values_and_mapping_keys() -> None:
    """Check numpy scalars, arrays, int keys, and an unsupported type."""
    stats = ExtraStats(
        scale=np.float64(0.5),
        weights=np.array([1.0, 2.0], dtype=np.float32),
        table={1: np.int64(3)},
    )
    data = spec_to_dict(dataclasses.replace(FACTORIES["fhn"], statistics=stats))
    assert data["statistics"]["scale"] == 0.5
    assert type(data["statistics"]["scale"]) is float
    assert data["statistics"]["weights"] == [1.0, 2.0]
    assert data["statistics"]["table"] == {"1": 3}
    bad = dataclasses.replace(FACTORIES["fhn"], statistics=ExtraStats(tags={"a"}))
    with pytest.raises(TypeError, match=r"field 'statistics.tags'.*set"):
        spec_to_dict(bad)


def test_equal_fields_different_class_differ() -> None:
    """Check that two classes with equal fields give different hashes."""
    spec = FACTORIES["fhn"]
    gaussian = GaussianPrior(("alpha", "beta"), (0.4, 0.4), (0.3, 0.4))
    other = dataclasses.replace(spec, prior=gaussian)

    @dataclasses.dataclass(frozen=True)
    class Twin(GaussianPrior):
        """Gaussian prior with a different class."""

    twin = dataclasses.replace(
        spec, prior=Twin(("alpha", "beta"), (0.4, 0.4), (0.3, 0.4))
    )
    assert spec_sha256(twin) != spec_sha256(other)


def test_stable_callables_are_named() -> None:
    """Check that a static method and a function are recorded as module:qualname."""
    spec = dataclasses.replace(FACTORIES["ar1"], accept=AR1.parameters_valid)
    assert spec_to_dict(spec)["accept"] == (
        "scientific_data_factory.factories.ar1.model:AR1.parameters_valid"
    )
    spec = dataclasses.replace(FACTORIES["ar1"], accept=module_level_accept)
    assert spec_to_dict(spec)["accept"] == f"{__name__}:module_level_accept"


@pytest.mark.parametrize(
    "accept",
    [
        lambda p: np.ones(len(p), dtype=bool),
        nested(),
        Holder().accept,
        main_copy(),
        functools.partial(module_level_accept),
    ],
    ids=["lambda", "nested", "bound", "main", "partial"],
)
def test_unstable_callables_raise(accept: Callable[[np.ndarray], np.ndarray]) -> None:
    """Check that callables without a stable name raise naming the field."""
    spec = dataclasses.replace(FACTORIES["ar1"], accept=accept)
    with pytest.raises(TypeError, match="field 'accept'"):
        spec_to_dict(spec)


def test_hash_stable_and_sensitive() -> None:
    """Check that the hash is stable and changes with a prior value."""
    spec = FACTORIES["fhn"]
    assert spec_sha256(spec) == spec_sha256(spec)
    assert len(spec_sha256(spec)) == 64
    assert spec_sha256(with_prior_mean((0.41, 0.4))) != spec_sha256(spec)


def test_non_finite_value_raises() -> None:
    """Check that a NaN in the spec raises naming the field path."""
    with pytest.raises(ValueError, match=r"field 'prior.mean\[0\]'"):
        spec_to_dict(with_prior_mean((float("nan"), 0.4)))


def test_sidecar_spec_hash_ignores_cli_overrides(tmp_path: Path) -> None:
    """Check that --n-vars and --n-replicas keep the registry spec hash (#34)."""
    common = ["--split", "check", "--n-samples", "2", "--Nt", "10"]
    hashes = []
    for extra in ([], ["--n-vars", "3"], ["--n-replicas", "2"]):
        save_dir = tmp_path / ("_".join(extra) or "default")
        argv = [*common, *extra, "--save-dir", str(save_dir)]
        assert cli.main(["ar1", "params", *argv]) == 0
        assert cli.main(["ar1", "states", *argv]) == 0
        (states,) = (save_dir / "ar1").glob("*_states_*.npy")
        hashes.append(read_sidecar(states)["spec_sha256"])
    assert hashes == [spec_sha256(FACTORIES["ar1"])] * 3


def git(repo: Path, *args: str) -> None:
    """Run a git command in a repository.

    Args:
        repo: Repository directory.
        *args: Git arguments.
    """
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)


def init_repo(repo: Path) -> Path:
    """Create a git repository with one committed file ``a.txt``.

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
