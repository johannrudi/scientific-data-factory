# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the sidecars and the provenance checks of the stages."""

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scientific_data_factory import cli
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import Grid, time_grid
from scientific_data_factory.io import NpyStore, sha256_file, writing
from scientific_data_factory.models import Model
from scientific_data_factory.priors import LoadedPriorParams
from scientific_data_factory.provenance import stage_spec_hashes
from scientific_data_factory.sidecar import (
    Provenance,
    ProvenanceError,
    read_sidecar,
    sidecar_path,
    write_sidecar,
)
from scientific_data_factory.stages import (
    RunConfig,
    axis_paths,
    generate_params,
    generate_states,
    generate_stats,
    prior_params_path,
    states_path,
    stats_path,
)
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.variables import Variable


def build_runconfig(spec: FactorySpec, save_dir: Path, **kwargs: Any) -> RunConfig:
    """Return a run config for the test split with spec defaults."""
    base: dict[str, Any] = {
        "split": "test",
        "n_samples": spec.splits["test"],
        "n_replicas": spec.n_replicas,
        "seed": spec.seed,
        "save_dir": save_dir,
    }
    return RunConfig(**{**base, **kwargs})


def load_json(path: Path) -> dict[str, Any]:
    """Return the JSON content of a file."""
    return json.loads(path.read_text())


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON content to a file."""
    path.write_text(json.dumps(data, indent=2))


@dataclass(frozen=True)
class LineModel(Model):
    """Deterministic model `a + b * t` with one state variable."""

    grid: Grid = field(default=time_grid(10, 0.5), kw_only=True)

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the scalar parameters `a` and `b`."""
        return (Variable("a"), Variable("b"))

    @property
    def defaults(self) -> dict[str, float]:
        """Return the default parameters."""
        return {"a": 0.0, "b": 1.0}

    @property
    def states(self) -> tuple[Variable, ...]:
        """Return the state `x` on the model's grid."""
        return (Variable("x", self.grid),)

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return the line."""
        return (model_params[0] + model_params[1] * self.grid.points("timesteps"))[
            np.newaxis, :
        ]


@dataclass(frozen=True)
class MarkedNanStats(Statistics):
    """Statistics `(a, 2 a)` of a line, `NaN` for `a` in `{1, 3}`."""

    @property
    def names(self) -> tuple[str, ...]:
        """Return the statistic names."""
        return ("a", "twice")

    def summarize(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Return the statistics of one trajectory."""
        a = float(state[0, 0])
        if a in (1.0, 3.0):
            return np.array([np.nan, np.nan])
        return np.array([a, 2 * a])


def line_spec(path: Path, n: int) -> FactorySpec:
    """Return a spec loading `n` rows `(i, 1)` from a new file at path."""
    rows = np.stack([np.arange(n, dtype=np.float64), np.ones(n)], axis=1)
    np.save(path, rows, allow_pickle=False)
    return FactorySpec(
        name="line",
        prior=LoadedPriorParams((Variable("a"), Variable("b")), {"test": path}),
        model=LineModel(),
        statistics=MarkedNanStats(),
        splits={"test": n, "train": n},
    )


def test_round_trip(tmp_path: Path) -> None:
    """Check that a written sidecar reads back with its fields in order."""
    path = tmp_path / "x_dt0.2.npy"
    with writing(NpyStore(), path, (2, 1), np.float32) as w:
        w.write(slice(0, 2), np.ones((2, 1), dtype=np.float32))
    seed = {"base": 0, "split_key": 1, "stage": 1, "rule": "r"}
    expected = {
        "kind": "scientific-data-factory/artifact",
        "schema_version": 1,
        "file": "x_dt0.2.npy",
        "sha256": sha256_file(path),
        "format": "npy",
        "shape": [2, 1],
        "dtype": "float32",
        "columns": [{"name": "a", "grid": {"axes": []}}],
        "summary": {"mean": [1.0]},
        "activity": {
            "stage": "params",
            "started": "2026-10-06T00:00:00Z",
            "duration_s": 0.5,
            "seed": seed,
            "inputs": [{"file": "f", "sha256": "s"}],
        },
        "config": {"split": "test", "seed": 0},
        "spec_sha256": "abc",
        "software": {"git_commit": None},
    }
    written = write_sidecar(
        w.info,
        stage="params",
        columns=(Variable("a"),),
        summary={"mean": [1.0]},
        inputs=[{"file": "f", "sha256": "s"}],
        store_format="npy",
        config={"split": "test", "seed": 0},
        seed=seed,
        spec_sha256="abc",
        software={"git_commit": None},
        started="2026-10-06T00:00:00Z",
        duration_s=0.5,
    )
    assert written == sidecar_path(path) == tmp_path / "x_dt0.2.json"
    data = read_sidecar(path)
    assert list(data["activity"])[1] == "command"
    assert isinstance(data["activity"].pop("command"), str)
    assert data == expected
    assert list(data) == list(expected)
    assert list(data["activity"]) == list(expected["activity"])
    assert not list(tmp_path.glob("*.tmp"))
    save_json(sidecar_path(path), {**data, "schema_version": 2})
    with pytest.raises(ProvenanceError, match="schema_version"):
        read_sidecar(path)


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"], ids=["invalid", "list"])
def test_corrupt_sidecar_raises(tmp_path: Path, text: str) -> None:
    """Check that a sidecar that is not a JSON object raises naming its path."""
    path = tmp_path / "a.npy"
    sidecar_path(path).write_text(text)
    with pytest.raises(ProvenanceError, match="a.json"):
        read_sidecar(path)


def test_nan_statistics_are_counted(tmp_path: Path) -> None:
    """Check count_nan of stats for known NaN rows and 0 for the states."""
    spec = line_spec(tmp_path / "rows.npy", 5)
    runconfig = build_runconfig(spec, tmp_path / "out")
    generate_params(spec, runconfig)
    states = generate_states(spec, runconfig)
    stats = generate_stats(spec, runconfig)
    assert stats is not None
    data = read_sidecar(stats)
    assert data["columns"] == [Variable("a").record(), Variable("twice").record()]
    summary = data["summary"]
    assert "columns" not in summary
    assert summary["count_nan"] == [2, 2]
    # the finite rows have a in {0, 2, 4}
    assert summary["mean"] == pytest.approx([2.0, 4.0])
    assert summary["std"] == pytest.approx([np.std([0, 2, 4]), np.std([0, 4, 8])])
    assert summary["min"] == [0.0, 0.0]
    assert summary["max"] == [4.0, 8.0]
    assert read_sidecar(states)["summary"]["count_nan"] == [0]
    assert read_sidecar(stats)["activity"]["seed"] is None


def test_states_rejects_other_seed_and_edited_params(
    toy_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that states refuses params of another seed or an edited file."""
    runconfig = build_runconfig(toy_spec, tmp_path)
    path = generate_params(toy_spec, runconfig)
    with pytest.raises(ProvenanceError, match="config.seed"):
        generate_states(toy_spec, build_runconfig(toy_spec, tmp_path, seed=1))
    np.save(path, np.zeros((4, 2), dtype=np.float32), allow_pickle=False)
    with pytest.raises(ProvenanceError, match="changed after it was written"):
        generate_states(toy_spec, runconfig)


def test_states_rejects_other_n_replicas(toy_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that states refuses a params file recorded with other replicas."""
    runconfig = build_runconfig(toy_spec, tmp_path)
    path = generate_params(toy_spec, runconfig)
    # edit the sidecar, as the file name and row count keep out a real file of another R
    data = load_json(sidecar_path(path))
    data["config"]["n_replicas"] = 2
    save_json(sidecar_path(path), data)
    with pytest.raises(ProvenanceError, match="config.n_replicas"):
        generate_states(toy_spec, runconfig)


def test_missing_sidecar_names_command(toy_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that a missing sidecar names the command with the model option."""
    model = dataclasses.replace(toy_spec.model, n_vars=3)
    spec = dataclasses.replace(toy_spec, model=model)
    runconfig = build_runconfig(spec, tmp_path)
    path = generate_params(spec, runconfig)
    sidecar_path(path).unlink()
    with pytest.raises(
        ProvenanceError,
        match="no sidecar .*data-factory toy params --split test .*--n-vars 3",
    ):
        generate_states(spec, runconfig)


def test_other_git_commit_warns(
    toy_spec: FactorySpec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a params sidecar of another commit warns, not fails (#41)."""
    runconfig = build_runconfig(toy_spec, tmp_path)
    path = generate_params(toy_spec, runconfig)
    data = load_json(sidecar_path(path))
    data["software"]["git_commit"] = "0123456789abcdef" * 2
    save_json(sidecar_path(path), data)
    capsys.readouterr()
    generate_states(toy_spec, runconfig)
    err = capsys.readouterr().err
    assert f"warning: {path.name} was written at git state 0123456789ab" in err


@pytest.mark.usefixtures("toy_registry")
def test_loaded_params_recorded_and_not_rechecked(tmp_path: Path) -> None:
    """Check the loaded file in the params sidecar and later stages without it (#51)."""
    rows = tmp_path / "rows.npy"
    np.save(rows, np.array([[1.0, 0.5], [2.0, 0.25], [3.0, 0.125]]))
    save = ["--split", "test", "--save-dir", str(tmp_path / "out")]
    assert cli.main(["toyloaded", "params", *save, "--load-params", str(rows)]) == 0
    directory = tmp_path / "out" / "toyloaded"
    params = directory / "toyloaded_test_N3_prior_params.npy"
    data = read_sidecar(params)
    entry = {
        "file": str(rows.resolve()),
        "sha256": sha256_file(rows),
    }
    assert data["config"]["loaded_param_file"] == entry
    assert data["activity"]["inputs"] == [entry]
    # the spec's default file missing.npy does not exist
    assert not Path("missing.npy").exists()
    np.save(rows, np.zeros((3, 2)))
    assert cli.main(["toyloaded", "states", *save]) == 0
    assert cli.main(["toyloaded", "stats", *save]) == 0
    np.save(params, np.zeros((3, 2), dtype=np.float32), allow_pickle=False)
    with pytest.raises(ProvenanceError, match="changed after it was written"):
        cli.main(["toyloaded", "states", *save])


def test_axis_sidecar_has_only_grid(toy_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that the axis file sidecar holds only the grid (#52)."""
    runconfig = build_runconfig(toy_spec, tmp_path)
    generate_params(toy_spec, runconfig)
    generate_states(toy_spec, runconfig)
    paths = axis_paths(toy_spec, runconfig, toy_spec.model.grid)
    assert list(paths) == ["timesteps"]
    data = read_sidecar(paths["timesteps"])
    assert data["config"] == {
        "grid": {"axes": [{"name": "timesteps", "start": 0.0, "step": 0.5, "n": 20}]}
    }
    assert "seed" not in data["activity"]
    assert "inputs" not in data["activity"]
    assert data["summary"] is None
    assert data["columns"] == []
    states = read_sidecar(states_path(toy_spec, runconfig))
    assert states["columns"] == [Variable("v0", toy_spec.model.grid).record()]
    assert states["activity"]["inputs"] == [
        {
            "file": prior_params_path(toy_spec, runconfig).name,
            "sha256": read_sidecar(prior_params_path(toy_spec, runconfig))["sha256"],
        }
    ]
    assert states["config"]["components"]["model"]["n_vars"] == 1


def test_split_order_does_not_matter(toy_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that rewriting the axis file from another split keeps stats valid (#52)."""
    test = build_runconfig(toy_spec, tmp_path)
    train = build_runconfig(toy_spec, tmp_path, split="train", n_samples=6)
    for runconfig in (test, train):
        generate_params(toy_spec, runconfig)
    generate_states(toy_spec, test)
    generate_states(toy_spec, train)
    generate_stats(toy_spec, train)
    ts = axis_paths(toy_spec, train, toy_spec.model.grid)["timesteps"]
    before = sha256_file(ts)
    generate_states(toy_spec, test)
    assert generate_stats(toy_spec, train) == stats_path(toy_spec, train)
    assert sha256_file(ts) == before


def test_provenance_start_hashes_the_spec(toy_spec: FactorySpec) -> None:
    """Check that the provenance holds the hashes of the spec of the run."""
    assert Provenance.start(toy_spec).spec_hashes == stage_spec_hashes(toy_spec)


def test_provenance_sidecar_uses_hash_stage(
    toy_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that hash_stage picks the recorded spec hash and stage the name."""
    path = tmp_path / "x.npy"
    with writing(NpyStore(), path, (2, 1), np.float32) as w:
        w.write(slice(0, 2), np.ones((2, 1), dtype=np.float32))
    prov = dataclasses.replace(
        Provenance.start(toy_spec), spec_hashes={"params": "hp", "states": "hs"}
    )
    common: dict[str, Any] = {
        "store_format": "npy",
        "columns": (Variable("a"),),
        "summary": None,
        "inputs": [],
        "config": {},
        "seed": None,
    }
    prov.sidecar(w.info, stage="mcmc", hash_stage="states", **common)
    data = read_sidecar(path)
    assert data["spec_sha256"] == "hs"
    assert data["activity"]["stage"] == "mcmc"
    prov.sidecar(w.info, stage="params", **common)
    assert read_sidecar(path)["spec_sha256"] == "hp"
