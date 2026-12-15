# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Tests for the shared pipeline stages."""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from helpers import TOY_SPEC, ToyModel
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import Grid, time_grid
from scientific_data_factory.models import Model
from scientific_data_factory.ode import SimulationError, solve_ode
from scientific_data_factory.priors import GaussianPrior, LoadedPriorParams
from scientific_data_factory.seeding import PARAMS_STAGE, rng_for
from scientific_data_factory.sidecar import read_sidecar
from scientific_data_factory.stages import (
    RunConfig,
    axis_paths,
    generate_params,
    generate_states,
    generate_stats,
    prior_params_path,
    stage_grids,
    states_path,
)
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


TIME_GRID = time_grid(10, 0.5)


@dataclass(frozen=True)
class MarkedNanModel(Model):
    """Deterministic model returning NaN for rows whose `a` is 1 or 3."""

    grid: Grid = field(default=TIME_GRID, kw_only=True)

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the scalar parameters `a` and `b`."""
        return (Variable("a"), Variable("b"))

    @property
    def defaults(self) -> dict[str, float]:
        """Return the default parameters."""
        return {"a": 0.0, "b": 0.0}

    @property
    def states(self) -> tuple[Variable, ...]:
        """Return the state `x` on the model's grid."""
        return (Variable("x", self.grid),)

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return NaN for the marked rows and zeros otherwise."""
        del rng  # unused
        fill = np.nan if model_params[0] in (1.0, 3.0) else 0.0
        return np.full((1, *self.grid.shape), fill)


@dataclass(frozen=True)
class NanRhsOdeModel(Model):
    """ODE model `y' = -b * y` whose right-hand side is NaN if `a == 2`."""

    grid: Grid = field(default=TIME_GRID, kw_only=True)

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
        """Return the state `y` on the model's grid."""
        return (Variable("y", self.grid),)

    def rhs(self, t: float, y: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Return the right-hand side."""
        del t  # unused
        if params[0] == 2.0:
            return np.full_like(y, np.nan)
        return -params[1] * y

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Solve the ODE from `y(0) = 1` with BDF."""
        del rng  # unused
        return solve_ode(
            self.rhs,
            [1.0],
            self.grid.points("timesteps"),
            method="BDF",
            args=(model_params,),
        )


@dataclass(frozen=True)
class FlatToyModel(ToyModel):
    """Toy model that wrongly returns the flat points `(1, n_points)`."""

    def simulate(
        self, model_params: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return the field flattened to `(1, n_points)`."""
        return super().simulate(model_params, rng).reshape(1, -1)


def data_files(directory: Path) -> list[str]:
    """Return the sorted names of the files in a directory that are no sidecars."""
    return sorted(p.name for p in directory.iterdir() if p.suffix != ".json")


def loaded_spec_with(model: Any, path: Path, n: int) -> FactorySpec:
    """Return a spec loading `n` rows `(i, 1)` from a new file at path."""
    rows = np.stack([np.arange(n, dtype=np.float64), np.ones(n)], axis=1)
    np.save(path, rows, allow_pickle=False)
    return FactorySpec(
        name="marked",
        prior=LoadedPriorParams((Variable("a"), Variable("b")), {"test": path}),
        model=model,
        splits={"test": n, "train": n},
    )


def accept_b_default_and_positive_a(params: np.ndarray) -> np.ndarray:
    """Return a mask of the full rows with `a > 0`, asserting the default `b`."""
    assert params.shape[1:] == (2,), f"expected full params (n, 2), got {params.shape}"
    assert np.all(params[:, 1] == 1.0), (
        f"expected the default b = 1, got {params[:, 1]}"
    )
    return params[:, 0] > 0.0


def test_accept_sees_the_defaults_of_unsampled_parameters(tmp_path: Path) -> None:
    """Check that accept gets full params with the default of an unsampled parameter."""
    spec = FactorySpec(
        name="partial",
        prior=GaussianPrior((Variable("a"),), {"a": 0.0}, {"a": 1.0}),
        model=NanRhsOdeModel(),
        accept=accept_b_default_and_positive_a,
        splits={"test": 8, "train": 8},
    )
    prior_params = np.load(generate_params(spec, build_runconfig(spec, tmp_path)))
    assert prior_params.shape == (8, 1)
    assert np.all(prior_params > 0.0)


def test_failed_rows_raise_and_leave_no_file(tmp_path: Path) -> None:
    """Check that NaN rows 1 and 3 raise with those indices and leave no file."""
    spec = loaded_spec_with(MarkedNanModel(), tmp_path / "rows.npy", 5)
    runconfig = build_runconfig(spec, tmp_path / "out", block_rows=2)
    generate_params(spec, runconfig)
    with pytest.raises(SimulationError, match=r"2 of 5 .*first rows: \[1, 3\]"):
        generate_states(spec, runconfig)
    files = sorted(
        p.name for p in (tmp_path / "out" / "marked").iterdir() if p.suffix == ".npy"
    )
    assert files == [prior_params_path(spec, runconfig).name]


def test_ode_nan_rhs_is_a_failed_row(tmp_path: Path) -> None:
    """Check that a NaN ODE right-hand side under BDF is a failed row (#49)."""
    spec = loaded_spec_with(NanRhsOdeModel(), tmp_path / "rows.npy", 4)
    runconfig = build_runconfig(spec, tmp_path / "out")
    generate_params(spec, runconfig)
    with pytest.raises(SimulationError, match=r"1 of 4 .*first rows: \[2\]"):
        generate_states(spec, runconfig)
    files = sorted(
        p.name for p in (tmp_path / "out" / "marked").iterdir() if p.suffix == ".npy"
    )
    assert files == [prior_params_path(spec, runconfig).name]


def test_parallel_failed_rows_match_serial(tmp_path: Path) -> None:
    """Check that 2 processes raise the serial SimulationError with the same rows and leave no file."""
    spec = loaded_spec_with(MarkedNanModel(), tmp_path / "rows.npy", 20)
    messages = []
    for n_processes in (1, 2):
        runconfig = build_runconfig(
            spec, tmp_path / str(n_processes), block_rows=6, n_processes=n_processes
        )
        generate_params(spec, runconfig)
        with pytest.raises(
            SimulationError, match=r"2 of 20 .*first rows: \[1, 3\]"
        ) as info:
            generate_states(spec, runconfig)
        messages.append(str(info.value))
        assert data_files(tmp_path / str(n_processes) / "marked") == [
            prior_params_path(spec, runconfig).name
        ]
    assert messages[0] == messages[1]


def test_states_and_stats_on_rectilinear_grid(tmp_path: Path) -> None:
    """Check states, axis files, and stats of the toy factory on a two-axis grid."""
    spec = TOY_SPEC
    grid = spec.model.grid
    runconfig = build_runconfig(spec, tmp_path)
    prior_params = np.load(generate_params(spec, runconfig))
    states = np.load(generate_states(spec, runconfig))
    # the states hold the model output flattened over the 4 x 5 points
    n = spec.splits["test"]
    assert states.shape == (n, 1, 20)
    params = spec.map_to_model_params(prior_params)
    for i in range(n):
        expected = spec.model.simulate(params[i], np.random.default_rng())
        np.testing.assert_array_equal(
            states[i].reshape(1, 4, 5), expected.astype(np.float32)
        )
    assert read_sidecar(states_path(spec, runconfig))["columns"] == [
        Variable("u", grid).record()
    ]
    # one shared float64 file per axis, named by the axis and the grid tag
    paths = axis_paths(spec, runconfig, grid)
    (tag,) = grid.tag()
    assert [p.name for p in paths.values()] == [f"toy_q_{tag}.npy", f"toy_x_{tag}.npy"]
    for axis, path in paths.items():
        points = np.load(path)
        assert points.dtype == np.float64
        assert points.tobytes() == grid.points(axis).tobytes()
        sidecar = read_sidecar(path)
        assert sidecar["columns"] == []
        assert sidecar["activity"]["stage"] == "states"
        assert sidecar["config"] == {"grid": grid.record()}
    # summarize receives (n_state_vars, *grid.shape), or ToyStatistics raises
    stats_path = generate_stats(spec, runconfig)
    assert stats_path is not None
    stats = np.load(stats_path)
    np.testing.assert_allclose(stats[:, 0], states.mean(axis=(1, 2)), rtol=1e-5)
    # the slope along q recovers the scalar a, the first flat column
    np.testing.assert_allclose(stats[:, 1], prior_params[:, 0], rtol=1e-4)
    inputs = read_sidecar(stats_path)["activity"]["inputs"]
    assert [entry["file"] for entry in inputs] == [
        states_path(spec, runconfig).name,
        *(p.name for p in paths.values()),
    ]


def test_params_write_the_axis_files_of_the_prior_grids(tmp_path: Path) -> None:
    """Check that params writes the axis files of the grid of an array variable."""
    spec = TOY_SPEC
    runconfig = build_runconfig(spec, tmp_path)
    params_file = generate_params(spec, runconfig)
    (grid,) = stage_grids(spec, "params")
    assert grid == spec.prior.parameters[1].grid
    paths = axis_paths(spec, runconfig, grid)
    assert data_files(tmp_path / "toy") == sorted(
        [params_file.name, *(p.name for p in paths.values())]
    )
    for axis, path in paths.items():
        assert np.load(path).tobytes() == grid.points(axis).tobytes()
        sidecar = read_sidecar(path)
        assert (sidecar["activity"]["stage"], sidecar["config"]) == (
            "params",
            {"grid": grid.record()},
        )
    assert stage_grids(spec, "states") == (spec.model.grid,)


def test_sidecar_config_has_the_stage_components(tmp_path: Path) -> None:
    """Check that a sidecar records the components of its stage."""
    spec = TOY_SPEC
    runconfig = build_runconfig(spec, tmp_path)
    generate_params(spec, runconfig)
    generate_states(spec, runconfig)
    params = read_sidecar(prior_params_path(spec, runconfig))["config"]
    states = read_sidecar(states_path(spec, runconfig))["config"]
    assert params["components"] == {
        "prior": spec.prior.record(),
        "prior_to_model_maps": [],
    }
    assert states["components"] == {
        "prior": spec.prior.record(),
        "prior_to_model_maps": [],
        "model": spec.model.record(),
    }


def test_states_reject_flat_model_output(tmp_path: Path) -> None:
    """Check that a model output of the right size but flat shape raises."""
    spec = dataclasses.replace(TOY_SPEC, model=FlatToyModel())
    runconfig = build_runconfig(spec, tmp_path)
    generate_params(spec, runconfig)
    with pytest.raises(ValueError, match=r"shape \(1, 20\).*expected \(1, 4, 5\)"):
        generate_states(spec, runconfig)


def test_stats_skipped_without_statistics(
    det_spec: FactorySpec, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that stats is skipped with a message for a factory without them."""
    assert generate_stats(det_spec, build_runconfig(det_spec, tmp_path)) is None
    assert "stats: skipped, factory det has no statistics" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_params_replicas_contiguous_without_shuffle(
    toy_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that n_replicas = 3 repeats each distinct row in 3 contiguous rows."""
    spec = dataclasses.replace(toy_spec, n_replicas=3)
    path3 = generate_params(spec, build_runconfig(spec, tmp_path))
    path1 = generate_params(spec, build_runconfig(spec, tmp_path, n_replicas=1))
    assert path3.name == "toy_test_N4_R3_prior_params.npy"
    params3 = np.load(path3)
    params1 = np.load(path1)
    assert params3.shape == (12, 2)
    assert params3.dtype == np.float32
    rng = rng_for(spec.seed, "test", PARAMS_STAGE)
    raw = spec.prior.sample(4, rng, "test").astype(np.float32)
    np.testing.assert_array_equal(params1, raw)
    for j in range(4):
        np.testing.assert_array_equal(params3[3 * j : 3 * j + 3], raw[[j, j, j]])


def test_states_replicas(toy_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that replica 0 equals the R=1 row and the two replicas differ."""
    states = {}
    for n_replicas in (1, 2):
        runconfig = build_runconfig(toy_spec, tmp_path, n_replicas=n_replicas)
        generate_params(toy_spec, runconfig)
        states[n_replicas] = np.load(generate_states(toy_spec, runconfig))
    assert states[2].shape == (8, 1, 20)
    for j in range(4):
        np.testing.assert_array_equal(states[2][2 * j], states[1][j])
        assert not np.array_equal(states[2][2 * j], states[2][2 * j + 1])


def test_block_rows_do_not_change_states(toy_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that block_rows 2 and 256 give byte-identical states files."""
    paths = []
    for block_rows in (2, 256):
        runconfig = build_runconfig(
            toy_spec, tmp_path / str(block_rows), n_samples=5, block_rows=block_rows
        )
        generate_params(toy_spec, runconfig)
        paths.append(generate_states(toy_spec, runconfig))
    assert np.load(paths[0]).shape == (5, 1, 20)
    assert paths[0].read_bytes() == paths[1].read_bytes()


def test_states_without_params_names_command(
    toy_spec: FactorySpec, loaded_spec: FactorySpec, tmp_path: Path
) -> None:
    """Check that a missing params file names the command that creates it."""
    with pytest.raises(
        FileNotFoundError, match="data-factory toy params --split test .* --n-vars 1"
    ):
        generate_states(toy_spec, build_runconfig(toy_spec, tmp_path))
    with pytest.raises(FileNotFoundError, match="--load-params missing.npy"):
        generate_states(loaded_spec, build_runconfig(loaded_spec, tmp_path))


@pytest.mark.parametrize(
    "kwargs",
    [{"n_samples": 0}, {"n_replicas": 0}, {"block_rows": 0}, {"n_processes": 0}],
)
def test_run_config_reject(toy_spec: FactorySpec, tmp_path: Path, kwargs: dict) -> None:
    """Check that an invalid run config raises."""
    with pytest.raises(ValueError):
        build_runconfig(toy_spec, tmp_path, **kwargs)
