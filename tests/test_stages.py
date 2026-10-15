"""Tests for the shared pipeline stages."""

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from scientific_data_factory.grid import Axis, Grid, RectilinearGrid, TimeGrid
from scientific_data_factory.ode import SimulationError, solve_ode
from scientific_data_factory.prior import GaussianPrior, LoadedParams
from scientific_data_factory.seeding import PARAMS_STAGE, rng_for
from scientific_data_factory.sidecar import read_sidecar
from scientific_data_factory.spec import FactorySpec, embed
from scientific_data_factory.stages import (
    RunConfig,
    axis_paths,
    generate_params,
    generate_states,
    generate_stats,
    params_path,
    states_path,
)
from scientific_data_factory.variable import Variable


def build_runconfig(spec: FactorySpec, save_dir: Path, **kwargs: Any) -> RunConfig:
    """Return a run config for the test split with spec defaults."""
    base: dict[str, Any] = dict(
        split="test",
        n_samples=spec.splits["test"],
        n_replicas=spec.n_replicas,
        grid=spec.grid,
        seed=spec.seed,
        save_dir=save_dir,
    )
    return RunConfig(**{**base, **kwargs})


@dataclass(frozen=True)
class MarkedNanModel:
    """Deterministic model returning NaN for rows whose ``a`` is 1 or 3."""

    cli_options: ClassVar[tuple[str, ...]] = ()
    stochastic: ClassVar[bool] = False

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the scalar parameters ``a`` and ``b``."""
        return (Variable("a"), Variable("b"))

    @property
    def nominal(self) -> dict[str, float]:
        """Return the nominal parameters."""
        return {"a": 0.0, "b": 0.0}

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return the state names."""
        return ("x",)

    def simulate(
        self, param: np.ndarray, grid: Grid, rng: np.random.Generator
    ) -> np.ndarray:
        """Return NaN for the marked rows and zeros otherwise."""
        del rng  # unused
        fill = np.nan if param[0] in (1.0, 3.0) else 0.0
        return np.full((1, *grid.shape), fill)


@dataclass(frozen=True)
class NanRhsOdeModel:
    """ODE model ``y' = -b * y`` whose right-hand side is NaN if ``a == 2``."""

    cli_options: ClassVar[tuple[str, ...]] = ()
    stochastic: ClassVar[bool] = False

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the scalar parameters ``a`` and ``b``."""
        return (Variable("a"), Variable("b"))

    @property
    def nominal(self) -> dict[str, float]:
        """Return the nominal parameters."""
        return {"a": 0.0, "b": 1.0}

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return the state names."""
        return ("y",)

    def rhs(self, t: float, y: np.ndarray, param: np.ndarray) -> np.ndarray:
        """Return the right-hand side."""
        del t  # unused
        if param[0] == 2.0:
            return np.full_like(y, np.nan)
        return -param[1] * y

    def simulate(
        self, param: np.ndarray, grid: Grid, rng: np.random.Generator
    ) -> np.ndarray:
        """Solve the ODE from ``y(0) = 1`` with BDF."""
        del rng  # unused
        return solve_ode(
            lambda t, y: self.rhs(t, y, param),
            [1.0],
            grid.points("timesteps"),
            method="BDF",
        )


SURFACE_GRID = RectilinearGrid(
    (Axis("q", (0.0, 0.5, 2.0)), Axis("x", (-1.0, 0.0, 1.0, 3.0)))
)


@dataclass(frozen=True)
class SurfaceModel:
    """Deterministic model ``u = a * q + b * x`` on a grid with the axes q and x."""

    cli_options: ClassVar[tuple[str, ...]] = ()
    stochastic: ClassVar[bool] = False

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Return the scalar parameters ``a`` and ``b``."""
        return (Variable("a"), Variable("b"))

    @property
    def nominal(self) -> dict[str, float]:
        """Return the nominal parameters."""
        return {"a": 1.0, "b": 2.0}

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return the state names."""
        return ("u",)

    def simulate(
        self, param: np.ndarray, grid: Grid, rng: np.random.Generator
    ) -> np.ndarray:
        """Return the surface of shape ``(1, len(q), len(x))``."""
        del rng  # unused
        q = grid.points("q")[:, np.newaxis]
        x = grid.points("x")[np.newaxis, :]
        return (param[0] * q + param[1] * x)[np.newaxis]


@dataclass(frozen=True)
class FlatSurfaceModel(SurfaceModel):
    """Surface model that wrongly returns the flat points ``(1, n_points)``."""

    def simulate(
        self, param: np.ndarray, grid: Grid, rng: np.random.Generator
    ) -> np.ndarray:
        """Return the surface flattened to ``(1, n_points)``."""
        return super().simulate(param, grid, rng).reshape(1, -1)


@dataclass(frozen=True)
class SurfaceStats:
    """The value at the last ``q`` and first ``x``, and the rank of the states."""

    names: tuple[str, ...] = ("corner", "rank")

    def compute(self, state: np.ndarray, grid: Grid) -> np.ndarray:
        """Return ``state[0, -1, 0]`` and ``state.ndim``."""
        return np.array([state[0, -1, 0], state.ndim])


def surface_spec(model: SurfaceModel) -> FactorySpec:
    """Return a factory on ``SURFACE_GRID`` with a Gaussian prior over a and b."""
    return FactorySpec(
        name="surface",
        prior=GaussianPrior((Variable("a"), Variable("b")), (1.0, 2.0), (0.1, 0.1)),
        model=model,
        grid=SURFACE_GRID,
        statistics=SurfaceStats(),
        splits={"test": 3, "train": 3},
    )


def data_files(directory: Path) -> list[str]:
    """Return the sorted names of the files in a directory that are no sidecars."""
    return sorted(p.name for p in directory.iterdir() if p.suffix != ".json")


def loaded_spec_with(model: Any, path: Path, n: int) -> FactorySpec:
    """Return a spec loading ``n`` rows ``(i, 1)`` from a new file at path."""
    rows = np.stack([np.arange(n, dtype=np.float64), np.ones(n)], axis=1)
    np.save(path, rows, allow_pickle=False)
    return FactorySpec(
        name="marked",
        prior=LoadedParams((Variable("a"), Variable("b")), {"test": path}),
        model=model,
        grid=TimeGrid(Nt=10, dt=0.5),
        splits={"test": n, "train": n},
    )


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
    assert files == [params_path(spec, runconfig).name]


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
    assert files == [params_path(spec, runconfig).name]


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
            params_path(spec, runconfig).name
        ]
    assert messages[0] == messages[1]


def test_states_and_stats_on_rectilinear_grid(tmp_path: Path) -> None:
    """Check states, axis files, and stats of a factory on a two-axis grid."""
    spec = surface_spec(SurfaceModel())
    runconfig = build_runconfig(spec, tmp_path)
    params = np.load(generate_params(spec, runconfig))
    states = np.load(generate_states(spec, runconfig))
    # the states hold the model output flattened over the 3 x 4 points
    assert states.shape == (3, 1, 12)
    full = embed(spec.model, spec.prior.variables, params)
    for i in range(3):
        expected = spec.model.simulate(full[i], SURFACE_GRID, np.random.default_rng())
        np.testing.assert_array_equal(
            states[i].reshape(1, 3, 4), expected.astype(np.float32)
        )
    assert read_sidecar(states_path(spec, runconfig))["columns"] == [
        {"name": "u", "shape": [3, 4]}
    ]
    # one shared float64 file per axis, named by the axis and the grid tag
    paths = axis_paths(spec, runconfig)
    tag = "_".join(SURFACE_GRID.tag())
    assert [p.name for p in paths.values()] == [
        f"surface_q_{tag}.npy",
        f"surface_x_{tag}.npy",
    ]
    for axis, path in paths.items():
        points = np.load(path)
        assert points.dtype == np.float64
        assert points.tobytes() == SURFACE_GRID.points(axis).tobytes()
        sidecar = read_sidecar(path)
        assert sidecar["columns"] == []
        assert sidecar["config"] == {"grid": SURFACE_GRID.to_dict()}
    # compute receives (n_state_vars, *grid.shape)
    stats_path = generate_stats(spec, runconfig)
    assert stats_path is not None
    stats = np.load(stats_path)
    np.testing.assert_array_equal(stats[:, 1], [3.0, 3.0, 3.0])
    np.testing.assert_array_equal(stats[:, 0], states[:, 0, 8])
    inputs = read_sidecar(stats_path)["activity"]["inputs"]
    assert [entry["file"] for entry in inputs] == [
        states_path(spec, runconfig).name,
        *(p.name for p in paths.values()),
    ]


def test_states_reject_flat_model_output(tmp_path: Path) -> None:
    """Check that a model output of the right size but flat shape raises."""
    spec = surface_spec(FlatSurfaceModel())
    runconfig = build_runconfig(spec, tmp_path)
    generate_params(spec, runconfig)
    with pytest.raises(ValueError, match=r"shape \(1, 12\).*expected \(1, 3, 4\)"):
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
    assert path3.name == "toy_test_N4_R3_params.npy"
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
    [dict(n_samples=0), dict(n_replicas=0), dict(block_rows=0), dict(n_processes=0)],
)
def test_run_config_reject(toy_spec: FactorySpec, tmp_path: Path, kwargs: dict) -> None:
    """Check that an invalid run config raises."""
    with pytest.raises(ValueError):
        build_runconfig(toy_spec, tmp_path, **kwargs)
