"""Tests for the shared pipeline stages."""

import dataclasses
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, NoReturn

import numpy as np
import pytest

from scientific_data_factory.ode import SimulationError, solve_ode
from scientific_data_factory.prior import LoadedParams
from scientific_data_factory.seeding import PARAMS_STAGE, rng_for
from scientific_data_factory.sidecar import read_sidecar
from scientific_data_factory.spec import FactorySpec, TimeGrid
from scientific_data_factory.stages import (
    RunConfig,
    generate_params,
    generate_states,
    generate_stats,
    params_path,
)


def build_runconfig(spec: FactorySpec, save_dir: Path, **kwargs: Any) -> RunConfig:
    """Return a run config for the test split with spec defaults."""
    base: dict[str, Any] = dict(
        split="test",
        n_samples=spec.splits["test"],
        n_replicas=spec.n_replicas,
        time_grid=spec.time_grid,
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
    def nominal(self) -> dict[str, float]:
        """Return the nominal parameters."""
        return {"a": 0.0, "b": 0.0}

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return the state names."""
        return ("x",)

    def simulate(
        self, param: np.ndarray, timesteps: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return NaN for the marked rows and zeros otherwise."""
        del rng  # unused
        fill = np.nan if param[0] in (1.0, 3.0) else 0.0
        return np.full((1, len(timesteps)), fill)


@dataclass(frozen=True)
class NanRhsOdeModel:
    """ODE model ``y' = -b * y`` whose right-hand side is NaN if ``a == 2``."""

    cli_options: ClassVar[tuple[str, ...]] = ()
    stochastic: ClassVar[bool] = False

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
        self, param: np.ndarray, timesteps: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Solve the ODE from ``y(0) = 1`` with BDF."""
        del rng  # unused
        return solve_ode(
            lambda t, y: self.rhs(t, y, param), [1.0], timesteps, method="BDF"
        )


@dataclass(frozen=True)
class LambdaHoldingModel:
    """Deterministic zero model holding a lambda, so it does not pickle."""

    cli_options: ClassVar[tuple[str, ...]] = ()
    stochastic: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Store a lambda outside the dataclass fields, so the spec still hashes."""
        object.__setattr__(self, "hook", lambda: None)

    @property
    def nominal(self) -> dict[str, float]:
        """Return the nominal parameters."""
        return {"a": 0.0, "b": 0.0}

    @property
    def state_names(self) -> tuple[str, ...]:
        """Return the state names."""
        return ("x",)

    def simulate(
        self, param: np.ndarray, timesteps: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return zeros."""
        del param, rng  # unused
        return np.zeros((1, len(timesteps)))


def raise_broken_pool(*args: Any, **kwargs: Any) -> NoReturn:
    """Raise ``BrokenProcessPool`` in place of ``map_ordered``."""
    del args, kwargs  # unused
    raise BrokenProcessPool("a worker died")


def data_files(directory: Path) -> list[str]:
    """Return the sorted names of the files in a directory that are no sidecars."""
    return sorted(p.name for p in directory.iterdir() if p.suffix != ".json")


def loaded_spec_with(model: Any, path: Path, n: int) -> FactorySpec:
    """Return a spec loading ``n`` rows ``(i, 1)`` from a new file at path."""
    rows = np.stack([np.arange(n, dtype=np.float64), np.ones(n)], axis=1)
    np.save(path, rows, allow_pickle=False)
    return FactorySpec(
        name="marked",
        prior=LoadedParams(("a", "b"), {"test": path}),
        model=model,
        time_grid=TimeGrid(Nt=10, dt=0.5),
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


def test_more_processes_than_chunks(det_spec: FactorySpec, tmp_path: Path) -> None:
    """Check that 8 processes for 3 rows use 3 processes and record exactly 3."""
    runconfig = build_runconfig(det_spec, tmp_path, n_samples=3, n_processes=8)
    generate_params(det_spec, runconfig)
    path = generate_states(det_spec, runconfig)
    assert read_sidecar(path)["activity"]["n_processes_used"] == 3


def test_unpicklable_model_names_n_processes(tmp_path: Path) -> None:
    """Check that a model holding a lambda raises naming --n-processes 1 for 2 processes and runs for 1."""
    spec = loaded_spec_with(LambdaHoldingModel(), tmp_path / "rows.npy", 4)
    runconfig = build_runconfig(spec, tmp_path / "out", n_processes=2)
    generate_params(spec, runconfig)
    with pytest.raises(TypeError, match="--n-processes 1"):
        generate_states(spec, runconfig)
    assert data_files(tmp_path / "out" / "marked") == [
        params_path(spec, runconfig).name
    ]
    path = generate_states(spec, dataclasses.replace(runconfig, n_processes=1))
    assert np.load(path).shape == (4, 1, 10)
    assert read_sidecar(path)["activity"]["n_processes_used"] == 1


def test_broken_pool_error_names_causes(
    det_spec: FactorySpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a broken pool raises a RuntimeError naming the fixes and leaves no file."""
    monkeypatch.setattr("scientific_data_factory.stages.map_ordered", raise_broken_pool)
    runconfig = build_runconfig(det_spec, tmp_path, n_processes=2)
    generate_params(det_spec, runconfig)
    with pytest.raises(RuntimeError, match="worker process") as info:
        generate_states(det_spec, runconfig)
    message = str(info.value)
    assert "--n-processes 1" in message
    assert ".py module" in message
    assert isinstance(info.value.__cause__, BrokenProcessPool)
    assert data_files(tmp_path / "det") == [params_path(det_spec, runconfig).name]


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
