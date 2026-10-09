"""Shared pipeline stages: parameters, states, and statistics.

Each stage reads only the spec, the run config, and the files on disk. It
prints the resolved config and the exact input and output paths, then returns
early on a dry run.
"""

import pickle
import shlex
import zlib
from collections.abc import Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import DTypeLike
from tqdm import tqdm

from scientific_data_factory.io import (
    ArrayInfo,
    ArrayStore,
    NpyStore,
    factory_dir,
    sha256_file,
    writing,
)
from scientific_data_factory.naming import check_identifier, file_name
from scientific_data_factory.ode import SimulationError
from scientific_data_factory.parallel import auto_chunk_size, map_ordered
from scientific_data_factory.prior import LoadedParams, rejection_sample
from scientific_data_factory.seeding import PARAMS_STAGE, STATES_STAGE, rng_for
from scientific_data_factory.sidecar import (
    Provenance,
    ProvenanceError,
    check_input,
    read_sidecar,
    sidecar_path,
    warn_git_state,
)
from scientific_data_factory.spec import (
    FactorySpec,
    Model,
    TimeGrid,
    embed,
    model_options,
    model_tag,
)
from scientific_data_factory.summary import SummaryAccumulator

_RULE_WIDTH = 60


@dataclass(frozen=True)
class RunConfig:
    """Config of one stage run for one split.

    Attributes:
        split: Split name.
        n_samples: Number of distinct parameter samples.
        n_replicas: Replicas per sample; the files have
            ``n_samples * n_replicas`` rows.
        time_grid: Time grid of the simulation.
        seed: Base seed.
        save_dir: Root directory of the generated files.
        dtype: Dtype of the saved ``params``, ``states``, and ``stats``.
        dry_run: Print the config and paths only, compute nothing.
        store: Array store used for reading and writing.
        block_rows: Number of rows per written block.
        n_processes: Requested number of processes of the ``states`` stage, at
            least 1. The stage uses ``min(n_processes, number of chunks)``
            processes; with one it runs in the calling process.
        spec_hashes: Per-stage hashes of the spec as defined in code, before
            the command line overrides, set by ``cli.run``; ``None`` means the
            stage computes ``stage_spec_hashes(spec)`` of the spec it receives.
    """

    split: str
    n_samples: int
    n_replicas: int
    time_grid: TimeGrid
    seed: int
    save_dir: Path
    dtype: DTypeLike = np.float32
    dry_run: bool = False
    store: ArrayStore = field(default_factory=NpyStore)
    block_rows: int = 256
    n_processes: int = 1
    spec_hashes: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        """Validate the config.

        Raises:
            ValueError: If the split is not a valid identifier or a count is
                below 1.
        """
        check_identifier(self.split, "split")
        if self.n_samples < 1:
            raise ValueError(f"n_samples must be at least 1, got {self.n_samples}")
        if self.n_replicas < 1:
            raise ValueError(f"n_replicas must be at least 1, got {self.n_replicas}")
        if self.block_rows < 1:
            raise ValueError(f"block_rows must be at least 1, got {self.block_rows}")
        if self.n_processes < 1:
            raise ValueError(f"n_processes must be at least 1, got {self.n_processes}")

    @property
    def n_rows(self) -> int:
        """Number of rows of every per-row array, ``n_samples * n_replicas``."""
        return self.n_samples * self.n_replicas


def _path(
    spec: FactorySpec,
    runconfig: RunConfig,
    datatype: str,
    **kwargs: Any,
) -> Path:
    """Return the path of a file in the factory directory.

    Args:
        spec: Factory spec.
        runconfig: Run config.
        datatype: Datatype of the file.
        **kwargs: Further keyword arguments of ``naming.file_name``.

    Returns:
        The path ``{save_dir}/{name}/{file name}`` with the store's extension.
    """
    name = file_name(spec.name, datatype, ext=runconfig.store.ext, **kwargs)
    return factory_dir(runconfig.save_dir, spec) / name


def params_path(spec: FactorySpec, runconfig: RunConfig) -> Path:
    """Return the path of the ``params`` file.

    Args:
        spec: Factory spec.
        runconfig: Run config.

    Returns:
        The path; the name carries no model tag and no time grid.
    """
    return _path(
        spec,
        runconfig,
        "params",
        split=runconfig.split,
        n_samples=runconfig.n_samples,
        n_replicas=runconfig.n_replicas,
    )


def states_path(spec: FactorySpec, runconfig: RunConfig) -> Path:
    """Return the path of the ``states`` file.

    Args:
        spec: Factory spec.
        runconfig: Run config.

    Returns:
        The path; the name carries the model tag and the time grid.
    """
    return _path(
        spec,
        runconfig,
        "states",
        tag=model_tag(spec.model),
        split=runconfig.split,
        n_samples=runconfig.n_samples,
        n_replicas=runconfig.n_replicas,
        time_grid=runconfig.time_grid,
    )


def timesteps_path(spec: FactorySpec, runconfig: RunConfig) -> Path:
    """Return the path of the ``timesteps`` file.

    Args:
        spec: Factory spec.
        runconfig: Run config.

    Returns:
        The path; the name carries only the time grid.
    """
    return _path(spec, runconfig, "timesteps", time_grid=runconfig.time_grid)


def stats_path(spec: FactorySpec, runconfig: RunConfig) -> Path:
    """Return the path of the ``stats`` file.

    Args:
        spec: Factory spec.
        runconfig: Run config.

    Returns:
        The path; the name carries the model tag and the time grid.
    """
    return _path(
        spec,
        runconfig,
        "stats",
        tag=model_tag(spec.model),
        split=runconfig.split,
        n_samples=runconfig.n_samples,
        n_replicas=runconfig.n_replicas,
        time_grid=runconfig.time_grid,
    )


def _print_config(
    spec: FactorySpec,
    runconfig: RunConfig,
    stage: str,
    inputs: list[Path],
    outputs: list[Path],
) -> None:
    """Print the resolved config, the input and output paths, and the dry run.

    Args:
        spec: Factory spec.
        runconfig: Run config.
        stage: Stage name.
        inputs: Paths read by the stage.
        outputs: Paths written by the stage.
    """
    config = {
        "factory": spec.name,
        "split": runconfig.split,
        "stage": stage,
        "n_samples": runconfig.n_samples,
        "n_replicas": runconfig.n_replicas,
        "rows": runconfig.n_rows,
        "Nt": runconfig.time_grid.Nt,
        "dt": f"{runconfig.time_grid.dt:g}",
        "t0": f"{runconfig.time_grid.t0:g}",
        "seed": runconfig.seed,
        "dtype": np.dtype(runconfig.dtype).name,
        "save_dir": runconfig.save_dir,
        "format": runconfig.store.format,
    }
    if stage == "states":
        config["n_processes"] = runconfig.n_processes
    _print_block(
        f"{spec.name} - {runconfig.split} - {stage}",
        config,
        inputs,
        outputs,
        runconfig.dry_run,
    )


def _print_block(
    title: str,
    config: Mapping[str, Any],
    inputs: Sequence[Path],
    outputs: Sequence[Path],
    dry_run: bool,
) -> None:
    """Print a banner, the config, the input and output paths, and the dry run.

    Args:
        title: Banner text, centered in a rule of ``=``.
        config: Value per config key, one ``key: value`` line each.
        inputs: Paths read by the stage.
        outputs: Paths written by the stage.
        dry_run: Print that nothing is written.
    """
    print(f" {title} ".center(_RULE_WIDTH, "="))
    for key, value in config.items():
        print(f"{key}: {value}")
    for path in inputs:
        print(f"input: {path}")
    for path in outputs:
        print(f"output: {path}")
    if dry_run:
        print("dry run: nothing written")


def _create_command(spec: FactorySpec, runconfig: RunConfig, stage: str) -> str:
    """Return the command that creates the input of a stage.

    Args:
        spec: Factory spec.
        runconfig: Run config.
        stage: Stage that creates the missing file, ``params``, ``states``, or
            ``stats``.

    Returns:
        The ``data-factory`` command line.
    """
    command = (
        f"data-factory {spec.name} {stage} --split {runconfig.split} "
        f"--n-samples {runconfig.n_samples}"
    )
    if runconfig.n_replicas > 1:
        command += f" --n-replicas {runconfig.n_replicas}"
    if runconfig.seed != spec.seed:
        command += f" --seed {runconfig.seed}"
    command += f" --save-dir {shlex.quote(str(runconfig.save_dir))}"
    grid = runconfig.time_grid
    if stage in ("states", "stats") and (
        grid.Nt != spec.time_grid.Nt or grid.dt != spec.time_grid.dt
    ):
        command += f" --Nt {grid.Nt} --dt {grid.dt:g}"
    for opt in type(spec.model).cli_options:
        value = shlex.quote(str(getattr(spec.model, opt)))
        command += f" --{opt.replace('_', '-')} {value}"
    prior = spec.prior
    if (
        stage == "params"
        and isinstance(prior, LoadedParams)
        and runconfig.split in prior.param_files
    ):
        command += (
            f" --load-params {shlex.quote(str(prior.param_files[runconfig.split]))}"
        )
    return command


def _open_input(
    spec: FactorySpec,
    runconfig: RunConfig,
    path: Path,
    stage: str,
    *,
    n_rows: int | None = None,
    mmap: bool = False,
) -> np.ndarray:
    """Open an input array and name the creating command if it is missing.

    Args:
        spec: Factory spec.
        runconfig: Run config.
        path: Path of the input.
        stage: Stage that creates the input.
        n_rows: Expected number of rows; not checked if ``None``.
        mmap: Open as a read-only memory map.

    Returns:
        The array.

    Raises:
        FileNotFoundError: If the input does not exist; the message names the
            command that creates it.
    """
    try:
        return runconfig.store.open(path, n_rows=n_rows, mmap=mmap)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"{exc}; create it with: {_create_command(spec, runconfig, stage)}"
        ) from exc


def _checked_input(
    spec: FactorySpec,
    runconfig: RunConfig,
    path: Path,
    stage: str,
    expected: Mapping[str, Any],
    prov: Provenance,
) -> dict[str, Any]:
    """Read an input's sidecar, check it, and warn on another git state.

    Args:
        spec: Factory spec.
        runconfig: Run config.
        path: Path of the input array.
        stage: Stage that creates the input.
        expected: Expected value per dotted sidecar key.
        prov: Provenance of the current run.

    Returns:
        The checked sidecar.

    Raises:
        ProvenanceError: If the sidecar is missing (the message names the
            command that regenerates the input), the file changed, or a field
            differs from the current run.
    """
    try:
        sidecar = read_sidecar(path)
    except FileNotFoundError as exc:
        raise ProvenanceError(
            f"no sidecar {sidecar_path(path)}; regenerate the input with: "
            f"{_create_command(spec, runconfig, stage)}"
        ) from exc
    check_input(path, sidecar, expected)
    warn_git_state(path, sidecar, prov.software)
    return sidecar


def _input_entry(path: Path, sidecar: Mapping[str, Any]) -> dict[str, str]:
    """Return the input entry of a checked input.

    Args:
        path: Path of the input array.
        sidecar: Its sidecar.

    Returns:
        ``{"file": name, "sha256": sha256}``.
    """
    return {"file": path.name, "sha256": sidecar["sha256"]}


def _expected(
    spec_hash: str, config: Mapping[str, Any], keys: Sequence[str]
) -> dict[str, Any]:
    """Return the expected sidecar values of an input check.

    Args:
        spec_hash: Hash of the spec fields the input's stage depends on
            (``provenance.stage_spec_sha256``), of the spec as defined in code.
        config: Config of the current run, as written to its sidecars.
        keys: Config keys to compare.

    Returns:
        Expected value per dotted key: ``spec_sha256`` and ``config.<key>``.
    """
    return {"spec_sha256": spec_hash, **{f"config.{k}": config[k] for k in keys}}


def _time_grid_dict(grid: TimeGrid) -> dict[str, Any]:
    """Return the time grid as a JSON-serializable dict.

    Args:
        grid: Time grid.

    Returns:
        Dict with ``Nt``, ``dt``, and ``t0``.
    """
    return {"Nt": int(grid.Nt), "dt": float(grid.dt), "t0": float(grid.t0)}


def _sidecar_split_config(runconfig: RunConfig) -> dict[str, Any]:
    """Return the sidecar config shared by every per-split file.

    Args:
        runconfig: Run config.

    Returns:
        Dict with ``split``, ``n_samples``, ``n_replicas``, and ``seed``.
    """
    return {
        "split": runconfig.split,
        "n_samples": runconfig.n_samples,
        "n_replicas": runconfig.n_replicas,
        "seed": runconfig.seed,
    }


def _sidecar_simulation_config(
    spec: FactorySpec, runconfig: RunConfig
) -> dict[str, Any]:
    """Return the sidecar config of a ``states`` or ``stats`` file.

    Args:
        spec: Factory spec.
        runconfig: Run config.

    Returns:
        The split config plus ``time_grid`` and ``model_options``.
    """
    return {
        **_sidecar_split_config(runconfig),
        "time_grid": _time_grid_dict(runconfig.time_grid),
        "model_options": model_options(spec.model),
    }


def _seed_info(runconfig: RunConfig, stage: int, rule: str) -> dict[str, Any]:
    """Return the seed description of a generator.

    Args:
        runconfig: Run config.
        stage: Stage number of the generator.
        rule: Rule of the generator key.

    Returns:
        Dict with ``base``, ``split_key``, ``stage``, and ``rule``.
    """
    return {
        "base": runconfig.seed,
        "split_key": zlib.crc32(runconfig.split.encode()),
        "stage": stage,
        "rule": rule,
    }


def generate_params(spec: FactorySpec, runconfig: RunConfig) -> Path:
    """Draw the parameter rows of a split and save them.

    The ``n_samples`` distinct rows come from one generator per split and do not
    depend on ``n_replicas``. Each row is repeated ``n_replicas`` times in
    contiguous rows, without shuffling.

    Args:
        spec: Factory spec.
        runconfig: Run config.

    Returns:
        The path of the ``params`` file.

    Raises:
        ValueError: If the prior returns an array of the wrong shape.
    """
    stage_desc = f"{spec.name} {runconfig.split} params"

    out_path = params_path(spec, runconfig)
    inputs: list[Path] = []
    if (
        isinstance(spec.prior, LoadedParams)
        and runconfig.split in spec.prior.param_files
    ):
        inputs.append(spec.prior.param_files[runconfig.split])
    _print_config(spec, runconfig, "params", inputs, [out_path])
    if runconfig.dry_run:
        return out_path
    prov = Provenance.start(spec, runconfig.spec_hashes)

    rng = rng_for(runconfig.seed, runconfig.split, PARAMS_STAGE)
    prior = spec.prior
    accept = spec.accept

    with tqdm(total=runconfig.n_samples, desc=stage_desc) as bar:
        if accept is None:
            param = prior.sample(runconfig.n_samples, rng, runconfig.split)
            bar.update(runconfig.n_samples)
        else:

            def accept_with_bar_update(rows: np.ndarray) -> np.ndarray:
                """Return the acceptance mask and count the accepted rows."""
                mask = np.asarray(accept(rows), dtype=bool)
                bar.update(int(mask.sum()))
                return mask

            param = rejection_sample(
                lambda n: prior.sample(n, rng, runconfig.split),
                accept_with_bar_update,
                runconfig.n_samples,
            )

    expected = (runconfig.n_samples, len(spec.prior.names))
    if param.shape != expected:
        raise ValueError(
            f"factory {spec.name!r}: prior returned shape {param.shape}, "
            f"expected {expected}"
        )
    out = np.repeat(param, runconfig.n_replicas, axis=0).astype(runconfig.dtype)

    sidecar_config = _sidecar_split_config(runconfig)
    sources: list[dict[str, str]] = []
    if isinstance(prior, LoadedParams):
        # record the loaded file, the only input of this stage
        loaded = prior.param_files[runconfig.split].resolve()
        entry = {"file": str(loaded), "sha256": sha256_file(loaded)}
        sidecar_config["loaded_param_file"] = entry
        sources.append(entry)

    acc = SummaryAccumulator(len(prior.names), (0,))
    with writing(
        runconfig.store, out_path, out.shape, runconfig.dtype, summary=acc
    ) as writer:
        writer.write(slice(0, out.shape[0]), out)
    prov.sidecar(
        writer.info,
        store_format=runconfig.store.format,
        stage="params",
        columns=prior.names,
        summary=acc.result(prior.names),
        inputs=sources,
        config=sidecar_config,
        seed=_seed_info(runconfig, PARAMS_STAGE, "per-split: [base, split_key, stage]"),
    )
    return out_path


@dataclass(frozen=True, eq=False)
class _StatesTask:
    """Consecutive rows of the ``states`` stage with every input to simulate them.

    Attributes:
        factory_name: Factory name, for the shape error message.
        model: Forward model, pickled with the task.
        timesteps: Time points, shape ``(Nt,)``.
        params: Full parameter rows, float64, shape ``(n, n_full_params)``.
        start: Absolute index of the first row.
        n_replicas: Replicas per sample.
        seed: Base seed.
        split: Split name.
        state_shape: Shape ``(n_state_vars, Nt)`` of one trajectory.
        dtype: Dtype of the saved states.
    """

    factory_name: str
    model: Model
    timesteps: np.ndarray
    params: np.ndarray
    start: int
    n_replicas: int
    seed: int
    split: str
    state_shape: tuple[int, int]
    dtype: DTypeLike


@dataclass(frozen=True, eq=False)
class _StatesResult:
    """Simulated rows of one ``_StatesTask``.

    Attributes:
        start: Absolute index of the first row.
        states: Trajectories, shape ``(n, *state_shape)``, dtype of the run.
        failed: Absolute indices of the failed rows, ascending.
    """

    start: int
    states: np.ndarray
    failed: tuple[int, ...]


def _simulate_rows(task: _StatesTask) -> _StatesResult:
    """Simulate the rows of a task, in a worker or in the calling process.

    Row ``i`` uses the generator ``rng_for(seed, split, STATES_STAGE, j, k)``
    with ``j, k = divmod(i, n_replicas)`` and the absolute row index ``i``, so
    the result does not depend on how the rows are cut into tasks.

    Args:
        task: Rows and inputs to simulate.

    Returns:
        The trajectories cast to the dtype of the run, ``NaN`` for a row that
        raised ``SimulationError``, and the rows that failed or are not finite.

    Raises:
        ValueError: If a trajectory has the wrong shape.
    """
    n = task.params.shape[0]
    states = np.empty((n, *task.state_shape), dtype=task.dtype)
    failed: list[int] = []
    for r in range(n):
        i = task.start + r
        j, k = divmod(i, task.n_replicas)
        rng = rng_for(task.seed, task.split, STATES_STAGE, j, k)
        try:
            state = np.asarray(task.model.simulate(task.params[r], task.timesteps, rng))
        except SimulationError:
            failed.append(i)
            states[r] = np.nan
            continue
        if state.shape != task.state_shape:
            raise ValueError(
                f"factory {task.factory_name!r}: simulate returned shape "
                f"{state.shape} for row {i}, expected {task.state_shape}"
            )
        # check after the cast, so overflow to inf also counts
        with np.errstate(over="ignore", invalid="ignore"):
            states[r] = state
        if not np.isfinite(states[r]).all():
            failed.append(i)
    return _StatesResult(start=task.start, states=states, failed=tuple(failed))


def generate_states(spec: FactorySpec, runconfig: RunConfig) -> Path:
    """Simulate one trajectory per parameter row and save the states.

    Row ``i`` is sample ``i // n_replicas``, replica ``i % n_replicas``, with its
    own random generator, so neither the block size nor the process count
    changes the output. The rows are simulated in chunks with
    ``min(runconfig.n_processes, number of chunks)`` processes. With one, the
    stage runs in the calling process with no pool and no pickling; with more,
    it runs in spawned worker processes and the model must pickle. Only the
    calling process writes the files. Failed rows (``SimulationError`` or a
    non-finite trajectory) are collected; if any, the partial file is deleted
    and an error lists them.

    Args:
        spec: Factory spec.
        runconfig: Run config.

    Returns:
        The path of the ``states`` file.

    Raises:
        FileNotFoundError: If the ``params`` file is missing.
        ProvenanceError: If the ``params`` sidecar is missing, the file changed
            after it was written, or its ``params`` spec hash, seed, or ``n_replicas``
            differs from this run.
        ValueError: If the ``params`` file or a trajectory has the wrong shape.
        TypeError: If more than one process is used and the model does not
            pickle.
        RuntimeError: If a worker process died.
        SimulationError: If any trajectory failed or is not finite.
    """
    stage_desc = f"{spec.name} {runconfig.split} states"

    in_path = params_path(spec, runconfig)
    out_path = states_path(spec, runconfig)
    ts_path = timesteps_path(spec, runconfig)
    _print_config(spec, runconfig, "states", [in_path], [out_path, ts_path])
    if runconfig.dry_run:
        return out_path
    prov = Provenance.start(spec, runconfig.spec_hashes)
    sidecar_config = _sidecar_simulation_config(spec, runconfig)

    params = _open_input(spec, runconfig, in_path, "params", n_rows=runconfig.n_rows)
    params_sidecar = _checked_input(
        spec,
        runconfig,
        in_path,
        "params",
        _expected(prov.spec_hashes["params"], sidecar_config, ("seed", "n_replicas")),
        prov,
    )
    params_input = _input_entry(in_path, params_sidecar)
    n_params = len(spec.prior.names)
    if params.ndim != 2 or params.shape[1] != n_params:
        raise ValueError(
            f"params file {in_path} has shape {params.shape}, expected "
            f"({runconfig.n_rows}, {n_params})"
        )
    full = embed(spec.model.nominal, spec.prior.names, params)
    timesteps = runconfig.time_grid.timesteps()
    n_rows = runconfig.n_rows
    state_shape = (len(spec.model.state_names), runconfig.time_grid.Nt)
    block_rows = runconfig.block_rows
    block = np.empty((min(block_rows, n_rows), *state_shape), dtype=runconfig.dtype)
    failed: list[int] = []
    acc = SummaryAccumulator(len(spec.model.state_names), (0, 2))

    # cut chunks at block ends, so the writes, and with them the summary
    # accumulation, are the same for every chunk size
    chunk_size = auto_chunk_size(n_rows, runconfig.n_processes, block_rows)
    bounds: list[tuple[int, int]] = []
    for b0 in range(0, n_rows, block_rows):
        b1 = min(b0 + block_rows, n_rows)
        bounds.extend((s, min(s + chunk_size, b1)) for s in range(b0, b1, chunk_size))
    n_processes_used = min(runconfig.n_processes, len(bounds))
    if n_processes_used > 1:
        try:
            pickle.dumps(spec.model)
        except (pickle.PicklingError, AttributeError, TypeError) as exc:
            raise TypeError(
                f"factory {spec.name!r}: model {type(spec.model).__name__} cannot "
                f"be pickled for {n_processes_used} processes ({exc}); define it "
                "at module level with picklable attributes, or run with "
                "--n-processes 1"
            ) from exc
    tasks = (
        _StatesTask(
            factory_name=spec.name,
            model=spec.model,
            timesteps=timesteps,
            params=full[s:e],
            start=s,
            n_replicas=runconfig.n_replicas,
            seed=runconfig.seed,
            split=runconfig.split,
            state_shape=state_shape,
            dtype=runconfig.dtype,
        )
        for s, e in bounds
    )

    with (
        writing(
            runconfig.store,
            out_path,
            (n_rows, *state_shape),
            runconfig.dtype,
            summary=acc,
        ) as writer,
        tqdm(total=n_rows, desc=stage_desc) as bar,
    ):
        try:
            with closing(
                map_ordered(_simulate_rows, tasks, n_processes_used)
            ) as results:
                for result in results:
                    start = result.start
                    stop = start + result.states.shape[0]
                    b0 = start - start % block_rows
                    block[start - b0 : stop - b0] = result.states
                    failed.extend(result.failed)
                    bar.set_postfix(failed=len(failed), refresh=False)
                    bar.update(stop - start)
                    # write the block once its last chunk is in
                    if stop % block_rows == 0 or stop == n_rows:
                        writer.write(slice(b0, stop), block[: stop - b0])
        except BrokenProcessPool as exc:
            # re-raise unchanged in a serial run, which uses no pool
            if n_processes_used == 1:
                raise
            raise RuntimeError(
                f"a worker process of the states stage died ({exc}). Likely "
                "causes: the model class is defined in a notebook or another "
                "__main__ without a file, or in a script without the "
                "'if __name__ == \"__main__\":' guard, so the worker cannot "
                "import it; a worker was killed for lack of memory; or a native "
                "library crashed. Define the model in a .py module or run with "
                "--n-processes 1"
            ) from exc
        if failed:
            raise SimulationError(
                f"{len(failed)} of {n_rows} trajectories failed (SimulationError or "
                f"non-finite); first rows: {failed[:20]}"
            )

    duration_s = prov.elapsed()
    prov.sidecar(
        writer.info,
        store_format=runconfig.store.format,
        stage="states",
        columns=spec.model.state_names,
        summary=acc.result(spec.model.state_names),
        inputs=[params_input],
        config=sidecar_config,
        seed=_seed_info(
            runconfig,
            STATES_STAGE,
            "per-sample: [base, split_key, stage, sample, replica]",
        ),
        duration_s=duration_s,
        activity_extra={"n_processes_used": n_processes_used},
    )

    with writing(runconfig.store, ts_path, timesteps.shape, np.float64) as ts_writer:
        ts_writer.write(slice(0, timesteps.shape[0]), timesteps)
    # the timesteps file is shared by all splits; its sidecar has no split data
    prov.sidecar(
        ts_writer.info,
        store_format=runconfig.store.format,
        stage="states",
        columns=["t"],
        summary=None,
        inputs=(),
        config={"time_grid": sidecar_config["time_grid"]},
        seed=None,
        shared=True,
        duration_s=duration_s,
    )
    return out_path


def generate_stats(spec: FactorySpec, runconfig: RunConfig) -> Path | None:
    """Compute the statistics of every trajectory and save them.

    ``NaN`` statistics are allowed.

    Args:
        spec: Factory spec.
        runconfig: Run config.

    Returns:
        The path of the ``stats`` file, or ``None`` if the factory has no
        statistics.

    Raises:
        FileNotFoundError: If the ``states`` or ``timesteps`` file is missing.
        ProvenanceError: If an input sidecar is missing, an input changed after
            it was written, or a recorded field differs from this run: the
            ``states`` spec hash, seed, ``n_replicas``, time grid, and model
            options for ``states``; only the time grid for ``timesteps``.
        ValueError: If the timesteps or a statistics vector have the wrong shape.
    """
    stage_desc = f"{spec.name} {runconfig.split} stats"

    if spec.statistics is None:
        print(f"{stage_desc}: skipped, factory {spec.name} has no statistics")
        return None

    statistics = spec.statistics
    states_in = states_path(spec, runconfig)
    ts_in = timesteps_path(spec, runconfig)
    out_path = stats_path(spec, runconfig)
    _print_config(spec, runconfig, "stats", [states_in, ts_in], [out_path])
    if runconfig.dry_run:
        return out_path
    prov = Provenance.start(spec, runconfig.spec_hashes)
    sidecar_config = _sidecar_simulation_config(spec, runconfig)

    states = _open_input(
        spec, runconfig, states_in, "states", n_rows=runconfig.n_rows, mmap=True
    )
    states_sidecar = _checked_input(
        spec,
        runconfig,
        states_in,
        "states",
        _expected(
            prov.spec_hashes["states"],
            sidecar_config,
            ("seed", "n_replicas", "time_grid", "model_options"),
        ),
        prov,
    )
    states_input = _input_entry(states_in, states_sidecar)
    timesteps = _open_input(spec, runconfig, ts_in, "states")
    ts_sidecar = _checked_input(
        spec,
        runconfig,
        ts_in,
        "states",
        {"config.time_grid": sidecar_config["time_grid"]},
        prov,
    )
    ts_input = _input_entry(ts_in, ts_sidecar)
    if timesteps.shape != (runconfig.time_grid.Nt,):
        raise ValueError(
            f"timesteps file {ts_in} has shape {timesteps.shape}, expected "
            f"({runconfig.time_grid.Nt},)"
        )
    n_rows = runconfig.n_rows
    stats_shape = (len(statistics.names),)
    block = np.empty(
        (min(runconfig.block_rows, n_rows), *stats_shape), dtype=runconfig.dtype
    )
    acc = SummaryAccumulator(len(statistics.names), (0,))

    with (
        writing(
            runconfig.store,
            out_path,
            (n_rows, *stats_shape),
            runconfig.dtype,
            summary=acc,
        ) as writer,
        tqdm(total=n_rows, desc=stage_desc) as bar,
    ):
        for start in range(0, n_rows, runconfig.block_rows):
            stop = min(start + runconfig.block_rows, n_rows)
            for i in range(start, stop):
                stats = np.asarray(
                    statistics.compute(states[i], timesteps), dtype=np.float64
                )
                if stats.shape != stats_shape:
                    raise ValueError(
                        f"factory {spec.name!r}: statistics returned shape "
                        f"{stats.shape} for row {i}, expected {stats_shape}"
                    )
                block[i - start] = stats
                bar.update(1)
            writer.write(slice(start, stop), block[: stop - start])
    prov.sidecar(
        writer.info,
        store_format=runconfig.store.format,
        stage="stats",
        columns=statistics.names,
        summary=acc.result(statistics.names),
        inputs=[states_input, ts_input],
        config=sidecar_config,
        seed=None,
    )
    return out_path
