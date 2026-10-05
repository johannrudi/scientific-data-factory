"""Shared pipeline stages: parameters, states, and statistics.

Each stage reads only the spec, the run config, and the files on disk. It
prints the resolved config and the exact input and output paths, then returns
early on a dry run.
"""

import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import DTypeLike
from tqdm import tqdm

from scientific_data_factory.io import ArrayStore, NpyStore, factory_dir, writing
from scientific_data_factory.naming import check_identifier, file_name
from scientific_data_factory.ode import SimulationError
from scientific_data_factory.prior import LoadedParams, rejection_sample
from scientific_data_factory.seeding import PARAMS_STAGE, STATES_STAGE, rng_for
from scientific_data_factory.spec import FactorySpec, TimeGrid, embed, model_tag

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

    @property
    def n_rows(self) -> int:
        """Number of rows of every per-row array, ``n_samples * n_replicas``."""
        return self.n_samples * self.n_replicas


def _path(spec: FactorySpec, run: RunConfig, datatype: str, **kwargs: Any) -> Path:
    """Return the path of a file in the factory directory.

    Args:
        spec: Factory spec.
        run: Run config.
        datatype: Datatype of the file.
        **kwargs: Further keyword arguments of ``naming.file_name``.

    Returns:
        The path ``{save_dir}/{name}/{file name}`` with the store's extension.
    """
    name = file_name(spec.name, datatype, ext=run.store.ext, **kwargs)
    return factory_dir(run.save_dir, spec) / name


def params_path(spec: FactorySpec, run: RunConfig) -> Path:
    """Return the path of the ``params`` file.

    Args:
        spec: Factory spec.
        run: Run config.

    Returns:
        The path; the name carries no model tag and no time grid.
    """
    return _path(
        spec,
        run,
        "params",
        split=run.split,
        n_samples=run.n_samples,
        n_replicas=run.n_replicas,
    )


def states_path(spec: FactorySpec, run: RunConfig) -> Path:
    """Return the path of the ``states`` file.

    Args:
        spec: Factory spec.
        run: Run config.

    Returns:
        The path; the name carries the model tag and the time grid.
    """
    return _path(
        spec,
        run,
        "states",
        tag=model_tag(spec.model),
        split=run.split,
        n_samples=run.n_samples,
        n_replicas=run.n_replicas,
        time_grid=run.time_grid,
    )


def timesteps_path(spec: FactorySpec, run: RunConfig) -> Path:
    """Return the path of the ``timesteps`` file.

    Args:
        spec: Factory spec.
        run: Run config.

    Returns:
        The path; the name carries only the time grid.
    """
    return _path(spec, run, "timesteps", time_grid=run.time_grid)


def stats_path(spec: FactorySpec, run: RunConfig) -> Path:
    """Return the path of the ``stats`` file.

    Args:
        spec: Factory spec.
        run: Run config.

    Returns:
        The path; the name carries the model tag and the time grid.
    """
    return _path(
        spec,
        run,
        "stats",
        tag=model_tag(spec.model),
        split=run.split,
        n_samples=run.n_samples,
        n_replicas=run.n_replicas,
        time_grid=run.time_grid,
    )


def _print_config(
    spec: FactorySpec,
    run: RunConfig,
    stage: str,
    inputs: list[Path],
    outputs: list[Path],
) -> None:
    """Print the resolved config, the input and output paths, and the dry run.

    Args:
        spec: Factory spec.
        run: Run config.
        stage: Stage name.
        inputs: Paths read by the stage.
        outputs: Paths written by the stage.
    """
    config = {
        "factory": spec.name,
        "split": run.split,
        "stage": stage,
        "n_samples": run.n_samples,
        "n_replicas": run.n_replicas,
        "rows": run.n_rows,
        "Nt": run.time_grid.Nt,
        "dt": f"{run.time_grid.dt:g}",
        "t0": f"{run.time_grid.t0:g}",
        "seed": run.seed,
        "dtype": np.dtype(run.dtype).name,
        "save_dir": run.save_dir,
        "format": run.store.format,
    }
    print(f" {spec.name} - {run.split} - {stage} ".center(_RULE_WIDTH, "="))
    for key, value in config.items():
        print(f"{key}: {value}")
    for path in inputs:
        print(f"input: {path}")
    for path in outputs:
        print(f"output: {path}")
    if run.dry_run:
        print("dry run: nothing written")


def _create_command(spec: FactorySpec, run: RunConfig, stage: str) -> str:
    """Return the command that creates the input of a stage.

    Args:
        spec: Factory spec.
        run: Run config.
        stage: Stage that creates the missing file, ``params`` or ``states``.

    Returns:
        The ``data-factory`` command line.
    """
    command = (
        f"data-factory {spec.name} {stage} --split {run.split} "
        f"--n-samples {run.n_samples}"
    )
    if run.n_replicas > 1:
        command += f" --n-replicas {run.n_replicas}"
    if run.seed != spec.seed:
        command += f" --seed {run.seed}"
    command += f" --save-dir {shlex.quote(str(run.save_dir))}"
    grid = run.time_grid
    if stage == "states" and (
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
        and run.split in prior.param_files
    ):
        command += f" --load-params {shlex.quote(str(prior.param_files[run.split]))}"
    return command


def _open_input(
    spec: FactorySpec,
    run: RunConfig,
    path: Path,
    stage: str,
    *,
    n_rows: int | None = None,
    mmap: bool = False,
) -> np.ndarray:
    """Open an input array and name the creating command if it is missing.

    Args:
        spec: Factory spec.
        run: Run config.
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
        return run.store.open(path, n_rows=n_rows, mmap=mmap)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"{exc}; create it with: {_create_command(spec, run, stage)}"
        ) from exc


def generate_params(spec: FactorySpec, run: RunConfig) -> Path:
    """Draw the parameter rows of a split and save them.

    The ``n_samples`` distinct rows come from one generator per split and do not
    depend on ``n_replicas``. Each row is repeated ``n_replicas`` times in
    contiguous rows, without shuffling.

    Args:
        spec: Factory spec.
        run: Run config.

    Returns:
        The path of the ``params`` file.

    Raises:
        ValueError: If the prior returns an array of the wrong shape.
    """
    stage_desc = f"{spec.name} {run.split} params"

    out_path = params_path(spec, run)
    inputs: list[Path] = []
    if isinstance(spec.prior, LoadedParams) and run.split in spec.prior.param_files:
        inputs.append(spec.prior.param_files[run.split])
    _print_config(spec, run, "params", inputs, [out_path])
    if run.dry_run:
        return out_path

    rng = rng_for(run.seed, run.split, PARAMS_STAGE)
    prior = spec.prior
    accept = spec.accept

    with tqdm(total=run.n_samples, desc=stage_desc) as bar:
        if accept is None:
            param = prior.sample(run.n_samples, rng, run.split)
            bar.update(run.n_samples)
        else:

            def accept_with_bar_update(rows: np.ndarray) -> np.ndarray:
                """Return the acceptance mask and count the accepted rows."""
                mask = np.asarray(accept(rows), dtype=bool)
                bar.update(int(mask.sum()))
                return mask

            param = rejection_sample(
                lambda n: prior.sample(n, rng, run.split),
                accept_with_bar_update,
                run.n_samples,
            )

    expected = (run.n_samples, len(spec.prior.names))
    if param.shape != expected:
        raise ValueError(
            f"factory {spec.name!r}: prior returned shape {param.shape}, "
            f"expected {expected}"
        )
    out = np.repeat(param, run.n_replicas, axis=0).astype(run.dtype)

    with writing(run.store, out_path, out.shape, run.dtype) as writer:
        writer.write(slice(0, out.shape[0]), out)
    return out_path


def generate_states(spec: FactorySpec, run: RunConfig) -> Path:
    """Simulate one trajectory per parameter row and save the states.

    Row ``i`` is sample ``i // n_replicas``, replica ``i % n_replicas``, with its
    own random generator, so the block size does not change the output. Failed
    rows (``SimulationError`` or a non-finite trajectory) are collected; if any,
    the partial file is deleted and an error lists them.

    Args:
        spec: Factory spec.
        run: Run config.

    Returns:
        The path of the ``states`` file.

    Raises:
        FileNotFoundError: If the ``params`` file is missing.
        ValueError: If the ``params`` file or a trajectory has the wrong shape.
        SimulationError: If any trajectory failed or is not finite.
    """
    stage_desc = f"{spec.name} {run.split} states"

    in_path = params_path(spec, run)
    out_path = states_path(spec, run)
    ts_path = timesteps_path(spec, run)
    _print_config(spec, run, "states", [in_path], [out_path, ts_path])
    if run.dry_run:
        return out_path

    params = _open_input(spec, run, in_path, "params", n_rows=run.n_rows)
    n_params = len(spec.prior.names)
    if params.ndim != 2 or params.shape[1] != n_params:
        raise ValueError(
            f"params file {in_path} has shape {params.shape}, expected "
            f"({run.n_rows}, {n_params})"
        )
    full = embed(spec.model.nominal, spec.prior.names, params)
    timesteps = run.time_grid.timesteps()
    n_rows = run.n_rows
    state_shape = (len(spec.model.state_names), run.time_grid.Nt)
    block = np.empty((min(run.block_rows, n_rows), *state_shape), dtype=run.dtype)
    failed: list[int] = []

    with (
        writing(run.store, out_path, (n_rows, *state_shape), run.dtype) as writer,
        tqdm(total=n_rows, desc=stage_desc) as bar,
    ):
        for start in range(0, n_rows, run.block_rows):
            stop = min(start + run.block_rows, n_rows)
            for i in range(start, stop):
                j, k = divmod(i, run.n_replicas)
                rng = rng_for(run.seed, run.split, STATES_STAGE, j, k)
                try:
                    state = np.asarray(spec.model.simulate(full[i], timesteps, rng))
                except SimulationError:
                    failed.append(i)
                    block[i - start] = np.nan
                    bar.set_postfix(failed=len(failed), refresh=False)
                    bar.update(1)
                    continue
                if state.shape != state_shape:
                    raise ValueError(
                        f"factory {spec.name!r}: simulate returned shape "
                        f"{state.shape} for row {i}, expected {state_shape}"
                    )
                # check after the cast, so overflow to inf also counts
                with np.errstate(over="ignore", invalid="ignore"):
                    block[i - start] = state
                if not np.isfinite(block[i - start]).all():
                    failed.append(i)
                bar.set_postfix(failed=len(failed), refresh=False)
                bar.update(1)
            writer.write(slice(start, stop), block[: stop - start])
        if failed:
            raise SimulationError(
                f"{len(failed)} of {n_rows} trajectories failed (SimulationError or "
                f"non-finite); first rows: {failed[:20]}"
            )

    with writing(run.store, ts_path, timesteps.shape, np.float64) as writer:
        writer.write(slice(0, timesteps.shape[0]), timesteps)
    return out_path


def generate_stats(spec: FactorySpec, run: RunConfig) -> Path | None:
    """Compute the statistics of every trajectory and save them.

    ``NaN`` statistics are allowed.

    Args:
        spec: Factory spec.
        run: Run config.

    Returns:
        The path of the ``stats`` file, or ``None`` if the factory has no
        statistics.

    Raises:
        FileNotFoundError: If the ``states`` or ``timesteps`` file is missing.
        ValueError: If the timesteps or a statistics vector have the wrong shape.
    """
    stage_desc = f"{spec.name} {run.split} stats"

    if spec.statistics is None:
        print(f"{stage_desc}: skipped, factory {spec.name} has no statistics")
        return None

    statistics = spec.statistics
    states_in = states_path(spec, run)
    ts_in = timesteps_path(spec, run)
    out_path = stats_path(spec, run)
    _print_config(spec, run, "stats", [states_in, ts_in], [out_path])
    if run.dry_run:
        return out_path

    states = _open_input(spec, run, states_in, "states", n_rows=run.n_rows, mmap=True)
    timesteps = _open_input(spec, run, ts_in, "states")
    if timesteps.shape != (run.time_grid.Nt,):
        raise ValueError(
            f"timesteps file {ts_in} has shape {timesteps.shape}, expected "
            f"({run.time_grid.Nt},)"
        )
    n_rows = run.n_rows
    stats_shape = (len(statistics.names),)
    block = np.empty((min(run.block_rows, n_rows), *stats_shape), dtype=run.dtype)

    with (
        writing(run.store, out_path, (n_rows, *stats_shape), run.dtype) as writer,
        tqdm(total=n_rows, desc=stage_desc) as bar,
    ):
        for start in range(0, n_rows, run.block_rows):
            stop = min(start + run.block_rows, n_rows)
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
    return out_path
