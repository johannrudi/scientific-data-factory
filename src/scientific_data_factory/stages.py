# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Shared pipeline stages: parameters, states, and statistics.

Each stage reads only the spec, the run config, and the files on disk. It
prints the resolved config and the exact input and output paths, then returns
early on a dry run.
"""

import shlex
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import DTypeLike
from tqdm import tqdm

from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grid import Grid
from scientific_data_factory.io import (
    ArrayStore,
    NpyStore,
    factory_dir,
    sha256_file,
    writing,
)
from scientific_data_factory.model import Model
from scientific_data_factory.naming import axis_file_name, check_identifier, file_name
from scientific_data_factory.ode import SimulationError
from scientific_data_factory.pool import process_pool
from scientific_data_factory.prior import LoadedParams, rejection_sample
from scientific_data_factory.provenance import stage_records, stage_tag
from scientific_data_factory.seeding import PARAMS_STAGE, STATES_STAGE, rng_for
from scientific_data_factory.sidecar import (
    Provenance,
    ProvenanceError,
    check_input,
    read_sidecar,
    sidecar_path,
    warn_git_state,
)
from scientific_data_factory.summary import SummaryAccumulator
from scientific_data_factory.variable import VariableLayout

_RULE_WIDTH = 60


# TODO: There is a disconnect how stages are configured, with RunConfig, and how MCMC
# is configured, with McmcConfig. Both are really the same operation, but in a way
# transpose of each other: stages operates on a struct-of-arrays data structure; and
# MCMC operates on an array-of-structs data structure. This should be unified in the
# future.


@dataclass(frozen=True)
class RunConfig:
    """Config of one stage run for one split.

    Attributes:
        split: Split name.
        n_samples: Number of distinct parameter samples.
        n_replicas: Replicas per sample; the files have
            ``n_samples * n_replicas`` rows.
        seed: Base seed.
        save_dir: Root directory of the generated files.
        dtype: Dtype of the saved ``params``, ``states``, and ``stats``.
        dry_run: Print the config and paths only, compute nothing.
        store: Array store used for reading and writing.
        block_rows: Number of rows per written block.
        n_processes: Number of processes of the ``states`` stage; with one,
            the stage runs in the calling process.
    """

    split: str
    n_samples: int
    n_replicas: int
    seed: int
    save_dir: Path
    dtype: DTypeLike = np.float32
    dry_run: bool = False
    store: ArrayStore = field(default_factory=NpyStore)
    block_rows: int = 256
    n_processes: int = 1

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
        The path; the name carries the tags of the ``params`` stage.
    """
    return _path(
        spec,
        runconfig,
        "params",
        tag=stage_tag(spec, "params"),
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
        The path; the name carries the tags of the ``states`` stage.
    """
    return _path(
        spec,
        runconfig,
        "states",
        tag=stage_tag(spec, "states"),
        split=runconfig.split,
        n_samples=runconfig.n_samples,
        n_replicas=runconfig.n_replicas,
    )


def stage_grids(spec: FactorySpec, stage: str) -> tuple[Grid, ...]:
    """Return the grids whose axis files a stage writes.

    Args:
        spec: Factory spec.
        stage: ``params`` (the grids of the prior's variables) or ``states``
            (the model's grid).

    Returns:
        The distinct grids with at least one axis, in order of appearance.

    Raises:
        ValueError: If the stage is neither ``params`` nor ``states``.
    """
    if stage == "params":
        candidates = [v.grid for v in spec.prior.parameters]
    elif stage == "states":
        candidates = [spec.model.grid]
    else:
        raise ValueError(f"stage {stage!r} writes no axis files")
    grids: list[Grid] = []
    for grid in candidates:
        if grid.axes and grid not in grids:
            grids.append(grid)
    return tuple(grids)


def axis_paths(spec: FactorySpec, runconfig: RunConfig, grid: Grid) -> dict[str, Path]:
    """Return the path of the coordinate file of every axis of a grid.

    The files are shared by all splits.

    Args:
        spec: Factory spec.
        runconfig: Run config.
        grid: Grid of the axes.

    Returns:
        Path per axis name, in axis order; each name carries only the grid tag,
        e.g. ``fhn_timesteps_g1a2b3c4d.npy``.
    """
    directory = factory_dir(runconfig.save_dir, spec)
    return {
        axis: directory
        / axis_file_name(spec.name, axis, grid.tag(), ext=runconfig.store.ext)
        for axis in grid.axis_names
    }


def stats_path(spec: FactorySpec, runconfig: RunConfig) -> Path:
    """Return the path of the ``stats`` file.

    Args:
        spec: Factory spec.
        runconfig: Run config.

    Returns:
        The path; the name carries the tags of the ``stats`` stage.
    """
    return _path(
        spec,
        runconfig,
        "stats",
        tag=stage_tag(spec, "stats"),
        split=runconfig.split,
        n_samples=runconfig.n_samples,
        n_replicas=runconfig.n_replicas,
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
        "grid": spec.model.grid.describe(),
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
    for name, setting in spec.model.settings().items():
        value = setting.default
        text = f"{value:g}" if isinstance(value, float) else str(value)
        command += f" --{name.replace('_', '-')} {shlex.quote(text)}"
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
            (``provenance.stage_spec_sha256``), of the spec of the run.
        config: Config of the current run, as written to its sidecars.
        keys: Config keys to compare.

    Returns:
        Expected value per dotted key: ``spec_sha256`` and ``config.<key>``.
    """
    return {"spec_sha256": spec_hash, **{f"config.{k}": config[k] for k in keys}}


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


def _sidecar_config(
    spec: FactorySpec, runconfig: RunConfig, stage: str
) -> dict[str, Any]:
    """Return the sidecar config of a per-split file of a stage.

    Args:
        spec: Factory spec.
        runconfig: Run config.
        stage: Stage that writes the file.

    Returns:
        The split config plus ``components``, the records of the stage's
        components (``provenance.stage_records``).
    """
    return {
        **_sidecar_split_config(runconfig),
        "components": stage_records(spec, stage),
    }


def _write_axis_files(
    spec: FactorySpec,
    runconfig: RunConfig,
    grid: Grid,
    prov: Provenance,
    stage: str,
    duration_s: float,
) -> None:
    """Write the coordinate file of every axis of a grid, with its sidecar.

    The files are shared by all splits; their sidecars have no split data and
    record the grid as ``config.grid``.

    Args:
        spec: Factory spec.
        runconfig: Run config.
        grid: Grid of the axes.
        prov: Provenance of the current run.
        stage: Stage that writes the files.
        duration_s: Duration to record.
    """
    for axis, axis_path in axis_paths(spec, runconfig, grid).items():
        points = grid.points(axis)
        with writing(
            runconfig.store, axis_path, points.shape, np.float64
        ) as axis_writer:
            axis_writer.write(slice(0, points.shape[0]), points)
        prov.sidecar(
            axis_writer.info,
            store_format=runconfig.store.format,
            stage=stage,
            columns=(),
            summary=None,
            inputs=(),
            config={"grid": grid.record()},
            seed=None,
            shared=True,
            duration_s=duration_s,
        )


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
    """Draw the sampled params of a split and save them in the ``params`` file.

    The ``n_samples`` distinct rows come from one generator per split and do not
    depend on ``n_replicas``. Each row is repeated ``n_replicas`` times in
    contiguous rows, without shuffling.

    Args:
        spec: Factory spec.
        runconfig: Run config.

    The coordinate files of the axes of the prior's grids are written too.

    Returns:
        The path of the ``params`` file.

    Raises:
        ValueError: If the prior returns an array of the wrong shape.
    """
    stage_desc = f"{spec.name} {runconfig.split} params"

    out_path = params_path(spec, runconfig)
    grids = stage_grids(spec, "params")
    axis_out = [p for g in grids for p in axis_paths(spec, runconfig, g).values()]
    inputs: list[Path] = []
    if (
        isinstance(spec.prior, LoadedParams)
        and runconfig.split in spec.prior.param_files
    ):
        inputs.append(spec.prior.param_files[runconfig.split])
    _print_config(spec, runconfig, "params", inputs, [out_path, *axis_out])
    if runconfig.dry_run:
        return out_path
    prov = Provenance.start(spec)

    rng = rng_for(runconfig.seed, runconfig.split, PARAMS_STAGE)
    prior = spec.prior
    accept = spec.accept

    with tqdm(total=runconfig.n_samples, desc=stage_desc) as bar:
        if accept is None:
            sampled_params = prior.sample(runconfig.n_samples, rng, runconfig.split)
            bar.update(runconfig.n_samples)
        else:

            def accept_with_bar_update(rows: np.ndarray) -> np.ndarray:
                """Return the acceptance mask of the completed rows and count them."""
                mask = np.asarray(accept(spec.complete_params(rows)), dtype=bool)
                bar.update(int(mask.sum()))
                return mask

            sampled_params = rejection_sample(
                lambda n: prior.sample(n, rng, runconfig.split),
                accept_with_bar_update,
                runconfig.n_samples,
            )

    variable_layout = prior.variable_layout
    expected = (runconfig.n_samples, variable_layout.flat_size)
    if sampled_params.shape != expected:
        raise ValueError(
            f"factory {spec.name!r}: prior returned shape {sampled_params.shape}, "
            f"expected {expected}"
        )
    out = np.repeat(sampled_params, runconfig.n_replicas, axis=0).astype(
        runconfig.dtype
    )

    sidecar_config = _sidecar_config(spec, runconfig, "params")
    sources: list[dict[str, str]] = []
    if isinstance(prior, LoadedParams):
        # record the loaded file, the only input of this stage
        loaded = prior.param_files[runconfig.split].resolve()
        entry = {"file": str(loaded), "sha256": sha256_file(loaded)}
        sidecar_config["loaded_param_file"] = entry
        sources.append(entry)

    acc = SummaryAccumulator(variable_layout)
    with writing(
        runconfig.store, out_path, out.shape, runconfig.dtype, summary=acc
    ) as writer:
        writer.write(slice(0, out.shape[0]), out)
    prov.sidecar(
        writer.info,
        store_format=runconfig.store.format,
        stage="params",
        columns=variable_layout.variables,
        summary=acc.result(),
        inputs=sources,
        config=sidecar_config,
        seed=_seed_info(runconfig, PARAMS_STAGE, "per-split: [base, split_key, stage]"),
    )
    duration_s = prov.elapsed()
    for grid in grids:
        _write_axis_files(spec, runconfig, grid, prov, "params", duration_s)
    return out_path


def _try_simulate(
    model: Model, task: tuple[np.ndarray, np.random.Generator]
) -> np.ndarray | None:
    """Simulate one trajectory, in a worker or in the calling process.

    Args:
        model: Forward model.
        task: Full parameter row and the random generator of the row.

    Returns:
        The trajectory, or ``None`` if the model raised ``SimulationError``.
    """
    params, rng = task
    try:
        return np.asarray(model.simulate(params, rng))
    except SimulationError:
        return None


def generate_states(spec: FactorySpec, runconfig: RunConfig) -> Path:
    """Simulate one trajectory per parameter row and save the states.

    Row ``i`` is sample ``i // n_replicas``, replica ``i % n_replicas``, with its
    own random generator, so neither the block size nor the process count
    changes the output. With ``runconfig.n_processes > 1``, the trajectories are
    solved in a pool of spawned worker processes, so the model must pickle;
    the calling process casts, checks, and writes them in row order. Failed rows
    (``SimulationError`` or a non-finite trajectory) are collected; if any, the
    partial file is deleted and an error lists them.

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
        SimulationError: If any trajectory failed or is not finite.
    """
    stage_desc = f"{spec.name} {runconfig.split} states"

    in_path = params_path(spec, runconfig)
    out_path = states_path(spec, runconfig)
    grids = stage_grids(spec, "states")
    axis_out = [p for g in grids for p in axis_paths(spec, runconfig, g).values()]
    _print_config(spec, runconfig, "states", [in_path], [out_path, *axis_out])
    if runconfig.dry_run:
        return out_path
    prov = Provenance.start(spec)
    sidecar_config = _sidecar_config(spec, runconfig, "states")

    sampled_params = _open_input(
        spec, runconfig, in_path, "params", n_rows=runconfig.n_rows
    )
    params_sidecar = _checked_input(
        spec,
        runconfig,
        in_path,
        "params",
        _expected(prov.spec_hashes["params"], sidecar_config, ("seed", "n_replicas")),
        prov,
    )
    params_input = _input_entry(in_path, params_sidecar)
    flat_size = spec.prior.variable_layout.flat_size
    if sampled_params.ndim != 2 or sampled_params.shape[1] != flat_size:
        raise ValueError(
            f"params file {in_path} has shape {sampled_params.shape}, expected "
            f"({runconfig.n_rows}, {flat_size})"
        )
    params = spec.complete_params(sampled_params)
    grid = spec.model.grid
    n_rows = runconfig.n_rows
    n_state_vars = len(spec.model.states)
    # the model returns (n_state_vars, *grid.shape), the file holds flat points
    model_shape = (n_state_vars, *grid.shape)
    state_shape = (n_state_vars, grid.n_points)
    block = np.empty(
        (min(runconfig.block_rows, n_rows), *state_shape), dtype=runconfig.dtype
    )
    failed: list[int] = []
    columns = spec.model.states
    acc = SummaryAccumulator(VariableLayout(columns))

    rngs = (
        rng_for(
            runconfig.seed,
            runconfig.split,
            STATES_STAGE,
            *divmod(i_glo, runconfig.n_replicas),
        )
        for i_glo in range(n_rows)
    )
    tasks = zip(params, rngs)
    simulate = partial(_try_simulate, spec.model)

    with (
        writing(
            runconfig.store,
            out_path,
            (n_rows, *state_shape),
            runconfig.dtype,
            summary=acc,
        ) as writer,
        tqdm(total=n_rows, desc=stage_desc) as bar,
        process_pool(runconfig.n_processes) as pool,
    ):
        states = pool.imap(simulate, tasks) if pool else map(simulate, tasks)
        for start_glo in range(0, n_rows, runconfig.block_rows):
            stop_glo = min(start_glo + runconfig.block_rows, n_rows)
            for i_glo in range(start_glo, stop_glo):
                i_loc = i_glo - start_glo
                state = next(states)
                if state is None:
                    failed.append(i_glo)
                    block[i_loc] = np.nan
                    bar.set_postfix(failed=len(failed), refresh=False)
                    bar.update(1)
                    continue
                # check before the reshape, so it cannot hide a wrong shape
                if state.shape != model_shape:
                    raise ValueError(
                        f"factory {spec.name!r}: simulate returned shape "
                        f"{state.shape} for row {i_glo}, expected {model_shape}"
                    )
                # check after the cast, so overflow to inf also counts
                with np.errstate(over="ignore", invalid="ignore"):
                    block[i_loc] = state.reshape(state_shape)
                if not np.isfinite(block[i_loc]).all():
                    failed.append(i_glo)
                bar.set_postfix(failed=len(failed), refresh=False)
                bar.update(1)
            writer.write(slice(start_glo, stop_glo), block[: stop_glo - start_glo])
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
        columns=columns,
        summary=acc.result(),
        inputs=[params_input],
        config=sidecar_config,
        seed=_seed_info(
            runconfig,
            STATES_STAGE,
            "per-sample: [base, split_key, stage, sample, replica]",
        ),
        duration_s=duration_s,
    )
    for axis_grid in grids:
        _write_axis_files(spec, runconfig, axis_grid, prov, "states", duration_s)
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
        FileNotFoundError: If the ``states`` file or an axis file is missing.
        ProvenanceError: If an input sidecar is missing, an input changed after
            it was written, or a recorded field differs from this run: the
            ``states`` spec hash, seed, and ``n_replicas`` for ``states``;
            only the grid for an axis file.
        ValueError: If an axis file or a statistics vector has the wrong shape.
    """
    stage_desc = f"{spec.name} {runconfig.split} stats"

    if spec.statistics is None:
        print(f"{stage_desc}: skipped, factory {spec.name} has no statistics")
        return None

    statistics = spec.statistics
    grid = spec.model.grid
    states_in = states_path(spec, runconfig)
    axis_in = axis_paths(spec, runconfig, grid)
    out_path = stats_path(spec, runconfig)
    _print_config(spec, runconfig, "stats", [states_in, *axis_in.values()], [out_path])
    if runconfig.dry_run:
        return out_path
    prov = Provenance.start(spec)
    sidecar_config = _sidecar_config(spec, runconfig, "stats")

    states = _open_input(
        spec, runconfig, states_in, "states", n_rows=runconfig.n_rows, mmap=True
    )
    states_sidecar = _checked_input(
        spec,
        runconfig,
        states_in,
        "states",
        _expected(prov.spec_hashes["states"], sidecar_config, ("seed", "n_replicas")),
        prov,
    )
    states_input = _input_entry(states_in, states_sidecar)
    # check each axis file by its sidecar and shape; the sha256 ties its values
    # to the recorded grid
    axis_inputs: list[dict[str, str]] = []
    for (axis, axis_path), size in zip(axis_in.items(), grid.shape, strict=True):
        points = _open_input(spec, runconfig, axis_path, "states")
        axis_sidecar = _checked_input(
            spec,
            runconfig,
            axis_path,
            "states",
            {"config.grid": grid.record()},
            prov,
        )
        axis_inputs.append(_input_entry(axis_path, axis_sidecar))
        if points.shape != (size,):
            raise ValueError(
                f"axis file {axis_path} of axis {axis!r} has shape {points.shape}, "
                f"expected ({size},)"
            )
    model_shape = (len(spec.model.states), *grid.shape)
    n_rows = runconfig.n_rows
    stats_shape = (statistics.n_stats,)
    block = np.empty(
        (min(runconfig.block_rows, n_rows), *stats_shape), dtype=runconfig.dtype
    )
    columns = statistics.variables
    acc = SummaryAccumulator(VariableLayout(columns))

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
                    statistics.summarize(states[i].reshape(model_shape), grid),
                    dtype=np.float64,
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
        columns=columns,
        summary=acc.result(),
        inputs=[states_input, *axis_inputs],
        config=sidecar_config,
        seed=None,
    )
    return out_path
