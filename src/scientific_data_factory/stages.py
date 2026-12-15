# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Shared pipeline stages: parameters, states, and statistics.

Each stage reads only the spec, the split, the execution options, and the
files on disk. It prints the resolved config and the exact input and output
paths, then returns early on a dry run. Every output is named after its spec
view (`FactorySpec.view`), and every input is checked against the view the
current spec expects.
"""

import dataclasses
import shlex
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from scientific_data_factory.factory import FactorySpec, SpecView, axis_view
from scientific_data_factory.grids import Grid
from scientific_data_factory.io import (
    ArrayStore,
    NpyStore,
    factory_dir,
    sha256_file,
    writing,
)
from scientific_data_factory.models import Model
from scientific_data_factory.naming import file_name
from scientific_data_factory.ode import SimulationError
from scientific_data_factory.pool import process_pool
from scientific_data_factory.priors import LoadedPriorParams, rejection_sample
from scientific_data_factory.seeding import PARAMS_STAGE, STATES_STAGE, rng_for
from scientific_data_factory.sidecar import (
    Activity,
    ProvenanceError,
    check_input,
    read_sidecar,
    sidecar_path,
    warn_git_state,
    write_sidecar,
)
from scientific_data_factory.summary import SummaryAccumulator
from scientific_data_factory.variables import VariableLayout

_RULE_WIDTH = 60


# TODO: There is a disconnect how stages are configured, with the spec and
# ExecOptions, and how MCMC is configured, with McmcConfig. Both are really the same
# operation, but in a way transpose of each other: stages operates on a
# struct-of-arrays data structure; and MCMC operates on an array-of-structs data
# structure. This should be unified in the future.


@dataclass(frozen=True)
class ExecOptions:
    """Options of how a stage runs; none of them changes the data.

    Attributes:
        save_dir: Root directory of the generated files.
        store: Array store used for reading and writing.
        block_rows: Number of rows per written block.
        n_processes: Number of processes of the `states` stage; with one,
            the stage runs in the calling process.
        dry_run: Print the config and paths only, compute nothing.
    """

    save_dir: Path
    store: ArrayStore = field(default_factory=NpyStore)
    block_rows: int = 256
    n_processes: int = 1
    dry_run: bool = False

    def __post_init__(self) -> None:
        """Validate the options.

        Raises:
            ValueError: If a count is below 1.
        """
        if self.block_rows < 1:
            raise ValueError(f"block_rows must be at least 1, got {self.block_rows}")
        if self.n_processes < 1:
            raise ValueError(f"n_processes must be at least 1, got {self.n_processes}")


def n_rows(spec: FactorySpec, split: str) -> int:
    """Return the number of rows of every per-row array of a split.

    Args:
        spec: Factory spec.
        split: Split name.

    Returns:
        `spec.splits[split] * spec.n_replicas`.

    Raises:
        ValueError: If the split is not in the spec's splits.
    """
    if split not in spec.splits:
        raise ValueError(
            f"factory {spec.name!r}: split {split!r} is not in the splits "
            f"{sorted(spec.splits)}"
        )
    return spec.splits[split] * spec.n_replicas


def view_path(
    spec: FactorySpec, view: SpecView, datatype: str, options: ExecOptions, ext: str
) -> Path:
    """Return the path of a file in the factory directory, named after its view.

    Args:
        spec: Factory spec.
        view: Spec view of the file.
        datatype: Datatype of the file, or the axis name of a coordinate file.
        options: Execution options; give `save_dir`.
        ext: File extension without the dot.

    Returns:
        The path `{save_dir}/{name}/{file name}`.
    """
    name = file_name(spec.name, datatype, tag=view.tag(), sha256=view.sha256(), ext=ext)
    return factory_dir(options.save_dir, spec) / name


def prior_params_path(spec: FactorySpec, split: str, options: ExecOptions) -> Path:
    """Return the path of the `prior_params` file, the output of the `params` stage.

    Args:
        spec: Factory spec.
        split: Split name.
        options: Execution options.

    Returns:
        The path, named after the `params` view of the split.
    """
    view = spec.view("params", split)
    return view_path(spec, view, "prior_params", options, options.store.ext)


def states_path(spec: FactorySpec, split: str, options: ExecOptions) -> Path:
    """Return the path of the `states` file.

    Args:
        spec: Factory spec.
        split: Split name.
        options: Execution options.

    Returns:
        The path, named after the `states` view of the split.
    """
    view = spec.view("states", split)
    return view_path(spec, view, "states", options, options.store.ext)


def stats_path(spec: FactorySpec, split: str, options: ExecOptions) -> Path:
    """Return the path of the `stats` file.

    Args:
        spec: Factory spec.
        split: Split name.
        options: Execution options.

    Returns:
        The path, named after the `stats` view of the split.
    """
    view = spec.view("stats", split)
    return view_path(spec, view, "stats", options, options.store.ext)


def stage_grids(spec: FactorySpec, stage: str) -> tuple[Grid, ...]:
    """Return the grids whose axis files a stage writes.

    Args:
        spec: Factory spec.
        stage: `params` (the grids of the prior's variables) or `states`
            (the model's grid).

    Returns:
        The distinct grids with at least one axis, in order of appearance.

    Raises:
        ValueError: If the stage is neither `params` nor `states`.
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


def axis_paths(spec: FactorySpec, grid: Grid, options: ExecOptions) -> dict[str, Path]:
    """Return the path of the coordinate file of every axis of a grid.

    The files are shared by all splits and named after the grid's view.

    Args:
        spec: Factory spec.
        grid: Grid of the axes.
        options: Execution options.

    Returns:
        Path per axis name, in axis order, e.g. `fhn_timesteps_8d4e389d.npy`.
    """
    view = axis_view(grid)
    return {
        axis: view_path(spec, view, axis, options, options.store.ext)
        for axis in grid.axis_names
    }


def _print_config(
    spec: FactorySpec,
    split: str,
    options: ExecOptions,
    stage: str,
    inputs: list[Path],
    outputs: list[Path],
) -> None:
    """Print the resolved config, the input and output paths, and the dry run.

    Args:
        spec: Factory spec.
        split: Split name.
        options: Execution options.
        stage: Stage name.
        inputs: Paths read by the stage.
        outputs: Paths written by the stage.
    """
    config = {
        "factory": spec.name,
        "split": split,
        "stage": stage,
        "n_samples": spec.splits[split],
        "n_replicas": spec.n_replicas,
        "rows": n_rows(spec, split),
        "grid": spec.model.grid.describe(),
        "seed": spec.seed,
        "dtype": spec.dtype,
        "save_dir": options.save_dir,
        "format": options.store.format,
    }
    if stage == "states":
        config["n_processes"] = options.n_processes
    _print_block(
        f"{spec.name} - {split} - {stage}", config, inputs, outputs, options.dry_run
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
        title: Banner text, centered in a rule of `=`.
        config: Value per config key, one `key: value` line each.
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


def _create_command(
    spec: FactorySpec, split: str, options: ExecOptions, stage: str
) -> str:
    """Return the command that creates the input of a stage.

    Args:
        spec: Factory spec.
        split: Split name.
        options: Execution options.
        stage: Stage that creates the missing file, `params`, `states`, or
            `stats`.

    Returns:
        The `data-factory` command line, with every setting of the spec.
    """
    command = f"data-factory {spec.name} {stage} --split {split}"
    command += f" --save-dir {shlex.quote(str(options.save_dir))}"
    for name, setting in spec.settings().items():
        value = setting.default
        text = f"{value:g}" if isinstance(value, float) else str(value)
        command += f" --{name.replace('_', '-')} {shlex.quote(text)}"
    prior = spec.prior
    if (
        stage == "params"
        and isinstance(prior, LoadedPriorParams)
        and split in prior.param_files
    ):
        command += f" --load-params {shlex.quote(str(prior.param_files[split]))}"
    return command


def _open_input(
    spec: FactorySpec,
    split: str,
    options: ExecOptions,
    path: Path,
    stage: str,
    *,
    n_rows: int | None = None,
    mmap: bool = False,
) -> np.ndarray:
    """Open an input array and name the creating command if it is missing.

    Args:
        spec: Factory spec.
        split: Split name.
        options: Execution options.
        path: Path of the input.
        stage: Stage that creates the input.
        n_rows: Expected number of rows; not checked if `None`.
        mmap: Open as a read-only memory map.

    Returns:
        The array.

    Raises:
        FileNotFoundError: If the input does not exist; the message names the
            command that creates it.
    """
    try:
        return options.store.open(path, n_rows=n_rows, mmap=mmap)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"{exc}; create it with: {_create_command(spec, split, options, stage)}"
        ) from exc


def _checked_input(
    spec: FactorySpec,
    split: str,
    options: ExecOptions,
    path: Path,
    stage: str,
    view: SpecView,
    activity: Activity,
) -> dict[str, Any]:
    """Read an input's sidecar, check it, and warn on another git state.

    Args:
        spec: Factory spec.
        split: Split name of the creating command.
        options: Execution options.
        path: Path of the input array.
        stage: Stage that creates the input.
        view: Spec view of the input under the current spec.
        activity: Activity of the current run.

    Returns:
        The checked sidecar.

    Raises:
        ProvenanceError: If the sidecar is missing (the message names the
            command that regenerates the input), the file changed, or its spec
            view differs from `view`.
    """
    try:
        sidecar = read_sidecar(path)
    except FileNotFoundError as exc:
        raise ProvenanceError(
            f"no sidecar {sidecar_path(path)}; regenerate the input with: "
            f"{_create_command(spec, split, options, stage)}"
        ) from exc
    check_input(path, sidecar, view)
    warn_git_state(path, sidecar, activity.software)
    return sidecar


def _input_entry(path: Path, sidecar: Mapping[str, Any]) -> dict[str, str]:
    """Return the input entry of a checked input.

    Args:
        path: Path of the input array.
        sidecar: Its sidecar.

    Returns:
        `{"file": name, "sha256": sha256}`.
    """
    return {"file": path.name, "sha256": sidecar["artifact"]["sha256"]}


def _write_axis_files(
    spec: FactorySpec, grid: Grid, options: ExecOptions, activity: Activity
) -> None:
    """Write the coordinate file of every axis of a grid, with its sidecar.

    The files are shared by all splits; their sidecars have the grid's view
    and an activity without seed and inputs.

    Args:
        spec: Factory spec.
        grid: Grid of the axes.
        options: Execution options.
        activity: Activity of the file, from `Activity.finish` without inputs.
    """
    for axis, axis_path in axis_paths(spec, grid, options).items():
        points = grid.points(axis)
        with writing(options.store, axis_path, points.shape, np.float64) as writer:
            writer.write(slice(0, points.shape[0]), points)
        write_sidecar(writer.info, activity, axis_view(grid))


def _seed_info(spec: FactorySpec, split: str, stage: int, rule: str) -> dict[str, Any]:
    """Return the seed description of a generator.

    Args:
        spec: Factory spec.
        split: Split name.
        stage: Stage number of the generator.
        rule: Rule of the generator key.

    Returns:
        Dict with `base`, `split_key`, `stage`, and `rule`.
    """
    return {
        "base": spec.seed,
        "split_key": zlib.crc32(split.encode()),
        "stage": stage,
        "rule": rule,
    }


def generate_params(spec: FactorySpec, split: str, options: ExecOptions) -> Path:
    """Draw the prior params of a split and save them in the `prior_params` file.

    The `n_samples` distinct rows come from one generator per split and do not
    depend on `n_replicas`. Each row is repeated `n_replicas` times in
    contiguous rows, without shuffling. A loaded parameter file is recorded
    with its sha256 in the inputs of the sidecar's activity.

    The coordinate files of the axes of the prior's grids are written too.

    Args:
        spec: Factory spec.
        split: Split name.
        options: Execution options.

    Returns:
        The path of the `prior_params` file.

    Raises:
        ValueError: If the prior returns an array of the wrong shape.
    """
    stage_desc = f"{spec.name} {split} params"
    out_path = prior_params_path(spec, split, options)
    n_samples = spec.splits[split]

    grids = stage_grids(spec, "params")
    axis_out = [p for g in grids for p in axis_paths(spec, g, options).values()]
    prior = spec.prior
    loaded = isinstance(prior, LoadedPriorParams) and split in prior.param_files
    inputs: list[Path] = [prior.param_files[split]] if loaded else []
    _print_config(spec, split, options, "params", inputs, [out_path, *axis_out])
    if options.dry_run:
        return out_path
    activity = Activity.start("params")

    rng = rng_for(spec.seed, split, PARAMS_STAGE)
    accept = spec.accept

    with tqdm(total=n_samples, desc=stage_desc) as bar:
        if accept is None:
            prior_params = prior.sample(n_samples, rng, split)
            bar.update(n_samples)
        else:

            def accept_with_bar_update(rows: np.ndarray) -> np.ndarray:
                """Return the acceptance mask of the mapped rows and count them."""
                mask = np.asarray(accept(spec.map_to_model_params(rows)), dtype=bool)
                bar.update(int(mask.sum()))
                return mask

            prior_params = rejection_sample(
                lambda n: prior.sample(n, rng, split),
                accept_with_bar_update,
                n_samples,
            )

    variable_layout = prior.variable_layout
    expected = (n_samples, variable_layout.flat_size)
    if prior_params.shape != expected:
        raise ValueError(
            f"factory {spec.name!r}: prior returned shape {prior_params.shape}, "
            f"expected {expected}"
        )
    dtype = np.dtype(spec.dtype)
    out = np.repeat(prior_params, spec.n_replicas, axis=0).astype(dtype)

    # record the loaded file, the only input of this stage
    sources: list[dict[str, str]] = []
    if isinstance(prior, LoadedPriorParams):
        loaded_path = prior.param_files[split].resolve()
        sources.append({"file": str(loaded_path), "sha256": sha256_file(loaded_path)})

    acc = SummaryAccumulator(variable_layout)
    with writing(options.store, out_path, out.shape, dtype, summary=acc) as writer:
        writer.write(slice(0, out.shape[0]), out)
    info = dataclasses.replace(
        writer.info, columns=variable_layout.variables, summary=acc.result()
    )
    finished = activity.finish(
        seed=_seed_info(
            spec, split, PARAMS_STAGE, "per-split: [base, split_key, stage]"
        ),
        inputs=sources,
    )
    write_sidecar(info, finished, spec.view("params", split))
    shared = activity.finish(duration_s=finished.duration_s)
    for grid in grids:
        _write_axis_files(spec, grid, options, shared)
    return out_path


def _try_simulate(
    model: Model, task: tuple[np.ndarray, np.random.Generator]
) -> np.ndarray | None:
    """Simulate one trajectory, in a worker or in the calling process.

    Args:
        model: Forward model.
        task: Full parameter row and the random generator of the row.

    Returns:
        The trajectory, or `None` if the model raised `SimulationError`.
    """
    model_params, rng = task
    try:
        return np.asarray(model.simulate(model_params, rng))
    except SimulationError:
        return None


def generate_states(spec: FactorySpec, split: str, options: ExecOptions) -> Path:
    """Simulate one trajectory per parameter row and save the states.

    Row `i` is sample `i // n_replicas`, replica `i % n_replicas`, with its
    own random generator, so neither the block size nor the process count
    changes the output. With `options.n_processes > 1`, the trajectories are
    solved in a pool of spawned worker processes, so the model must pickle;
    the calling process casts, checks, and writes them in row order. Failed rows
    (`SimulationError` or a non-finite trajectory) are collected; if any, the
    partial file is deleted and an error lists them.

    Args:
        spec: Factory spec.
        split: Split name.
        options: Execution options.

    Returns:
        The path of the `states` file.

    Raises:
        FileNotFoundError: If the `prior_params` file is missing.
        ProvenanceError: If the `prior_params` sidecar is missing, the file changed
            after it was written, or its spec view differs from the `params`
            view of this run.
        ValueError: If the `prior_params` file or a trajectory has the wrong shape.
        SimulationError: If any trajectory failed or is not finite.
    """
    stage_desc = f"{spec.name} {split} states"
    rows = n_rows(spec, split)

    in_path = prior_params_path(spec, split, options)
    out_path = states_path(spec, split, options)
    grids = stage_grids(spec, "states")
    axis_out = [p for g in grids for p in axis_paths(spec, g, options).values()]
    _print_config(spec, split, options, "states", [in_path], [out_path, *axis_out])
    if options.dry_run:
        return out_path
    activity = Activity.start("states")

    prior_params = _open_input(spec, split, options, in_path, "params", n_rows=rows)
    params_sidecar = _checked_input(
        spec, split, options, in_path, "params", spec.view("params", split), activity
    )
    params_input = _input_entry(in_path, params_sidecar)
    flat_size = spec.prior.variable_layout.flat_size
    if prior_params.ndim != 2 or prior_params.shape[1] != flat_size:
        raise ValueError(
            f"prior_params file {in_path} has shape {prior_params.shape}, expected "
            f"({rows}, {flat_size})"
        )
    model_params = spec.map_to_model_params(prior_params)
    grid = spec.model.grid
    n_state_vars = len(spec.model.states)
    # the model returns (n_state_vars, *grid.shape), the file holds flat points
    model_shape = (n_state_vars, *grid.shape)
    state_shape = (n_state_vars, grid.n_points)
    dtype = np.dtype(spec.dtype)
    block = np.empty((min(options.block_rows, rows), *state_shape), dtype=dtype)
    failed: list[int] = []
    columns = spec.model.states
    acc = SummaryAccumulator(VariableLayout(columns))

    rngs = (
        rng_for(spec.seed, split, STATES_STAGE, *divmod(i_glo, spec.n_replicas))
        for i_glo in range(rows)
    )
    tasks = zip(model_params, rngs)
    simulate = partial(_try_simulate, spec.model)

    with (
        writing(
            options.store, out_path, (rows, *state_shape), dtype, summary=acc
        ) as writer,
        tqdm(total=rows, desc=stage_desc) as bar,
        process_pool(options.n_processes) as pool,
    ):
        states = pool.imap(simulate, tasks) if pool else map(simulate, tasks)
        for start_glo in range(0, rows, options.block_rows):
            stop_glo = min(start_glo + options.block_rows, rows)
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
                f"{len(failed)} of {rows} trajectories failed (SimulationError or "
                f"non-finite); first rows: {failed[:20]}"
            )

    info = dataclasses.replace(writer.info, columns=columns, summary=acc.result())
    finished = activity.finish(
        seed=_seed_info(
            spec,
            split,
            STATES_STAGE,
            "per-sample: [base, split_key, stage, sample, replica]",
        ),
        inputs=[params_input],
    )
    write_sidecar(info, finished, spec.view("states", split))
    shared = activity.finish(duration_s=finished.duration_s)
    for axis_grid in grids:
        _write_axis_files(spec, axis_grid, options, shared)
    return out_path


def generate_stats(spec: FactorySpec, split: str, options: ExecOptions) -> Path | None:
    """Compute the statistics of every trajectory and save them.

    `NaN` statistics are allowed.

    Args:
        spec: Factory spec.
        split: Split name.
        options: Execution options.

    Returns:
        The path of the `stats` file, or `None` if the factory has no
        statistics.

    Raises:
        FileNotFoundError: If the `states` file or an axis file is missing.
        ProvenanceError: If an input sidecar is missing, an input changed after
            it was written, or its spec view differs from this run: the
            `states` view of the split for `states`, the grid's view for an
            axis file.
        ValueError: If an axis file or a statistics vector has the wrong shape.
    """
    stage_desc = f"{spec.name} {split} stats"

    if spec.statistics is None:
        print(f"{stage_desc}: skipped, factory {spec.name} has no statistics")
        return None

    statistics = spec.statistics
    grid = spec.model.grid
    rows = n_rows(spec, split)
    states_in = states_path(spec, split, options)
    axis_in = axis_paths(spec, grid, options)
    out_path = stats_path(spec, split, options)
    _print_config(
        spec, split, options, "stats", [states_in, *axis_in.values()], [out_path]
    )
    if options.dry_run:
        return out_path
    activity = Activity.start("stats")

    states = _open_input(
        spec, split, options, states_in, "states", n_rows=rows, mmap=True
    )
    states_sidecar = _checked_input(
        spec, split, options, states_in, "states", spec.view("states", split), activity
    )
    states_input = _input_entry(states_in, states_sidecar)
    # check each axis file by its sidecar and shape; the sha256 ties its values
    # to the recorded grid
    axis_inputs: list[dict[str, str]] = []
    for (axis, axis_path), size in zip(axis_in.items(), grid.shape, strict=True):
        points = _open_input(spec, split, options, axis_path, "states")
        axis_sidecar = _checked_input(
            spec, split, options, axis_path, "states", axis_view(grid), activity
        )
        axis_inputs.append(_input_entry(axis_path, axis_sidecar))
        if points.shape != (size,):
            raise ValueError(
                f"axis file {axis_path} of axis {axis!r} has shape {points.shape}, "
                f"expected ({size},)"
            )
    model_shape = (len(spec.model.states), *grid.shape)
    stats_shape = (statistics.n_stats,)
    dtype = np.dtype(spec.dtype)
    block = np.empty((min(options.block_rows, rows), *stats_shape), dtype=dtype)
    columns = statistics.variables
    acc = SummaryAccumulator(VariableLayout(columns))

    with (
        writing(
            options.store, out_path, (rows, *stats_shape), dtype, summary=acc
        ) as writer,
        tqdm(total=rows, desc=stage_desc) as bar,
    ):
        for start in range(0, rows, options.block_rows):
            stop = min(start + options.block_rows, rows)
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
    info = dataclasses.replace(writer.info, columns=columns, summary=acc.result())
    finished = activity.finish(inputs=[states_input, *axis_inputs])
    write_sidecar(info, finished, spec.view("stats", split))
    return out_path
