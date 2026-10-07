"""Shared pipeline stages: parameters, states, and statistics.

Each stage reads only the spec, the run config, and the files on disk. It
prints the resolved config and the exact input and output paths, then returns
early on a dry run.
"""

import shlex
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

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
from scientific_data_factory.prior import LoadedParams, rejection_sample
from scientific_data_factory.provenance import software_info, stage_spec_hashes
from scientific_data_factory.seeding import PARAMS_STAGE, STATES_STAGE, rng_for
from scientific_data_factory.sidecar import (
    ProvenanceError,
    check_input,
    read_sidecar,
    sidecar_path,
    warn_git_state,
    write_sidecar,
)
from scientific_data_factory.spec import (
    FactorySpec,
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


@dataclass(frozen=True)
class _Provenance:
    """Provenance of one stage run, shared by its input checks and sidecars.

    Attributes:
        started: UTC start time, ``YYYY-MM-DDTHH:MM:SSZ``.
        t0: ``time.perf_counter()`` at the start.
        spec_hashes: Per-stage hashes of the spec as defined in code.
        software: Git state and software versions of the current run.
    """

    started: str
    t0: float
    spec_hashes: Mapping[str, str]
    software: dict[str, Any]

    @classmethod
    def start(cls, spec: FactorySpec, runconfig: RunConfig) -> Self:
        """Record the start of a stage run.

        Args:
            spec: Factory spec.
            runconfig: Run config; its ``spec_hashes``, if set, are used instead of
                hashing ``spec``.

        Returns:
            The provenance of the run.
        """
        return cls(
            started=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            t0=time.perf_counter(),
            spec_hashes=(
                dict(runconfig.spec_hashes)
                if runconfig.spec_hashes is not None
                else stage_spec_hashes(spec)
            ),
            software=software_info(),
        )

    def elapsed(self) -> float:
        """Return the seconds since the start, rounded to milliseconds.

        Returns:
            The duration.
        """
        return round(time.perf_counter() - self.t0, 3)

    def sidecar(
        self,
        info: ArrayInfo,
        runconfig: RunConfig,
        *,
        stage: str,
        columns: Sequence[str],
        summary: Mapping[str, Any] | None,
        inputs: Sequence[Mapping[str, str]],
        config: Mapping[str, Any],
        seed: Mapping[str, Any] | None,
        shared: bool = False,
        duration_s: float | None = None,
    ) -> Path:
        """Write the sidecar of a finished array with this run's provenance.

        The sidecar's ``spec_sha256`` is the spec hash of ``stage``.

        Args:
            info: Description of the finished array, with its sha256.
            runconfig: Run config.
            stage: Stage that wrote the array.
            columns: Column names of the array.
            summary: Dataset summary, ``None`` if there is none.
            inputs: File name and sha256 of every input.
            config: Config the array depends on.
            seed: Seed description of the generator; ``None`` if none is used.
            shared: The file is shared by all splits.
            duration_s: Duration to record; ``None`` means the time elapsed now.

        Returns:
            The path of the sidecar.
        """
        return write_sidecar(
            info,
            stage=stage,
            columns=columns,
            summary=summary,
            inputs=inputs,
            runconfig=runconfig,
            config=config,
            seed=seed,
            spec_sha256=self.spec_hashes[stage],
            software=self.software,
            started=self.started,
            duration_s=self.elapsed() if duration_s is None else duration_s,
            shared=shared,
        )


def _checked_input(
    spec: FactorySpec,
    runconfig: RunConfig,
    path: Path,
    stage: str,
    expected: Mapping[str, Any],
    prov: _Provenance,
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
    prov = _Provenance.start(spec, runconfig)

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
        runconfig,
        stage="params",
        columns=prior.names,
        summary=acc.result(prior.names),
        inputs=sources,
        config=sidecar_config,
        seed=_seed_info(runconfig, PARAMS_STAGE, "per-split: [base, split_key, stage]"),
    )
    return out_path


def generate_states(spec: FactorySpec, runconfig: RunConfig) -> Path:
    """Simulate one trajectory per parameter row and save the states.

    Row ``i`` is sample ``i // n_replicas``, replica ``i % n_replicas``, with its
    own random generator, so the block size does not change the output. Failed
    rows (``SimulationError`` or a non-finite trajectory) are collected; if any,
    the partial file is deleted and an error lists them.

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
    ts_path = timesteps_path(spec, runconfig)
    _print_config(spec, runconfig, "states", [in_path], [out_path, ts_path])
    if runconfig.dry_run:
        return out_path
    prov = _Provenance.start(spec, runconfig)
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
    block = np.empty(
        (min(runconfig.block_rows, n_rows), *state_shape), dtype=runconfig.dtype
    )
    failed: list[int] = []
    acc = SummaryAccumulator(len(spec.model.state_names), (0, 2))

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
        for start in range(0, n_rows, runconfig.block_rows):
            stop = min(start + runconfig.block_rows, n_rows)
            for i in range(start, stop):
                j, k = divmod(i, runconfig.n_replicas)
                rng = rng_for(runconfig.seed, runconfig.split, STATES_STAGE, j, k)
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

    duration_s = prov.elapsed()
    prov.sidecar(
        writer.info,
        runconfig,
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
    )

    with writing(runconfig.store, ts_path, timesteps.shape, np.float64) as ts_writer:
        ts_writer.write(slice(0, timesteps.shape[0]), timesteps)
    # the timesteps file is shared by all splits; its sidecar has no split data
    prov.sidecar(
        ts_writer.info,
        runconfig,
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
    prov = _Provenance.start(spec, runconfig)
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
        runconfig,
        stage="stats",
        columns=statistics.names,
        summary=acc.result(statistics.names),
        inputs=[states_input, ts_input],
        config=sidecar_config,
        seed=None,
    )
    return out_path
