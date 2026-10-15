"""The ``finalize`` stage: one JSON record per factory from the files on disk.

The record combines the sidecars of every split, the subsets, the scales of
the training subset, and the index sets chosen by the factory's selector. It
reads only arrays and sidecars and never writes an array or a sidecar.
"""

import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scientific_data_factory.io import factory_dir
from scientific_data_factory.naming import file_name
from scientific_data_factory.provenance import spec_to_dict
from scientific_data_factory.seeding import FINALIZE_STAGE, rng_for
from scientific_data_factory.sidecar import (
    Provenance,
    ProvenanceError,
    sidecar_path,
    write_json,
)
from scientific_data_factory.spec import FactorySpec, model_options, model_tag
from scientific_data_factory.stages import (
    RunConfig,
    _checked_input,
    _create_command,
    _expected,
    _input_entry,
    _print_block,
    _sidecar_simulation_config,
    _sidecar_split_config,
    _time_grid_dict,
    params_path,
    states_path,
    stats_path,
    timesteps_path,
)
from scientific_data_factory.subsets import (
    DatasetSlice,
    IndexSet,
    Subset,
    compute_scale,
    make_subsets,
)
from scientific_data_factory.variables import Variable, VariableLayout

RECORD_KIND = "scientific-data-factory/record"
RECORD_SCHEMA_VERSION = 1

_PARAMS_KEYS = ("seed", "n_replicas", "n_samples")
_SIMULATION_KEYS = (*_PARAMS_KEYS, "time_grid", "model_options")


def record_path(spec: FactorySpec, runconfig: RunConfig) -> Path:
    """Return the path of the record of a factory.

    Args:
        spec: Factory spec.
        runconfig: Run config; gives ``save_dir``, ``n_replicas``, and the time grid.

    Returns:
        ``{save_dir}/{name}/{name}_record[_R{R}][_{tag token}...]_Nt{Nt}_dt{dt}.json``.
    """
    name = file_name(
        spec.name,
        "record",
        tag=model_tag(spec.model),
        n_replicas=runconfig.n_replicas,
        grid_tag=runconfig.time_grid.tag(),
        ext="json",
    )
    return factory_dir(runconfig.save_dir, spec) / name


def _runs_by_split(
    spec: FactorySpec, runs: Sequence[RunConfig]
) -> dict[str, RunConfig]:
    """Return the run config per split in spec order and check that they agree.

    Args:
        spec: Factory spec.
        runs: One run config per split.

    Returns:
        Run config per split, in the order of ``spec.splits``.

    Raises:
        ValueError: If the runs do not cover exactly ``spec.splits`` or differ
            in ``n_replicas``, ``time_grid``, ``seed``, ``save_dir``, ``store``,
            or ``spec_hashes``.
    """
    given = [runconfig.split for runconfig in runs]
    if sorted(given) != sorted(spec.splits):
        raise ValueError(
            f"factory {spec.name!r}: finalize needs one run per split "
            f"{list(spec.splits)}, got {given}"
        )
    first = runs[0]
    for runconfig in runs[1:]:
        for key in ("n_replicas", "time_grid", "seed", "save_dir", "spec_hashes"):
            if getattr(runconfig, key) != getattr(first, key):
                raise ValueError(
                    f"factory {spec.name!r}: runs differ in {key}: "
                    f"{getattr(first, key)!r} and {getattr(runconfig, key)!r}"
                )
        # compare the store by class and format, as instances differ
        if (type(runconfig.store), runconfig.store.format) != (
            type(first.store),
            first.store.format,
        ):
            raise ValueError(f"factory {spec.name!r}: runs differ in store")
    by_split = {runconfig.split: runconfig for runconfig in runs}
    return {split: by_split[split] for split in spec.splits}


def _input_files(
    spec: FactorySpec, runs: Mapping[str, RunConfig]
) -> list[tuple[str, str, RunConfig, Path]]:
    """Return the arrays read by ``finalize`` in the order they are checked.

    Args:
        spec: Factory spec.
        runs: Run config per split, in spec order.

    Returns:
        ``(split, datatype, runconfig, path)`` per array: ``params``, ``states``, and
        ``stats`` (with statistics) per split, then the shared ``timesteps``
        with the split ``""`` and the run config of the first split.
    """
    files: list[tuple[str, str, RunConfig, Path]] = []
    for split, runconfig in runs.items():
        files.append((split, "params", runconfig, params_path(spec, runconfig)))
        files.append((split, "states", runconfig, states_path(spec, runconfig)))
        if spec.statistics is not None:
            files.append((split, "stats", runconfig, stats_path(spec, runconfig)))
    first = next(iter(runs.values()))
    files.append(("", "timesteps", first, timesteps_path(spec, first)))
    return files


def _print_finalize_config(
    spec: FactorySpec,
    runs: Mapping[str, RunConfig],
    inputs: Sequence[Path],
    output: Path,
    dry_run: bool,
) -> None:
    """Print the resolved config, the input and output paths, and the dry run.

    Args:
        spec: Factory spec.
        runs: Run config per split, in spec order.
        inputs: Sidecars read by the stage.
        output: Path of the record.
        dry_run: The stage computes nothing.
    """
    first = next(iter(runs.values()))
    config = {
        "factory": spec.name,
        "stage": "finalize",
        "splits": ", ".join(f"{s}={r.n_samples}" for s, r in runs.items()),
        "n_replicas": first.n_replicas,
        "Nt": first.time_grid.Nt,
        "dt": f"{first.time_grid.dt:g}",
        "t0": f"{first.time_grid.t0:g}",
        "seed": first.seed,
        "save_dir": first.save_dir,
    }
    _print_block(f"{spec.name} - finalize", config, inputs, [output], dry_run)


def _index_set_entry(
    subset: Subset, name: object, value: object, n: int, n_replicas: int
) -> dict[str, Any]:
    """Validate one index set of a selector and expand it to absolute rows.

    Args:
        subset: Subset the selector was called for.
        name: Name of the index set.
        value: ``IndexSet`` or bare array of sample indices relative to the
            subset.
        n: Number of samples of the subset.
        n_replicas: Replicas per sample, ``R``.

    Returns:
        Dict with ``relative_samples``, absolute ``samples``, absolute ``rows``
        (each sample expanded to its ``R`` rows), and ``info``.

    Raises:
        TypeError: If the name is not a string or the value is neither an
            ``IndexSet`` nor an ``np.ndarray``.
        ValueError: If the samples are not a 1-D integer array, out of
            ``[0, n)``, or not unique.
    """
    if not isinstance(name, str):
        raise TypeError(f"subset {subset.name!r}: index set name {name!r} is no str")
    where = f"subset {subset.name!r}, index set {name!r}"
    if isinstance(value, np.ndarray):
        value = IndexSet(samples=value)
    if not isinstance(value, IndexSet):
        raise TypeError(
            f"{where}: selector returned {type(value).__name__}, expected IndexSet "
            "or np.ndarray"
        )
    samples = np.asarray(value.samples)
    if samples.ndim != 1:
        raise ValueError(f"{where}: samples have shape {samples.shape}, expected 1-D")
    if samples.size > 0 and not np.issubdtype(samples.dtype, np.integer):
        raise ValueError(f"{where}: samples have dtype {samples.dtype}, expected int")
    relative = [int(s) for s in samples]
    out_of_range = [s for s in relative if not 0 <= s < n]
    if out_of_range:
        raise ValueError(f"{where}: samples {out_of_range[:20]} are outside [0, {n})")
    if len(set(relative)) != len(relative):
        raise ValueError(f"{where}: samples are not unique")
    s0 = subset.samples[0]
    absolute = [s0 + s for s in relative]
    rows = [s * n_replicas + k for s in absolute for k in range(n_replicas)]
    return {
        "relative_samples": relative,
        "samples": absolute,
        "rows": rows,
        "info": dict(value.info),
    }


def generate_record(spec: FactorySpec, runs: Sequence[RunConfig]) -> Path:
    """Check every split's files and write the record of the factory.

    Reads the sidecars of ``params``, ``states``, ``stats`` (with statistics)
    per split and the shared ``timesteps``, builds the subsets, computes the
    scales over the training subset, calls the index selector per subset, and
    writes ``{name}_record[_R{R}][_{tag token}...]_Nt{Nt}_dt{dt}.json``. A
    loaded parameter file is not opened; its sidecar entry is copied.

    Args:
        spec: Factory spec with the command line overrides applied.
        runs: One run config per split of ``spec.splits``.

    Returns:
        The path of the record.

    Raises:
        ValueError: If the runs do not cover exactly ``spec.splits`` or
            disagree, or an index set is invalid.
        TypeError: If the selector returns a value of the wrong type.
        ProvenanceError: If an array or sidecar is missing, a file changed, or
            a sidecar field differs from the current run.
    """
    by_split = _runs_by_split(spec, runs)
    first = next(iter(by_split.values()))
    R = first.n_replicas
    grid = first.time_grid
    dry_run = any(runconfig.dry_run for runconfig in runs)
    files = _input_files(spec, by_split)
    out_path = record_path(spec, first)
    _print_finalize_config(
        spec, by_split, [sidecar_path(path) for *_, path in files], out_path, dry_run
    )
    if dry_run:
        return out_path
    if out_path.exists():
        print(f"overwriting {out_path}")
    prov = Provenance.start(spec, first.spec_hashes)

    # check every array against its sidecar and the current run
    artifacts: dict[str, dict[str, Any]] = {}
    loaded_files: dict[str, dict[str, Any]] = {}
    hashes = prov.spec_hashes
    for split, datatype, runconfig, path in files:
        # the shared timesteps file is checked for its time grid only
        stage = "states" if datatype == "timesteps" else datatype
        if datatype == "timesteps":
            expected = {"config.time_grid": _time_grid_dict(grid)}
        elif datatype == "params":
            expected = _expected(
                hashes["params"], _sidecar_split_config(runconfig), _PARAMS_KEYS
            )
        else:
            expected = _expected(
                hashes[datatype],
                _sidecar_simulation_config(spec, runconfig),
                _SIMULATION_KEYS,
            )
        if not path.is_file():
            raise ProvenanceError(
                f"array file not found: {path}; create it with: "
                f"{_create_command(spec, runconfig, stage)}"
            )
        sidecar = _checked_input(spec, runconfig, path, stage, expected, prov)
        entry = _input_entry(path, sidecar)
        if datatype == "timesteps":
            artifacts["timesteps"] = entry
            continue
        artifacts.setdefault(split, {})[datatype] = entry
        loaded = sidecar.get("config", {}).get("loaded_param_file")
        if datatype == "params" and loaded is not None:
            loaded_files[split] = dict(loaded)
    # copy the loaded parameter file entries without opening the files
    for split, loaded in loaded_files.items():
        artifacts[split]["loaded_param_file"] = loaded

    subsets = make_subsets(
        {split: runconfig.n_samples for split, runconfig in by_split.items()},
        R,
        spec.validation_fraction,
    )

    # open every array as a memory map and scale over the training subset only
    train = subsets["train"]
    grid = next(iter(by_split.values())).time_grid
    scaled: list[
        tuple[str, Callable[[FactorySpec, RunConfig], Path], VariableLayout]
    ] = [
        (
            "params",
            params_path,
            VariableLayout(tuple(Variable(n) for n in spec.prior.names)),
        ),
        (
            "states",
            states_path,
            VariableLayout(
                tuple(Variable(n, grid.shape) for n in spec.model.state_names)
            ),
        ),
    ]
    if spec.statistics is not None:
        scaled.append(
            (
                "stats",
                stats_path,
                VariableLayout(tuple(Variable(n) for n in spec.statistics.names)),
            )
        )
    arrays: dict[str, dict[str, np.ndarray]] = {}
    scales: dict[str, Any] = {"reference_subset": "train"}
    for datatype, path_of, variable_layout in scaled:
        arrays[datatype] = {
            s: r.store.open(path_of(spec, r), n_rows=r.n_rows, mmap=True)
            for s, r in by_split.items()
        }
        scales[datatype] = compute_scale(
            arrays[datatype][train.split],
            train.rows,
            variable_layout,
            spec.scaling.get(datatype, "standardize"),
        )
    timesteps = first.store.open(timesteps_path(spec, first), mmap=True)

    # select the index sets of every subset on sample-level views
    n_vars = len(spec.model.state_names)
    n_stats = len(spec.statistics.names) if spec.statistics is not None else 0
    selector = spec.index_selector
    index_sets: dict[str, dict[str, Any]] = {}
    for name, subset in subsets.items():
        r0, r1 = subset.rows
        n = subset.samples[1] - subset.samples[0]
        if selector is None or n == 0:
            index_sets[name] = {}
            continue
        stats = arrays.get("stats")
        data = DatasetSlice(
            subset=name,
            n_replicas=R,
            params=arrays["params"][subset.split][r0:r1:R],
            states=arrays["states"][subset.split][r0:r1].reshape(n, R, n_vars, grid.Nt),
            stats=(
                None
                if stats is None
                else stats[subset.split][r0:r1].reshape(n, R, n_stats)
            ),
            timesteps=timesteps,
            prior=spec.prior,
        )
        result = selector(data, rng_for(first.seed, name, FINALIZE_STAGE))
        if not isinstance(result, Mapping):
            raise TypeError(
                f"subset {name!r}: selector returned {type(result).__name__}, "
                "expected a mapping of index sets"
            )
        index_sets[name] = {
            set_name: _index_set_entry(subset, set_name, value, n, R)
            for set_name, value in result.items()
        }

    record = {
        "kind": RECORD_KIND,
        "schema_version": RECORD_SCHEMA_VERSION,
        "factory": spec.name,
        "file": out_path.name,
        "activity": {
            "stage": "finalize",
            "command": shlex.join(sys.argv),
            "started": prov.started,
            "duration_s": prov.elapsed(),
        },
        "spec": spec_to_dict(spec),
        "spec_sha256": prov.spec_hashes["finalize"],
        "config": {
            "seed": first.seed,
            "n_replicas": R,
            "time_grid": _time_grid_dict(grid),
            "model_options": model_options(spec.model),
            "splits": {
                split: runconfig.n_samples for split, runconfig in by_split.items()
            },
        },
        "software": prov.software,
        "artifacts": artifacts,
        "subsets": {
            name: {
                "split": subset.split,
                "samples": list(subset.samples),
                "rows": list(subset.rows),
            }
            for name, subset in subsets.items()
        },
        "scales": scales,
        "index_sets": index_sets,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, record)
    return out_path
