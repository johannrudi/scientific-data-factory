# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""The `finalize` stage: one JSON manifest per factory from the files on disk.

The manifest holds the `finalize` view of the spec, references to the arrays
of every split, the subsets, the scales of the training subset, and the index
sets chosen by the factory's selector. It reads only arrays and sidecars and
never writes an array or a sidecar.
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from scientific_data_factory.factory import FactorySpec, SpecView, axis_view
from scientific_data_factory.seeding import FINALIZE_STAGE, rng_for
from scientific_data_factory.sidecar import (
    Activity,
    ProvenanceError,
    sidecar_path,
    write_json,
)
from scientific_data_factory.stages import (
    ExecOptions,
    _checked_input,
    _create_command,
    _input_entry,
    _print_block,
    axis_paths,
    n_rows,
    prior_params_path,
    stage_grids,
    states_path,
    stats_path,
    view_path,
)
from scientific_data_factory.subsets import (
    DatasetSlice,
    IndexSet,
    Subset,
    compute_scale,
    make_subsets,
)
from scientific_data_factory.variables import VariableLayout

MANIFEST_KIND = "scientific-data-factory/manifest"
MANIFEST_SCHEMA_VERSION = 1


def manifest_path(spec: FactorySpec, options: ExecOptions) -> Path:
    """Return the path of the manifest of a factory.

    Args:
        spec: Factory spec.
        options: Execution options; give `save_dir`.

    Returns:
        `{save_dir}/{name}/{name}_manifest_{hash}.json`, named after the
        `finalize` view.
    """
    return view_path(spec, spec.view("finalize", None), "manifest", options, "json")


class _Input(NamedTuple):
    """One array read by `finalize`.

    Attributes:
        split: Split of a per-split array; for an axis file, the first split,
            whose command creates it.
        datatype: Datatype, or the axis name of an axis file.
        stage: Stage that creates the array.
        path: Path of the array.
        view: Spec view the array must have.
        axis: Whether the array is an axis file, shared by every split.
    """

    split: str
    datatype: str
    stage: str
    path: Path
    view: SpecView
    axis: bool


def _input_files(spec: FactorySpec, options: ExecOptions) -> list[_Input]:
    """Return the arrays read by `finalize` in the order they are checked.

    Args:
        spec: Factory spec.
        options: Execution options.

    Returns:
        `prior_params`, `states`, and `stats` (with statistics) per split, then
        the distinct axis files of the `params` and `states` stages.
    """
    files: list[_Input] = []
    for split in spec.splits:
        files.append(
            _Input(
                split,
                "prior_params",
                "params",
                prior_params_path(spec, split, options),
                spec.view("params", split),
                False,
            )
        )
        files.append(
            _Input(
                split,
                "states",
                "states",
                states_path(spec, split, options),
                spec.view("states", split),
                False,
            )
        )
        if spec.statistics is not None:
            files.append(
                _Input(
                    split,
                    "stats",
                    "stats",
                    stats_path(spec, split, options),
                    spec.view("stats", split),
                    False,
                )
            )
    first = next(iter(spec.splits))
    seen: set[Path] = set()
    for stage in ("params", "states"):
        for grid in stage_grids(spec, stage):
            for axis, path in axis_paths(spec, grid, options).items():
                if path not in seen:
                    seen.add(path)
                    files.append(
                        _Input(first, axis, stage, path, axis_view(grid), True)
                    )
    return files


def _print_finalize_config(
    spec: FactorySpec,
    options: ExecOptions,
    inputs: Sequence[Path],
    output: Path,
) -> None:
    """Print the resolved config, the input and output paths, and the dry run.

    Args:
        spec: Factory spec.
        options: Execution options.
        inputs: Sidecars read by the stage.
        output: Path of the manifest.
    """
    config = {
        "factory": spec.name,
        "stage": "finalize",
        "splits": ", ".join(f"{s}={n}" for s, n in spec.splits.items()),
        "n_replicas": spec.n_replicas,
        "grid": spec.model.grid.describe(),
        "seed": spec.seed,
        "dtype": spec.dtype,
        "save_dir": options.save_dir,
    }
    _print_block(f"{spec.name} - finalize", config, inputs, [output], options.dry_run)


def _index_set_entry(
    subset: Subset, name: object, value: object, n: int, n_replicas: int
) -> dict[str, Any]:
    """Validate one index set of a selector and expand it to absolute rows.

    Args:
        subset: Subset the selector was called for.
        name: Name of the index set.
        value: `IndexSet` or bare array of sample indices relative to the
            subset.
        n: Number of samples of the subset.
        n_replicas: Replicas per sample, `R`.

    Returns:
        Dict with `relative_samples`, absolute `samples`, absolute `rows`
        (each sample expanded to its `R` rows), and `info`.

    Raises:
        TypeError: If the name is not a string or the value is neither an
            `IndexSet` nor an `np.ndarray`.
        ValueError: If the samples are not a 1-D integer array, out of
            `[0, n)`, or not unique.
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


def generate_manifest(spec: FactorySpec, options: ExecOptions) -> Path:
    """Check every split's files and write the manifest of the factory.

    Reads the sidecars of `prior_params`, `states`, `stats` (with statistics)
    per split and of the shared axis files, builds the subsets, computes the
    scales over the training subset, calls the index selector per subset, and
    writes the manifest at `manifest_path`. A loaded parameter file is not
    opened; the `params` sidecars record it.

    Args:
        spec: Factory spec with the command line settings applied.
        options: Execution options.

    Returns:
        The path of the manifest.

    Raises:
        ValueError: If the splits have no `train` split or an index set is
            invalid.
        TypeError: If the selector returns a value of the wrong type.
        ProvenanceError: If an array or sidecar is missing, a file changed, or
            a spec view differs from the current run.
    """
    if "train" not in spec.splits:
        raise ValueError(
            f"factory {spec.name!r}: finalize needs a 'train' split for the scales "
            f"and the validation subset, the splits are {list(spec.splits)}"
        )
    R = spec.n_replicas
    grid = spec.model.grid
    files = _input_files(spec, options)
    out_path = manifest_path(spec, options)
    _print_finalize_config(
        spec, options, [sidecar_path(f.path) for f in files], out_path
    )
    if options.dry_run:
        return out_path
    if out_path.exists():
        print(f"overwriting {out_path}")
    activity = Activity.start("finalize")

    # check every array against its sidecar and the current spec
    artifacts: dict[str, Any] = {split: {} for split in spec.splits}
    axes: list[dict[str, str]] = []
    for f in files:
        if not f.path.is_file():
            raise ProvenanceError(
                f"array file not found: {f.path}; create it with: "
                f"{_create_command(spec, f.split, options, f.stage)}"
            )
        sidecar = _checked_input(
            spec, f.split, options, f.path, f.stage, f.view, activity
        )
        entry = _input_entry(f.path, sidecar)
        if f.axis:
            axes.append({"axis": f.datatype, **entry})
        else:
            artifacts[f.split][f.datatype] = entry
    artifacts["axes"] = axes

    subsets = make_subsets(dict(spec.splits), R, spec.validation_fraction)

    # open every array as a memory map and scale over the training subset only
    train = subsets["train"]
    scaled: list[
        tuple[str, Callable[[FactorySpec, str, ExecOptions], Path], VariableLayout]
    ] = [
        (
            "prior_params",
            prior_params_path,
            spec.prior.variable_layout,
        ),
        (
            "states",
            states_path,
            VariableLayout(spec.model.states),
        ),
    ]
    if spec.statistics is not None:
        scaled.append(
            (
                "stats",
                stats_path,
                VariableLayout(spec.statistics.variables),
            )
        )
    arrays: dict[str, dict[str, np.ndarray]] = {}
    scales: dict[str, Any] = {"reference_subset": "train"}
    for datatype, path_of, variable_layout in scaled:
        arrays[datatype] = {
            s: options.store.open(
                path_of(spec, s, options), n_rows=n_rows(spec, s), mmap=True
            )
            for s in spec.splits
        }
        scales[datatype] = compute_scale(
            arrays[datatype][train.split],
            train.rows,
            variable_layout,
            spec.scaling.get(datatype, "standardize"),
        )
    # select the index sets of every subset on sample-level views
    n_vars = len(spec.model.states)
    n_stats = spec.statistics.n_stats if spec.statistics is not None else 0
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
            prior_params=arrays["prior_params"][subset.split][r0:r1:R],
            states=arrays["states"][subset.split][r0:r1].reshape(
                n, R, n_vars, *grid.shape
            ),
            stats=(
                None
                if stats is None
                else stats[subset.split][r0:r1].reshape(n, R, n_stats)
            ),
            grid=grid,
            prior=spec.prior,
        )
        result = selector(data, rng_for(spec.seed, name, FINALIZE_STAGE))
        if not isinstance(result, Mapping):
            raise TypeError(
                f"subset {name!r}: selector returned {type(result).__name__}, "
                "expected a mapping of index sets"
            )
        index_sets[name] = {
            set_name: _index_set_entry(subset, set_name, value, n, R)
            for set_name, value in result.items()
        }

    view = spec.view("finalize", None)
    manifest = {
        "kind": MANIFEST_KIND,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "activity": activity.finish().record(),
        "spec_view": view.record(),
        "spec_view_sha256": view.sha256(),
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
    write_json(out_path, manifest)
    return out_path
