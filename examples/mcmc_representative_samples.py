# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Prepare and collect MCMC runs at the representative points of a data set subset.

The script works for any factory whose data set has a manifest with a
`representative` index set for the subset and whose spec has an
`AdditiveNoiseLikelihood`. The factory is read from the manifest of the data
set (the `name` of its spec view), so it always matches the data.
The base config must have the config blocks `[manufacture]` and `[mcmc]`,
exactly one single-line `true_prior_params = { ... }`, whose names are the
parameter names of the data set, and exactly one single-line
`observation_file = "..."` in `[spec]`; both are replaced per point.

The manufacturing and the sampling run outside this script, through
`examples/mcmc_representative_samples_run.sh`, which calls this script
before and after the runs.

Prepare (default):

- read the representative points from the manifest of the data set
  (`index_sets[subset]["representative"]["rows"]`) and the params file of the
  split that holds the subset
- check that the base config has one `true_prior_params` line and one
  `observation_file` line, that it is a valid config of the factory with both
  config blocks (as `data-factory <factory> manufacture` and `mcmc` read it),
  and that the factory's prior has the parameter names of the data set
- write one config per point to `<save-dir>/<factory>/configs/{run_prefix}{row}.toml`,
  the base TOML with the `true_prior_params` line replaced and the
  `observation_file` set to
  `<save-dir>/<factory>/observations/{run_prefix}{row}_observation.npy`;
  the config's stem is the run name, so the sidecars of every run record the
  config that it used
- write the list of the config paths, one per line, to
  `<save-dir>/<factory>/configs/{run_prefix}_list.txt`
- write the index `{factory}_mcmc_{run_prefix}_index.json` in
  `<save-dir>/<factory>/`, which lists every point with its run, config, and
  observation file

Collect (`--collect`):

- set the status of every point in the index from the files of its run:
  `complete` (chain sidecar exists), `failed` (`logs/<run>.status` holds
  a nonzero exit code), `interrupted` (log without status), or `not run`
- add the posterior mean and std, the diagnostics, and the acceptance of every
  complete run to the index, and rewrite it
- write a plain text table of all runs to
  `{factory}_mcmc_{run_prefix}_summary.txt` in `<save-dir>/<factory>/`

Print (`--print factory`):

- print the factory of the data set, for the shell script

Run from the root directory:

    uv run --no-sync python examples/mcmc_representative_samples.py \\
        --base-config examples/fhn_mcmc_config.toml \\
        --data-dir generated_data/fhn \\
        --save-dir runs
    uv run --no-sync python examples/mcmc_representative_samples.py \\
        --data-dir generated_data/fhn \\
        --save-dir runs --collect
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from scientific_data_factory.config import load_config, require_block
from scientific_data_factory.factories import FACTORIES
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.mcmc import RHAT_WARN

TRUE_PRIOR_PARAMS_LINE = re.compile(r"^true_prior_params\s*=.*$", re.MULTILINE)
OBSERVATION_FILE_LINE = re.compile(r"^observation_file\s*=.*$", re.MULTILINE)

# arguments required per mode, by their attribute names
REQUIRED_ARGS = {
    "prepare": ("base_config", "data_dir", "save_dir"),
    "collect": ("data_dir", "save_dir"),
    "factory": ("data_dir",),
}


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments.

    Returns:
        The parsed arguments, with `mode` set to `prepare`, `collect`, or
        `factory`.
    """
    parser = argparse.ArgumentParser(
        description="Prepare or collect MCMC runs at the representative points "
        "of a data set subset."
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        help="base TOML config; its true_prior_params and observation_file lines "
        "are replaced per point (required to prepare)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="directory of the generated data set, holding its manifest; the "
        "factory is read from the manifest",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        help="save directory of the runs (required to prepare and collect)",
    )
    parser.add_argument(
        "--subset",
        default="test",
        help="subset of the manifest (default: test)",
    )
    parser.add_argument(
        "--run-prefix",
        default="rep",
        help="run name prefix (default: rep)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--collect",
        action="store_true",
        help="collect the runs into the index and the summary, instead of preparing",
    )
    mode.add_argument(
        "--print",
        choices=("factory",),
        help="print the factory of the data set, instead of preparing",
    )
    args = parser.parse_args()
    args.mode = args.print or ("collect" if args.collect else "prepare")
    missing = [
        "--" + name.replace("_", "-")
        for name in REQUIRED_ARGS[args.mode]
        if getattr(args, name) is None
    ]
    if missing:
        parser.error(f"{', '.join(missing)} required for mode {args.mode}")
    return args


def read_manifest(data_dir: Path) -> dict[str, Any]:
    """Read the single manifest file in a data directory.

    Args:
        data_dir: Directory of the generated data set.

    Returns:
        The content of the manifest, whose `spec_view.fields.name` names the
        factory.

    Raises:
        FileNotFoundError: If there is not exactly one manifest file.
    """
    manifests = sorted(data_dir.glob("*_manifest_*.json"))
    if len(manifests) != 1:
        raise FileNotFoundError(
            f"expected one *_manifest_*.json in {data_dir}, found {len(manifests)}"
        )
    return json.loads(manifests[0].read_text())


def read_representative_points(
    data_dir: Path, manifest: dict[str, Any], subset: str
) -> tuple[list[str], list[int], np.ndarray]:
    """Read the representative points of a subset.

    Args:
        data_dir: Directory of the generated data set.
        manifest: Content of the manifest of the data set.
        subset: Subset name of the manifest, such as `test`.

    Returns:
        The parameter names, the absolute rows in the split's params file, and
        the prior params at those rows, shape `(n_points, n_prior_params)`.

    Raises:
        KeyError: If the manifest has no such subset or no representative set.
        ValueError: If a parameter is not a scalar.
    """
    if subset not in manifest["subsets"]:
        raise KeyError(
            f"subset {subset!r} not in manifest: {sorted(manifest['subsets'])}"
        )
    split = manifest["subsets"][subset]["split"]
    rows = [int(r) for r in manifest["index_sets"][subset]["representative"]["rows"]]

    # load the params of the split and the names of their columns
    params_file = data_dir / manifest["artifacts"][split]["prior_params"]["file"]
    prior_params = np.load(params_file)
    sidecar = json.loads(params_file.with_suffix(".json").read_text())
    names = []
    for column in sidecar["artifact"]["columns"]:
        if isinstance(column, str):
            names.append(column)
        else:
            # a scalar lives on the empty grid
            if column["grid"]["axes"]:
                raise ValueError(f"parameter {column['name']} is not a scalar")
            names.append(column["name"])
    return names, rows, prior_params[rows]


def format_true_prior_params(names: list[str], prior_params: np.ndarray) -> str:
    """Format prior params as the TOML `true_prior_params` line.

    Args:
        names: Parameter names.
        prior_params: Prior params, shape `(n_prior_params,)`.

    Returns:
        The line `true_prior_params = { name = value, ... }`, with TOML floats.
    """
    # repr of a python float is a valid toml float and round-trips exactly
    entries = ", ".join(
        f"{name} = {float(value)!r}" for name, value in zip(names, prior_params)
    )
    return f"true_prior_params = {{ {entries} }}"


def format_observation_file(path: Path) -> str:
    """Format a path as the TOML `observation_file` line.

    Args:
        path: Path of the observation.

    Returns:
        The line `observation_file = "<path>"`.
    """
    # a json string of a path is a valid toml basic string
    return f"observation_file = {json.dumps(str(path))}"


def observation_path(run_dir: Path, run_name: str) -> Path:
    """Return the observation file of a run, as the shell script expects it.

    Args:
        run_dir: Directory of the runs, `<save-dir>/<factory>`.
        run_name: Run name.

    Returns:
        `<run_dir>/observations/<run_name>_observation.npy`.
    """
    return run_dir / "observations" / f"{run_name}_observation.npy"


def check_base_config(
    base_config: Path, base_text: str, spec: FactorySpec, names: list[str]
) -> None:
    """Check that the base config is valid and fits the parameters of the data set.

    Args:
        base_config: Path of the base config.
        base_text: Content of the base config file.
        spec: Factory spec of the data set, as `data-factory <factory>
            manufacture` and `mcmc` use it.
        names: Parameter names of the data set.

    Raises:
        ValueError: If the base has not exactly one `true_prior_params` line
            and one `observation_file` line, `load_config` rejects it, a
            config block is missing, or the prior's parameters differ from the
            parameter names of the data set.
    """
    for pattern, key in (
        (TRUE_PRIOR_PARAMS_LINE, "true_prior_params"),
        (OBSERVATION_FILE_LINE, "observation_file"),
    ):
        n = len(pattern.findall(base_text))
        if n != 1:
            raise ValueError(
                f"{base_config}: needs exactly one single-line {key}, found {n}"
            )

    # check the whole config as every run does, true_prior_params names included
    config = load_config(base_config, spec)
    require_block(config, "manufacture")
    require_block(config, "mcmc")

    # check that the data set was generated with the prior of the spec
    prior_names = list(spec.prior.variable_layout.names)
    if prior_names != names:
        raise ValueError(
            f"the parameter names of the data set {names} differ from the "
            f"parameters of the {spec.name} prior {prior_names}"
        )


def write_point_config(
    base_text: str, params_line: str, observation_line: str, path: Path
) -> None:
    """Write the config of one point, the base text with its two lines replaced.

    Args:
        base_text: Content of the base config file, checked by
            `check_base_config`.
        params_line: The `true_prior_params` line of the point.
        observation_line: The `observation_file` line of the point.
        path: Path of the config file to write.

    Raises:
        FileExistsError: If the file exists with other content.
    """
    text = TRUE_PRIOR_PARAMS_LINE.sub(params_line, base_text, count=1)
    text = OBSERVATION_FILE_LINE.sub(observation_line, text, count=1)
    # keep an existing config, which earlier outputs may record
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError(
                f"{path} exists with other content; delete it or change --run-prefix"
            )
        return
    path.write_text(text)


def write_index(path: Path, index: dict[str, Any]) -> None:
    """Write the index file.

    Args:
        path: Path of the index file.
        index: Content of the index.
    """
    path.write_text(json.dumps(index, indent=2) + "\n")


def prepare(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    run_dir: Path,
    index_path: Path,
) -> None:
    """Write one config per representative point, the list of configs, and the index.

    Args:
        args: The parsed arguments.
        manifest: Content of the manifest of the data set.
        run_dir: Directory of the runs, `<save-dir>/<factory>`.
        index_path: Path of the index file.
    """
    names, rows, prior_params = read_representative_points(
        args.data_dir, manifest, args.subset
    )
    base_text = args.base_config.read_text()
    spec = FACTORIES[manifest["spec_view"]["fields"]["name"]]
    check_base_config(args.base_config, base_text, spec, names)
    config_dir = run_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    points = []
    for row, point_params in zip(rows, prior_params):
        run_name = f"{args.run_prefix}{row}"
        config = config_dir / f"{run_name}.toml"
        observation = observation_path(run_dir, run_name)
        write_point_config(
            base_text,
            format_true_prior_params(names, point_params),
            format_observation_file(observation),
            config,
        )
        points.append(
            {
                "row": row,
                "true_prior_params": dict(zip(names, (float(v) for v in point_params))),
                "run_name": run_name,
                "config": str(config),
                "observation_file": str(observation),
            }
        )
    list_path = config_dir / f"{args.run_prefix}_list.txt"
    list_path.write_text("".join(f"{p['config']}\n" for p in points))
    write_index(
        index_path,
        {
            "base_config": str(args.base_config),
            "data_dir": str(args.data_dir),
            "subset": args.subset,
            "points": points,
        },
    )
    print(f"{len(points)} representative points of subset {args.subset!r}")
    print(f"configs: {list_path}")
    print(f"index: {index_path}")


def run_status(run_dir: Path, factory: str, run_name: str) -> str:
    """Return the status of a run from its files.

    Args:
        run_dir: Directory of the runs, `<save-dir>/<factory>`.
        factory: Factory name.
        run_name: Run name.

    Returns:
        `complete`, `failed (exit <code>)`, `interrupted`, or `not run`.
    """
    # the chain sidecar is written last, so it exists only for a complete run
    if (run_dir / f"{factory}_mcmc_{run_name}_chain.json").exists():
        return "complete"
    status = run_dir / "logs" / f"{run_name}.status"
    if status.exists():
        return f"failed (exit {status.read_text().strip()})"
    if (run_dir / "logs" / f"{run_name}.log").exists():
        return "interrupted"
    return "not run"


def read_diagnostics(path: Path) -> dict[str, Any]:
    """Read the diagnostics of a complete run from its chain sidecar.

    Args:
        path: Path of the chain sidecar.

    Returns:
        The diagnostics, the posterior mean and std, and the acceptance.
    """
    summary = json.loads(path.read_text())["artifact"]["summary"]
    return {
        "mean": summary["mean"],
        "std": summary["std"],
        "diagnostics": summary["diagnostics"],
        "acceptance": summary["acceptance"],
    }


def format_number(value: float | None) -> str:
    """Format a number for the summary table.

    Args:
        value: The number, or `None` for a missing value.

    Returns:
        The number with four significant digits, or `-`.
    """
    return "-" if value is None else f"{value:.4g}"


def summary_row(point: dict[str, Any]) -> list[str]:
    """Return the cells of one point in the summary table.

    Args:
        point: Entry of the point in the index, after collecting.

    Returns:
        The cells: run, row, status, per parameter the true value, the
        posterior mean, std, split R-hat, ESS, and tau, then the mean
        acceptance, the number of frozen chains, and the flags.
    """
    cells = [point["run_name"], str(point["row"]), point["status"]]
    if point["status"] != "complete":
        for true in point["true_prior_params"].values():
            cells += [format_number(true)] + ["-"] * 5
        return cells + ["-", "-", ""]
    diagnostics = point["diagnostics"]
    rhat = diagnostics["split_rhat"]
    for j, true in enumerate(point["true_prior_params"].values()):
        cells += [
            format_number(true),
            format_number(point["mean"][j]),
            format_number(point["std"][j]),
            format_number(rhat[j]),
            format_number(diagnostics["ess"][j]),
            format_number(diagnostics["autocorr_time"][j]),
        ]
    acceptance = [a for a in point["acceptance"] if a is not None]
    flags = []
    if any(r is not None and r > RHAT_WARN for r in rhat):
        flags.append(f"R-hat>{RHAT_WARN}")
    if diagnostics["n_frozen_chains"] > 0:
        flags.append("frozen")
    if diagnostics["note"] is not None:
        flags.append("null")
    return cells + [
        format_number(float(np.mean(acceptance)) if acceptance else None),
        str(diagnostics["n_frozen_chains"]),
        ",".join(flags),
    ]


def format_summary(index: dict[str, Any]) -> str:
    """Format the summary of all runs as a plain text table.

    Args:
        index: Content of the index, after collecting.

    Returns:
        The summary text: a header with the counts of every status, a legend,
        and one table line per run.
    """
    points = index["points"]
    names = list(points[0]["true_prior_params"]) if points else []
    header = ["run", "row", "status"]
    for name in names:
        header += [f"{name}_{c}" for c in ("true", "mean", "std", "rhat", "ess", "tau")]
    header += ["acc", "frozen", "flags"]
    table = [header] + [summary_row(p) for p in points]

    # left-align the text columns, right-align the numbers
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    text_columns = {0, 2, len(header) - 1}
    lines = []
    for row in table:
        cells = [
            cell.ljust(w) if i in text_columns else cell.rjust(w)
            for i, (cell, w) in enumerate(zip(row, widths))
        ]
        lines.append("  ".join(cells).rstrip())

    # count the runs of every status, merging the exit codes of failed runs
    counts: dict[str, int] = {}
    for p in points:
        status = p["status"].split(" (")[0]
        counts[status] = counts.get(status, 0) + 1
    count_text = ", ".join(f"{n} {status}" for status, n in counts.items())
    return (
        f"base_config: {index['base_config']}\n"
        f"data_dir: {index['data_dir']}\n"
        f"subset: {index['subset']}\n"
        f"runs: {len(points)} ({count_text})\n"
        "\n"
        "rhat: split R-hat, ess: effective sample size, tau: integrated "
        "autocorrelation time,\n"
        "acc: mean acceptance over chains, frozen: chains that did not move, "
        f"flags: R-hat>{RHAT_WARN}, frozen, null (a diagnostic is null)\n"
        "\n" + "\n".join(lines) + "\n"
    )


def collect(
    args: argparse.Namespace, factory: str, run_dir: Path, index_path: Path
) -> None:
    """Set the status and the diagnostics of every run, and write the summary.

    Args:
        args: The parsed arguments.
        factory: Factory name.
        run_dir: Directory of the runs, `<save-dir>/<factory>`.
        index_path: Path of the index file.
    """
    index = json.loads(index_path.read_text())
    for point in index["points"]:
        # drop the results of an earlier collect, which may be outdated
        for key in ("status", "mean", "std", "diagnostics", "acceptance"):
            point.pop(key, None)
        point["status"] = run_status(run_dir, factory, point["run_name"])
        if point["status"] == "complete":
            sidecar = run_dir / f"{factory}_mcmc_{point['run_name']}_chain.json"
            point.update(read_diagnostics(sidecar))
    write_index(index_path, index)
    summary_path = run_dir / f"{factory}_mcmc_{args.run_prefix}_summary.txt"
    summary = format_summary(index)
    summary_path.write_text(summary)
    print(summary, end="")
    print(f"index: {index_path}")
    print(f"summary: {summary_path}")


def main() -> int:
    """Prepare or collect the runs, or print the factory for the shell script.

    Returns:
        Exit status: 0 on success.
    """
    # parse command line arguments
    args = parse_args()

    # print factory name and exit
    manifest = read_manifest(args.data_dir)
    factory = manifest["spec_view"]["fields"]["name"]
    if args.mode == "factory":
        print(factory)
        return 0

    # run prepare or collect
    run_dir = args.save_dir / factory
    index_path = run_dir / f"{factory}_mcmc_{args.run_prefix}_index.json"
    if args.mode == "collect":
        collect(args, factory, run_dir, index_path)
    else:
        prepare(args, manifest, run_dir, index_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
