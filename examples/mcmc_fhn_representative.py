# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Prepare and collect MCMC runs at the representative points of a data set subset.

The sampling itself runs outside this script, through
``examples/mcmc_fhn_representative_run.sh``, which calls this script
before and after the runs.

Prepare (default):

- read the representative points from the record of the data set
  (``index_sets[subset]["representative"]["rows"]``) and the params file of the
  split that holds the subset
- write one config per point to ``<save-dir>/<factory>/configs/{run_prefix}{row}.toml``,
  the base TOML with only the ``theta_true`` line replaced; the config's stem is
  the run name, so every run's sidecar records the ``theta_true`` that it used
- write the list of the config paths, one per line, to
  ``<save-dir>/<factory>/configs/{run_prefix}_list.txt``
- write the index ``{factory}_mcmc_{run_prefix}_index.json`` in
  ``<save-dir>/<factory>/``, which lists every point with its run and config

Collect (``--collect``):

- set the status of every point in the index from the files of its run:
  ``complete`` (chain sidecar exists), ``failed`` (``logs/<run>.status`` holds
  a nonzero exit code), ``interrupted`` (log without status), or ``not run``
- add the posterior mean and std, the diagnostics, and the acceptance of every
  complete run to the index, and rewrite it
- write a plain text table of all runs to
  ``{factory}_mcmc_{run_prefix}_summary.txt`` in ``<save-dir>/<factory>/``

Run from the root directory:

    uv run --no-sync python examples/mcmc_fhn_representative.py \\
        --data-dir generated_data/fhn \\
        --base-config examples/mcmc_fhn_config.toml \\
        --save-dir runs
    uv run --no-sync python examples/mcmc_fhn_representative.py \\
        --save-dir runs --collect
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from scientific_data_factory.mcmc import RHAT_WARN

THETA_TRUE_LINE = re.compile(r"^theta_true\s*=.*$", re.MULTILINE)


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Prepare or collect MCMC runs at the representative points "
        "of a data set subset."
    )
    parser.add_argument("--factory", default="fhn", help="factory name (default: fhn)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="directory of the generated data set, holding its record "
        "(required to prepare)",
    )
    parser.add_argument(
        "--subset",
        default="test",
        help="subset of the record (default: test)",
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        help="base TOML config; its theta_true line is replaced per point "
        "(required to prepare)",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        required=True,
        help="save directory of the runs",
    )
    parser.add_argument(
        "--run-prefix",
        default="rep",
        help="run name prefix (default: rep)",
    )
    parser.add_argument(
        "--collect",
        action="store_true",
        help="collect the runs into the index and the summary, instead of preparing",
    )
    args = parser.parse_args()
    if not args.collect and (args.data_dir is None or args.base_config is None):
        parser.error("--data-dir and --base-config are required to prepare")
    return args


def find_record(data_dir: Path, factory: str) -> Path:
    """Find the single record file of a factory in a data directory.

    Args:
        data_dir: Directory of the generated data set.
        factory: Factory name.

    Returns:
        Path of the record file.

    Raises:
        FileNotFoundError: If there is not exactly one record file.
    """
    records = sorted(data_dir.glob(f"{factory}_record_*.json"))
    if len(records) != 1:
        raise FileNotFoundError(
            f"expected one {factory}_record_*.json in {data_dir}, found {len(records)}"
        )
    return records[0]


def read_representative_points(
    data_dir: Path, factory: str, subset: str
) -> tuple[list[str], list[int], np.ndarray]:
    """Read the representative points of a subset.

    Args:
        data_dir: Directory of the generated data set.
        factory: Factory name.
        subset: Subset name of the record, such as ``test``.

    Returns:
        The parameter names, the absolute rows in the split's params file, and
        the parameters at those rows, shape ``(n_points, n_params)``.

    Raises:
        KeyError: If the record has no such subset or no representative set.
        ValueError: If a parameter is not a scalar.
    """
    record = json.loads(find_record(data_dir, factory).read_text())
    if subset not in record["subsets"]:
        raise KeyError(f"subset {subset!r} not in record: {sorted(record['subsets'])}")
    split = record["subsets"][subset]["split"]
    rows = [int(r) for r in record["index_sets"][subset]["representative"]["rows"]]

    # load the params of the split and the names of their columns
    params_file = data_dir / record["artifacts"][split]["params"]["file"]
    params = np.load(params_file)
    sidecar = json.loads(params_file.with_suffix(".json").read_text())
    names = []
    for column in sidecar["columns"]:
        if isinstance(column, str):
            names.append(column)
        else:
            if column.get("shape", []):
                raise ValueError(f"parameter {column['name']} is not a scalar")
            names.append(column["name"])
    return names, rows, params[rows]


def format_theta_true(names: list[str], theta: np.ndarray) -> str:
    """Format a parameter vector as the TOML ``theta_true`` line.

    Args:
        names: Parameter names.
        theta: Parameter values, shape ``(n_params,)``.

    Returns:
        The line ``theta_true = { name = value, ... }``, with TOML floats.
    """
    # repr of a python float is a valid toml float and round-trips exactly
    entries = ", ".join(
        f"{name} = {float(value)!r}" for name, value in zip(names, theta)
    )
    return f"theta_true = {{ {entries} }}"


def write_point_config(base_text: str, theta_line: str, path: Path) -> None:
    """Write the config of one point, the base text with a new theta_true line.

    Args:
        base_text: Content of the base config file.
        theta_line: The ``theta_true`` line of the point.
        path: Path of the config file to write.

    Raises:
        ValueError: If the base has not exactly one theta_true line.
        FileExistsError: If the file exists with other content.
    """
    text, n = THETA_TRUE_LINE.subn(theta_line, base_text)
    if n != 1:
        raise ValueError(f"base config needs exactly one theta_true line, found {n}")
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


def prepare(args: argparse.Namespace, run_dir: Path, index_path: Path) -> None:
    """Write one config per representative point, the list of configs, and the index.

    Args:
        args: The parsed arguments.
        run_dir: Directory of the runs, ``<save-dir>/<factory>``.
        index_path: Path of the index file.
    """
    config_dir = run_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    names, rows, thetas = read_representative_points(
        args.data_dir, args.factory, args.subset
    )
    base_text = args.base_config.read_text()
    points = []
    for row, theta in zip(rows, thetas):
        run_name = f"{args.run_prefix}{row}"
        config = config_dir / f"{run_name}.toml"
        write_point_config(base_text, format_theta_true(names, theta), config)
        points.append(
            {
                "row": row,
                "theta_true": dict(zip(names, (float(v) for v in theta))),
                "run_name": run_name,
                "config": str(config),
            }
        )
    list_path = config_dir / f"{args.run_prefix}_list.txt"
    list_path.write_text("".join(f"{p['config']}\n" for p in points))
    write_index(
        index_path,
        {
            "data_dir": str(args.data_dir),
            "subset": args.subset,
            "base_config": str(args.base_config),
            "points": points,
        },
    )
    print(f"{len(points)} representative points of subset {args.subset!r}")
    print(f"configs: {list_path}")
    print(f"index: {index_path}")


def run_status(run_dir: Path, factory: str, run_name: str) -> str:
    """Return the status of a run from its files.

    Args:
        run_dir: Directory of the runs, ``<save-dir>/<factory>``.
        factory: Factory name.
        run_name: Run name.

    Returns:
        ``complete``, ``failed (exit <code>)``, ``interrupted``, or ``not run``.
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
    summary = json.loads(path.read_text())["summary"]
    return {
        "mean": summary["mean"],
        "std": summary["std"],
        "diagnostics": summary["diagnostics"],
        "acceptance": summary["acceptance"],
    }


def format_number(value: float | None) -> str:
    """Format a number for the summary table.

    Args:
        value: The number, or ``None`` for a missing value.

    Returns:
        The number with four significant digits, or ``-``.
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
        for true in point["theta_true"].values():
            cells += [format_number(true)] + ["-"] * 5
        return cells + ["-", "-", ""]
    diagnostics = point["diagnostics"]
    rhat = diagnostics["split_rhat"]
    for j, true in enumerate(point["theta_true"].values()):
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
    names = list(points[0]["theta_true"]) if points else []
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
        f"data_dir: {index['data_dir']}\n"
        f"subset: {index['subset']}\n"
        f"base_config: {index['base_config']}\n"
        f"runs: {len(points)} ({count_text})\n"
        "\n"
        "rhat: split R-hat, ess: effective sample size, tau: integrated "
        "autocorrelation time,\n"
        "acc: mean acceptance over chains, frozen: chains that did not move, "
        f"flags: R-hat>{RHAT_WARN}, frozen, null (a diagnostic is null)\n"
        "\n" + "\n".join(lines) + "\n"
    )


def collect(args: argparse.Namespace, run_dir: Path, index_path: Path) -> None:
    """Set the status and the diagnostics of every run, and write the summary.

    Args:
        args: The parsed arguments.
        run_dir: Directory of the runs, ``<save-dir>/<factory>``.
        index_path: Path of the index file.
    """
    index = json.loads(index_path.read_text())
    for point in index["points"]:
        # drop the results of an earlier collect, which may be outdated
        for key in ("status", "mean", "std", "diagnostics", "acceptance"):
            point.pop(key, None)
        point["status"] = run_status(run_dir, args.factory, point["run_name"])
        if point["status"] == "complete":
            sidecar = run_dir / f"{args.factory}_mcmc_{point['run_name']}_chain.json"
            point.update(read_diagnostics(sidecar))
    write_index(index_path, index)
    summary_path = run_dir / f"{args.factory}_mcmc_{args.run_prefix}_summary.txt"
    summary = format_summary(index)
    summary_path.write_text(summary)
    print(summary, end="")
    print(f"index: {index_path}")
    print(f"summary: {summary_path}")


def main() -> int:
    """Prepare or collect the runs.

    Returns:
        Exit status: 0 on success.
    """
    args = parse_args()
    run_dir = args.save_dir / args.factory
    index_path = run_dir / f"{args.factory}_mcmc_{args.run_prefix}_index.json"
    if args.collect:
        collect(args, run_dir, index_path)
    else:
        prepare(args, run_dir, index_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
