# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""MCMC sampling at every representative point of a subset of a generated data set.

- the representative points are read from the record of the data set
  (``index_sets[subset]["representative"]["rows"]``) and the params file of the
  split that holds the subset
- each point gets its own config file, the base TOML with only the
  ``theta_true`` line replaced, so that every run's sidecar records the
  ``theta_true`` that the run used
- every point is checked first with ``data-factory <factory> mcmc --dry-run``;
  if any point is rejected (e.g. ``theta_true`` outside the support of the
  prior), no sampling run starts
- the sampling runs go one after another through ``data-factory <factory> mcmc``,
  with the run name ``{run_prefix}{row}``; a point whose chain sidecar already
  exists is skipped, so a rerun resumes where the last one stopped
- an index file ``{factory}_mcmc_{run_prefix}_index.json`` in
  ``<save-dir>/<factory>/`` lists every point with its run and diagnostics

Run from the root directory:

    uv run python examples/mcmc_sampling_fhn_representative.py \\
        --data-dir generated_data/fhn \\
        --base-config examples/mcmc_fhn_config.toml \\
        --save-dir runs
"""

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

THETA_TRUE_LINE = re.compile(r"^theta_true\s*=.*$", re.MULTILINE)
RUN_PREFIX_PATTERN = re.compile(r"^[a-z]+$")


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Run MCMC at every representative point of a data set subset."
    )
    parser.add_argument("--factory", default="fhn", help="factory name (default: fhn)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="directory of the generated data set, holding its record",
    )
    parser.add_argument(
        "--subset",
        default="test",
        help="subset of the record (default: test)",
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        required=True,
        help="base TOML config; its theta_true line is replaced per point",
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
        help="run name prefix, lowercase letters only (default: rep)",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="pass --allow-dirty to the sampling runs",
    )
    parser.add_argument(
        "--dry-run-only",
        action="store_true",
        help="write the configs and run the dry runs, but do not sample",
    )
    return parser.parse_args()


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


def mcmc_command(
    factory: str, config: Path, run_name: str, save_dir: Path
) -> list[str]:
    """Build the ``data-factory <factory> mcmc`` command of one point.

    Args:
        factory: Factory name.
        config: Config file of the point.
        run_name: Run name of the point.
        save_dir: Save directory of the runs.

    Returns:
        The command as a list of arguments.
    """
    return [
        "uv",
        "run",
        "data-factory",
        factory,
        "mcmc",
        "--config",
        str(config),
        "--run-name",
        run_name,
        "--save-dir",
        str(save_dir),
    ]


def chain_sidecar(save_dir: Path, factory: str, run_name: str) -> Path:
    """Return the path of a run's chain sidecar, which exists only for a complete run.

    Args:
        save_dir: Save directory of the runs.
        factory: Factory name.
        run_name: Run name.

    Returns:
        Path of the chain sidecar.
    """
    return save_dir / factory / f"{factory}_mcmc_{run_name}_chain.json"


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


def main() -> int:
    """Check every representative point with a dry run, then sample each one.

    Returns:
        Exit status: 0 if every point ran or was skipped, 1 otherwise.
    """
    args = parse_args()
    if not RUN_PREFIX_PATTERN.match(args.run_prefix):
        raise SystemExit(f"invalid --run-prefix {args.run_prefix!r}: must match [a-z]+")
    factory = args.factory
    save_dir = args.save_dir
    config_dir = save_dir / factory / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    # read the points and write one config per point
    names, rows, thetas = read_representative_points(
        args.data_dir, factory, args.subset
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
    print(f"{len(points)} representative points of subset {args.subset!r}")

    # check every point with a dry run before any sampling starts
    rejected = []
    for point in points:
        command = mcmc_command(
            factory, Path(point["config"]), point["run_name"], save_dir
        )
        done = subprocess.run(
            [*command, "--dry-run"], capture_output=True, text=True, check=False
        )
        status = "ok" if done.returncode == 0 else f"rejected (exit {done.returncode})"
        print(f"dry run {point['run_name']} {point['theta_true']}: {status}")
        if done.returncode != 0:
            rejected.append(point["run_name"])
            print(done.stderr.strip())
    if rejected:
        print(f"{len(rejected)} point(s) rejected, no sampling: {', '.join(rejected)}")
        return 1
    if args.dry_run_only:
        print("dry runs only: no sampling")
        return 0

    # sample each point, skipping complete runs and continuing after a failure
    index_path = save_dir / factory / f"{factory}_mcmc_{args.run_prefix}_index.json"
    for i, point in enumerate(points, start=1):
        sidecar = chain_sidecar(save_dir, factory, point["run_name"])
        print(f"===== point {i}/{len(points)}: {point['run_name']} =====")
        if sidecar.exists():
            print(f"skipped: {sidecar} exists")
            point["status"] = "complete"
        else:
            command = mcmc_command(
                factory, Path(point["config"]), point["run_name"], save_dir
            )
            if args.allow_dirty:
                command.append("--allow-dirty")
            done = subprocess.run(command, check=False)
            point["status"] = "complete" if done.returncode == 0 else "failed"
        if point["status"] == "complete":
            point.update(read_diagnostics(sidecar))
        # rewrite the index after every point, so it is current if interrupted
        index_path.write_text(
            json.dumps(
                {
                    "data_dir": str(args.data_dir),
                    "subset": args.subset,
                    "base_config": str(args.base_config),
                    "points": points,
                },
                indent=2,
            )
            + "\n"
        )

    failed = [p["run_name"] for p in points if p.get("status") == "failed"]
    print(f"index: {index_path}")
    if failed:
        print(f"{len(failed)} run(s) failed: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
