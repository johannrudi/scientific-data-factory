# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Command line interface of the data factory.

Usage::

    data-factory                              # lists factories
    data-factory <factory>                    # lists stages and commands
    data-factory <factory> <stage> [options]  # stage: params | states | stats | finalize | all
    data-factory <factory> manufacture --config <file> [options]
    data-factory <factory> mcmc --config <file> [options]

`all` runs `params`, `states`, and `stats` per split, then `finalize`
once if it ran every split of the spec and the splits have a `train` split.
Every setting of the spec is a flag, e.g. `--splits train=200,test=50`;
`--split` selects one split of the spec and changes no data. `manufacture`
writes a synthetic observation to the likelihood's `observation_file`, and
`mcmc` samples the posterior of the factory's prior params given the data
of its likelihood; both read the same config file.
"""

import argparse
import dataclasses
import sys
from pathlib import Path

from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.finalize import generate_manifest
from scientific_data_factory.naming import check_identifier
from scientific_data_factory.ode import SimulationError
from scientific_data_factory.priors import LoadedPriorParams
from scientific_data_factory.provenance import confirm_clean_tree
from scientific_data_factory.stages import (
    ExecOptions,
    generate_params,
    generate_states,
    generate_stats,
)

STAGES = ("params", "states", "stats", "finalize", "all")
COMMANDS = (*STAGES, "manufacture", "mcmc")

USAGE = """\
data-factory                              # lists factories
data-factory <factory>                    # lists stages and commands
data-factory <factory> <stage> [options]  # stage: params | states | stats | finalize | all
data-factory <factory> manufacture --config <file> [options]
data-factory <factory> mcmc --config <file> [options]"""


def main(argv: list[str] | None = None) -> int:
    """Resolve the factory from the registry and run the command.

    Args:
        argv: Command line arguments; `None` means `sys.argv[1:]`.

    Returns:
        The exit status.
    """
    # import lazily so factory modules can import cli
    from scientific_data_factory.factories import FACTORIES

    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        for name in FACTORIES:
            print(name)
        return 0
    if argv[0] in ("-h", "--help"):
        print(USAGE)
        print()
        print("factories:")
        for name in FACTORIES:
            print(f"  {name}")
        return 0
    if argv[0] not in FACTORIES:
        print(
            f"unknown factory {argv[0]}; known factories: {', '.join(FACTORIES)}",
            file=sys.stderr,
        )
        return 2
    return run(FACTORIES[argv[0]], argv[1:])


class _SpecDefaultsFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Help formatter that shows a default only when it is not `None`."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        """Return the help text, with the default appended unless it is `None`.

        Args:
            action: The argument action.

        Returns:
            The help text.
        """
        if action.default is None:
            return action.help
        return super()._get_help_string(action)


def _build_argument_parser(spec: FactorySpec) -> argparse.ArgumentParser:
    """Build the argument parser of a factory with defaults from its spec.

    Args:
        spec: Factory spec.

    Returns:
        The parser.

    Raises:
        TypeError: If a model setting is not an `int`, `float`, or `str`.
    """
    # turn off abbreviations, so a missing --dt is no prefix of --dtype
    parser = argparse.ArgumentParser(
        prog=f"data-factory {spec.name}",
        formatter_class=_SpecDefaultsFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "stage",
        choices=STAGES,
        help="stage to run",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="split of the spec to run, see --splits; required for params, states, "
        "stats; for all, omitted means every split; not allowed for finalize",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("generated_data"),
        help="directory that receives the generated files",
    )
    parser.add_argument(
        "--n-processes",
        type=int,
        default=1,
        help="processes of the states stage",
    )
    if isinstance(spec.prior, LoadedPriorParams):
        files = ", ".join(f"{k}={v}" for k, v in spec.prior.param_files.items())
        parser.add_argument(
            "--load-params",
            type=Path,
            default=None,
            help=f"parameter file for --split; spec files: {files}",
        )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the config and paths, compute nothing",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run on a dirty git tree without asking; also DATA_FACTORY_ALLOW_DIRTY=1",
    )
    # add one flag per setting of the spec and its components
    try:
        settings = spec.settings()
    except TypeError as exc:
        raise TypeError(f"factory {spec.name!r}: {exc}") from exc
    for name, setting in settings.items():
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            type=setting.type,
            default=setting.default,
            help=setting.help,
        )
    return parser


def _apply_cli_overrides(spec: FactorySpec, args: argparse.Namespace) -> FactorySpec:
    """Return the spec with the settings and the loaded file applied.

    Args:
        spec: Factory spec.
        args: Parsed arguments.

    Returns:
        The spec of this run.

    Raises:
        ValueError: If the resulting spec is invalid.
    """
    spec = spec.with_settings({name: getattr(args, name) for name in spec.settings()})
    load_params = getattr(args, "load_params", None)
    if isinstance(spec.prior, LoadedPriorParams) and load_params is not None:
        prior = dataclasses.replace(
            spec.prior,
            param_files={**spec.prior.param_files, args.split: load_params},
        )
        spec = dataclasses.replace(spec, prior=prior)
    return spec


def _build_config_parser(spec: FactorySpec, command: str) -> argparse.ArgumentParser:
    """Build the argument parser of the `manufacture` or `mcmc` command of a factory.

    The settings come from the config file, so the parser has no setting flags.

    Args:
        spec: Factory spec.
        command: `manufacture` or `mcmc`.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog=f"data-factory {spec.name} {command}",
        formatter_class=_SpecDefaultsFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help=f"TOML config file with the config blocks [spec] and [{command}]",
    )
    if command == "mcmc":
        parser.add_argument(
            "--run-name",
            default=None,
            help="name of the run in the file names; default: the config file's stem",
        )
        parser.add_argument(
            "--save-dir",
            type=Path,
            default=Path("generated_data"),
            help="directory that receives the generated files",
        )
        parser.add_argument(
            "--n-processes",
            type=int,
            default=1,
            help="processes of the sampler; the chain is the same for every value",
        )
    dry_run_help = {
        "manufacture": "manufacture the observation with one solve, print the config "
        "and paths, write nothing",
        "mcmc": "check the config and the data, print the config and paths, sample "
        "and write nothing",
    }
    parser.add_argument("--dry-run", action="store_true", help=dry_run_help[command])
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run on a dirty git tree without asking; also DATA_FACTORY_ALLOW_DIRTY=1",
    )
    return parser


def _config_command(spec: FactorySpec, command: str, argv: list[str]) -> int:
    """Run the `manufacture` or `mcmc` command of one factory.

    Usage errors (the flags, the config file, and every check of the
    preparation) exit with status 2 before the dirty-tree check; errors of
    the sampling and writing propagate.

    Args:
        spec: Factory spec.
        command: `manufacture` or `mcmc`.
        argv: Command line arguments after the command.

    Returns:
        The exit status, `0` on success.

    Raises:
        SystemExit: On a usage error, or on a dirty git tree without
            `--allow-dirty` if the run is not confirmed.
        FileExistsError: If an output file of the run exists.
    """
    # import lazily, so the stages need no sampler module
    from scientific_data_factory.config import load_config
    from scientific_data_factory.manufacture import (
        execute_manufacture,
        manufacture_paths,
        prepare_manufacture,
        print_manufacture_config,
    )
    from scientific_data_factory.mcmc import (
        execute_mcmc,
        mcmc_paths,
        prepare_mcmc,
        print_mcmc_config,
    )

    # parse the flags and check the run name
    parser = _build_config_parser(spec, command)
    args = parser.parse_args(argv)
    run_name = ""
    if command == "mcmc":
        from_stem = args.run_name is None
        run_name = args.config.stem if from_stem else args.run_name
        try:
            check_identifier(run_name, "run name")
        except ValueError as exc:
            parser.error(f"{exc}; pass --run-name" if from_stem else str(exc))
        if args.n_processes < 1:
            parser.error(f"--n-processes must be at least 1, got {args.n_processes}")

    # load and check the config
    try:
        config = load_config(args.config, spec)
    except OSError as exc:
        parser.error(f"cannot read config file {args.config}: {exc.strerror or exc}")
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))

    # prepare the run: manufacture solves once, mcmc reads the data
    usage_errors = (ValueError, TypeError, ImportError, SimulationError, OSError)
    if command == "manufacture":
        try:
            manufacture_run = prepare_manufacture(spec, config)
        except usage_errors as exc:
            parser.error(str(exc))
        paths = manufacture_paths(manufacture_run.spec)
        print_manufacture_config(manufacture_run, paths, args.dry_run)
        if args.dry_run:
            return 0
        confirm_clean_tree(command, args.allow_dirty)
        execute_manufacture(manufacture_run)
        return 0
    try:
        mcmc_run = prepare_mcmc(spec, config)
    except FileNotFoundError as exc:
        parser.error(f"{exc}; write the data first, e.g. with the manufacture command")
    except usage_errors as exc:
        parser.error(str(exc))
    paths = mcmc_paths(mcmc_run.spec, run_name, args.save_dir)
    print_mcmc_config(mcmc_run, paths, args.dry_run)
    if args.dry_run:
        return 0
    confirm_clean_tree(command, args.allow_dirty)
    execute_mcmc(mcmc_run, run_name, args.save_dir, n_processes=args.n_processes)
    return 0


def run(spec: FactorySpec, argv: list[str] | None = None) -> int:
    """Run a stage of one factory from command line arguments.

    Without arguments, prints the stages, `manufacture`, and `mcmc`, one per
    line. The commands `manufacture` and `mcmc` run `_config_command`.

    Args:
        spec: Factory spec.
        argv: Command line arguments after the factory name; `None` means
            `sys.argv[1:]`.

    Returns:
        The exit status, `0` on success. User errors exit with status 2
        through `argparse`; errors from the stages propagate.

    Raises:
        SystemExit: On a user error, or if `all`, `manufacture`, or `mcmc`
            runs on a dirty git tree without `--allow-dirty` and the run is
            not confirmed.
    """
    # build and parse arguments
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        for command in COMMANDS:
            print(command)
        return 0
    if argv[0] in ("manufacture", "mcmc"):
        return _config_command(spec, argv[0], argv[1:])
    parser = _build_argument_parser(spec)
    args = parser.parse_args(argv)

    # check stage and split arguments
    if args.stage == "finalize" and args.split is not None:
        parser.error("finalize reads every split of the spec; omit --split")
    if args.stage not in ("all", "finalize") and args.split is None:
        parser.error(f"--split is required for stage '{args.stage}'")

    # check load_params, stage, and split arguments
    load_params = getattr(args, "load_params", None)
    if load_params is not None and args.stage in ("states", "stats", "finalize"):
        parser.error("--load-params applies to the 'params' stage")
    if load_params is not None and args.split is None:
        parser.error("--load-params needs --split")

    # check the n_processes argument
    if 1 < args.n_processes and args.stage not in ("states", "all"):
        parser.error("--n-processes above 1 applies only to the 'states' stage")

    # apply the settings and create the execution options
    try:
        effective_spec = _apply_cli_overrides(spec, args)
        options = ExecOptions(
            save_dir=args.save_dir, n_processes=args.n_processes, dry_run=args.dry_run
        )
    except ValueError as exc:
        parser.error(str(exc))

    # select the splits to run; finalize needs every split and a train split
    known = list(effective_spec.splits)
    if args.split is not None and args.split not in known:
        parser.error(f"split {args.split!r} is not in the splits {known}; see --splits")
    splits = [args.split] if args.split is not None else known
    has_train = "train" in effective_spec.splits
    if args.stage == "finalize" and not has_train:
        parser.error(
            f"finalize needs a 'train' split for the scales and the validation "
            f"subset, the splits are {known}"
        )

    # ask for user confirmation; a dry run writes nothing, so it needs no confirmation
    if not args.dry_run:
        confirm_clean_tree(args.stage, args.allow_dirty)

    # run stages
    for split in splits:
        if args.stage in ("params", "all"):
            generate_params(effective_spec, split, options)
        if args.stage in ("states", "all"):
            generate_states(effective_spec, split, options)
        if args.stage in ("stats", "all"):
            generate_stats(effective_spec, split, options)
    if args.stage == "finalize" or (args.stage == "all" and args.split is None):
        if has_train:
            generate_manifest(effective_spec, options)
        else:
            print(f"finalize skipped: the splits {known} have no 'train' split")
    return 0
