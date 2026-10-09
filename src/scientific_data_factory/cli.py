"""Command line interface of the data factory.

Usage::

    data-factory                              # lists factories
    data-factory <factory>                    # lists stages
    data-factory <factory> <stage> [options]  # stage: params | states | stats | finalize | all
    data-factory <factory> mcmc --config <file> [options]

``all`` runs ``params``, ``states``, and ``stats`` per split, then ``finalize``
once if it ran every split of the spec. ``mcmc`` samples the posterior of the
factory's parameters given an observation manufactured from a config file.
"""

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Any

from scientific_data_factory.naming import check_identifier
from scientific_data_factory.ode import SimulationError
from scientific_data_factory.parallel import resolve_processes
from scientific_data_factory.prior import LoadedParams
from scientific_data_factory.provenance import confirm_clean_tree, stage_spec_hashes
from scientific_data_factory.record import generate_record
from scientific_data_factory.spec import FactorySpec, TimeGrid
from scientific_data_factory.stages import (
    RunConfig,
    generate_params,
    generate_states,
    generate_stats,
)

STAGES = ("params", "states", "stats", "finalize", "all")
COMMANDS = (*STAGES, "mcmc")

USAGE = """\
data-factory                              # lists factories
data-factory <factory>                    # lists stages
data-factory <factory> <stage> [options]  # stage: params | states | stats | finalize | all
data-factory <factory> mcmc --config <file> [options]"""


def main(argv: list[str] | None = None) -> int:
    """Resolve the factory from the registry and run the command.

    Args:
        argv: Command line arguments; ``None`` means ``sys.argv[1:]``.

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
    """Help formatter that shows a default only when it is not ``None``."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        """Return the help text, with the default appended unless it is ``None``.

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
        TypeError: If a model option is not an ``int``, ``float``, or ``str``.
    """
    parser = argparse.ArgumentParser(
        prog=f"data-factory {spec.name}",
        formatter_class=_SpecDefaultsFormatter,
    )
    split_sizes = ", ".join(f"{k}={v}" for k, v in spec.splits.items())
    parser.add_argument(
        "stage",
        choices=STAGES,
        help="stage to run",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="split name; required for params, states, stats; for all, omitted "
        f"means every split of the spec ({', '.join(spec.splits)}); not allowed "
        "for finalize",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help=f"distinct parameter samples; default: from the split ({split_sizes})",
    )
    parser.add_argument(
        "--n-replicas",
        type=int,
        default=spec.n_replicas,
        help="replicas per sample; above 1 only for stochastic models",
    )
    parser.add_argument(
        "--Nt",
        type=int,
        default=spec.time_grid.Nt,
        help="number of time points",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=spec.time_grid.dt,
        help="time step",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=spec.seed,
        help="base seed",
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
        default=None,
        help="processes of the states stage; default 1; 0 means all usable CPUs; "
        "the files are identical for every value",
    )
    if isinstance(spec.prior, LoadedParams):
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
    model = spec.model
    for opt in type(model).cli_options:
        value = getattr(model, opt)
        kind = type(value)
        if kind not in (int, float, str):
            raise TypeError(
                f"factory {spec.name!r}: model option {opt!r} has type "
                f"{kind.__name__}, expected int, float, or str"
            )
        parser.add_argument(
            f"--{opt.replace('_', '-')}",
            type=kind,
            default=value,
            help=f"model option {opt}",
        )
    return parser


def _apply_cli_overrides(spec: FactorySpec, args: argparse.Namespace) -> FactorySpec:
    """Return the spec with the model options, loaded file, and replicas applied.

    Args:
        spec: Factory spec.
        args: Parsed arguments.

    Returns:
        The spec of this run.

    Raises:
        ValueError: If the resulting spec is invalid.
        TypeError: If the model has options but is not a dataclass.
    """
    changes: dict[str, Any] = {"n_replicas": args.n_replicas}
    options = type(spec.model).cli_options
    if options:
        model = spec.model
        # narrow the protocol to a dataclass for dataclasses.replace
        if not dataclasses.is_dataclass(model) or isinstance(model, type):
            raise TypeError(
                f"factory {spec.name!r}: a model with options must be a dataclass"
            )
        changes["model"] = dataclasses.replace(
            model, **{opt: getattr(args, opt) for opt in options}
        )
    load_params = getattr(args, "load_params", None)
    if isinstance(spec.prior, LoadedParams) and load_params is not None:
        changes["prior"] = dataclasses.replace(
            spec.prior,
            param_files={**spec.prior.param_files, args.split: load_params},
        )
    return dataclasses.replace(spec, **changes)


def _build_mcmc_parser(spec: FactorySpec) -> argparse.ArgumentParser:
    """Build the argument parser of the ``mcmc`` command of a factory.

    Args:
        spec: Factory spec.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog=f"data-factory {spec.name} mcmc",
        formatter_class=_SpecDefaultsFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="TOML file with the observation, simulation, and sampler settings",
    )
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
        "--dry-run",
        action="store_true",
        help="validate the config with one solve, print the config and paths, "
        "sample and write nothing",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run on a dirty git tree without asking; also DATA_FACTORY_ALLOW_DIRTY=1",
    )
    return parser


def _mcmc_command(spec: FactorySpec, argv: list[str]) -> int:
    """Run the ``mcmc`` command of one factory.

    Usage errors (the run name, the config file, and every check of
    ``prepare_mcmc``) exit with status 2 before the dirty-tree check; errors
    of the sampling and writing propagate.

    Args:
        spec: Factory spec.
        argv: Command line arguments after ``mcmc``.

    Returns:
        The exit status, ``0`` on success.

    Raises:
        SystemExit: On a usage error, or on a dirty git tree without
            ``--allow-dirty`` if the run is not confirmed.
        FileExistsError: If an output file of the run exists.
    """
    # import lazily, since mcmc imports noise, which imports the factories
    from scientific_data_factory.mcmc import (
        execute_mcmc,
        load_mcmc_config,
        mcmc_paths,
        prepare_mcmc,
        print_mcmc_config,
    )

    # parse the flags and check the run name
    parser = _build_mcmc_parser(spec)
    args = parser.parse_args(argv)
    from_stem = args.run_name is None
    run_name: str = args.config.stem if from_stem else args.run_name
    try:
        check_identifier(run_name, "run name")
    except ValueError as exc:
        parser.error(f"{exc}; pass --run-name" if from_stem else str(exc))

    # load and check the config with one solve
    try:
        config = load_mcmc_config(args.config, spec)
    except OSError as exc:
        parser.error(f"cannot read config file {args.config}: {exc.strerror or exc}")
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    try:
        mcmc_run = prepare_mcmc(spec, config)
    except (ValueError, TypeError, ImportError, SimulationError) as exc:
        parser.error(str(exc))

    paths = mcmc_paths(mcmc_run.spec, run_name, args.save_dir)
    print_mcmc_config(mcmc_run, paths, args.dry_run)
    if args.dry_run:
        return 0
    confirm_clean_tree("mcmc", args.allow_dirty)
    execute_mcmc(mcmc_run, run_name, args.save_dir, config_path=args.config)
    return 0


def run(spec: FactorySpec, argv: list[str] | None = None) -> int:
    """Run a stage of one factory from command line arguments.

    Without arguments, prints the stages and ``mcmc``, one per line. The
    command ``mcmc`` runs ``_mcmc_command``.

    Args:
        spec: Factory spec.
        argv: Command line arguments after the factory name; ``None`` means
            ``sys.argv[1:]``.

    Returns:
        The exit status, ``0`` on success. User errors exit with status 2
        through ``argparse``; errors from the stages propagate.

    Raises:
        SystemExit: On a user error, or if ``all`` or ``mcmc`` runs on a dirty
            git tree without ``--allow-dirty`` and the run is not confirmed.
    """
    # build and parse arguments
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        for command in COMMANDS:
            print(command)
        return 0
    if argv[0] == "mcmc":
        return _mcmc_command(spec, argv[1:])
    parser = _build_argument_parser(spec)
    args = parser.parse_args(argv)

    # check stage and split arguments
    if args.stage == "finalize" and args.split is not None:
        parser.error("finalize reads every split of the spec; omit --split")
    if args.stage not in ("all", "finalize") and args.split is None:
        parser.error(f"--split is required for stage {args.stage}")

    # check load_params, stage, and split arguments
    load_params = getattr(args, "load_params", None)
    if load_params is not None and args.stage in ("states", "stats", "finalize"):
        parser.error("--load-params applies to the params stage")
    if load_params is not None and args.split is None:
        parser.error("--load-params needs --split")

    # check the n_processes argument
    if args.n_processes is not None and args.stage not in ("states", "all"):
        parser.error("--n-processes applies to the states stage")
    if args.n_processes is not None and args.n_processes < 0:
        parser.error("--n-processes must be 0 or more")

    # create the target splits and num samples per split
    splits: list[str] = [args.split] if args.split is not None else list(spec.splits)
    sizes: dict[str, int] = {}
    for split in splits:
        n_samples = (
            args.n_samples if args.n_samples is not None else spec.splits.get(split)
        )
        if n_samples is None:
            parser.error(
                f"split {split!r} is not in the spec, give --n-samples; "
                f"known splits: {', '.join(spec.splits)}"
            )
        sizes[split] = n_samples

    # hash the spec as defined in code, before the overrides
    registry_hashes = stage_spec_hashes(spec)

    # create the target runs
    n_processes = 1 if args.n_processes is None else resolve_processes(args.n_processes)
    try:
        effective_spec = _apply_cli_overrides(spec, args)
        time_grid = TimeGrid(Nt=args.Nt, dt=args.dt, t0=spec.time_grid.t0)
        runs = [
            RunConfig(
                split=split,
                n_samples=n_samples,
                n_replicas=effective_spec.n_replicas,
                time_grid=time_grid,
                seed=args.seed,
                save_dir=args.save_dir,
                dry_run=args.dry_run,
                spec_hashes=registry_hashes,
                n_processes=n_processes,
            )
            for split, n_samples in sizes.items()
        ]
    except ValueError as exc:
        parser.error(str(exc))

    # ask for user confirmation; a dry run writes nothing, so it needs no confirmation
    if not args.dry_run:
        confirm_clean_tree(args.stage, args.allow_dirty)

    # run stages
    for runconfig in runs:
        if args.stage in ("params", "all"):
            generate_params(effective_spec, runconfig)
        if args.stage in ("states", "all"):
            generate_states(effective_spec, runconfig)
        if args.stage in ("stats", "all"):
            generate_stats(effective_spec, runconfig)
    if args.stage in ("finalize", "all") and set(sizes) == set(spec.splits):
        generate_record(effective_spec, runs)
    return 0
