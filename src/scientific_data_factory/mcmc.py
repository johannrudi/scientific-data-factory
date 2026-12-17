# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""MCMC runs of a factory's posterior: the checks before sampling, and the run.

A run is a pure function of the spec and the `[spec]` and `[mcmc]` config
blocks (`config.py`). `prepare_mcmc` applies the settings, builds the
`LogPosterior` of `posterior.py`, and checks the likelihood's data, so usage
errors surface before the sampler starts; `execute_mcmc` turns the log
posterior into a `SamplerResult` and writes the log posterior and the chain
with their sidecars. The data document themselves; the sidecars hold the
data files with their sha256.
"""

import dataclasses
import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from scientific_data_factory.config import ConfigFile, McmcConfig, require_block
from scientific_data_factory.diagnostics import summarize
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.io import NpyStore, factory_dir, sha256_file, writing
from scientific_data_factory.naming import MCMC_DATATYPES, mcmc_file_name
from scientific_data_factory.posterior import LogPosterior
from scientific_data_factory.samplers.base import require_package, run_sampler
from scientific_data_factory.seeding import POSTERIOR_STAGE
from scientific_data_factory.sidecar import Activity, sidecar_path, write_sidecar
from scientific_data_factory.stages import _print_block
from scientific_data_factory.summary import SummaryAccumulator
from scientific_data_factory.variables import Variable, VariableLayout

RHAT_WARN = 1.1

# --------------------------------------
# Preparation
# --------------------------------------


@dataclass(frozen=True)
class McmcRun:
    """Everything a run needs before sampling, checked.

    Attributes:
        spec: Factory spec with the settings of `[spec]` applied.
        config: Config with an `[mcmc]` config block.
        log_posterior: Log posterior of the spec, its data checked and read.
        inputs: File and sha256 of each data file of the likelihood.
    """

    spec: FactorySpec
    config: ConfigFile
    log_posterior: LogPosterior
    inputs: tuple[Mapping[str, str], ...]

    @property
    def mcmc(self) -> McmcConfig:
        """The `[mcmc]` config block."""
        return require_block(self.config, "mcmc")


def prepare_mcmc(spec: FactorySpec, config: ConfigFile) -> McmcRun:
    """Check a run and build its log posterior.

    Applies the settings of `[spec]`, checks that the sampler package is
    installed, and checks and reads the likelihood's data.

    Args:
        spec: Factory spec.
        config: Config with an `[mcmc]` config block.

    Returns:
        The checked run.

    Raises:
        ValueError: If the config has no `[mcmc]` config block, a setting is
            rejected, the spec has no likelihood, or the data do not fit the
            model output.
        TypeError: If a setting makes a spec without a prior density or with
            a stochastic model.
        ImportError: If the sampler package is not installed.
        FileNotFoundError: If a data file of the likelihood is missing.
    """
    block: McmcConfig = require_block(config, "mcmc")
    spec = spec.with_settings(config.spec_settings)
    log_posterior = LogPosterior(spec)
    require_package(block.sampler)
    likelihood = log_posterior.likelihood
    likelihood.check_data(spec.model)
    inputs = tuple(
        {"file": str(path.resolve()), "sha256": sha256_file(path)}
        for path in likelihood.data_files(spec.model)
    )
    return McmcRun(spec=spec, config=config, log_posterior=log_posterior, inputs=inputs)


def mcmc_paths(spec: FactorySpec, run_name: str, save_dir: Path) -> dict[str, Path]:
    """Return the path of each output file of a run.

    Args:
        spec: Factory spec.
        run_name: Name of the run.
        save_dir: Root output directory.

    Returns:
        The path of each `MCMC_DATATYPES` entry, in that order, under
        `factory_dir(save_dir, spec)`.

    Raises:
        ValueError: If the run name is not a valid name token.
    """
    directory = factory_dir(save_dir, spec)
    return {
        datatype: directory / mcmc_file_name(spec.name, run_name, datatype)
        for datatype in MCMC_DATATYPES
    }


def print_mcmc_config(run: McmcRun, paths: Mapping[str, Path], dry_run: bool) -> None:
    """Print the resolved config, the data files, and the output paths, as the stages do.

    Args:
        run: Checked run.
        paths: Output path per datatype.
        dry_run: Print that nothing is written.
    """
    spec = run.spec
    block = run.mcmc
    lines = {
        "factory": spec.name,
        "likelihood": type(run.log_posterior.likelihood).__name__,
        "grid": spec.model.grid.describe(),
        "sampler": block.sampler,
        "n_steps": block.n_steps,
        "seed": block.seed,
    }
    inputs = [Path(entry["file"]) for entry in run.inputs]
    _print_block(f"{spec.name} mcmc", lines, inputs, list(paths.values()), dry_run)


# --------------------------------------
# Execution
# --------------------------------------


class _Block(NamedTuple):
    """One output array of a run and the extra content of its sidecar.

    Attributes:
        data: Rows-first array written in one block.
        dtype: Dtype of the file.
        variable_layout: Layout of the flat vectors in `data`, one column
            and one summary entry per variable.
        summary_extra: Entries added to the summary.
    """

    data: np.ndarray
    dtype: type[np.floating]
    variable_layout: VariableLayout
    summary_extra: Mapping[str, Any] = MappingProxyType({})


def _format_value(value: float | None) -> str:
    """Return a diagnostic value for printing.

    Args:
        value: Value, or `None` if it is not computable.

    Returns:
        `null` or the value with 4 significant digits.
    """
    return "null" if value is None else f"{value:.4g}"


def _pool(
    values: list[float | None], pick: Callable[[list[float]], float]
) -> float | None:
    """Return one value of the elements of a variable, skipping `None`.

    Args:
        values: Diagnostic per element, `None` where not computable.
        pick: `max` or `min`.

    Returns:
        `pick` of the computable values, `None` if there is none.
    """
    computable = [v for v in values if v is not None]
    return pick(computable) if computable else None


def _report_diagnostics(
    variable_layout: VariableLayout,
    diagnostics: Mapping[str, Any],
    acceptance: list[float | None],
) -> None:
    """Print the diagnostics to stdout and warnings to stderr.

    One line per variable; an array variable shows the maximum split R-hat
    and autocorrelation time and the minimum ESS over its elements.

    Args:
        variable_layout: Layout of the sampled variables.
        diagnostics: Output of `summarize`, one entry per element.
        acceptance: Acceptance fraction per chain, `None` where not finite.
    """
    print(
        f"diagnostics (discard {diagnostics['discard']}, kept {diagnostics['n_kept']}):"
    )
    rhat = diagnostics["split_rhat"]
    tau = diagnostics["autocorr_time"]
    ess = diagnostics["ess"]
    high: list[str] = []
    for v in variable_layout.variables:
        part = variable_layout.slices[v.name]
        max_rhat = _pool(rhat[part], max)
        max_tau = _pool(tau[part], max)
        min_ess = _pool(ess[part], min)
        if max_rhat is not None and max_rhat > RHAT_WARN:
            high.append(v.name)
        if v.grid.shape:
            print(
                f"  {v.name} (shape {v.grid.shape}): max split R-hat "
                f"{_format_value(max_rhat)}, max tau {_format_value(max_tau)}, "
                f"min ESS {_format_value(min_ess)}"
            )
        else:
            print(
                f"  {v.name}: split R-hat {_format_value(max_rhat)}, tau "
                f"{_format_value(max_tau)}, ESS {_format_value(min_ess)}"
            )
    print(f"  acceptance: {', '.join(_format_value(a) for a in acceptance)}")

    # warn on a run that has not mixed
    if any(v is None for v in (*rhat, *tau, *ess)):
        print(
            f"warning: some diagnostics are null: {diagnostics['note']}",
            file=sys.stderr,
        )
    if diagnostics["n_frozen_chains"] > 0:
        print(
            f"warning: {diagnostics['n_frozen_chains']} chains did not move in the "
            "kept steps",
            file=sys.stderr,
        )
    if high:
        print(
            f"warning: split R-hat above {RHAT_WARN} for {', '.join(high)}; the "
            "chains have not mixed",
            file=sys.stderr,
        )


def execute_mcmc(
    run: McmcRun,
    run_name: str,
    save_dir: Path,
    *,
    n_processes: int = 1,
    progress: bool = True,
) -> dict[str, Path]:
    """Sample the posterior of a checked run and write its arrays.

    The arrays are the log posterior and the chain. Their sidecars have the
    posterior view of the spec, the data files with their sha256 as the
    activity's inputs, and under `mcmc` the config, the run name, the
    sampler, and `n_steps`. All sidecar content except the summaries fed by
    the writers is checked as strict JSON before the first file is written;
    the chain's sidecar, written last, marks a complete run.

    Args:
        run: Checked run from `prepare_mcmc`.
        run_name: Name of the run, a valid name token.
        save_dir: Root output directory.
        n_processes: Number of processes of the sampler; the chain does not
            depend on it.
        progress: Show the sampler's progress output.

    Returns:
        The path per datatype of the written arrays.

    Raises:
        FileExistsError: If an output array or sidecar exists; the message
            lists every existing file.
        ValueError: If the sidecar content is not strict JSON, for example a
            NaN in the sampler's info.
        TypeError: If the sidecar content cannot be written as JSON.
    """
    spec = run.spec
    block = run.mcmc
    paths = mcmc_paths(spec, run_name, save_dir)
    existing = [
        p for path in paths.values() for p in (path, sidecar_path(path)) if p.exists()
    ]
    if existing:
        listing = "\n".join(f"  {p}" for p in existing)
        raise FileExistsError(
            f"MCMC run {run_name!r} has existing files:\n{listing}\ndelete them or "
            "choose another --run-name"
        )

    # sample
    activity = Activity.start("mcmc")
    result = run_sampler(
        run.log_posterior,
        block.sampler,
        block.n_steps,
        block.seed,
        n_processes,
        progress,
    )
    chain = np.asarray(result.chain, dtype=np.float64)
    log_post = np.asarray(result.log_posterior, dtype=np.float64)
    n_steps, n_chains = chain.shape[:2]

    # compute and check every sidecar part that can fail before writing
    diagnostics = summarize(chain, n_steps // 2)
    acceptance = [
        float(a) if np.isfinite(a) else None
        for a in np.asarray(result.acceptance, dtype=np.float64)
    ]
    info = dict(result.info)
    seed = {
        "sampler": block.seed,
        "stage": POSTERIOR_STAGE,
        "keys": ["initial_points", "sampler"],
    }
    extra = {
        "mcmc": {
            "config": run.config.record(),
            "run_name": run_name,
            "sampler": {
                "name": type(block.sampler).package,
                **dataclasses.asdict(block.sampler),
            },
            "n_steps": block.n_steps,
        }
    }
    try:
        json.dumps(
            {
                "diagnostics": diagnostics,
                "acceptance": acceptance,
                "info": info,
                "extra": extra,
                "seed": seed,
                "inputs": run.inputs,
                "activity": activity.record(),
            },
            allow_nan=False,
        )
    except (ValueError, TypeError) as exc:
        raise type(exc)(
            f"MCMC run {run_name!r}: the sidecar content is not strict JSON, "
            f"nothing written: {exc}"
        ) from exc

    store = NpyStore()
    variable_layout = spec.prior.variable_layout
    blocks = {
        "logpost": _Block(
            log_post,
            np.float32,
            VariableLayout(tuple(Variable(f"chain{i}") for i in range(n_chains))),
        ),
        "chain": _Block(
            chain,
            np.float32,
            variable_layout,
            summary_extra={
                "diagnostics": diagnostics,
                "acceptance": acceptance,
                "info": info,
            },
        ),
    }
    for datatype in paths:
        b = blocks[datatype]
        acc = SummaryAccumulator(b.variable_layout)
        with writing(store, paths[datatype], b.data.shape, b.dtype, summary=acc) as w:
            w.write(slice(0, b.data.shape[0]), b.data)
        written = dataclasses.replace(
            w.info,
            columns=b.variable_layout.variables,
            summary={**acc.result(), **b.summary_extra},
        )
        write_sidecar(
            written,
            activity.finish(seed=seed, inputs=run.inputs),
            spec.posterior_view(),
            extra=extra,
        )

    _report_diagnostics(variable_layout, diagnostics, acceptance)
    return paths
