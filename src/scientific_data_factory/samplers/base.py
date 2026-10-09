"""Sampler configs, the common result layout, and ``run_sampler``.

This module imports no sampler package. ``run_sampler`` checks the config and
the installed package, then imports the adapter module of the package lazily.
Every adapter returns a ``SamplerResult`` with the chain of shape
``(n_steps, n_chains, d)``, whatever layout the package uses.
"""

import importlib
import importlib.util
import multiprocessing
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.pool import Pool
from typing import Any, Protocol

import numpy as np

from scientific_data_factory.seeding import POSTERIOR_STAGE, rng_for

# --------------------------------------
# Target
# --------------------------------------


class Target(Protocol):
    """What run_sampler uses of a LogPosterior."""

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the sampled parameters, in column order."""
        ...

    def log_prior(self, theta: np.ndarray) -> float:
        """Return the log prior density, ``-inf`` outside the support.

        Args:
            theta: Parameter vector of shape ``(n_params,)``.

        Returns:
            The log prior density.
        """
        ...

    def log_likelihood(self, theta: np.ndarray) -> float:
        """Return the log-likelihood.

        Args:
            theta: Parameter vector of shape ``(n_params,)``.

        Returns:
            The log-likelihood.
        """
        ...

    def __call__(self, theta: np.ndarray) -> float:
        """Return the log posterior.

        Args:
            theta: Parameter vector of shape ``(n_params,)``.

        Returns:
            ``log_prior + log_likelihood``, ``-inf`` outside the support.
        """
        ...

    def initial_points(self, n: int, seed: int) -> np.ndarray:
        """Draw starting points inside the support.

        Args:
            n: Number of points.
            seed: Seed of ``rng_for(seed, "initial_points", POSTERIOR_STAGE)``.

        Returns:
            Float64 points of shape ``(n, n_params)``.
        """
        ...


# --------------------------------------
# Configs
# --------------------------------------

EMCEE_MOVES = ("de", "stretch", "desnooker")
PINTS_METHODS = (  # gradient-free only
    "MetropolisRandomWalkMCMC",
    "HaarioACMC",
    "HaarioBardenetACMC",
    "DramACMC",
    "RaoBlackwellACMC",
    "PopulationMCMC",
    "SliceDoublingMCMC",
    "SliceStepoutMCMC",
    "DifferentialEvolutionMCMC",
    "DreamMCMC",
    "EmceeHammerMCMC",
)

_EXTRA_HINT = (
    'install the mcmc extra with "uv sync --extra mcmc" or '
    '"pip install scientific-data-factory[mcmc]"'
)


def _check_at_least(value: int, minimum: int, field: str) -> None:
    """Check that an integer field is at least a minimum.

    Args:
        value: Value of the field.
        minimum: Smallest allowed value.
        field: Name of the field, for the message.

    Raises:
        ValueError: If ``value < minimum``.
    """
    if value < minimum:
        raise ValueError(f"{field} must be at least {minimum}, got {value}")


@dataclass(frozen=True)
class EmceeConfig:
    """Settings of emcee's ensemble sampler.

    Attributes:
        n_walkers: Number of walkers, at least 2 and at least ``2 * n_params``.
        move: Proposal move, one of ``EMCEE_MOVES``.
    """

    n_walkers: int = 32
    move: str = "de"

    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If ``n_walkers < 2`` or ``move`` is unknown.
        """
        _check_at_least(self.n_walkers, 2, "n_walkers")
        if self.move not in EMCEE_MOVES:
            raise ValueError(
                f"unknown move {self.move!r}; known: {', '.join(EMCEE_MOVES)}"
            )

    def validate(self, n_params: int, n_steps: int) -> None:
        """Check the config against the number of parameters and steps.

        Args:
            n_params: Number of sampled parameters.
            n_steps: Number of steps per chain.

        Raises:
            ValueError: If ``n_walkers < 2 * n_params`` (emcee's requirement).
        """
        if self.n_walkers < 2 * n_params:
            raise ValueError(
                f"n_walkers must be at least 2 * n_params = {2 * n_params} for "
                f"emcee, got {self.n_walkers}"
            )


@dataclass(frozen=True)
class ReddemceeConfig:
    """Settings of reddemcee's parallel tempering sampler.

    Attributes:
        n_walkers: Number of walkers per temperature, at least 2.
        n_temps: Number of temperatures, at least 2.
        steps_per_sweep: Steps between temperature swaps, at least 1.
    """

    n_walkers: int = 32
    n_temps: int = 4
    steps_per_sweep: int = 1

    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a count is below its minimum.
        """
        _check_at_least(self.n_walkers, 2, "n_walkers")
        _check_at_least(self.n_temps, 2, "n_temps")
        _check_at_least(self.steps_per_sweep, 1, "steps_per_sweep")

    def validate(self, n_params: int, n_steps: int) -> None:
        """Check the config against the number of parameters and steps.

        Args:
            n_params: Number of sampled parameters.
            n_steps: Number of steps per chain.

        Raises:
            ValueError: If ``n_steps`` is not a multiple of ``steps_per_sweep``.
        """
        if n_steps % self.steps_per_sweep != 0:
            raise ValueError(
                f"n_steps {n_steps} is not a multiple of steps_per_sweep "
                f"{self.steps_per_sweep}"
            )


@dataclass(frozen=True)
class PintsConfig:
    """Settings of a PINTS MCMC method.

    Attributes:
        method: Name of a gradient-free PINTS method, one of ``PINTS_METHODS``.
        n_chains: Number of chains, at least 1.
    """

    method: str = "HaarioBardenetACMC"
    n_chains: int = 4

    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If ``method`` is not a gradient-free PINTS method or
                ``n_chains < 1``.
        """
        if self.method not in PINTS_METHODS:
            raise ValueError(
                f"unknown or gradient-based method {self.method!r}; known: "
                f"{', '.join(PINTS_METHODS)}"
            )
        _check_at_least(self.n_chains, 1, "n_chains")

    def validate(self, n_params: int, n_steps: int) -> None:
        """Check nothing beyond ``__post_init__``; PINTS checks its chain minimums.

        Args:
            n_params: Number of sampled parameters.
            n_steps: Number of steps per chain.
        """


SamplerConfig = EmceeConfig | ReddemceeConfig | PintsConfig

# config type per package import name; the adapter is {package}_sampler
SAMPLER_CONFIGS: Mapping[str, type[SamplerConfig]] = {
    "emcee": EmceeConfig,
    "reddemcee": ReddemceeConfig,
    "pints": PintsConfig,
}
_PACKAGES: dict[type, str] = {cls: name for name, cls in SAMPLER_CONFIGS.items()}


def _package_name(config: SamplerConfig) -> str:
    """Return the import name of the package that runs a config.

    Args:
        config: Sampler config.

    Returns:
        ``"emcee"``, ``"reddemcee"``, or ``"pints"``.

    Raises:
        TypeError: If ``config`` is no sampler config.
    """
    try:
        return _PACKAGES[type(config)]
    except KeyError:
        raise TypeError(f"unknown sampler config {type(config).__name__}") from None


def require_package(config: SamplerConfig) -> None:
    """Check that the package of a config is installed, without importing it.

    Args:
        config: Sampler config.

    Raises:
        ImportError: If ``importlib.util.find_spec`` finds no package; the
            message names the extra to install.
        TypeError: If ``config`` is no sampler config.
    """
    package = _package_name(config)
    if importlib.util.find_spec(package) is None:
        raise ImportError(f"{package} is not installed; {_EXTRA_HINT}")


# --------------------------------------
# Result
# --------------------------------------


@dataclass(frozen=True, eq=False)
class SamplerResult:
    """Result of one run in the layout common to every package.

    ``eq=False``, since the fields are arrays.

    Attributes:
        chain: Float64 chain of shape ``(n_steps, n_chains, d)``.
        log_posterior: Float64 log posterior of shape ``(n_steps, n_chains)``.
        acceptance: Float64 fraction of steps that moved, shape ``(n_chains,)``.
        info: JSON values: ``package``, ``version``, and sampler-specific entries.
    """

    chain: np.ndarray
    log_posterior: np.ndarray
    acceptance: np.ndarray
    info: Mapping[str, Any]


# --------------------------------------
# Running
# --------------------------------------


def run_sampler(
    target: Target,
    config: SamplerConfig,
    n_steps: int,
    seed: int,
    n_processes: int = 1,
    progress: bool = True,
) -> SamplerResult:
    """Run the package of a config on a target.

    Calls ``config.validate(len(target.names), n_steps)`` and
    ``require_package(config)``, then imports the adapter module of the
    package lazily and calls its ``run``.

    Args:
        target: Log posterior to sample, for example a ``LogPosterior``.
        config: Sampler config; its type selects the package.
        n_steps: Number of steps per chain, at least 1.
        seed: Seed of the initial points and of the sampler's random draws.
        n_processes: Number of processes; above 1, emcee and reddemcee use a
            spawned process pool and PINTS ``set_parallel``.
        progress: Show emcee's and reddemcee's progress bars and PINTS's
            screen log.

    Returns:
        The chain, log posterior, acceptance fractions, and info of the run.

    Raises:
        ValueError: If ``n_steps < 1``, ``n_processes < 1``, or
            ``config.validate`` fails.
        ImportError: If the package is missing; the message names the extra
            (``uv sync --extra mcmc`` or
            ``pip install scientific-data-factory[mcmc]``).
        TypeError: If ``config`` is no sampler config.
    """
    _check_at_least(n_steps, 1, "n_steps")
    _check_at_least(n_processes, 1, "n_processes")
    config.validate(len(target.names), n_steps)
    require_package(config)
    # import the adapter lazily, so base needs no sampler package
    adapter = importlib.import_module(
        f"scientific_data_factory.samplers.{_package_name(config)}_sampler"
    )
    return adapter.run(target, config, n_steps, seed, n_processes, progress)


def package_seeds(seed: int, n: int) -> tuple[int, ...]:
    """Return independent seeds, one per random stream of a package.

    Args:
        seed: Seed of the run.
        n: Number of seeds, at least 1.

    Returns:
        ``rng_for(seed, "sampler", POSTERIOR_STAGE).integers(2**32, size=n)``
        as Python ints.

    Raises:
        ValueError: If ``n < 1``.
    """
    _check_at_least(n, 1, "n")
    rng = rng_for(seed, "sampler", POSTERIOR_STAGE)
    return tuple(int(s) for s in rng.integers(2**32, size=n))


@contextmanager
def process_pool(n_processes: int) -> Iterator[Pool | None]:
    """Yield a spawned process pool, or ``None`` for a single process.

    The pool uses ``multiprocessing.get_context("spawn")``, so the target is
    pickled into fresh processes; it is closed on exit.

    Args:
        n_processes: Number of processes.

    Yields:
        A pool of ``n_processes`` processes for ``n_processes > 1``, else ``None``.
    """
    if n_processes <= 1:
        yield None
        return
    with multiprocessing.get_context("spawn").Pool(n_processes) as pool:
        yield pool


@contextmanager
def seeded_global_numpy(seed: int) -> Iterator[None]:
    """Seed np.random's global state, and restore the previous state on exit.

    The previous state is restored also when the body raises.

    Args:
        seed: Seed of the global state.

    Yields:
        Nothing; the body runs with the seeded global state.
    """
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def acceptance_fraction(chain: np.ndarray) -> np.ndarray:
    """Return the fraction of steps per chain in which any coordinate changed.

    The denominator is the number of transitions, ``n_steps - 1``: a chain of
    ``n_steps`` entries has ``n_steps - 1`` steps between them.

    Args:
        chain: Chain of shape ``(n_steps, n_chains, d)``.

    Returns:
        Float64 array of shape ``(n_chains,)``; NaN for every chain when the
        chain has fewer than 2 steps, since it has no transition.

    Raises:
        ValueError: If the chain is not 3-dimensional.
    """
    chain = np.asarray(chain)
    if chain.ndim != 3:
        raise ValueError(
            f"chain must have shape (n_steps, n_chains, d), got shape {chain.shape}"
        )
    if chain.shape[0] < 2:
        return np.full(chain.shape[1], np.nan)
    moved = np.any(chain[1:] != chain[:-1], axis=2)
    return moved.mean(axis=0, dtype=np.float64)
