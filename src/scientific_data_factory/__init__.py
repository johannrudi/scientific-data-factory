"""Scientific data factory: synthetic training and test data for inverse problems."""

from scientific_data_factory.cli import run
from scientific_data_factory.grid import TimeGrid
from scientific_data_factory.ode import solve_ode
from scientific_data_factory.prior import (
    GaussianPrior,
    LoadedParams,
    TruncatedGaussianPrior,
)
from scientific_data_factory.spec import FactorySpec
from scientific_data_factory.stages import (
    RunConfig,
    generate_params,
    generate_states,
    generate_stats,
)

__all__ = [
    "FactorySpec",
    "GaussianPrior",
    "LoadedParams",
    "RunConfig",
    "TimeGrid",
    "TruncatedGaussianPrior",
    "generate_params",
    "generate_states",
    "generate_stats",
    "run",
    "solve_ode",
]
