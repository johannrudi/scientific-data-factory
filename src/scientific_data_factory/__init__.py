"""Scientific data factory: synthetic training and test data for inverse problems."""

from scientific_data_factory.cli import run
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grid import Axis, Grid, RectilinearGrid, TimeGrid
from scientific_data_factory.model import Model
from scientific_data_factory.ode import solve_ode
from scientific_data_factory.prior import (
    GaussianFieldPrior,
    GaussianPrior,
    LoadedParams,
    TruncatedGaussianPrior,
)
from scientific_data_factory.stages import (
    RunConfig,
    generate_params,
    generate_states,
    generate_stats,
)
from scientific_data_factory.statistics import Statistics
from scientific_data_factory.variable import Variable, VariableLayout

__all__ = [
    "Axis",
    "FactorySpec",
    "GaussianFieldPrior",
    "GaussianPrior",
    "Grid",
    "LoadedParams",
    "Model",
    "RectilinearGrid",
    "RunConfig",
    "Statistics",
    "TimeGrid",
    "TruncatedGaussianPrior",
    "Variable",
    "VariableLayout",
    "generate_params",
    "generate_states",
    "generate_stats",
    "run",
    "solve_ode",
]
