# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Factory spec `lorenz63`."""

import sys

from scientific_data_factory.cli import run
from scientific_data_factory.factories.lorenz63.model import Lorenz63
from scientific_data_factory.factories.lorenz63.selectors import select_indices
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import time_grid
from scientific_data_factory.priors import TruncatedGaussianPrior
from scientific_data_factory.variables import Variable

SPEC = FactorySpec(
    name="lorenz63",
    prior=TruncatedGaussianPrior(
        parameters=(Variable("sigma"), Variable("rho"), Variable("beta")),
        mean={"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0},
        stddev={"sigma": 3.0, "rho": 8.4, "beta": 0.8},
        bounds={"sigma": (0.0, 20.0), "rho": (0.0, 56.0), "beta": (0.0, 5.4)},
    ),
    model=Lorenz63(grid=time_grid(4000, 0.025)),
    accept=Lorenz63.parameters_valid,
    index_selector=select_indices,
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
