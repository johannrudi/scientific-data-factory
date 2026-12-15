# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Factory spec `ar1`."""

import sys

from scientific_data_factory.cli import run
from scientific_data_factory.factories.ar1.model import AR1
from scientific_data_factory.factories.ar1.selectors import select_indices
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import time_grid
from scientific_data_factory.priors import GaussianPrior
from scientific_data_factory.variables import Variable

SPEC = FactorySpec(
    name="ar1",
    prior=GaussianPrior(
        parameters=(Variable("rho"), Variable("sigma")),
        mean={"rho": 0.7, "sigma": 0.07},
        stddev={"rho": 0.05, "sigma": 0.01},
    ),
    model=AR1(grid=time_grid(2000, 0.2)),
    accept=AR1.parameters_valid,
    n_replicas=1,
    index_selector=select_indices,
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
