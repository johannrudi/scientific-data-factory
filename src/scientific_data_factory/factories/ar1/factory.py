# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Factory spec ``ar1``."""

import sys

from scientific_data_factory.cli import run
from scientific_data_factory.factories.ar1.model import AR1
from scientific_data_factory.factories.ar1.selectors import select_indices
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grid import TimeGrid
from scientific_data_factory.prior import GaussianPrior
from scientific_data_factory.variable import Variable

SPEC = FactorySpec(
    name="ar1",
    prior=GaussianPrior(
        variables=(Variable("rho"), Variable("sigma")),
        mean=(0.7, 0.07),
        stddev=(0.05, 0.01),
    ),
    model=AR1(),
    grid=TimeGrid(Nt=2000, dt=0.2),
    accept=AR1.parameters_valid,
    n_replicas=1,
    index_selector=select_indices,
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
