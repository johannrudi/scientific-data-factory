# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Factory spec ``lorenz63``."""

import sys

from scientific_data_factory.cli import run
from scientific_data_factory.factories.lorenz63.model import Lorenz63
from scientific_data_factory.factories.lorenz63.selectors import select_indices
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grid import TimeGrid
from scientific_data_factory.prior import TruncatedGaussianPrior
from scientific_data_factory.variable import Variable

SPEC = FactorySpec(
    name="lorenz63",
    prior=TruncatedGaussianPrior(
        variables=(Variable("sigma"), Variable("rho"), Variable("beta")),
        mean=(10.0, 28.0, 8.0 / 3.0),
        stddev=(3.0, 8.4, 0.8),
        bounds=(
            (0.0, 20.0),
            (0.0, 56.0),
            (0.0, 5.4),
        ),
    ),
    model=Lorenz63(),
    grid=TimeGrid(Nt=4000, dt=0.025),
    accept=Lorenz63.parameters_valid,
    index_selector=select_indices,
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
