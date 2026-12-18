# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Factory spec `ar1`."""

import sys

import numpy as np

from scientific_data_factory.cli import run
from scientific_data_factory.factories.ar1.model import AR1
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import time_grid
from scientific_data_factory.priors import GaussianPrior
from scientific_data_factory.subsets import RepresentativeShellSelector, ShellTargets
from scientific_data_factory.variables import Variable

# Representative samples: 13 points per shell for train, 5 for validation and
# test, with rotation offsets that give each subset its own points
INDEX_SELECTOR = RepresentativeShellSelector(
    targets={
        "train": ShellTargets((0.25, 0.5, 0.75), 13),
        "validation": ShellTargets((0.25, 0.5, 0.75), 5, offset=np.pi / 36.0),
        "test": ShellTargets((0.25, 0.5, 0.75), 5, offset=np.pi / 18.0),
    }
)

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
    index_selector=INDEX_SELECTOR,
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
