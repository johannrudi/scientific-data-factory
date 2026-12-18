# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Factory spec `lorenz63`."""

import sys

import numpy as np

from scientific_data_factory.cli import run
from scientific_data_factory.factories.lorenz63.model import Lorenz63
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import time_grid
from scientific_data_factory.likelihoods import (
    AdditiveNoiseLikelihood,
    ObservationOperator,
)
from scientific_data_factory.noise import AR1Noise
from scientific_data_factory.priors import TruncatedGaussianPrior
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

# AR(1) noise on every 10th point of x, y, and z; sigma is 0.1 times the std
# of each variable (which was measured at sigma = 10, rho = 28, beta = 2.66666
# with nt = 2000 and dt = 0.025)
LIKELIHOOD = AdditiveNoiseLikelihood(
    operator=ObservationOperator(("x", "y", "z"), (("timesteps", 10),)),
    noise=AR1Noise(rho=0.7),
    sigma={"x": 0.79, "y": 0.87, "z": 0.80},
    observation_file="generated_data/lorenz63/lorenz63_observation.npy",
)

SPEC = FactorySpec(
    name="lorenz63",
    prior=TruncatedGaussianPrior(
        parameters=(Variable("sigma"), Variable("rho"), Variable("beta")),
        mean={"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0},
        stddev={"sigma": 3.0, "rho": 8.4, "beta": 0.8},
        bounds={"sigma": (0.0, 20.0), "rho": (0.0, 56.0), "beta": (0.0, 5.4)},
    ),
    model=Lorenz63(grid=time_grid(4000, 0.025)),
    likelihood=LIKELIHOOD,
    accept=Lorenz63.parameters_valid,
    index_selector=INDEX_SELECTOR,
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
