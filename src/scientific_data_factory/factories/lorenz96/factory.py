# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Factory spec `lorenz96`."""

import sys

import numpy as np

from scientific_data_factory.cli import run
from scientific_data_factory.factories.lorenz96.model import Lorenz96
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import time_grid
from scientific_data_factory.likelihoods import (
    AdditiveNoiseLikelihood,
    ObservationOperator,
)
from scientific_data_factory.noise import GaussianNoise
from scientific_data_factory.priors import GaussianPrior
from scientific_data_factory.subsets import RepresentativeShellSelector, ShellTargets
from scientific_data_factory.variable_maps.elementwise import Exp
from scientific_data_factory.variables import Variable

# White Gaussian noise on the even sites at every time point; sigma is 0.1
# times the std of a site (which was measured as 3.64 at forcing 8 over 1000
# time units)
OBSERVED_STATES = tuple(f"x{k}" for k in range(0, 40, 2))
LIKELIHOOD = AdditiveNoiseLikelihood(
    operator=ObservationOperator(OBSERVED_STATES),
    noise=GaussianNoise(),
    sigma=dict.fromkeys(OBSERVED_STATES, 0.36),
    observation_file="generated_data/lorenz96/lorenz96_observation.npy",
)

# Representative samples of the one-dimensional prior: at most 2 points per
# shell, so the subsets differ by their quantiles
INDEX_SELECTOR = RepresentativeShellSelector(
    targets={
        "train": ShellTargets((0.1, 0.3, 0.5, 0.7, 0.9), 2),
        "validation": ShellTargets((0.2, 0.6), 2),
        "test": ShellTargets((0.4, 0.8), 2),
    }
)

SPEC = FactorySpec(
    name="lorenz96",
    prior=GaussianPrior(
        parameters=(Variable("log_forcing"),),
        mean={"log_forcing": float(np.log(8.0))},
        stddev={"log_forcing": 0.2},
    ),
    prior_to_model_maps=(Exp(Variable("log_forcing"), "forcing"),),
    model=Lorenz96(grid=time_grid(2000, 0.05)),
    likelihood=LIKELIHOOD,
    index_selector=INDEX_SELECTOR,
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
