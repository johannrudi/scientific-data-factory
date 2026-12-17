# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Factory specs `fhn` (truncated Gaussian prior) and `fhnsg` (loaded params)."""

import dataclasses
import sys
from pathlib import Path

from scientific_data_factory.cli import run
from scientific_data_factory.factories.fhn.model import FitzhughNagumo
from scientific_data_factory.factories.fhn.selectors import select_indices
from scientific_data_factory.factories.fhn.statistics import SpikeStatistics
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grids import time_grid
from scientific_data_factory.likelihoods import (
    AdditiveNoiseLikelihood,
    ObservationOperator,
)
from scientific_data_factory.noise import AR1Noise
from scientific_data_factory.priors import LoadedPriorParams, TruncatedGaussianPrior
from scientific_data_factory.variables import Variable

# AR(1) noise on every 10th point of the voltage x; sigma is 0.1 times the std
# of x (which was measured at alpha = beta = 0.4 with nt = 1000 and dt = 0.2)
LIKELIHOOD = AdditiveNoiseLikelihood(
    operator=ObservationOperator(("x",), (("timesteps", 10),)),
    noise=AR1Noise(rho=0.7),
    sigma={"x": 0.14},
    observation_file="generated_data/fhn/fhn_observation.npy",
)

SPEC = FactorySpec(
    name="fhn",
    prior=TruncatedGaussianPrior(
        parameters=(Variable("alpha"), Variable("beta")),
        mean={"alpha": 0.4, "beta": 0.4},
        stddev={"alpha": 0.3, "beta": 0.4},
        bounds={"alpha": (-0.2, 1.0), "beta": (-0.4, 1.2)},
    ),
    model=FitzhughNagumo(grid=time_grid(2000, 0.2)),
    statistics=SpikeStatistics(),
    likelihood=LIKELIHOOD,
    index_selector=select_indices,
)

# loaded parameters have no prior density, so fhnsg has no likelihood
SG_SPEC = dataclasses.replace(
    SPEC,
    name="fhnsg",
    likelihood=None,
    prior=LoadedPriorParams(
        parameters=(Variable("alpha"), Variable("beta")),
        param_files={
            "test": Path("params/sg_2d_l20_n210.npy"),  # TODO: placeholder path
            "train": Path("params/sg_2d_l200_n20100.npy"),  # TODO: placeholder path
        },
        stddev={"alpha": 0.3, "beta": 0.4},
    ),
    splits={"test": 210, "train": 20100},
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
