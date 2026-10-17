# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Factory specs ``fhn`` (truncated Gaussian prior) and ``fhnsg`` (loaded params)."""

import dataclasses
import sys
from pathlib import Path

from scientific_data_factory.cli import run
from scientific_data_factory.factories.fhn.model import FitzhughNagumo
from scientific_data_factory.factories.fhn.selectors import select_indices
from scientific_data_factory.factories.fhn.statistics import SpikeStatistics
from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grid import TimeGrid
from scientific_data_factory.prior import LoadedParams, TruncatedGaussianPrior
from scientific_data_factory.variable import Variable

SPEC = FactorySpec(
    name="fhn",
    prior=TruncatedGaussianPrior(
        variables=(Variable("alpha"), Variable("beta")),
        mean=(0.4, 0.4),
        stddev=(0.3, 0.4),
        bounds=(
            (-0.2, 1.0),
            (-0.4, 1.2),
        ),
    ),
    model=FitzhughNagumo(),
    grid=TimeGrid(Nt=2000, dt=0.2),
    statistics=SpikeStatistics(),
    index_selector=select_indices,
)

SG_SPEC = dataclasses.replace(
    SPEC,
    name="fhnsg",
    prior=LoadedParams(
        variables=(Variable("alpha"), Variable("beta")),
        param_files={
            "test": Path("params/sg_2d_l20_n210.npy"),  # TODO: placeholder path
            "train": Path("params/sg_2d_l200_n20100.npy"),  # TODO: placeholder path
        },
        stddev=(0.3, 0.4),
    ),
    splits={"test": 210, "train": 20100},
)

if __name__ == "__main__":
    sys.exit(run(SPEC))
