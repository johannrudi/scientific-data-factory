# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Deterministic random number generators per split, stage, sample, and replica."""

import zlib

import numpy as np

PARAMS_STAGE = 1
STATES_STAGE = 2
FINALIZE_STAGE = 3
POSTERIOR_STAGE = 4


def rng_for(
    seed: int,
    split: str,
    stage: int,
    sample: int | None = None,
    replica: int = 0,
) -> np.random.Generator:
    """Return the generator for one stage, split, sample, and replica.

    Args:
        seed: Base seed of the factory.
        split: Split or subset name.
        stage: Stage number, ``PARAMS_STAGE``, ``STATES_STAGE``,
            ``FINALIZE_STAGE``, or ``POSTERIOR_STAGE``.
        sample: Sample index; ``None`` for a generator shared by the whole stage.
        replica: Replica index of the sample.

    Returns:
        A ``numpy.random.Generator`` seeded from the key.
    """
    key = [seed, zlib.crc32(split.encode()), stage]
    if sample is not None:
        key += [sample, replica]
    return np.random.default_rng(np.random.SeedSequence(key))
