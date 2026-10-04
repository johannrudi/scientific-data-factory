"""Deterministic random number generators per split, stage, sample, and replica."""

import zlib

import numpy as np

PARAMS_STAGE = 1
STATES_STAGE = 2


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
        split: Split name.
        stage: Stage number, ``PARAMS_STAGE`` or ``STATES_STAGE``.
        sample: Sample index; ``None`` for a generator shared by the whole stage.
        replica: Replica index of the sample.

    Returns:
        A ``numpy.random.Generator`` seeded from the key.
    """
    key = [seed, zlib.crc32(split.encode()), stage]
    if sample is not None:
        key += [sample, replica]
    return np.random.default_rng(np.random.SeedSequence(key))
