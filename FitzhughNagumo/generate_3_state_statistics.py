import argparse
import pathlib

import numpy as np
from tqdm import tqdm

from .FitzhughNagumo import FitzhughNagumo

# set time parameters
time_begin = 0.0  # [ms]
time_end = 400.0  # [ms]
dt = 0.2  # [ms]

# set time steps
timesteps = np.arange(time_begin, time_end, dt)
Nt = timesteps.shape[0]

# set spike paramters
spike_threshold = 1.5
spike_delta_threshold = 1.0

# set directory and prefix for file names
outputDir = pathlib.Path("./generated_data")
file_prefix = "fhn"


def generate(n_samples=1000, fileSubStr="Ntrain", dtype=np.float32):
    # set filenames
    file_state = f"{file_prefix}_{fileSubStr}{n_samples}_state_Nt{Nt}_dt{dt}.npy"
    file_state_stats = f"{file_prefix}_{fileSubStr}{n_samples}_state_stats.npy"

    # load data
    state = np.load(outputDir / file_state)

    print(f"{outputDir=}")
    print(f"{file_state=}")
    print(f"state:     {state.shape}, {state.dtype}")
    assert state.shape[0] == n_samples

    # generate statistics
    state_stats = np.empty((n_samples, 2), dtype=dtype)
    for i in tqdm(range(n_samples)):
        spike_rate, spike_duration = FitzhughNagumo.compute_spike_rate_and_duration(
            state[i, 0],
            timesteps,
            spike_threshold,
            spike_delta_threshold,
        )
        state_stats[i, 0] = spike_rate
        state_stats[i, 1] = spike_duration

    print(f"{state_stats.shape=}, {state_stats.dtype=}")
    print(f"{file_state_stats=}")

    # save files
    outputDir.mkdir(parents=True, exist_ok=True)
    np.save(outputDir / file_state_stats, state_stats, allow_pickle=False)


###############################################################################

if __name__ == "__main__":
    # process arguments
    parser = argparse.ArgumentParser(description="Generator for state statistics.")
    parser.add_argument(
        "--n_samples",
        type=int,
        required=True,
        help="Number of samples to process",
    )
    parser.add_argument(
        "--fileSubStr",
        type=str,
        required=True,
        help="Substring for input and output file",
    )
    args = parser.parse_args()

    # run data generator
    generate(**vars(args))
