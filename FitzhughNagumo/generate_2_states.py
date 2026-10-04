import argparse
import pathlib

import numpy as np
from tqdm import tqdm

from .FitzhughNagumo import FitzhughNagumo

# set time parameters
time_begin = 0.0  # [ms]
time_end = 400.0  # [ms]
dt = 0.2  # [ms]

# set model parameters
parameter = np.array(
    [
        0.7,  # alpha
        0.8,  # beta
        3.0,  # gamma
    ]
)
activation = np.array(
    [
        1.0,  # alpha
        1.0,  # beta
        0.0,  # gamma
    ]
)
stimulus = -0.4

# set time steps
timesteps = np.arange(time_begin, time_end, dt)
Nt = timesteps.shape[0]

# set directory and prefix for file names
outputDir = pathlib.Path("./generated_data")
file_prefix = "fhn"


def generate(n_samples=1000, fileSubStr="Ntrain", dtype=np.float32):
    # set filenames
    file_param = f"{file_prefix}_{fileSubStr}{n_samples}_param.npy"
    file_state = f"{file_prefix}_{fileSubStr}{n_samples}_state_Nt{Nt}_dt{dt}.npy"
    file_timesteps = f"{file_prefix}_timesteps_Nt{Nt}_dt{dt}.npy"

    # load parameters
    param = np.load(outputDir / file_param)

    print(f"{outputDir=}")
    print(f"{file_param=}")
    print(f"{param.shape=}, {param.dtype=}")
    assert param.shape[0] == n_samples

    # create FHN model
    fhn = FitzhughNagumo(parameter, activation, stimulus)

    print(f"{Nt=}, {dt=}, {time_begin=}, {time_end=}, {timesteps.shape=}")

    # generate states
    state = np.empty((n_samples, 2, Nt), dtype=dtype)
    for i in tqdm(range(n_samples)):
        fhn.set_parameters(param[i])
        y = fhn.solve(time_begin, timesteps)
        state[i, :, :] = y.astype(dtype)

    print(f"{state.shape=}, {state.dtype=}")
    print(f"{file_state=}")
    print(f"{file_timesteps=}")

    # save files
    outputDir.mkdir(parents=True, exist_ok=True)
    np.save(outputDir / file_state, state, allow_pickle=False)
    np.save(outputDir / file_timesteps, timesteps, allow_pickle=False)


###############################################################################

if __name__ == "__main__":
    # process arguments
    parser = argparse.ArgumentParser(description="Generator for states.")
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
