import argparse
import pathlib

import numpy as np

from .Prior import Prior

# set prior parameters
prior_mean = np.array(
    [
        0.4,
        0.4,
    ],
)
prior_stddev = np.array(
    [
        0.3,
        0.4,
    ],
)
prior_bounds = np.array(
    [
        [-0.2, 1.0],
        [-0.4, 1.2],
    ]
)

# set directory and prefix for file names
outputDir = pathlib.Path("./generated_data")
file_prefix = "fhn"


def generate(n_samples=1000, fileSubStr="Ntrain", dtype=np.float32):
    # set filename
    file_param = f"{file_prefix}_{fileSubStr}{n_samples}_param.npy"

    print(f"{prior_mean=}")
    print(f"{prior_stddev=}")
    print(f"{prior_bounds=}")
    print(f"#samples={n_samples}")

    # generate parameters
    prior = Prior(prior_mean, prior_stddev)
    param = prior.sample(prior_bounds, n_samples)

    # set dtype and shuffle
    param = param.astype(dtype)
    np.random.shuffle(param)

    print(f"{param.shape=}, {param.dtype=}")
    print(f"{outputDir=}")
    print(f"{file_param=}")

    # save files
    outputDir.mkdir(parents=True, exist_ok=True)
    np.save(outputDir / file_param, param, allow_pickle=False)


###############################################################################

if __name__ == "__main__":
    # process arguments
    parser = argparse.ArgumentParser(description="Generator for parameters.")
    parser.add_argument(
        "--n_samples",
        type=int,
        required=True,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--fileSubStr",
        type=str,
        default="",
        help="Substring to include in the output file",
    )
    args = parser.parse_args()

    # run data generator
    generate(**vars(args))
