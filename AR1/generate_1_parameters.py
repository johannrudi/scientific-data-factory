import argparse
import pathlib
import numpy as np


# set prior parameters
prior_mean = np.array([
    0.8,
    0.07
])
prior_stddev = np.array([
    0.05,
    0.01
])

# set directory
outputDir = pathlib.Path('./generated_data')


def generate(n_samples=1000, n_repeat=1, fileSubStr='Ntrain', dtype=np.float32):
    # set filename
    file_param = f"ar1_{fileSubStr}{n_samples*n_repeat}_param.npy"

    print(f"{prior_mean=}")
    print(f"{prior_stddev=}")
    print(f"#samples={n_samples}")
    print(f"#repeat={n_repeat}")

    # generate parameters
    param = np.random.multivariate_normal(prior_mean, np.diag(prior_stddev**2), n_samples)

    # repeat parameters
    param = np.repeat(param, n_repeat, axis=0)

    # set dtype and shuffle
    param = param.astype(dtype)
    np.random.shuffle(param)

    print(f"{param.shape=}, {param.dtype=}")
    print(f"{outputDir=}")
    print(f"{file_param=}")

    # save files
    np.save(outputDir/file_param, param, allow_pickle=False)

###############################################################################

if __name__ == "__main__":
    # process arguments
    parser = argparse.ArgumentParser(description="Generator for parameters.")
    parser.add_argument(
            "--n_samples",
            type=int,
            required=True,
            help="Number of samples to generate"
    )
    parser.add_argument(
            "--n_repeat",
            type=int,
            default=1,
            help="Number of times to repeat each generated sample"
    )
    parser.add_argument(
            "--fileSubStr",
            type=str,
            default="",
            help="Substring to include in the output file"
    )
    args = parser.parse_args()

    # run data generator
    generate(n_samples=args.n_samples, n_repeat=args.n_repeat, fileSubStr=args.fileSubStr)
