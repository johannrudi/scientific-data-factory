import argparse
import pathlib
import numpy as np
from tqdm import tqdm


# set directory
outputDir = pathlib.Path('./generated_data')


def simulate_ar1(param, n_vars, Nt, dt):
    ''' Creates auto-correlated identically distributed noise using an
    Autoregressive model (AR 1).

        noise_t = rho * noise_t-1 + eps

    where

        -1 < rho < +1
        noise_0 ~ N(0, stddev^2/dt^2)
        eps     ~ N(0, stddev^2/dt^2 * (1 - rho^2))
    '''
    correlation_factor, noise_stddev = param

    stddev_total = noise_stddev/dt
    stddev_iid   = noise_stddev/dt * np.sqrt(1.0 - correlation_factor**2)
    noise_iid    = np.random.normal(0.0, stddev_iid, (n_vars, Nt))

    y = np.empty((n_vars, Nt))

    # calculate time steps
    y[:,0] = np.random.normal(0.0, stddev_total, n_vars)
    for i in range(1, Nt):
        y[:,i] = correlation_factor * y[:,i-1] + noise_iid[:,i]

    return y


def generate(n_samples=1000, n_repeat=1, n_vars=1, Nt=2000, dt=0.2, fileSubStr='Ntrain', dtype=np.float32):
    # set filenames
    file_param = f"ar1_{fileSubStr}{n_samples*n_repeat}_param.npy"
    file_state = f"ar1_{fileSubStr}{n_samples*n_repeat}_state_Nt{Nt}_dt{dt}.npy"
    file_timesteps = f"ar1_timesteps_Nt{Nt}_dt{dt}.npy"

    # load parameters
    param = np.load(outputDir/file_param)

    print(f"{outputDir=}")
    print(f"{file_param=}")
    print(f"{param.shape=}, {param.dtype=}")
    assert param.shape[0] == n_samples*n_repeat

    print(f"{n_vars=}, {Nt=}, {dt=}")

    # generate states
    state = np.empty((n_samples*n_repeat, n_vars, Nt), dtype=dtype)
    for i in tqdm(range(n_samples*n_repeat)):
        y = simulate_ar1(param[i], n_vars, Nt, dt)
        state[i,:,:] = y.astype(dtype)

    print(f"{state.shape=}, {state.dtype=}")
    print(f"{file_state=}")

    # generate timesteps
    time_begin = 0.0
    time_end   = Nt*dt
    timesteps = np.arange(time_begin, time_end, dt)

    print(f"{time_begin=}, {time_end=}")
    print(f"{timesteps.shape=}, {timesteps.dtype=}")
    print(f"{file_timesteps=}")

    # save files
    outputDir.mkdir(parents=True, exist_ok=True)
    np.save(outputDir/file_state, state, allow_pickle=False)
    np.save(outputDir/file_timesteps, timesteps, allow_pickle=False)

###############################################################################

if __name__ == "__main__":
    # process arguments
    parser = argparse.ArgumentParser(description="Generator for states.")
    parser.add_argument(
            "--n_samples",
            type=int,
            required=True,
            help="Number of samples to process"
    )
    parser.add_argument(
            "--n_repeat",
            type=int,
            default=1,
            help="Number of times to repeat each generated sample"
    )
    parser.add_argument(
            "--n_vars",
            type=int,
            default=2,
            help="Number of state variables"
    )
    parser.add_argument(
            "--Nt",
            type=int,
            default=2000,
            help="Number of time steps"
    )
    parser.add_argument(
            "--dt",
            type=float,
            default=0.2,
            help="Length of one time step"
    )
    parser.add_argument(
            "--fileSubStr",
            type=str,
            required=True,
            help="Substring for input and output file"
    )
    args = parser.parse_args()

    # run data generator
    generate(**vars(args))
