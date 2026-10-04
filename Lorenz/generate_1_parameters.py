import pathlib

import numpy as np

from .Prior import Prior

# set directory
filesDir = pathlib.Path("./generated_data")

# set filename substring
file_substr = "Ntrain20000"

# set number of samples
n_param_samples = 2000


# set prior of parameters (use: stddev = mean/3 * 0.9)
prior_mean = np.array(
    [
        10.0,  # sigma
        28.0,  # rho
        8.0 / 3.0,  # beta
    ]
)
prior_stddev = np.array(
    [
        3.0,  # sigma
        8.4,  # rho
        0.8,  # beta
    ]
)
prior_bounds = np.array(
    [
        [0.0, 20.0],  # sigma
        [0.0, 56.0],  # rho
        [0.0, 5.4],  # beta
    ]
)

print("#samples", n_param_samples)
print(f"{prior_mean=}")
print(f"{prior_stddev=}")
print(f"{prior_bounds=}")


# generate parameters
prior = Prior(prior_mean, prior_stddev)
param = prior.sample(prior_bounds, n_param_samples)

# shuffle
param = param.astype(np.float32)
np.random.shuffle(param)

print(f"{param.shape=}, {param.dtype=}")


# save files
filesDir.mkdir(parents=True, exist_ok=True)
# np.save(filesDir/f"lorenz63_{file_substr}_param.npy", param, allow_pickle=False)
