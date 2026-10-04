import pathlib

import numpy as np
from tqdm import tqdm

from .Lorenz import Lorenz63

# set directory
filesDir = pathlib.Path("./generated_data")

# set filename substring
file_substr = "Ntrain20000"


# load parameters
param = np.load(filesDir / f"lorenz63_{file_substr}_param.npy")
n_param_samples = param.shape[0]

print("#samples", n_param_samples)
print(f"{param.shape}, {param.dtype}")


# set time parameters
time_begin = 0.0
time_end = 100.0
dt = 0.025

# set model parameters
parameter = np.array(
    [
        10.0,  # sigma
        28.0,  # rho
        8.0 / 3.0,  # beta
    ]
)
activation = np.array(
    [
        1.0,  # sigma
        1.0,  # rho
        1.0,  # beta
    ]
)
initial_condition = np.array(
    [
        0.0,  # x
        1.0,  # y
        1.0,  # z
    ]
)

# generate time steps
time_steps = np.arange(time_begin, time_end, dt)
Nt = time_steps.shape[0]

# create model
model = Lorenz63(parameter, activation, initial_condition)

print(f"{dt=}, {Nt=}, {time_begin=}, {time_steps.shape=}")


# generate states
state = np.empty((n_param_samples, 3, Nt), dtype=np.float32)
for i in tqdm(range(n_param_samples)):
    model.set_parameters(param[i])
    y = model.solve(time_begin, time_steps)
    state[i, :, :] = y.astype(np.float32)

print(f"{state.shape=}, {state.dtype=}")


# save files
filesDir.mkdir(parents=True, exist_ok=True)
# np.save(filesDir/f"lorenz63_{file_substr}_state_Nt{Nt}_dt{dt}.npy", state, allow_pickle=False)
# np.save(filesDir/f"lorenz63_timesteps_Nt{Nt}_dt{dt}.npy", time_steps, allow_pickle=False)
