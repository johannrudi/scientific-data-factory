import numpy as np


class Prior:

    #   Variables:
    #
    #   np.array: mean
    #   np.array: stddev

    def __init__(self, mean, stddev):
        self.mean = mean
        self.stddev = stddev
        assert self.mean.shape == self.stddev.shape, (
            self.mean.shape,
            self.stddev.shape,
        )

    def sample(self, bounds, n_samples):
        cov = np.diag(self.stddev**2)
        samples = np.empty((n_samples, len(self.mean)))
        Ns = n_samples
        while 0 < Ns:
            s = np.random.default_rng().multivariate_normal(self.mean, cov, Ns)
            idx_accept = np.logical_and(
                np.logical_and(bounds[0, 0] <= s[:, 0], s[:, 0] <= bounds[0, 1]),
                np.logical_and(bounds[1, 0] <= s[:, 1], s[:, 1] <= bounds[1, 1]),
            )
            Na = np.count_nonzero(idx_accept)
            if 0 < Na:
                i = n_samples - Ns
                samples[i : i + Na, :] = s[idx_accept, :]
                Ns = Ns - Na
        return samples
