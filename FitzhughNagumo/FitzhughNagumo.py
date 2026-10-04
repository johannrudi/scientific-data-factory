import numpy as np
import scipy.integrate


class FitzhughNagumo:

    #   Variables:
    #
    #   float[3]: parameter
    #   int[3]:   active
    #   float:    stimulus

    def __init__(self, parameter, activation, stimulus):
        self.parameter = parameter
        self.active = 0.0 < activation
        self.stimulus = stimulus
        # assert self.parameters_valid(), self.parameter

    def get_parameters(self):
        return self.parameter[self.active]

    def set_parameters(self, p_inversion):
        self.parameter[self.active] = p_inversion
        # assert self.parameters_valid(), self.parameter

    def parameters_valid(self):
        return (
            (
                1.0 - 2.0 / 3.0 * self.parameter[1] < self.parameter[0]
                and self.parameter[0] < 1.0
            )
            and (0.0 < self.parameter[1] and self.parameter[1] < 1.0)
            and (self.parameter[1] < self.parameter[2] ** 2)
        )

    #
    #   ODE System
    #

    def ode_eq(self, t, state_t):
        """Computes right-hand side of the FitzHugh-Nagumo equations.

        The system models neuron dynamics with voltage x and recovery variable y:
            dx/dt = gamma * (x - x^3/3 + y + zeta)
            dy/dt = -1/gamma * (x - alpha + beta*y)

        Parameters:
            t: current time
            state_t: [x, y] current state vector

        Model parameters (self.parameter = [alpha, beta, gamma]):
            alpha: excitation threshold
            beta: recovery rate
            gamma: time scale separation
            zeta: external stimulus (self.stimulus)

        Stability constraints for equilibrium point:
            1 - 2*beta/3 < alpha < 1
            0 < beta < 1
            beta < gamma^2
        """
        del t  # unused
        assert not np.isnan(state_t).any()
        x_dt = self.parameter[2] * (
            state_t[0] - state_t[0] ** 3 / 3.0 + state_t[1] + self.stimulus
        )
        y_dt = (
            -1.0
            / self.parameter[2]
            * (state_t[0] - self.parameter[0] + self.parameter[1] * state_t[1])
        )
        # return right-hand side
        return np.array([x_dt, y_dt])

    def ode_ic(self):
        """Returns initial condition."""
        return np.array([0.0, 0.0])

    #
    #   ODE Solver
    #

    def solve(self, t0, ts):
        # run scipy integrator
        sol = scipy.integrate.solve_ivp(
            self.ode_eq, [t0, ts[-1]], self.ode_ic(), method="BDF", t_eval=ts
        )
        # return solution
        return sol.y

    def create_empty_solution(self, t0, ts):
        del t0  # unused
        return np.empty([2, ts.size])

    #
    #   Summary statistics
    #

    @staticmethod
    def compute_spike_indicator(state0, threshold, delta_threshold):
        # compute indicator for spikes
        indicator = np.empty_like(state0)
        indicator[state0 <= threshold] = 0.0
        indicator[state0 > threshold] = 1.0
        # compute gradient of indicator
        indicator_grad = np.zeros_like(indicator)
        indicator_grad[1:] = indicator[1:] - indicator[0:-1]
        # eliminate spikes below delta threshold
        idx_begin = np.where(0.0 < indicator_grad)[0]
        for i in range(len(idx_begin) - 1):
            state_min = np.amin(state0[idx_begin[i] : idx_begin[i + 1]])
            state_max = np.amax(state0[idx_begin[i] : idx_begin[i + 1]])
            if state_max - state_min < delta_threshold:
                indicator[idx_begin[i] : idx_begin[i + 1]] = 0.0
        # re-compute gradient of indicator
        indicator_grad[1:] = indicator[1:] - indicator[0:-1]
        return indicator, indicator_grad

    @staticmethod
    def compute_spike_rate_and_duration(
        state0, time_steps_ms, threshold, delta_threshold
    ):
        indicator, indicator_grad = FitzhughNagumo.compute_spike_indicator(
            state0, threshold, delta_threshold
        )
        n_spikes = np.count_nonzero(0.0 < indicator_grad)
        if 1 < n_spikes:
            spike_rate = float(n_spikes) / time_steps_ms[-1] * 1.0e3
        else:
            spike_rate = np.nan
        if 1 <= n_spikes:
            duration = np.trapezoid(indicator, time_steps_ms) / float(n_spikes)
        else:
            duration = 0.0
        return spike_rate, duration
