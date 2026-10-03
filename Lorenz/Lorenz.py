import numpy as np
import scipy.integrate

class Lorenz63:

#   Variables:
#
#   float[3]: parameter = [sigma, rho, beta]
#   int[3]:   active
#   float[3]: initial_condition

    def __init__(self, parameter, activation, initial_condition):
        self.parameter = parameter
        self.active    = 0.0 < activation
        assert self.parameters_valid(), self.parameter
        self.initial_condition = initial_condition

    def get_parameters(self):
        return self.parameter[self.active]

    def set_parameters(self, p_inversion):
        self.parameter[self.active] = p_inversion

    def parameters_valid(self):
        return 0 < self.parameter[0] and \
               0 < self.parameter[1] and \
               0 < self.parameter[2]

    def get_initial_condition(self):
        return self.initial_condition

    def set_initial_condition(self, initial_condition):
        self.initial_condition = initial_condition

#
#   ODE System
#

    def ode_eq(self, t, state_t):
        ''' Computes the right-hand side of the ODE.
            d/dt x = sigma * (y - x)
            d/dt y = x * (rho - z) - y
            d/dt z = x*y - beta*z
        '''
        assert not np.isnan(state_t).any()
        x_dt = self.parameter[0] * (state_t[1] - state_t[0])
        y_dt = state_t[0] * (self.parameter[1] - state_t[2]) - state_t[1]
        z_dt = state_t[0] * state_t[1] - self.parameter[2] * state_t[2]
        # return right-hand side
        return np.array([x_dt, y_dt, z_dt])

#
#   ODE Solver
#

    def solve(self, t0, ts):
        # run scipy integrator
        sol = scipy.integrate.solve_ivp(
                self.ode_eq,
                [t0, ts[-1]],
                self.initial_condition,
                method='BDF',
                t_eval=ts
        )
        # return solution
        return sol.y

    def create_empty_solution(self, t0, ts):
        return np.empty([3, ts.size])

#
#   Summary statistics
#

