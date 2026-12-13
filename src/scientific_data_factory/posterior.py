# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Log posterior of a factory's parameters given a manufactured observation.

The log posterior is a pure function of the spec, the observation operator, the
noise model, and the observation, all frozen and picklable, so it can be passed
to a process pool or an external MCMC sampler as is.
"""

import dataclasses
from dataclasses import dataclass

import numpy as np

from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.grid import Grid
from scientific_data_factory.model import Model
from scientific_data_factory.noise import Noise
from scientific_data_factory.ode import SimulationError
from scientific_data_factory.prior import DensityPrior, rejection_sample
from scientific_data_factory.seeding import POSTERIOR_STAGE, rng_for
from scientific_data_factory.variable import Variable

# --------------------------------------
# Prior
# --------------------------------------


def _check_spec(spec: FactorySpec) -> DensityPrior:
    """Check that a spec has a prior density and a deterministic model.

    Args:
        spec: Factory spec.

    Returns:
        ``spec.prior``, narrowed to a prior with a log density.

    Raises:
        TypeError: If the prior is no ``DensityPrior`` or the model is
            stochastic.
    """
    prior = spec.prior
    if not isinstance(prior, DensityPrior):
        raise TypeError(
            f"factory {spec.name!r}: prior {type(spec.prior).__name__} has no "
            "log_density, a posterior needs a prior density"
        )
    if type(spec.model).stochastic:
        raise TypeError(
            f"factory {spec.name!r}: model {type(spec.model).__name__} is stochastic; "
            "the log posterior needs a deterministic model"
        )
    return prior


def _log_prior(spec: FactorySpec, sampled_params: np.ndarray) -> float:
    """Return the log prior density, ``-inf`` outside the support.

    Args:
        spec: Factory spec whose prior has a log density.
        sampled_params: Sampled params of shape `(n_sampled_params,)`.

    Returns:
        `spec.prior.log_density(sampled_params)`, or `-inf` if `spec.accept` is
        set and rejects the completed params.

    Raises:
        TypeError: If the prior has no log density or the model is stochastic.
    """
    prior = _check_spec(spec)
    if spec.accept is not None and not bool(
        np.asarray(spec.accept(spec.complete_params(sampled_params[None])), dtype=bool)[
            0
        ]
    ):
        return -np.inf
    return float(prior.log_density(sampled_params))


# --------------------------------------
# Observation Operator
# --------------------------------------


@dataclass(frozen=True)
class ObservationOperator:
    """Observed state variables and the stride per grid axis.

    Attributes:
        state_names: Names of the observed state variables, in output order.
        strides: ``(axis, k)`` pairs: every ``k``-th point of that axis is
            observed; an axis not listed has stride 1. Pairs keep the operator
            hashable.
    """

    state_names: tuple[str, ...]
    strides: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        """Validate the state names and the strides.

        Raises:
            ValueError: If ``state_names`` is empty or has duplicates, an axis
                is listed twice in ``strides``, or a stride is below 1.
        """
        if not self.state_names:
            raise ValueError("state_names must not be empty")
        if len(set(self.state_names)) != len(self.state_names):
            raise ValueError(f"state_names has duplicates: {self.state_names}")
        axes = [axis for axis, _ in self.strides]
        if len(set(axes)) != len(axes):
            raise ValueError(f"strides lists an axis twice: {axes}")
        for axis, stride in self.strides:
            if stride < 1:
                raise ValueError(
                    f"stride of axis {axis!r} must be at least 1, got {stride}"
                )

    def check(self, model: Model) -> Grid:
        """Check the operator against a model, before any solve.

        Args:
            model: Model whose state names and grid are observed.

        Returns:
            The observed grid ``model.grid.subgrid(dict(strides))``, its
            points copied bit for bit.

        Raises:
            ValueError: If a name is not a state variable of the model, a
                stride names an axis the grid does not have, or fewer than 2
                points remain.
        """
        grid = model.grid
        observed = grid.subgrid(dict(self.strides))
        if observed.n_points < 2:
            raise ValueError(
                f"the grid ({grid.describe()}) with strides {dict(self.strides)} "
                f"leaves {observed.n_points} observed point, need at least 2"
            )
        known = [v.name for v in model.states]
        unknown = [n for n in self.state_names if n not in known]
        if unknown:
            raise ValueError(f"unknown state names {unknown}; known: {list(known)}")
        return observed

    def observe(self, model: Model, state: np.ndarray) -> tuple[np.ndarray, Grid]:
        """Return the observed rows of a trajectory on the observed subgrid.

        Args:
            model: Model whose `states` label the rows of `state` and
                whose grid carries it.
            state: Trajectory of shape ``(n_state_vars, *model.grid.shape)``.

        Returns:
            The rows for ``state_names`` at every ``k``-th point per axis, the
            grid points flattened, shape ``(n_obs_vars, n_obs_points)``; and
            the observed grid of `check`.

        Raises:
            ValueError: If `check` rejects the model.
        """
        grid = model.grid
        observed = self.check(model)
        names = [v.name for v in model.states]
        rows = [names.index(n) for n in self.state_names]
        strides = dict(self.strides)
        points = tuple(slice(None, None, strides.get(n, 1)) for n in grid.axis_names)
        data = state[rows][(slice(None), *points)]
        return data.reshape(len(rows), -1), observed


@dataclass(frozen=True, eq=False)
class Observation:
    """A manufactured observation and how it was made; eq=False, since the fields are arrays.

    Attributes:
        data: Noisy observation, float64, shape ``(n_obs_vars, n_obs_points)``.
        sigma: Noise standard deviation per variable, shape ``(n_obs_vars,)``.
        grid: Observed grid, the coordinates of ``data``, with
            ``n_points == n_obs_points``.
        true_sampled_params: Sampled params of the clean trajectory, shape
            `(n_sampled_params,)`.
        operator: Observation operator that made ``data``.
        noise: Noise model that made ``data``.
        seed: Key of ``rng_for(seed, "observation", POSTERIOR_STAGE)``.
        rtol: Relative solver tolerance of the clean trajectory, ``None`` if
            the model has no ``rtol`` and ``atol`` fields.
        atol: Absolute solver tolerance of the clean trajectory, ``None`` if
            the model has no ``rtol`` and ``atol`` fields.
    """

    data: np.ndarray
    sigma: np.ndarray
    grid: Grid
    true_sampled_params: np.ndarray
    operator: ObservationOperator
    noise: Noise
    seed: int
    rtol: float | None
    atol: float | None


def _has_tolerances(model: Model) -> bool:
    """Return whether a model has ``rtol`` and ``atol`` fields.

    Args:
        model: Model of a spec.

    Returns:
        ``True`` if ``dataclasses.replace(model, rtol=..., atol=...)`` works.
    """
    names = {f.name for f in dataclasses.fields(model)}
    return {"rtol", "atol"} <= names


def manufacture_observation(
    spec: FactorySpec,
    observation_operator: ObservationOperator,
    noise: Noise,
    true_sampled_params: np.ndarray,
    seed: int,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> Observation:
    """Simulate at true_sampled_params with tight tolerances, apply H, add noise.

    Args:
        spec: Factory spec with a deterministic model and a prior density.
        observation_operator: Observed state variables and strides.
        noise: Noise model added to the clean observation.
        true_sampled_params: True sampled params, shape `(n_sampled_params,)`.
        seed: Seed of the noise, ``rng_for(seed, "observation", POSTERIOR_STAGE)``.
        rtol: Relative solver tolerance of the clean trajectory; applied only
            if the model has ``rtol`` and ``atol`` fields.
        atol: Absolute solver tolerance of the clean trajectory; applied only
            if the model has ``rtol`` and ``atol`` fields.

    Returns:
        The observation with the settings that made it; its ``rtol`` and
        ``atol`` are ``None`` for a model without these fields.

    Raises:
        TypeError: If the prior has no log density or the model is stochastic.
        ValueError: If a stride names an unknown axis, fewer than 2 points are
            observed, ``true_sampled_params`` is outside the support, a state name is
            unknown, the model output has a wrong shape, or an observed
            variable is constant.
        SimulationError: If the solver fails at ``true_sampled_params``.
    """
    _check_spec(spec)
    observation_operator.check(spec.model)
    true_sampled_params = np.array(true_sampled_params, dtype=np.float64)
    if not np.isfinite(_log_prior(spec, true_sampled_params)):
        raise ValueError(
            f"factory {spec.name!r}: true_sampled_params {true_sampled_params.tolist()} is outside "
            "the support of the prior"
        )
    model = spec.model
    tolerances: tuple[float, float] | tuple[None, None] = (None, None)
    if _has_tolerances(model):
        model = dataclasses.replace(model, rtol=rtol, atol=atol)
        tolerances = (rtol, atol)
    params = spec.complete_params(true_sampled_params)
    state = np.asarray(model.simulate(params, np.random.default_rng(0)))
    expected = (len(model.states), *model.grid.shape)
    if state.shape != expected:
        raise ValueError(
            f"factory {spec.name!r}: model output has shape {state.shape}, "
            f"expected {expected} on the model's grid"
        )
    clean, grid = observation_operator.observe(model, state)
    clean = np.asarray(clean, dtype=np.float64)
    sigma = np.asarray(noise.sigma(clean), dtype=np.float64)
    data = noise.sample(
        clean, sigma, grid, rng_for(seed, "observation", POSTERIOR_STAGE)
    )
    return Observation(
        data=np.asarray(data, dtype=np.float64),
        sigma=sigma,
        grid=grid,
        true_sampled_params=true_sampled_params,
        operator=observation_operator,
        noise=noise,
        seed=seed,
        rtol=tolerances[0],
        atol=tolerances[1],
    )


# --------------------------------------
# Posterior
# --------------------------------------


@dataclass(frozen=True)
class LogPosterior:
    """Log posterior `log p(sampled_params) + log p(y | sampled_params)` up to a constant.

    Attributes:
        spec: Factory spec with a deterministic model and a prior density.
        observation_operator: Observed state variables and strides.
        noise: Noise model of the observation.
        observation: Observation made with ``observation_operator`` and ``noise``.
    """

    spec: FactorySpec
    observation_operator: ObservationOperator
    noise: Noise
    observation: Observation

    def __post_init__(self) -> None:
        """Validate the spec and the observation.

        Raises:
            TypeError: If the prior has no log density or the model is stochastic.
            ValueError: If the observation shapes do not match the observation
                operator and the parameters, or the observation was made with
                another observation operator or noise model.
        """
        prior = _check_spec(self.spec)
        obs = self.observation
        if self.observation_operator != obs.operator:
            raise ValueError(
                f"observation_operator {self.observation_operator} differs from the "
                f"one that made the observation, {obs.operator}"
            )
        if self.noise != obs.noise:
            raise ValueError(
                f"noise {self.noise} differs from the one that made the "
                f"observation, {obs.noise}"
            )
        n_obs_vars = len(self.observation_operator.state_names)
        expected_data = (n_obs_vars, obs.grid.n_points)
        if obs.data.shape != expected_data:
            raise ValueError(
                f"observation data has shape {obs.data.shape}, expected "
                f"{expected_data} from the observation operator and grid"
            )
        if obs.sigma.shape != (n_obs_vars,):
            raise ValueError(
                f"observation sigma has shape {obs.sigma.shape}, expected "
                f"{(n_obs_vars,)}"
            )
        variable_layout = prior.variable_layout
        expected_sampled_params = (variable_layout.flat_size,)
        if obs.true_sampled_params.shape != expected_sampled_params:
            raise ValueError(
                f"observation true_sampled_params has shape {obs.true_sampled_params.shape}, expected "
                f"{expected_sampled_params} from the prior parameters "
                f"{variable_layout.names}"
            )

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Sampled parameters of `spec.prior`, in the order of the flat layout."""
        return self.spec.prior.parameters

    @property
    def n_sampled_params(self) -> int:
        """Number of sampled values, the length of the flat parameter vector."""
        return self.spec.prior.variable_layout.flat_size

    def log_prior(self, sampled_params: np.ndarray) -> float:
        """Return the log prior density, ``-inf`` outside the support.

        Args:
            sampled_params: Parameter vector of shape ``(n_sampled_params,)``.

        Returns:
            ``prior.log_density(sampled_params)``, or ``-inf`` if ``spec.accept`` rejects
            ``sampled_params``.
        """
        return _log_prior(self.spec, np.asarray(sampled_params, dtype=np.float64))

    def log_likelihood(self, sampled_params: np.ndarray) -> float:
        """Return the log-likelihood of the observation up to a constant.

        Args:
            sampled_params: Parameter vector of shape ``(n_sampled_params,)``.

        Returns:
            ``noise.log_likelihood`` of the predicted observation, or ``-inf``
            if the solver fails or the prediction is not finite.
        """
        spec = self.spec
        obs = self.observation
        params = spec.complete_params(sampled_params)
        try:
            state = spec.model.simulate(params, np.random.default_rng(0))
        except SimulationError:
            return -np.inf
        predicted, _ = self.observation_operator.observe(spec.model, state)
        if not np.all(np.isfinite(predicted)):
            return -np.inf
        return float(self.noise.log_likelihood(predicted, obs.data, obs.sigma))

    def __call__(self, sampled_params: np.ndarray) -> float:
        """Return the log posterior up to a constant.

        Args:
            sampled_params: Parameter vector of shape ``(n_sampled_params,)``.

        Returns:
            ``log_prior + log_likelihood``; the likelihood is skipped when the
            prior is ``-inf``.
        """
        sampled_params = np.asarray(sampled_params, dtype=np.float64)
        lp = self.log_prior(sampled_params)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(sampled_params)

    def initial_points(self, n: int, seed: int) -> np.ndarray:
        """Draw starting points for walkers or chains from the prior support.

        Args:
            n: Number of points.
            seed: Seed of ``rng_for(seed, "initial_points", POSTERIOR_STAGE)``.

        Returns:
            Float64 points of shape ``(n, n_sampled_params)``, inside the prior box and
            accepted by ``spec.accept`` when it is set.

        Raises:
            ValueError: If ``n < 1``.
            RuntimeError: If the filters reject almost all draws.
        """
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        rng = rng_for(seed, "initial_points", POSTERIOR_STAGE)
        spec = self.spec
        prior = spec.prior
        accept = spec.accept
        if accept is None:
            points = prior.sample(n, rng, "initial_points")
        else:
            points = rejection_sample(
                lambda k: prior.sample(k, rng, "initial_points"),
                lambda rows: accept(spec.complete_params(rows)),
                n,
            )
        return np.asarray(points, dtype=np.float64)
