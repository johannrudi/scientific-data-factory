"""Log posterior of a factory's parameters given a manufactured observation.

The log posterior is a pure function of the spec, the observation operator, the
noise model, and the observation, all frozen and picklable, so it can be passed
to a process pool or an external MCMC sampler as is.
"""

import dataclasses
from dataclasses import dataclass
from typing import Any, Protocol, cast

import numpy as np

from scientific_data_factory.grid import Grid, RectilinearGrid
from scientific_data_factory.noise import Noise
from scientific_data_factory.ode import SimulationError
from scientific_data_factory.prior import rejection_sample
from scientific_data_factory.seeding import POSTERIOR_STAGE, rng_for
from scientific_data_factory.spec import FactorySpec, Model, embed
from scientific_data_factory.variable import Variable, VariableLayout

# --------------------------------------
# Prior
# --------------------------------------


class DensityPrior(Protocol):
    """Prior with a log density, as needed by the log posterior."""

    @property
    def variables(self) -> tuple[Variable, ...]:
        """Sampled variables, in the order of the flat layout."""
        ...

    def log_density(self, theta: np.ndarray) -> float:
        """Return the log density up to a constant.

        Args:
            theta: Flat parameter vector of shape ``(n_values,)``.

        Returns:
            The log density, ``-inf`` outside the support of the prior.
        """
        ...

    def sample(
        self, n_samples: int, rng: np.random.Generator, split: str
    ) -> np.ndarray:
        """Return float64 parameters of shape ``(n_samples, n_params)``.

        Args:
            n_samples: Number of rows.
            rng: Random number generator.
            split: Split name.

        Returns:
            Parameters of shape ``(n_samples, n_params)``.
        """
        ...


def _check_spec(spec: FactorySpec) -> DensityPrior:
    """Check that a spec has a prior density and a deterministic model.

    Args:
        spec: Factory spec.

    Returns:
        ``spec.prior``, typed as a prior with a log density.

    Raises:
        TypeError: If the prior has no ``log_density`` method or the model is
            stochastic.
    """
    if not callable(getattr(spec.prior, "log_density", None)):
        raise TypeError(
            f"factory {spec.name!r}: prior {type(spec.prior).__name__} has no "
            "log_density, a posterior needs a prior density"
        )
    if spec.model.stochastic:
        raise TypeError(
            f"factory {spec.name!r}: model {type(spec.model).__name__} is stochastic; "
            "the log posterior needs a deterministic model"
        )
    return cast(DensityPrior, spec.prior)


def _log_prior(spec: FactorySpec, theta: np.ndarray) -> float:
    """Return the log prior density, ``-inf`` outside the support.

    Args:
        spec: Factory spec whose prior has a log density.
        theta: Parameter vector of shape ``(n_params,)``.

    Returns:
        ``spec.prior.log_density(theta)``, or ``-inf`` if ``spec.accept`` is set
        and rejects ``theta``.
    """
    prior = cast(DensityPrior, spec.prior)
    if spec.accept is not None and not bool(
        np.asarray(spec.accept(theta[None]), dtype=bool)[0]
    ):
        return -np.inf
    return float(prior.log_density(theta))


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

    def grid(self, grid: Grid) -> RectilinearGrid:
        """Return the observed subgrid, its points copied bit for bit.

        Args:
            grid: Grid of the simulation.

        Returns:
            ``grid.subgrid(dict(strides))``.

        Raises:
            ValueError: If a stride names an axis the grid does not have, or
                fewer than 2 points remain.
        """
        observed = grid.subgrid(dict(self.strides))
        if observed.n_points < 2:
            raise ValueError(
                f"the grid ({grid.describe()}) with strides {dict(self.strides)} "
                f"leaves {observed.n_points} observed point, need at least 2"
            )
        return observed

    def apply(self, model: Model, state: np.ndarray) -> np.ndarray:
        """Return the observed rows of a trajectory, the grid points flattened.

        Args:
            model: Model whose ``state_names`` label the rows of ``state``.
            state: Trajectory of shape ``(n_state_vars, *grid.shape)`` on the
                observed grid.

        Returns:
            The rows for ``state_names``, shape ``(n_obs_vars, n_obs_points)``.

        Raises:
            ValueError: If a name is not a state variable of the model.
        """
        known = model.state_names
        unknown = [n for n in self.state_names if n not in known]
        if unknown:
            raise ValueError(f"unknown state names {unknown}; known: {list(known)}")
        rows = [known.index(n) for n in self.state_names]
        return state[rows].reshape(len(rows), -1)


@dataclass(frozen=True, eq=False)
class Observation:
    """A manufactured observation and how it was made; eq=False, since the fields are arrays.

    Attributes:
        data: Noisy observation, float64, shape ``(n_obs_vars, n_obs_points)``.
        sigma: Noise standard deviation per variable, shape ``(n_obs_vars,)``.
        grid: Observed grid, ``n_points == n_obs_points``.
        theta_true: Parameters of the clean trajectory, shape ``(n_params,)``.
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
    grid: RectilinearGrid
    theta_true: np.ndarray
    operator: ObservationOperator
    noise: Noise
    seed: int
    rtol: float | None
    atol: float | None


def _has_tolerances(model: Model) -> bool:
    """Return whether a model is a dataclass with ``rtol`` and ``atol`` fields.

    Args:
        model: Model of a spec.

    Returns:
        ``True`` if ``dataclasses.replace(model, rtol=..., atol=...)`` works.
    """
    if not dataclasses.is_dataclass(model) or isinstance(model, type):
        return False
    names = {f.name for f in dataclasses.fields(model)}
    return {"rtol", "atol"} <= names


def manufacture_observation(
    spec: FactorySpec,
    observation_operator: ObservationOperator,
    noise: Noise,
    theta_true: np.ndarray,
    seed: int,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> Observation:
    """Simulate at theta_true with tight tolerances, apply H, add noise.

    Args:
        spec: Factory spec with a deterministic model and a prior density.
        observation_operator: Observed state variables and strides.
        noise: Noise model added to the clean observation.
        theta_true: True sampled parameters, shape ``(n_params,)``.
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
            observed, ``theta_true`` is outside the support, a state name is
            unknown, the model output has a wrong shape, or an observed
            variable is constant.
        SimulationError: If the solver fails at ``theta_true``.
    """
    prior = _check_spec(spec)
    grid = observation_operator.grid(spec.grid)
    theta_true = np.array(theta_true, dtype=np.float64)
    if not np.isfinite(_log_prior(spec, theta_true)):
        raise ValueError(
            f"factory {spec.name!r}: theta_true {theta_true.tolist()} is outside "
            "the support of the prior"
        )
    model = spec.model
    tolerances: tuple[float, float] | tuple[None, None] = (None, None)
    if _has_tolerances(model):
        # cast through Any, since the Model protocol is no dataclass type for replace
        model = cast(Model, dataclasses.replace(cast(Any, model), rtol=rtol, atol=atol))
        tolerances = (rtol, atol)
    state = np.asarray(
        model.simulate(
            embed(spec.model, prior.variables, theta_true),
            grid,
            np.random.default_rng(0),
        )
    )
    expected = (len(model.state_names), *grid.shape)
    if state.shape != expected:
        raise ValueError(
            f"factory {spec.name!r}: model output has shape {state.shape}, "
            f"expected {expected} on the observed grid"
        )
    clean = np.asarray(observation_operator.apply(model, state), dtype=np.float64)
    sigma = np.asarray(noise.sigma(clean), dtype=np.float64)
    data = noise.sample(
        clean, sigma, grid, rng_for(seed, "observation", POSTERIOR_STAGE)
    )
    return Observation(
        data=np.asarray(data, dtype=np.float64),
        sigma=sigma,
        grid=grid,
        theta_true=theta_true,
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
    """Log posterior ``log p(theta) + log p(y | theta)`` up to a constant.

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
        variable_layout = VariableLayout(prior.variables)
        expected_theta = (variable_layout.n_values,)
        if obs.theta_true.shape != expected_theta:
            raise ValueError(
                f"observation theta_true has shape {obs.theta_true.shape}, expected "
                f"{expected_theta} from the prior variables {variable_layout.names}"
            )

    @property
    def variables(self) -> tuple[Variable, ...]:
        """Sampled variables of ``spec.prior``, in the order of the flat layout."""
        return self.spec.prior.variables

    @property
    def n_params(self) -> int:
        """Number of sampled values, the length of the flat parameter vector."""
        return VariableLayout(self.variables).n_values

    def log_prior(self, theta: np.ndarray) -> float:
        """Return the log prior density, ``-inf`` outside the support.

        Args:
            theta: Parameter vector of shape ``(n_params,)``.

        Returns:
            ``prior.log_density(theta)``, or ``-inf`` if ``spec.accept`` rejects
            ``theta``.
        """
        return _log_prior(self.spec, np.asarray(theta, dtype=np.float64))

    def log_likelihood(self, theta: np.ndarray) -> float:
        """Return the log-likelihood of the observation up to a constant.

        Args:
            theta: Parameter vector of shape ``(n_params,)``.

        Returns:
            ``noise.log_likelihood`` of the predicted observation, or ``-inf``
            if the solver fails or the prediction is not finite.
        """
        spec = self.spec
        obs = self.observation
        param = embed(spec.model, spec.prior.variables, theta)
        try:
            state = spec.model.simulate(param, obs.grid, np.random.default_rng(0))
        except SimulationError:
            return -np.inf
        predicted = self.observation_operator.apply(spec.model, state)
        if not np.all(np.isfinite(predicted)):
            return -np.inf
        return float(self.noise.log_likelihood(predicted, obs.data, obs.sigma))

    def __call__(self, theta: np.ndarray) -> float:
        """Return the log posterior up to a constant.

        Args:
            theta: Parameter vector of shape ``(n_params,)``.

        Returns:
            ``log_prior + log_likelihood``; the likelihood is skipped when the
            prior is ``-inf``.
        """
        theta = np.asarray(theta, dtype=np.float64)
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(theta)

    def initial_points(self, n: int, seed: int) -> np.ndarray:
        """Draw starting points for walkers or chains from the prior support.

        Args:
            n: Number of points.
            seed: Seed of ``rng_for(seed, "initial_points", POSTERIOR_STAGE)``.

        Returns:
            Float64 points of shape ``(n, n_params)``, inside the prior box and
            accepted by ``spec.accept`` when it is set.

        Raises:
            ValueError: If ``n < 1``.
            RuntimeError: If the filters reject almost all draws.
        """
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        rng = rng_for(seed, "initial_points", POSTERIOR_STAGE)
        prior = self.spec.prior
        accept = self.spec.accept
        if accept is None:
            points = prior.sample(n, rng, "initial_points")
        else:
            points = rejection_sample(
                lambda k: prior.sample(k, rng, "initial_points"), accept, n
            )
        return np.asarray(points, dtype=np.float64)
