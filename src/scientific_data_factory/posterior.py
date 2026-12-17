# SPDX-FileCopyrightText: 2025-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Log posterior of a factory's prior params given the data of its likelihood.

The log posterior is a pure function of the spec, which is frozen and
picklable, so it can be passed to a process pool or an external MCMC sampler
as is.
"""

from dataclasses import dataclass

import numpy as np

from scientific_data_factory.factory import FactorySpec
from scientific_data_factory.likelihoods import Likelihood
from scientific_data_factory.ode import SimulationError
from scientific_data_factory.priors import DensityPrior, rejection_sample
from scientific_data_factory.seeding import POSTERIOR_STAGE, rng_for
from scientific_data_factory.variables import Variable


def require_likelihood(spec: FactorySpec) -> Likelihood:
    """Return the likelihood of a spec.

    Args:
        spec: Factory spec.

    Returns:
        `spec.likelihood`.

    Raises:
        ValueError: If the spec has no likelihood.
    """
    if spec.likelihood is None:
        raise ValueError(
            f"factory {spec.name!r} has no likelihood; manufacture and mcmc need one"
        )
    return spec.likelihood


@dataclass(frozen=True)
class LogPosterior:
    """Log posterior `log p(prior_params) + log p(data | prior_params)` up to a constant.

    The spec guarantees a prior density and a deterministic model when it has
    a likelihood.

    Attributes:
        spec: Factory spec with a likelihood.
    """

    spec: FactorySpec

    def __post_init__(self) -> None:
        """Check that the spec has a likelihood.

        Raises:
            ValueError: If the spec has no likelihood.
        """
        require_likelihood(self.spec)

    @property
    def likelihood(self) -> Likelihood:
        """Likelihood of the spec."""
        return require_likelihood(self.spec)

    @property
    def prior(self) -> DensityPrior:
        """Prior of the spec, which has a log density."""
        prior = self.spec.prior
        assert isinstance(prior, DensityPrior), (
            f"expected a DensityPrior, got {type(prior).__name__}"
        )
        return prior

    @property
    def parameters(self) -> tuple[Variable, ...]:
        """Sampled parameters of `spec.prior`, in the order of the flat layout."""
        return self.spec.prior.parameters

    @property
    def n_prior_params(self) -> int:
        """Number of sampled values, the length of the flat parameter vector."""
        return self.spec.prior.variable_layout.flat_size

    def log_prior(self, prior_params: np.ndarray) -> float:
        """Return the log prior density, `-inf` outside the support.

        Args:
            prior_params: Parameter vector of shape `(n_prior_params,)`.

        Returns:
            `prior.log_density(prior_params)`, or `-inf` if `spec.accept` rejects
            the model params of `prior_params`.
        """
        spec = self.spec
        prior_params = np.asarray(prior_params, dtype=np.float64)
        if spec.accept is not None:
            model_params = spec.map_to_model_params(prior_params[None])
            if not bool(np.asarray(spec.accept(model_params), dtype=bool)[0]):
                return -np.inf
        return float(self.prior.log_density(prior_params))

    def log_likelihood(self, prior_params: np.ndarray) -> float:
        """Return the log-likelihood of the data up to a constant.

        Args:
            prior_params: Parameter vector of shape `(n_prior_params,)`.

        Returns:
            `likelihood.log_likelihood` of the model output, or `-inf` if the
            solver fails or the value is not finite.
        """
        spec = self.spec
        model_params = spec.map_to_model_params(np.asarray(prior_params))
        try:
            state = spec.model.simulate(model_params, np.random.default_rng(0))
        except SimulationError:
            return -np.inf
        value = float(self.likelihood.log_likelihood(state, spec.model))
        return value if np.isfinite(value) else -np.inf

    def __call__(self, prior_params: np.ndarray) -> float:
        """Return the log posterior up to a constant.

        Args:
            prior_params: Parameter vector of shape `(n_prior_params,)`.

        Returns:
            `log_prior + log_likelihood`; the likelihood is skipped when the
            prior is `-inf`.
        """
        prior_params = np.asarray(prior_params, dtype=np.float64)
        lp = self.log_prior(prior_params)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(prior_params)

    def initial_points(self, n: int, seed: int) -> np.ndarray:
        """Draw starting points for walkers or chains from the prior support.

        Args:
            n: Number of points.
            seed: Seed of `rng_for(seed, "initial_points", POSTERIOR_STAGE)`.

        Returns:
            Float64 points of shape `(n, n_prior_params)`, inside the prior box and
            accepted by `spec.accept` when it is set.

        Raises:
            ValueError: If `n < 1`.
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
                lambda rows: accept(spec.map_to_model_params(rows)),
                n,
            )
        return np.asarray(points, dtype=np.float64)
