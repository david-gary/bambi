"""Joint priors that allocate the explained variance among the terms of a block."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from bambi.priors.prior import Prior
from bambi.priors.selection import Param


class R2D2:
    """R2D2 prior for a `Block` of common terms in a Gaussian model.

    It has a prior on the proportion of variance explained by the terms, and a Dirichlet
    distribution that allocates that variance among their coefficients:

        R2      ~ Beta(mean_r2 * prec_r2, (1 - mean_r2) * prec_r2)
        phi     ~ Dirichlet(cons_d2, ..., cons_d2)
        beta[j] ~ Normal(0, sigma * sqrt(phi[j] * R2 / (1 - R2)))

    Here `sigma` is the residual standard deviation, so it must not have a formula.

    Parameters
    ----------
    mean_r2 : float, optional
        Prior mean of `R2`. Defaults to 0.5.
    prec_r2 : float, optional
        Prior precision of `R2`, the sum of the two parameters of its Beta distribution.
        Defaults to 2, which with the default mean gives a uniform distribution.
    cons_d2 : float or numpy.ndarray, optional
        Concentration of the Dirichlet distribution, either one value for all the design columns
        of the block or one value per column, in selection order. Smaller values concentrate the
        explained variance in fewer coefficients. Defaults to 0.5.
    noncentered : bool or None, optional
        Whether to use the non-centered parameterization for the coefficients. `None` (default)
        uses it for common terms and inherits `Model.noncentered` for group-specific terms.
        With a lot of data, `False` can be faster.

    Notes
    -----
    The prior does not rescale the predictors, so they should be on a common scale. If they are
    standardized, the expected variance of the terms is a share `R2` of the total variance, and
    `phi` allocates it.

    The model gets the variables `R2` and `phi`, and the scale of each term's coefficients
    under the name of the term followed by `_scale`. There is no `phi` if the block has a single
    design column.

    This is the prior of Zhang et al. (2022) with a normal kernel instead of a double exponential.

    Examples
    --------
    The prior can be given by name or as a function.

    >>> import bambi as bmb
    >>> by_name = {bmb.Block("common"): bmb.Prior("R2D2", mean_r2=0.3, prec_r2=5)}
    >>> by_function = {bmb.Block("common"): bmb.R2D2(mean_r2=0.3, prec_r2=5)}

    References
    ----------
    Zhang, Y. D., Naughton, B. P., Bondell, H. D., & Reich, B. J. (2022). Bayesian regression
    using a prior on the model fit: The R2-D2 shrinkage prior. Journal of the American
    Statistical Association, 117(538), 862-874.
    """

    def __init__(self, mean_r2=0.5, prec_r2=2, cons_d2=0.5, noncentered=None):
        if not 0 < mean_r2 < 1:
            raise ValueError("'mean_r2' must be between 0 and 1.")
        if not 0 < prec_r2 < np.inf:
            raise ValueError("'prec_r2' must be positive and finite.")
        if not np.all((np.asarray(cons_d2) > 0) & np.isfinite(cons_d2)):
            raise ValueError("'cons_d2' must be positive and finite.")

        self.mean_r2 = mean_r2
        self.prec_r2 = prec_r2
        self.cons_d2 = cons_d2
        self.noncentered = noncentered

    def __repr__(self):
        args = ", ".join(f"{name}={value}" for name, value in vars(self).items())
        return f"{type(self).__name__}({args})"

    def __call__(self, terms):
        """Return the priors of the terms and the hyperparameters that they share."""
        # Allocate one weight per design column, regardless of the number of groups.
        columns = {name: term.predictor.size // len(term.predictor) for name, term in terms.items()}
        priors = {
            "R2": Prior(
                "Beta",
                alpha=self.mean_r2 * self.prec_r2,
                beta=(1 - self.mean_r2) * self.prec_r2,
            ),
        }
        shared = {"sigma": Param("sigma"), "r2": Param("R2")}
        total = sum(columns.values())
        concentration = np.broadcast_to(self.cons_d2, (total,))
        # For a single column, phi would always be 1.
        if total > 1:
            priors["phi"] = Prior("Dirichlet", a=concentration)
            shared["phi"] = Param("phi")

        start = 0
        for name, size in columns.items():
            scale = f"{name}_scale"
            priors[scale] = Prior(
                "R2D2Scale",
                dist=r2d2_scale,
                **shared,
                start=start,
                stop=start + size,
            )
            noncentered = self.noncentered
            if noncentered is None:
                # Only group-specific terms have this attribute. It follows `Model.noncentered`.
                noncentered = getattr(terms[name], "noncentered", True)
            priors[name] = Prior("Normal", noncentered=noncentered, mu=0, sigma=Param(scale))
            start += size

        return priors


class R2D2M2(R2D2):
    """R2D2M2 prior for a `Block` of common and group-specific terms in a Gaussian model.

    It extends the R2D2 prior to multilevel models. There is one proportion of explained
    variance `R2` for all the terms, and `phi` allocates it among the common coefficients, the
    varying intercepts and the varying slopes:

        R2        ~ Beta(mean_r2 * prec_r2, (1 - mean_r2) * prec_r2)
        phi       ~ Dirichlet(cons_d2, ..., cons_d2)
        beta[j]   ~ Normal(0, sigma * sqrt(phi[j] * R2 / (1 - R2)))
        u[k, g]   ~ Normal(0, sigma * sqrt(phi[k] * R2 / (1 - R2)))

    All the groups `g` of a varying coefficient `k` share one component of `phi`, so their number
    does not change the prior.

    The parameters are the same as in `R2D2`.

    Notes
    -----
    Unlike the prior of Aguilar and Bürkner (2023), this one does not rescale the predictors, so
    they should be on a common scale.

    Examples
    --------
    >>> import bambi as bmb
    >>> priors = {bmb.Block("common", "group_specific"): bmb.R2D2M2(mean_r2=0.3, prec_r2=5)}

    References
    ----------
    Aguilar, J. E., & Bürkner, P.-C. (2023). Intuitive joint priors for Bayesian linear multilevel
    models: The R2D2M2 prior. Electronic Journal of Statistics, 17(1), 1711-1767.
    """


BLOCK_PRIORS = {"R2D2": R2D2, "R2D2M2": R2D2M2}


def r2d2_scale(name, sigma, r2, start, stop, phi=None, dims=None):
    """Define the scale of a term's coefficients, with one value per design column."""
    variance = r2 / (1 - r2)
    if phi is not None:
        # `Prior` stores numbers as floating point arrays.
        start, stop = int(start), int(stop)
        variance = variance * (phi[start] if stop - start == 1 else phi[start:stop])
    return pm.Deterministic(name, sigma * pt.sqrt(variance), dims=dims)
