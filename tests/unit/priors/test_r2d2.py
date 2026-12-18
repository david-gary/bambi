"""Expansion of the R2D2 priors into priors for each term."""

from types import SimpleNamespace

import numpy as np
import pytest

import bambi as bmb


def make_terms(**columns):
    """Terms with the given number of design columns. A single column can be a vector."""
    return {
        name: SimpleNamespace(predictor=np.zeros((6, size) if size > 1 else 6))
        for name, size in columns.items()
    }


@pytest.mark.parametrize("constructor", [bmb.R2D2, bmb.R2D2M2])
def test_default_hyperparameters(constructor):
    """The defaults give a uniform prior for R2 and a concentration of one half."""
    priors = constructor()(make_terms(x=1, c=2))

    assert priors["R2"] == bmb.Prior("Beta", alpha=1, beta=1)
    assert priors["phi"] == bmb.Prior("Dirichlet", a=np.full(3, 0.5))


def test_mean_and_precision():
    """The mean and the precision of R2 set the parameters of its Beta prior."""
    priors = bmb.R2D2(mean_r2=0.2, prec_r2=10)(make_terms(x=1))

    assert priors["R2"] == bmb.Prior("Beta", alpha=2, beta=8)


def test_allocation_follows_the_design_columns():
    """Every design column gets one component of phi, in selection order."""
    priors = bmb.R2D2(cons_d2=2)(make_terms(x=1, c=3, z=1))

    slices = {
        name: (priors[f"{name}_scale"].args["start"], priors[f"{name}_scale"].args["stop"])
        for name in ("x", "c", "z")
    }
    assert slices == {"x": (0, 1), "c": (1, 4), "z": (4, 5)}
    assert priors["phi"] == bmb.Prior("Dirichlet", a=np.full(5, 2))
    for name in ("x", "c", "z"):
        scale = bmb.Param(f"{name}_scale")
        assert priors[name] == bmb.Prior("Normal", noncentered=True, mu=0, sigma=scale)


def test_concentration_per_column():
    """The concentration can differ between design columns."""
    concentration = np.array([1.0, 2.0, 3.0])

    priors = bmb.R2D2(cons_d2=concentration)(make_terms(x=1, c=2))

    assert priors["phi"] == bmb.Prior("Dirichlet", a=concentration)


def test_concentration_of_the_wrong_size():
    """The concentration needs one value or as many as there are design columns."""
    prior = bmb.R2D2(cons_d2=np.ones(2))

    with pytest.raises(ValueError, match="could not be broadcast"):
        prior(make_terms(x=1, c=2))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("mean_r2", 0),
        ("mean_r2", 1),
        ("mean_r2", np.nan),
        ("prec_r2", 0),
        ("prec_r2", -1),
        ("prec_r2", np.nan),
        ("prec_r2", np.inf),
        ("cons_d2", 0),
        ("cons_d2", np.nan),
        ("cons_d2", np.array([1.0, -1.0])),
        ("cons_d2", np.array([1.0, np.inf])),
    ],
)
def test_invalid_hyperparameters(name, value):
    """Values outside the support of the Beta and Dirichlet parameters are rejected."""
    with pytest.raises(ValueError, match=f"'{name}' must be"):
        bmb.R2D2(**{name: value})


def test_repr():
    """The representation shows the hyperparameters."""
    expected = "R2D2M2(mean_r2=0.3, prec_r2=2, cons_d2=0.5, noncentered=None)"
    assert repr(bmb.R2D2M2(mean_r2=0.3)) == expected
