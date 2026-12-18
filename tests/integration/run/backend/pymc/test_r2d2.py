"""Draws and predictions of models with R2D2 and R2D2M2 priors."""

import numpy as np
import pytest
import xarray as xr
from scipy.stats import beta, dirichlet, norm

import bambi as bmb

DIMS = ("chain", "draw")
PRIORS = {bmb.Block("common", "group_specific"): bmb.R2D2M2(mean_r2=0.3, prec_r2=5)}


def draw_from_prior(data):
    model = bmb.Model("z ~ x + c + (x|g)", data, priors=PRIORS)
    model.build()
    draws = model.prior_predictive(draws=8, random_seed=42)["prior"].dataset
    return model, xr.DataTree.from_dict({"posterior": draws})


def expected_scales(draws):
    """Scales of the design columns in selection order: x, c[b], c[c], 1|g and x|g."""
    variance = draws.phi * draws.R2 / (1 - draws.R2)
    return (draws.sigma * np.sqrt(variance)).transpose(*DIMS, ...).to_numpy()


def test_scales_allocate_the_explained_variance(group_data):
    """Each coefficient gets its share of the explained variance, relative to sigma."""
    _, idata = draw_from_prior(group_data)
    draws = idata["posterior"].dataset

    scales = [draws[f"{name}_scale"].to_numpy() for name in ("x", "c", "1|g", "x|g")]

    actual = np.concatenate([np.reshape(scale, (1, 8, -1)) for scale in scales], axis=-1)
    np.testing.assert_allclose(actual, expected_scales(draws))


def test_log_prior(group_data):
    """The log prior follows the distributions in the documentation."""
    model, idata = draw_from_prior(group_data)
    draws = idata["posterior"].dataset
    scales = expected_scales(draws)

    model.compute_log_prior(idata)

    log_prior = idata["log_prior"].dataset
    phi = draws.phi.to_numpy().reshape(-1, 5)
    expected = {
        "R2": beta.logpdf(draws.R2, 1.5, 3.5),
        "phi": dirichlet.logpdf(phi.T / phi.sum(axis=1), np.full(5, 0.5)).reshape(1, 8),
        "x": norm.logpdf(draws.x, scale=scales[..., 0]),
        "c": norm.logpdf(draws.c, scale=scales[..., 1:3]),
        "1|g": norm.logpdf(draws["1|g"], scale=scales[..., [3]]),
        "x|g": norm.logpdf(draws["x|g"], scale=scales[..., [4]]),
    }
    for name, values in expected.items():
        np.testing.assert_allclose(log_prior[name], values)


@pytest.mark.parametrize("sparse", [False, True])
def test_new_groups_use_the_shared_scales(group_data, monkeypatch, sparse):
    """The effects of a new group follow the scales of the varying coefficients."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse)
    model, idata = draw_from_prior(group_data)
    new = group_data.iloc[:2].assign(g="new")
    for name in ("Intercept", "x", "c"):
        idata["posterior"][name] *= 0

    first = model.predict(idata, data=new, random_seed=42, inplace=False)
    for name in ("1|g_scale", "x|g_scale"):
        idata["posterior"][name] *= 2
    second = model.predict(idata, data=new, random_seed=42, inplace=False)

    assert (first["predictions"]["mu"] != 0).all()
    np.testing.assert_allclose(second["predictions"]["mu"], 2 * first["predictions"]["mu"])


@pytest.mark.real_sampling
@pytest.mark.parametrize("center", [False, True])
def test_fit(group_data, center):
    """Sampling works with the standardized coefficients, which are not in the posterior."""
    model = bmb.Model("z ~ x + c + (x|g)", group_data, priors=PRIORS, center_predictors=center)

    idata = model.fit(
        inference_method="pymc", chains=1, draws=20, tune=20, random_seed=42, progressbar=False
    )

    posterior = idata["posterior"].dataset
    assert posterior.phi.sizes == {"chain": 1, "draw": 20, "phi_dim": 5}
    np.testing.assert_allclose(posterior.phi.sum("phi_dim"), 1)
    assert not [name for name in posterior if name.endswith("_offset")]
    model.predict(idata, data=group_data.iloc[:2].assign(g=["a", "new"]))
    assert np.isfinite(idata["predictions"]["mu"]).all()
