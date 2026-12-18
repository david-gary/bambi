"""Construction of models with R2D2 and R2D2M2 priors."""

import numpy as np
import pymc as pm
import pytest
from pytensor.graph import ancestors

import bambi as bmb

COMMON = bmb.Block("common")
ALL = bmb.Block("common", "group_specific")

NORMAL = bmb.Family("gaussian", bmb.Likelihood("Normal", ["mu", "sigma"], "mu"), "identity")
NORMAL.set_default_priors({"sigma": bmb.Prior("HalfNormal", sigma=1)})


@pytest.mark.parametrize("update", [False, True])
@pytest.mark.parametrize(
    ("block", "prior"),
    [
        (COMMON, bmb.R2D2(mean_r2=0.3, prec_r2=5, cons_d2=1)),
        (COMMON, bmb.Prior("R2D2", mean_r2=0.3, prec_r2=5, cons_d2=1)),
        (ALL, bmb.R2D2M2(mean_r2=0.3, prec_r2=5, cons_d2=1)),
        (ALL, bmb.Prior("R2D2M2", mean_r2=0.3, prec_r2=5, cons_d2=1)),
    ],
)
def test_selected_terms_share_the_explained_variance(group_data, block, prior, update):
    """By name and by function, only the selected coefficients depend on R2, phi and sigma."""
    model = bmb.Model("z ~ x + c + (x|g)", group_data, priors=None if update else {block: prior})
    if update:
        model.set_priors({block: prior})

    model.build()

    graph = model.backend.model
    shared = {graph[name] for name in ("R2", "phi", "sigma")}
    selected = {"x", "c"} if block == COMMON else {"x", "c", "1|g", "x|g"}
    for name in ("x", "c", "1|g", "x|g"):
        expected = shared if name in selected else set()
        assert shared & set(ancestors([graph[name]])) == expected
    assert graph["phi"].type.shape == (3 if block == COMMON else 5,)


@pytest.mark.parametrize(
    ("block", "prior", "noncentered", "expected"),
    [
        (ALL, bmb.R2D2M2(), True, ["x", "c", "1|g", "x|g"]),
        (ALL, bmb.R2D2M2(), False, ["x", "c"]),
        (ALL, bmb.R2D2M2(noncentered=True), False, ["x", "c", "1|g", "x|g"]),
        (ALL, bmb.R2D2M2(noncentered=False), True, []),
        (ALL, bmb.Prior("R2D2M2", noncentered=True), False, ["x", "c", "1|g", "x|g"]),
        (ALL, bmb.Prior("R2D2M2", noncentered=False), True, []),
        (COMMON, bmb.R2D2(noncentered=False), False, []),
    ],
)
def test_parameterization(group_data, block, prior, noncentered, expected):
    """Only group-specific terms follow the model, and the prior's own setting overrides it."""
    priors = {block: prior}
    model = bmb.Model("z ~ x + c + (x|g)", group_data, priors=priors, noncentered=noncentered)

    model.build()

    assert sorted(model.backend.model.__bambi_attrs__["offset_terms"]) == sorted(expected)


def test_single_coefficient(group_data):
    """A single coefficient gets all the explained variance, so there is no phi."""
    model = bmb.Model("z ~ x", group_data, priors={COMMON: bmb.R2D2()})

    model.build()

    graph = model.backend.model
    assert "phi" not in graph
    givens = {graph["R2"]: 0.5, graph["sigma"]: 2.0}
    np.testing.assert_allclose(graph["x"].owner.inputs[-1].eval(givens), 2)


@pytest.mark.parametrize(
    ("formula", "name", "start"),
    [("z ~ 0 + c:d + x", "c:d", 0), ("z ~ x + (0 + c:d | g)", "c:d|g", 1)],
)
def test_interaction_scales_follow_the_design_columns(group_data, formula, name, start):
    """The components of phi are matched with the levels of an interaction in design order."""
    phi = np.arange(1, 8) / 28
    model = bmb.Model(formula, group_data, priors={ALL: bmb.R2D2M2()})

    model.build()

    graph = model.backend.model
    scale = graph[name].owner.inputs[-1]
    values = scale.eval({graph["phi"]: phi, graph["R2"]: 0.5, graph["sigma"]: 2.0})
    expected = 2 * np.sqrt(phi[start : start + 6]).reshape(3, 2)
    np.testing.assert_allclose(values.squeeze(), expected)


@pytest.mark.parametrize(
    ("formula", "kwargs"),
    [
        ("z ~ x + c", {"family": "t"}),
        ("z ~ x + c", {"family": NORMAL}),
        ("z ~ x + c", {"link": "log"}),
        ("risks(z, status, cause) ~ x + c", {}),
        ("d ~ x + z", {"family": "bernoulli"}),
        (bmb.Formula("z ~ a", "a ~ x + c", nlpars=("a",)), {}),
        (bmb.Formula("z ~ x", "sigma ~ x + c"), {}),
    ],
)
@pytest.mark.parametrize(
    "prior", [bmb.R2D2(), bmb.R2D2M2(), bmb.Prior("R2D2"), bmb.Prior("R2D2M2")], ids=repr
)
def test_unsupported_models(group_data, formula, kwargs, prior):
    """The priors are rejected outside the single mean of a built-in Gaussian model."""
    data = group_data.assign(status="event", cause=group_data["d"])
    priors = {COMMON: prior}
    if isinstance(formula, bmb.Formula):
        priors = {formula.additionals_lhs[0]: priors}

    with pytest.raises(ValueError, match="only available for the mean of a model"):
        bmb.Model(formula, data, priors=priors, **kwargs)


def test_sigma_with_a_formula(group_data):
    """The residual scale must be the same for all observations."""
    formula = bmb.Formula("z ~ x + c", "sigma ~ x")

    with pytest.raises(ValueError, match="sigma.*marginal"):
        bmb.Model(formula, group_data, priors={COMMON: bmb.R2D2()})


@pytest.mark.parametrize("prior", [bmb.R2D2(), bmb.Prior("R2D2")], ids=repr)
def test_r2d2_rejects_group_specific_terms(group_data, prior):
    """Group-specific terms need the R2D2M2 prior, and a rejected update changes nothing."""
    model = bmb.Model("z ~ x + (1|g)", group_data)
    original = model.parameter_graph

    with pytest.raises(ValueError, match="The R2D2 prior only supports common terms"):
        model.set_priors({ALL: prior})

    assert model.parameter_graph is original


def test_one_explained_variance_per_model(group_data):
    """Two R2D2 priors in one model are rejected because R2 describes the whole mean."""
    priors = {bmb.Block("x"): bmb.R2D2(), bmb.Block("c"): bmb.R2D2()}

    with pytest.raises(ValueError, match="Conflicting block hyperparameters.*R2"):
        bmb.Model("z ~ x + c", group_data, priors=priors)


def test_prior_with_its_own_distribution(group_data):
    """A joint prior that is called R2D2 but has its own distribution is used as it is."""
    prior = bmb.Prior("R2D2", dist=pm.Normal, mu=0, sigma=1)
    model = bmb.Model("z ~ x + c", group_data, priors={COMMON: prior})

    model.build()

    assert "(x, c)" in model.backend.model
    assert "R2" not in model.backend.model
