import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import pytest
from formulae import design_matrices

from bambi.backend.pymc.coords import coords_from_common
from bambi.backend.pymc.terms.common import (
    build_coefficient_rv,
    build_common_term,
    flatten_data,
    flatten_param,
    shape_prior_arg,
)
from bambi.backend.pymc.terms.info import CommonTermInfo
from bambi.backend.pymc.utils import loc_scale_transform
from bambi.families.types import ParamSpec
from bambi.parameters import Hyperparameter
from bambi.priors import Prior
from bambi.terms import CommonTerm


def test_shape_prior_arg():
    """Prior arguments broadcast or reshape to the coefficient dimensions."""
    np.testing.assert_array_equal(shape_prior_arg(np.array([2]), (2, 3)), np.full((2, 3), 2))
    np.testing.assert_array_equal(shape_prior_arg(np.arange(6), (2, 3)), np.arange(6).reshape(2, 3))
    np.testing.assert_array_equal(shape_prior_arg(np.array([1, 2]), (2, 3)), [[1, 1, 1], [2, 2, 2]])
    with pytest.raises(ValueError):
        shape_prior_arg(np.arange(4), (2, 3))


def test_flatten_term_and_response_dimensions():
    """Flatten predictor dimensions while retaining the response axis."""
    data = pt.as_tensor_variable(np.arange(24).reshape(4, 2, 3))
    coefficients = pt.as_tensor_variable(np.arange(12).reshape(2, 3, 2))
    term_coords = {"group": ["a", "b"], "basis": range(3)}
    response_coords = {"response": ["left", "right"]}
    np.testing.assert_array_equal(
        flatten_data(data, term_coords).eval(), np.arange(24).reshape(4, 6)
    )
    np.testing.assert_array_equal(
        flatten_param(coefficients, term_coords, response_coords).eval(),
        np.arange(12).reshape(6, 2),
    )


def test_build_common_term_with_categorical_predictor():
    """Categorical predictors use a coefficient for each non-reference level."""
    data = pd.DataFrame({"g": ["a", "b", "c", "a"]})
    design = design_matrices("1 + g", data)
    term = CommonTerm(design.common.terms["g"], Prior("Normal", mu=np.array([1, 2]), sigma=1))
    info = CommonTermInfo(term, coords_from_common(term))
    with pm.Model(coords={"__obs__": range(4)}) as model:
        model.__bambi_attrs__ = {}
        values, coefficients = build_common_term(info, ParamSpec(links=["identity"]), model)
    np.testing.assert_array_equal(values.eval(), [[0, 0], [1, 0], [0, 1], [0, 0]])
    assert model.named_vars_to_dims["g"] == ("g_dim_reduced",)
    np.testing.assert_array_equal(model.initial_point()["g"], [1, 2])
    assert tuple(coefficients.shape.eval()) == (2,)


@pytest.mark.parametrize("shape", [(), (2,), (2, 3)])
def test_shape_prior_arg_scalar_broadcasts_to_any_rank(shape):
    """A scalar prior argument broadcasts to scalar and coefficient-array shapes."""
    original = np.array(2.5)
    result = shape_prior_arg(original, shape)
    assert result.shape == shape
    np.testing.assert_array_equal(result, np.full(shape, 2.5))


def test_shape_prior_arg_broadcasts_across_response_dimensions():
    """Term-wise prior scales expand along all trailing response dimensions."""
    scales = np.array([[1.0, 2.0], [3.0, 4.0]])
    actual = shape_prior_arg(scales, (2, 2, 3))
    expected = np.broadcast_to(scales[..., None], (2, 2, 3))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(scales, [[1.0, 2.0], [3.0, 4.0]])


def test_shape_prior_arg_reshapes_flat_tensors():
    """Tensors with one value per coefficient follow the order of the coefficient dimensions."""
    flat = pt.as_tensor_variable(np.arange(6))

    np.testing.assert_array_equal(shape_prior_arg(flat, (2, 3)).eval(), [[0, 1, 2], [3, 4, 5]])
    np.testing.assert_array_equal(shape_prior_arg(flat[:1], ()).eval(), 0)
    np.testing.assert_array_equal(shape_prior_arg(flat[:3], (2, 3)).eval(), [[0, 1, 2], [0, 1, 2]])


@pytest.mark.parametrize(
    ("noncentered", "random_scale", "expected"),
    [(True, True, ["x"]), (True, False, []), (False, True, [])],
)
def test_noncentered_coefficients(noncentered, random_scale, expected):
    """Coefficients are standardized if requested and if their scale is estimated."""
    with pm.Model(coords={"x_dim": range(2)}) as model:
        model.__bambi_attrs__ = {"offset_terms": []}
        scale = pm.HalfNormal("scale") if random_scale else np.array(1.0)

    kwargs = {"mu": np.array(0.0), "sigma": scale}
    rv = build_coefficient_rv(Prior("Normal"), "x", kwargs, ("x_dim",), noncentered, model)

    assert model.__bambi_attrs__["offset_terms"] == expected
    assert (model.rvs_to_transforms[rv] is loc_scale_transform) is bool(expected)
    assert tuple(rv.shape.eval()) == (2,)


def test_noncentered_common_term_follows_its_prior():
    """A common term is centered unless its own prior asks for standardized coefficients."""
    design = design_matrices("0 + x", pd.DataFrame({"x": [1.0, 2.0]}))
    models = []

    for noncentered in (None, False, True):
        with pm.Model(coords={"__obs__": range(2)}) as model:
            model.__bambi_attrs__ = {"offset_terms": []}
            pm.HalfNormal("scale")
        prior = Prior(
            "Normal", noncentered=noncentered, mu=0, sigma=Hyperparameter("scale", None, None)
        )
        term = CommonTerm(design.common.terms["x"], prior)
        info = CommonTermInfo(term, coords_from_common(term))
        build_common_term(info, ParamSpec(links=["identity"]), model)
        models.append(model)

    assert [model.__bambi_attrs__["offset_terms"] for model in models] == [[], [], ["x"]]


def test_flatten_helpers_preserve_unlabeled_tensors():
    """Terms without coefficient coordinates retain their existing tensor ranks."""
    data = pt.vector("data")
    coefficients = pt.matrix("coefficients")
    assert flatten_data(data, {}) is data
    assert flatten_param(coefficients, {}, {"response": ["a", "b"]}) is coefficients


def test_build_common_numeric_term_reuses_data_container():
    """Building a common term reuses an existing mutable data container."""
    frame = pd.DataFrame({"x": [1.0, 2.0, 4.0]})
    design = design_matrices("1 + x", frame)
    term = CommonTerm(design.common.terms["x"], Prior("Normal", mu=0, sigma=1))
    info = CommonTermInfo(term, coords_from_common(term))

    with pm.Model(coords={"__obs__": range(3)}) as model:
        model.__bambi_attrs__ = {}
        existing_data = pm.Data("x_data", frame["x"].to_numpy(), dims="__obs__")

        data, param = build_common_term(info, ParamSpec(["identity"]), model)

    assert model["x_data"] is existing_data
    assert data is existing_data
    assert param is model["x"]
    assert list(model.named_vars).count("x_data") == 1
    np.testing.assert_array_equal(data.eval(), frame["x"].to_numpy())
