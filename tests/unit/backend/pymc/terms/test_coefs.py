import numpy as np
import pymc as pm
import pytest

from bambi.backend.pymc.terms.coefs import build_coefficient_rv
from bambi.backend.pymc.utils import loc_scale_transform
from bambi.priors import Prior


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
