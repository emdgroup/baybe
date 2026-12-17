"""Validation tests for constraints."""

import pytest
from pytest import param

from baybe.constraints.continuous import (
    ContinuousCardinalityConstraint,
    ContinuousLinearConstraint,
)
from baybe.constraints.discrete import DiscreteProductConstraint


@pytest.mark.parametrize(
    ("cardinalities", "error", "match"),
    [
        param(("0", 0), TypeError, "must be <class 'int'>", id="type_min"),
        param((0, "1"), TypeError, "must be <class 'int'>", id="type_max"),
        param((-1, 0), ValueError, "'min_cardinality' must be >= 0", id="loo_small"),
        param((1, 0), ValueError, "larger than the upper bound", id="wrong_order"),
        param((0, 3), ValueError, "exceed the number of parameters", id="too_large"),
        param((0, 2), ValueError, r"No constraint .* required", id="inactive"),
    ],
)
def test_invalid_cardinalities(cardinalities, error, match):
    """Providing an invalid parameter name raises an exception."""
    with pytest.raises(error, match=match):
        ContinuousCardinalityConstraint(["x", "y"], *cardinalities)


@pytest.mark.parametrize(
    ("coefficients", "match"),
    [
        param((1.0, 2.0), "'coefficients' list must have one", id="length-mismatch"),
        param((1.0, 0.0, 1.0), "'coefficients' must be non-zero", id="zero-coeff"),
    ],
)
def test_invalid_coefficients(coefficients, match):
    """Invalid coefficients raise a ValueError."""
    with pytest.raises(ValueError, match=match):
        ContinuousLinearConstraint(
            parameters=["A", "B", "C"],
            operator="<=",
            coefficients=coefficients,
        )


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "match"),
    [
        param((["A", "B"],), {}, TypeError, "missing.*operator", id="missing"),
        param(
            (["A", "B"], "=", 1, 0.01, True),
            {},
            TypeError,
            "too many positional",
            id="positional-exclude",
        ),
        param(
            (["A", "B"], "="),
            {"operator": "="},
            TypeError,
            "multiple values",
            id="duplicate",
        ),
        param(
            (["A", "B"],),
            {"operator": "bad"},
            ValueError,
            "must be in",
            id="invalid-operator",
        ),
        param(
            (["A", "B"],),
            {"operator": "=", "unknown": 1},
            TypeError,
            "unexpected keyword",
            id="unknown",
        ),
    ],
)
def test_invalid_product_arguments(args, kwargs, error, match):
    """Product argument binding rejects invalid modern call shapes."""
    with pytest.raises(error, match=match):
        DiscreteProductConstraint(*args, **kwargs)
