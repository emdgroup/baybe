"""Test alternative ways of creation not considered in the strategies."""

import itertools

import hypothesis.strategies as st
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from pandas.testing import assert_frame_equal
from pytest import param

from baybe.constraints.discrete import DiscreteLinearConstraint
from baybe.parameters import (
    CategoricalParameter,
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.searchspace import SearchSpace, SubspaceContinuous
from baybe.searchspace.discrete import SubspaceDiscrete
from baybe.settings import Settings
from tests.hypothesis_strategies.parameters import numerical_discrete_parameters

# Discrete inputs for testing
s_x = pd.Series([1, 2, 3], name="x")
p_x = NumericalDiscreteParameter(name="x", values=[1, 2, 3])
p_x_over = NumericalDiscreteParameter(name="x", values=[1, 2, 3, 4])
p_x_under = NumericalDiscreteParameter(name="x", values=[1, 2])
s_y = pd.Series(["a", "b", "c"], name="y")
p_y = CategoricalParameter(name="y", values=["a", "b", "c"])
df_discrete = pd.concat([s_x, s_y], axis=1)

# Continuous inputs for testing
s_a = pd.Series([1, 2, 3], name="a")
p_a = NumericalContinuousParameter(name="a", bounds=(1, 3))
p_a_over = NumericalContinuousParameter(name="a", bounds=(1, 4))
p_a_under = NumericalContinuousParameter(name="a", bounds=(1, 2))
s_b = pd.Series([10, 15, 20], name="b")
p_b = NumericalContinuousParameter(name="b", bounds=(10, 20))
df_continuous = pd.concat([s_a, s_b], axis=1)

# Mixed inputs for testing
df = pd.concat([df_discrete, df_continuous], axis=1)


@pytest.mark.parametrize(
    ("df", "parameters", "expected"),
    [
        param(s_x.to_frame(), (p_x,), (p_x,), id="num-match"),
        param(s_x.to_frame(), (p_x_over,), (p_x_over,), id="num_overparametrized"),
        param(s_x.to_frame(), (p_x_under,), ValueError, id="num_underparametrized"),
        param(df_discrete, (p_x, p_x), ValueError, id="duplicate-name"),
        param(s_x.to_frame(), (p_x, p_y), ValueError, id="no_match"),
        param(s_y.to_frame(), (p_y,), (p_y,), id="cat-match"),
        param(df_discrete, (p_x, p_y), (p_x, p_y), id="both-match"),
        param(df_discrete, (p_x,), (p_x, p_y), id="one-unspecified"),
    ],
)
def test_discrete_space_creation_from_dataframe(df, parameters, expected):
    """Parameters are automatically inferred and exceptions are triggered."""
    if isinstance(expected, tuple):
        subspace = SubspaceDiscrete.from_dataframe(df, parameters)
        actual = subspace.parameters
        assert actual == expected, (actual, expected)
    else:
        with pytest.raises(expected):
            SubspaceDiscrete.from_dataframe(df, parameters)


@pytest.mark.parametrize(
    ("df", "parameters", "expected"),
    [
        param(s_a.to_frame(), (p_a,), (p_a,), id="match"),
        param(s_a.to_frame(), (p_a_over,), (p_a_over,), id="overparametrized"),
        param(s_a.to_frame(), (p_a_under,), ValueError, id="underparametrized"),
        param(df_continuous, (p_a, p_a), ValueError, id="duplicate-name"),
        param(s_a.to_frame(), (p_a, p_b), ValueError, id="no_match"),
        param(df_continuous, (p_a,), (p_a, p_b), id="one-unspecified"),
    ],
)
def test_continuous_space_creation_from_dataframe(df, parameters, expected):
    """Parameters are automatically inferred and exceptions are triggered."""
    if isinstance(expected, tuple):
        subspace = SubspaceContinuous.from_dataframe(df, parameters)
        actual = subspace.parameters
        assert actual == expected, (actual, expected)
    else:
        with pytest.raises(expected):
            SubspaceContinuous.from_dataframe(df, parameters)


@pytest.mark.parametrize(
    ("df", "parameters", "expected"),
    [
        param(df, (p_x, p_y, p_a, p_b), (p_x, p_y, p_a, p_b), id="match"),
        param(df, (p_x, p_x, p_x, p_x), ValueError, id="duplicates"),
        param(df, (p_x,), ValueError, id="missing"),
    ],
)
def test_searchspace_creation_from_dataframe(df, parameters, expected):
    """Parameters are automatically inferred and exceptions are triggered."""
    if isinstance(expected, tuple):
        subspace = SearchSpace.from_dataframe(df, parameters)
        actual = subspace.parameters
        assert actual == expected, (actual, expected)
    else:
        with pytest.raises(expected):
            SearchSpace.from_dataframe(df, parameters)


def test_discrete_searchspace_creation_from_degenerate_dataframe():
    """A degenerate dataframe with index but no columns yields an empty space."""
    df = pd.DataFrame(index=[0])
    subspace = SubspaceDiscrete.from_dataframe(df)
    assert subspace._get_candidates_nw().collect().is_empty()


def _max_n_values(n_parameters: int) -> int:
    """Interpolate the maximum number of values per parameter linearly.

    The runtime grows with the product of the value counts, so the limit decreases
    with the number of parameters, from 50 values for 2 parameters to 10 values for
    5 parameters, e.g. 23 values for 4 parameters.

    Args:
        n_parameters: The number of drawn parameters.

    Returns:
        The maximum number of values per parameter.
    """
    return round(50 + (10 - 50) * (n_parameters - 2) / (5 - 2))


@Settings(default_dataframe_backend="pandas")
@pytest.mark.parametrize("boundary_only", (False, True))
@given(data=st.data())
def test_discrete_space_creation_from_simplex_inner(data, boundary_only):
    """Candidates from a simplex space satisfy the simplex constraint."""
    n_parameters = data.draw(st.integers(min_value=2, max_value=5))
    parameters = data.draw(
        st.lists(
            numerical_discrete_parameters(
                min_value=-1.0,
                max_value=1.0,
                max_n_values=_max_n_values(n_parameters),
            ),
            min_size=n_parameters,
            max_size=n_parameters,
            unique_by=lambda p: p.name,
        )
    )
    tolerance = 1e-6
    max_possible = sum(max(p.values) for p in parameters)
    min_possible = sum(min(p.values) for p in parameters)

    if boundary_only:
        # Ensure there exists configurations both inside and outside the simplex
        max_sum = (max_possible + min_possible) / 2
    else:
        # We use the maximum parameter sum because it can be exactly achieved (for other
        # values, except for the minimum, it's not guaranteed there actually exists
        # a parameter combination that can exactly hit it)
        max_sum = max_possible

    subspace = SubspaceDiscrete.from_simplex(
        max_sum, parameters, boundary_only=boundary_only, tolerance=tolerance
    )

    candidates = subspace.get_candidates()
    if boundary_only:
        assert np.allclose(candidates.sum(axis=1), max_sum, atol=tolerance)
    else:
        assert (candidates.sum(axis=1) <= max_sum + tolerance).all()


p_d1 = NumericalDiscreteParameter(name="d1", values=[0.0, 0.5, 1.0])
p_d2 = NumericalDiscreteParameter(name="d2", values=[0.0, 0.5, 1.0])
p_c1 = CategoricalParameter(name="c1", values=["A", "B"])
p_c2 = CategoricalParameter(name="c2", values=["A", "B"])


@Settings(default_dataframe_backend="pandas")
@pytest.mark.parametrize(
    ("simplex_parameters", "product_parameters", "n_elements"),
    [
        param([p_d1, p_d2], [p_c1, p_c2], 6 * 4, id="both"),
        param([p_d1, p_d2], [], 6, id="simplex-only"),
    ],
)
def test_discrete_space_creation_from_simplex_mixed(
    simplex_parameters, product_parameters, n_elements
):
    """Additional non-simplex parameters enter in form of a Cartesian product."""
    max_sum = 1.0
    subspace = SubspaceDiscrete.from_simplex(
        max_sum,
        simplex_parameters,
        product_parameters=product_parameters,
        boundary_only=False,
    )
    candidates = subspace.get_candidates()
    assert len(candidates) == n_elements  # <-- (# simplex part) x (# task part)
    assert not any(candidates.duplicated())
    assert len(subspace.parameters) == len(candidates.columns)
    assert all(p.name in candidates.columns for p in subspace.parameters)


@Settings(default_dataframe_backend="pandas")
@pytest.mark.parametrize("boundary_only", (False, True))
def test_discrete_space_creation_from_simplex_restricted(boundary_only):
    """The number of nonzero simplex parameters is controllable."""
    params = [
        NumericalDiscreteParameter(f"p{i}", np.linspace(0, 1, 11)) for i in range(10)
    ]
    subspace = SubspaceDiscrete.from_simplex(
        max_sum=1.0,
        simplex_parameters=params,
        min_nonzero=2,
        max_nonzero=4,
        boundary_only=True,
    )
    candidates = subspace.get_candidates()
    n_nonzero = (candidates > 0.0).sum(axis=1)
    if boundary_only:
        assert np.allclose(candidates.sum(axis=1), 1.0)
    assert n_nonzero.min() == 2
    assert n_nonzero.max() == 4
    assert len(subspace.parameters) == len(candidates.columns)
    assert all(p.name in candidates.columns for p in subspace.parameters)


_simplex_params = [
    NumericalDiscreteParameter(name="A", values=[0.0, 0.5, 1.0]),
    NumericalDiscreteParameter(name="B", values=[0.0, 0.5, 1.0]),
    NumericalDiscreteParameter(name="C", values=[0.0, 0.5, 1.0]),
]

_simplex_params_negative = [
    NumericalDiscreteParameter(name="A", values=[-1.0, -0.5, 0.0, 0.5, 1.0]),
    NumericalDiscreteParameter(name="B", values=[-1.0, -0.5, 0.0, 0.5, 1.0]),
    NumericalDiscreteParameter(name="C", values=[-1.0, -0.5, 0.0, 0.5, 1.0]),
]


def _brute_force_weighted_simplex(
    params, max_sum, coefficients, *, boundary_only=False, tol=1e-9
):
    """Return all combinations satisfying the weighted simplex constraint."""
    df = pd.DataFrame(
        list(itertools.product(*[p.values for p in params])),
        columns=[p.name for p in params],
    )
    weighted = sum(df[p.name] * c for p, c in zip(params, coefficients))
    mask = weighted <= max_sum + tol
    if boundary_only:
        mask &= weighted >= max_sum - tol
    return df[mask].reset_index(drop=True)


@Settings(default_dataframe_backend="pandas")
@pytest.mark.parametrize(
    ("params", "coefficients", "max_sum", "boundary_only"),
    [
        param(_simplex_params, None, 1.0, False, id="default"),
        param(_simplex_params, [1.0, 1.0, 1.0], 1.0, False, id="explicit-ones"),
        param(_simplex_params, [2.0, 1.0, 0.5], 1.5, False, id="positive"),
        param(_simplex_params, [2.0, 1.0, 0.5], 1.5, True, id="positive-boundary"),
        param(_simplex_params, [1.0, -0.5, 2.0], 1.0, False, id="mixed-sign"),
        param(_simplex_params_negative, None, 0.5, False, id="negative-values-default"),
        param(
            _simplex_params_negative,
            [1.0, -0.5, 2.0],
            0.5,
            False,
            id="negative-values-mixed-sign",
        ),
        param(
            _simplex_params_negative,
            [1.0, 1.0, 1.0],
            0.0,
            True,
            id="negative-values-boundary",
        ),
    ],
)
def test_discrete_space_creation_from_simplex_coefficients(
    params, coefficients, max_sum, boundary_only
):
    """Simplex subspace with coefficients matches brute-force and from_product."""
    coeffs = coefficients or [1.0, 1.0, 1.0]
    cols = [p.name for p in params]

    # Ground truth via brute force
    expected = (
        _brute_force_weighted_simplex(
            params, max_sum, coeffs, boundary_only=boundary_only
        )
        .sort_values(cols)
        .reset_index(drop=True)
    )

    # from_simplex
    result_simplex = SubspaceDiscrete.from_simplex(
        max_sum,
        params,
        simplex_coefficients=coefficients,
        boundary_only=boundary_only,
    ).get_candidates()
    assert_frame_equal(
        result_simplex.sort_values(cols).reset_index(drop=True),
        expected,
        check_dtype=False,
    )

    # from_product with equivalent constraint
    operator = "=" if boundary_only else "<="
    constraint = DiscreteLinearConstraint(
        parameters=cols,
        operator=operator,
        rhs=max_sum,
        coefficients=tuple(coeffs),
    )
    result_product = SubspaceDiscrete.from_product(
        params, constraints=[constraint]
    ).get_candidates()
    assert_frame_equal(
        result_product.sort_values(cols).reset_index(drop=True),
        expected,
        check_dtype=False,
    )


@pytest.mark.parametrize(
    ("simplex_coefficients", "match"),
    [
        param([], "'simplex_coefficients' must have one entry", id="empty"),
        param(
            [1.0], "'simplex_coefficients' must have one entry", id="length-mismatch"
        ),
        param([1.0, 0.0], "'simplex_coefficients' must be non-zero", id="zero-coeff"),
    ],
)
def test_from_simplex_invalid_coefficients(simplex_coefficients, match):
    """Invalid simplex_coefficients raise a ValueError."""
    with pytest.raises(ValueError, match=match):
        SubspaceDiscrete.from_simplex(
            1.0,
            [
                NumericalDiscreteParameter(name="x", values=[0.0, 0.5, 1.0]),
                NumericalDiscreteParameter(name="y", values=[0.0, 0.5, 1.0]),
            ],
            simplex_coefficients=simplex_coefficients,
        )
