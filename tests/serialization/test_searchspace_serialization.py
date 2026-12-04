"""Search space serialization tests."""

import json
from collections.abc import Sequence

import narwhals.stable.v2 as nw
import pandas as pd
import pytest

from baybe.constraints import DiscreteLinearConstraint
from baybe.parameters.base import Parameter
from baybe.parameters.numerical import NumericalDiscreteParameter
from baybe.searchspace import SearchSpace
from baybe.searchspace.candidates import ProductCandidates
from baybe.searchspace.discrete import SubspaceDiscrete
from baybe.serialization.core import converter
from tests.serialization.utils import assert_roundtrip_consistency


@pytest.mark.parametrize(
    "parameter_names",
    [
        ["Categorical_1", "Num_disc_1"],
        ["Fraction_1"],
        ["Conti_finite1"],
        ["Custom_1"],
        ["Solvent_1"],
    ],
)
def test_roundtrip(parameters: Sequence[Parameter]) -> None:
    """A serialization roundtrip yields an equivalent object."""
    searchspace = SearchSpace.from_product(parameters)
    assert_roundtrip_consistency(searchspace)


def test_product_candidates_filters_roundtrip() -> None:
    """Product candidates serialize their discrete filtering constraints."""
    parameters = (
        NumericalDiscreteParameter("p1", [0.0, 1.0]),
        NumericalDiscreteParameter("p2", [0.0, 1.0]),
    )
    constraint = DiscreteLinearConstraint(["p1", "p2"], operator="<=", rhs=1.0)
    subspace = SubspaceDiscrete(ProductCandidates(parameters, filters=(constraint,)))

    assert_roundtrip_consistency(subspace)


def test_null_candidates_roundtrip() -> None:
    """An absent discrete subspace serializes with the null candidate type."""
    subspace = SubspaceDiscrete.empty()
    assert subspace.to_dict()["candidates"] == {"type": "NullCandidates"}
    assert_roundtrip_consistency(subspace)


def test_product_candidates_non_constraint_filter_serialization_fails() -> None:
    """Product candidates reject non-constraint filters during serialization."""
    parameter = NumericalDiscreteParameter("p", [0.0, 1.0])
    candidates = ProductCandidates([parameter], filters=(nw.col("p") > 0,))
    subspace = SubspaceDiscrete(candidates)

    with pytest.raises(ValueError, match="Only 'DiscreteFilteringConstraint' filters"):
        subspace.to_json()


def test_from_dataframe_deserialization():
    """Deserialization via ``from_dataframe`` constructor yields the original object."""
    p = NumericalDiscreteParameter("p", [0.0, 1.0])
    df = pd.DataFrame({"p": [0.0, 1.0]})
    expected = SearchSpace.from_dataframe(df, parameters=[p])
    df_string = json.dumps(converter.unstructure(df))
    parameters_string = json.dumps([converter.unstructure(p, unstructure_as=Parameter)])
    config = """
    {
        "constructor": "from_dataframe",
        "df": __fillin_dataframe__,
        "parameters": __fillin__parameters__
    }
    """.replace("__fillin_dataframe__", df_string).replace(
        "__fillin__parameters__", parameters_string
    )
    deserialized = SearchSpace.from_json(config)
    assert expected == deserialized, (expected, deserialized)


def test_from_simplex_deserialization():
    """Deserialization from simplex yields back the original object."""
    parameters = [
        NumericalDiscreteParameter("p1", [0, 0.5, 1]),
        NumericalDiscreteParameter("p2", [0, 0.5, 1]),
    ]
    max_sum = 1.0
    subspace = SubspaceDiscrete.from_simplex(max_sum, simplex_parameters=parameters)
    parameters_string = json.dumps(converter.unstructure(parameters))
    config = """
    {
        "constructor": "from_simplex",
        "max_sum": __fillin__max_sum__,
        "simplex_parameters": __fillin__parameters__
    }
    """.replace("__fillin__max_sum__", str(max_sum)).replace(
        "__fillin__parameters__", parameters_string
    )
    deserialized = SubspaceDiscrete.from_json(config)
    assert subspace == deserialized, (subspace, deserialized)
