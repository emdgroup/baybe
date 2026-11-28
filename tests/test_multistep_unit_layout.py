"""Requirement tests for the factorized configuration layout.

The layout must describe configurations without enumerating their global product,
validate a configuration against the owned parameter definitions, and transform it
into the computational representation used by the models.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from baybe.exceptions import IncompatibilityError
from baybe.multistep import MultiStepDAG, MultiStepNode
from baybe.multistep.layout import _ConfigurationSpace
from baybe.parameters.categorical import CategoricalParameter
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.targets.numerical import NumericalTarget


def _make_layout() -> _ConfigurationSpace:
    """Create a layout with one parameter of each supported numerical kind."""
    return _ConfigurationSpace(
        parameters=(
            NumericalContinuousParameter("x", (0.0, 1.0)),
            NumericalDiscreteParameter("level", (0.0, 0.5, 1.0)),
            CategoricalParameter("cat", ("a", "b")),
        )
    )


def _valid_configuration() -> dict[str, object]:
    """Return a configuration inside every parameter domain."""
    return {"x": 0.25, "level": 0.5, "cat": "b"}


def test_validate_requires_exactly_the_owned_parameters() -> None:
    """A configuration names every owned parameter and no others."""
    layout = _make_layout()

    layout.validate(_valid_configuration())

    missing = _valid_configuration()
    del missing["level"]
    with pytest.raises(IncompatibilityError, match="missing parameter"):
        layout.validate(missing)

    extra = {**_valid_configuration(), "ghost": 0.0}
    with pytest.raises(IncompatibilityError, match="unknown parameter"):
        layout.validate(extra)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        pytest.param("x", 1.5, id="continuous-above-bounds"),
        pytest.param("x", -0.5, id="continuous-below-bounds"),
        pytest.param("level", 0.25, id="discrete-nonmember"),
        pytest.param("cat", "c", id="categorical-nonmember"),
        pytest.param("x", True, id="boolean-instead-of-number"),
        pytest.param("x", math.nan, id="non-finite-number"),
    ],
)
def test_validate_rejects_values_outside_the_parameter_domain(
    name: str, value: object
) -> None:
    """Values must be real, finite, and inside the declared domain."""
    configuration = {**_valid_configuration(), name: value}

    with pytest.raises(
        IncompatibilityError, match="outside the allowed|real value|finite"
    ):
        _make_layout().validate(configuration)


def test_validate_does_not_mutate_the_configuration() -> None:
    """Validation is a read-only check of the caller's mapping."""
    layout = _make_layout()
    invalid = {**_valid_configuration(), "x": 2.0}
    original = dict(invalid)

    with pytest.raises(IncompatibilityError):
        layout.validate(invalid)

    assert invalid == original


def test_factorized_layout_handles_a_product_above_the_materialization_cap() -> None:
    """Constructing the layout must not enumerate the 10^8 global product."""
    parameters = tuple(
        NumericalDiscreteParameter(
            f"p{index}", tuple(float(level) for level in range(10))
        )
        for index in range(8)
    )
    node = MultiStepNode(name="root", output="y", inputs=parameters)
    dag = MultiStepDAG(
        nodes=(node,),
        objective=NumericalTarget("y").to_objective(),
        product_free=True,
    )

    layout = dag._configuration_space
    sampled = layout.sample(sampling_seed=7)

    assert layout.parameter_names == tuple(parameter.name for parameter in parameters)
    assert len(layout.comp_rep_columns) == 8
    assert layout.bounds.shape == (2, 8)
    assert tuple(layout.bounds.columns) == layout.comp_rep_columns
    assert sampled.shape == (1, 8)
    layout.validate(sampled.iloc[0].to_dict())


def test_bounds_are_returned_defensively() -> None:
    """Mutating the returned bounds frame must not change the layout."""
    layout = _make_layout()
    before = layout.bounds.copy(deep=True)

    returned = layout.bounds
    returned.iloc[0, 0] = 99.0

    pd.testing.assert_frame_equal(layout.bounds, before)


def test_active_levels_report_the_declared_domains() -> None:
    """Discrete and categorical parameters expose their stable level order."""
    layout = _make_layout()

    assert layout.active_levels("level") == (0.0, 0.5, 1.0)
    assert layout.active_levels("cat") == ("a", "b")

    with pytest.raises(IncompatibilityError, match="Unknown parameter"):
        layout.active_levels("ghost")
    with pytest.raises(IncompatibilityError, match="not a discrete parameter"):
        layout.active_levels("x")


def test_transform_projects_a_configuration_to_comp_rep() -> None:
    """Continuous values stay numeric; discrete values become exact encodings."""
    layout = _make_layout()

    transformed = layout.transform(pd.DataFrame([_valid_configuration()]))

    assert tuple(transformed.columns) == layout.comp_rep_columns
    assert transformed.iloc[0].to_dict() == {
        "cat_a": 0.0,
        "cat_b": 1.0,
        "level": 0.5,
        "x": 0.25,
    }


def test_transform_requires_exact_parameter_columns_unless_allowed() -> None:
    """Missing and extra columns are rejected unless their flag permits them."""
    layout = _make_layout()
    frame = pd.DataFrame([_valid_configuration()])

    with pytest.raises(ValueError, match="cannot be matched"):
        layout.transform(frame.drop(columns=["level"]))
    with pytest.raises(ValueError, match="cannot be matched"):
        layout.transform(frame.assign(unrelated=1.0))

    missing = layout.transform(frame.drop(columns=["level"]), allow_missing=True)
    extra = layout.transform(frame.assign(unrelated=1.0), allow_extra=True)

    assert missing.shape == (1, len(layout.comp_rep_columns) - 1)
    pd.testing.assert_frame_equal(extra, layout.transform(frame))
