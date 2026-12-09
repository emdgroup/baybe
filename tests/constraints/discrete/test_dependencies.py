"""Tests for the discrete dependencies constraint."""

import narwhals.stable.v2 as nw
import pytest
from pytest import param

from baybe.constraints.conditions import SubSelectionCondition, ThresholdCondition
from baybe.constraints.discrete import DiscreteDependenciesConstraint
from baybe.symmetries.dependency import DependencySymmetry
from tests.constraints.discrete.utils import assert_filter, assert_partial_rejected
from tests.constraints.utils import requires_fulltest

pytestmark = requires_fulltest

##### API #####


@pytest.mark.parametrize(
    ("parameters", "conditions", "affected", "error", "match"),
    [
        param(
            ["s"],
            [],
            [],
            ValueError,
            "condition",
            id="empty-conditions",
        ),
        param(
            ["s", "t"],
            [SubSelectionCondition(["on"])],
            [["a"]],
            ValueError,
            "condition",
            id="too-few-conditions",
        ),
        param(
            ["s"],
            [SubSelectionCondition(["on"])] * 2,
            [["a"], ["b"]],
            ValueError,
            "condition",
            id="too-many-conditions",
        ),
        param(
            ["s"],
            [SubSelectionCondition(["on"])],
            [],
            ValueError,
            "condition",
            id="group-count",
        ),
        param(
            ["s"],
            [1],
            [["a"]],
            TypeError,
            "Condition",
            id="invalid-condition",
        ),
        param(
            ["s"],
            [SubSelectionCondition(["on"])],
            [["s"]],
            ValueError,
            "affected",
            id="self-dependency",
        ),
        param(
            ["s"],
            [SubSelectionCondition(["on"])],
            ["a"],
            ValueError,
            "Each group in 'affected_parameters' must be a sequence, not a string",
            id="string-group",
        ),
        param(
            ["s"],
            [SubSelectionCondition(["on"])],
            "a",
            ValueError,
            "Argument passed to 'affected_parameters'.*cannot be a string",
            id="string-groups",
        ),
        param(
            ["s"],
            [SubSelectionCondition(["on"])],
            [[1]],
            TypeError,
            "str",
            id="invalid-name",
        ),
    ],
)
def test_dependencies_invalid_groups(parameters, conditions, affected, error, match):
    """Every causing parameter requires a condition and valid affected group."""
    with pytest.raises(error, match=match):
        DiscreteDependenciesConstraint(parameters, conditions, affected)


def test_dependencies_to_symmetries():
    """Conversion preserves each causing parameter, condition, and affected group."""
    first = SubSelectionCondition(["on"])
    second = ThresholdCondition(0.0, ">")
    constraint = DiscreteDependenciesConstraint(
        ["switch", "amount"], [first, second], [["a", "b"], ["c"]]
    )
    assert constraint.to_symmetries() == (
        DependencySymmetry("switch", first, ["a", "b"]),
        DependencySymmetry("amount", second, ["c"]),
    )


##### Behavior #####


@pytest.mark.parametrize("exclude", [False, True], ids=["keep", "exclude"])
def test_dependencies_filter(exclude, backend):
    """Keep one equivalent row while respecting other columns and inversion."""
    data = [
        {"switch": "on", "value": 1, "group": "a"},
        {"switch": "on", "value": 2, "group": "a"},
        {"switch": "off", "value": 1, "group": "a"},
        {"switch": "off", "value": 2, "group": "a"},
        {"switch": "off", "value": 2, "group": "b"},
        {"switch": "other", "value": 2, "group": "a"},
    ]
    constraint = DiscreteDependenciesConstraint(
        ["switch"], [SubSelectionCondition(["on"])], [["value"]], exclude=exclude
    )
    expected = [data[3]] if exclude else [data[i] for i in (0, 1, 2, 4, 5)]
    assert_filter(constraint, data, expected, backend)


@pytest.mark.parametrize("exclude", [False, True], ids=["keep", "exclude"])
@pytest.mark.parametrize(
    ("values", "matching"),
    [
        param([10, 2, 2], [False, True, False], id="forward"),
        param([2, 2, 10], [True, False, False], id="reverse"),
    ],
)
def test_dependencies_lexicographic_representatives(values, matching, exclude, backend):
    """Choose numerically smallest available values and retain first duplicates."""
    data = [{"switch": "off", "value": value} for value in values]
    constraint = DiscreteDependenciesConstraint(
        ["switch"], [SubSelectionCondition(["on"])], [["value"]], exclude=exclude
    )
    expected = [
        row for row, match in zip(data, matching, strict=True) if match != exclude
    ]
    assert_filter(constraint, data, expected, backend)
    frame = nw.from_dicts(data, backend=backend)
    assert constraint._to_mask(frame).to_list() == [
        match != exclude for match in matching
    ]


@pytest.mark.parametrize(
    "data",
    [
        param(
            [
                {"switch": 1.0, "value": float("nan")},
                {"switch": 1.0, "value": float("nan")},
            ],
            id="nan-in-affected-parameter",
        ),
        param(
            [
                {"switch": 1.0, "value": 1.0, "other": None},
                {"switch": 1.0, "value": 1.0, "other": None},
            ],
            id="null-in-unrelated-column",
        ),
    ],
)
def test_dependencies_reject_missing_values(data, backend):
    """Reject NaN or null in causing, affected, and unrelated columns."""
    constraint = DiscreteDependenciesConstraint(
        ["switch"], [ThresholdCondition(0.0, ">")], [["value"]]
    )
    frame = nw.from_dicts(data, backend=backend)
    with pytest.raises(ValueError, match="Null and NaN values are not supported"):
        constraint(frame.to_native())


@pytest.mark.parametrize(
    ("parameters", "affected", "match"),
    [
        param(
            ["first", "second"],
            [["value"], ["value"]],
            "may appear in only one group",
            id="overlap",
        ),
        param(
            ["first"],
            [["value", "value"]],
            "may appear in only one group",
            id="duplicate-within-group",
        ),
        param(
            ["first", "second"],
            [["second"], ["value"]],
            "cannot also be a causing",
            id="chain",
        ),
    ],
)
def test_dependencies_invalid_nesting(parameters, affected, match):
    """Affected groups must be unique and must not contain causing parameters."""
    with pytest.raises(ValueError, match=match):
        DiscreteDependenciesConstraint(
            parameters,
            [SubSelectionCondition(["on"])] * len(parameters),
            affected,
        )


@pytest.mark.parametrize("exclude", [False, True], ids=["keep", "exclude"])
@pytest.mark.parametrize(
    "data",
    [[{"switch": "on"}], [{"value": 1}]],
    ids=["missing-affected", "missing-causing"],
)
def test_dependencies_partial_rejected(exclude, data, backend):
    """Both causing and affected parameters are required for evaluation."""
    constraint = DiscreteDependenciesConstraint(
        ["switch"], [SubSelectionCondition(["on"])], [["value"]], exclude=exclude
    )
    assert_partial_rejected(constraint, data, backend)


##### DTypes #####


def test_dependencies_accept_different_column_dtypes(backend):
    """Causing and affected parameters need not have the same dtype."""
    data = [{"switch": "on", "value": 1}, {"switch": "on", "value": 2}]
    constraint = DiscreteDependenciesConstraint(
        ["switch"], [SubSelectionCondition(["on"])], [["value"]]
    )
    assert_filter(constraint, data, data, backend)


def test_dependencies_reject_condition_dtype_mismatch(backend):
    """Each causing parameter dtype must be compatible with its condition."""
    frame = nw.from_dicts([{"switch": "on", "value": 1}], backend=backend)
    constraint = DiscreteDependenciesConstraint(
        ["switch"], [ThresholdCondition(0.0, ">")], [["value"]]
    )
    with pytest.raises(TypeError, match="NumericType"):
        constraint(frame.to_native())
