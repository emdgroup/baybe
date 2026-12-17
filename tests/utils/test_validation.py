"""Tests for validation utilities."""

import narwhals.stable.v2 as nw
import pandas as pd
import pytest

from baybe.exceptions import InvalidRowsError
from baybe.parameters import (
    CategoricalParameter,
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.utils.validation import validate_parameter_input

_CAT = CategoricalParameter("p", ["a", "b"])
_DISC = NumericalDiscreteParameter("p", [1, 2], tolerance=0.1)
_CONT = NumericalContinuousParameter("p", [0, 2])
_OTHER = CategoricalParameter("other", ["a", "b"])
_MIXED = [
    NumericalDiscreteParameter("num", [1, 2]),
    CategoricalParameter("cat", ["a", "b"]),
]
_DUPLICATES = {"p": ["a", "a"], "extra": [1, 2]}
_RANGE_CHECK = {"numerical_measurements_must_be_within_tolerance": True}
_INVALID_ROWS_ATTRIBUTE = "invalid_rows"


@pytest.mark.parametrize(
    ("parameters", "data", "options", "error"),
    [
        pytest.param(
            [_CAT],
            {"p": ["a", "c"]},
            {},
            ValueError("invalid parameter values"),
            id="invalid-category",
        ),
        pytest.param(
            [_CAT],
            {"p": [1, 2]},
            {},
            ValueError("invalid parameter values"),
            id="category-type",
        ),
        pytest.param(
            [_DISC],
            {"p": [1.2, 2.0]},
            _RANGE_CHECK,
            ValueError("invalid parameter values"),
            id="out-of-tolerance",
        ),
        pytest.param(
            [_CONT],
            {"p": [0.0, 3.0]},
            _RANGE_CHECK,
            ValueError("invalid parameter values"),
            id="out-of-bounds",
        ),
        pytest.param(
            [_CONT], {"p": ["0", "1"]}, {}, TypeError("non-numeric"), id="numeric-type"
        ),
        pytest.param(
            [_CONT],
            {"p": [1.0, float("nan")]},
            {},
            ValueError("missing values"),
            id="nan",
        ),
        pytest.param(
            [_CAT], {"p": ["a", None]}, {}, ValueError("missing values"), id="null"
        ),
        pytest.param(
            [_CAT],
            _DUPLICATES,
            {},
            ValueError("duplicate parameter configurations"),
            id="duplicates",
        ),
        pytest.param(
            [_CAT],
            _DUPLICATES,
            {"allow_extra": False},
            ValueError("columns that do not correspond"),
            id="extra-column",
        ),
        pytest.param(
            [_OTHER],
            _DUPLICATES,
            {},
            ValueError("missing columns"),
            id="missing-column",
        ),
        pytest.param([_CAT], {"p": []}, {}, ValueError("cannot be empty"), id="empty"),
        pytest.param(
            [_CAT, _OTHER],
            {"p": []},
            {"allow_empty": True},
            ValueError("missing columns"),
            id="empty-missing-column",
        ),
        pytest.param(
            _MIXED,
            {"num": [3, 3], "cat": ["a", "c"]},
            {},
            ValueError("invalid parameter values"),
            id="unchecked-numeric-invalid-category",
        ),
        pytest.param(
            _MIXED,
            {"num": [3, 3], "cat": ["a", "a"]},
            {},
            ValueError("duplicate parameter configurations"),
            id="unchecked-numeric-duplicates",
        ),
    ],
)
def test_validate_parameter_input(
    parameters, data, options, error, dataframe_constructor
):
    """Invalid parameter input raises an appropriate error."""
    dataframe = nw.from_native(dataframe_constructor(data), eager_only=True)
    with pytest.raises(error.__class__, match=str(error)):
        validate_parameter_input(dataframe.to_native(), parameters, **options)


def test_validate_parameter_input_duplicate_columns():
    """Duplicate column names raise a validation error."""
    dataframe = pd.DataFrame(columns=["p", "p"])
    with pytest.raises(ValueError, match="duplicate column names"):
        validate_parameter_input(dataframe, [_CAT])


def test_invalid_parameter_values_include_all_rows(dataframe_constructor):
    """All invalid rows are available in the exception dataframe."""
    data = {
        "num": [1, 3, 1, 4, 2, 3, 1, 3, 1],
        "cat": ["a", "a", "c", "c", "a", "a", "c", "c", "a"],
        "extra": list(range(9)),
    }
    expected = [
        (3, "a", 1),
        (1, "c", 2),
        (4, "c", 3),
        (3, "a", 5),
        (1, "c", 6),
        (3, "c", 7),
    ]
    dataframe = nw.from_native(dataframe_constructor(data), eager_only=True).to_native()
    with pytest.raises(InvalidRowsError, match="invalid parameter values") as exc:
        validate_parameter_input(dataframe, _MIXED, **_RANGE_CHECK)

    error = exc.value
    assert isinstance(error, ValueError)
    assert f"{len(expected)} row(s) containing invalid parameter values" in str(error)
    assert _INVALID_ROWS_ATTRIBUTE in str(error)
    assert type(getattr(error, _INVALID_ROWS_ATTRIBUTE)) is type(dataframe)
    invalid_rows = nw.from_native(
        getattr(error, _INVALID_ROWS_ATTRIBUTE), eager_only=True
    )
    assert invalid_rows.columns == list(data)
    assert invalid_rows.rows() == expected
