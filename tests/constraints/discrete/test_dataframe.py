"""Tests for the dataframe-based constraint."""

import narwhals.stable.v2 as nw
import pandas as pd
import polars as pl
import pytest
from pytest import param

from baybe.constraints._dataframe import _DataFrameConstraint
from tests.constraints.discrete.utils import assert_filter, assert_partial_rejected
from tests.constraints.utils import requires_fulltest

pytestmark = requires_fulltest

##### API #####


def test_dataframe_constraint_invalid_parameters():
    """Dataframe columns must match the parameter names."""
    with pytest.raises(ValueError, match="dataframe columns must match"):
        _DataFrameConstraint(parameters=["B"], dataframe=pd.DataFrame({"A": [1]}))


def test_dataframe_constraint_no_columns(backend):
    """A filter dataframe must contain at least one column."""
    frame = nw.from_dict({}, backend=backend)
    with pytest.raises(ValueError, match="at least one column"):
        _DataFrameConstraint(parameters=["A"], dataframe=frame)
    with pytest.raises(ValueError, match="parameters"):
        _DataFrameConstraint.from_dataframe(frame)


@pytest.mark.parametrize("wrapped", [False, True], ids=["native", "narwhals"])
def test_dataframe_constraint_lazy_filter_rejected(wrapped):
    """Filter dataframes must be eager, even when wrapped by Narwhals."""
    frame = pl.DataFrame({"A": [1]}).lazy()
    filter_ = nw.from_native(frame) if wrapped else frame
    with pytest.raises(TypeError, match="dataframe.*DataFrame"):
        _DataFrameConstraint(parameters=["A"], dataframe=filter_)


@pytest.mark.parametrize(
    ("tolerances", "error", "match"),
    [
        param({"missing": 0.1}, ValueError, "Tolerance columns", id="unknown-column"),
        param(
            {"A": 0.1, "B": -0.2, "C": float("inf"), "D": float("nan")},
            ValueError,
            r"\{'B': -0\.2, 'C': inf, 'D': nan\}",
            id="multiple-invalid",
        ),
        param({"A": "bad"}, TypeError, "real number", id="non-numeric"),
    ],
)
def test_dataframe_constraint_invalid_tolerances(tolerances, error, match):
    """Invalid tolerance values and column names are rejected at construction."""
    with pytest.raises(error, match=match):
        _DataFrameConstraint.from_dataframe(
            pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0], "D": [4.0]}),
            tolerances=tolerances,
        )


##### Behavior #####


_DATAFRAME_DATA = [
    {"A": 1, "B": 4},
    {"A": 2, "B": 5},
    {"A": 3, "B": 6},
]


@pytest.mark.parametrize(
    ("exclude", "expected_rows"),
    [
        param(False, [_DATAFRAME_DATA[0], _DATAFRAME_DATA[2]], id="keep"),
        param(True, [_DATAFRAME_DATA[1]], id="exclude"),
    ],
)
@pytest.mark.parametrize("fuzzy", [False, True], ids=["exact", "fuzzy"])
def test_dataframe_constraint(exclude, expected_rows, fuzzy, backend):
    """The constraint applies exact and fuzzy matching in either exclusion mode."""
    matches = nw.from_dict({"A": [1.25, 3.25] if fuzzy else [1, 3]}, backend=backend)
    constraint = _DataFrameConstraint.from_dataframe(
        matches, exclude=exclude, tolerances={"A": 0.25} if fuzzy else None
    )
    assert_filter(constraint, _DATAFRAME_DATA, expected_rows, backend)


@pytest.mark.parametrize(
    ("exclude", "data"),
    [
        param(False, [{"C": 1.0}], id="keep-no-matching-columns"),
        param(True, [{"C": 1.0}], id="exclude-no-matching-columns"),
        param(True, [{"A": 1.0}], id="exclude-partial"),
    ],
)
def test_dataframe_constraint_partial_rejected(exclude, data, backend):
    """Reject partial filtering when it cannot safely narrow candidates."""
    constraint = _DataFrameConstraint.from_dataframe(
        nw.from_dict({"A": [1.0], "B": [2.0]}, backend=backend), exclude=exclude
    )
    assert_partial_rejected(constraint, data, backend)


@pytest.mark.parametrize(
    ("tolerances", "expected_indices"),
    [
        param(None, [0, 2], id="exact"),
        param({"A": 0.25}, [0, 1, 2], id="fuzzy-available"),
        param({"B": 0.25}, [0, 2], id="fuzzy-unavailable"),
        param({"A": 0.25, "B": 0.25}, [0, 1, 2], id="fuzzy-both"),
    ],
)
def test_dataframe_constraint_partial_accepted(tolerances, expected_indices, backend):
    """Keeping matches safely filters using the available dataframe columns."""
    constraint = _DataFrameConstraint.from_dataframe(
        nw.from_dict({"A": [0.0, 1.0], "B": [10.0, 20.0]}, backend=backend),
        tolerances=tolerances,
    )
    data = [
        {"A": 0.0, "C": "a"},
        {"A": 0.2, "C": "b"},
        {"A": 1.0, "C": "c"},
        {"A": 2.0, "C": "d"},
    ]
    assert constraint._can_evaluate({"A", "C"})
    assert_filter(constraint, data, [data[i] for i in expected_indices], backend)


##### DTypes #####


@pytest.mark.parametrize("value", ["1", True], ids=["string", "boolean"])
def test_dataframe_constraint_non_numeric_tolerance_column(value, backend):
    """A fuzzy filter column must have a numeric dtype."""
    frame = nw.from_dict({"A": [value]}, backend=backend)
    with pytest.raises(ValueError, match="numerical"):
        _DataFrameConstraint.from_dataframe(frame, tolerances={"A": 0.1})


@pytest.mark.parametrize("value", ["1", True], ids=["string", "boolean"])
@pytest.mark.parametrize("exclude", [False, True], ids=["keep", "exclude"])
def test_dataframe_constraint_rejects_incompatible_dtypes(value, exclude, backend):
    """Filter keys must not be silently cast to incompatible candidate dtypes."""
    frame = nw.from_dict({"A": [1]}, backend=backend)
    matches = nw.from_dict({"A": [value]}, backend=backend)
    constraint = _DataFrameConstraint.from_dataframe(matches, exclude=exclude)
    with pytest.raises(ValueError, match="incompatible dtypes"):
        constraint(frame.to_native())
