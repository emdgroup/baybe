"""Tests for dataframe utilities."""

from contextlib import nullcontext

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from pytest import param

from baybe.exceptions import InputDataTypeWarning
from baybe.settings import Settings
from baybe.targets import BinaryTarget, NumericalTarget
from baybe.utils.dataframe import (
    _filter_by_dataframe,
    add_noise_to_perturb_degenerate_rows,
    add_parameter_noise,
    handle_missing_values,
    normalize_input_dtypes,
)


def test_degenerate_rows():
    """Test noise-based deduplication of degenerate rows."""
    # Create random dataframe
    df = pd.DataFrame(np.random.randint(0, 100, size=(5, 3))).astype(float)

    # Manually create some degenerate rows
    df.loc[1] = df.loc[0]  # Make row 1 identical to row 0
    df.loc[3] = df.loc[2]  # Make row 3 identical to row 2
    df.iloc[:, -1] = 50.0  # Make last column constant to test the edge case

    # Add noise
    add_noise_to_perturb_degenerate_rows(df)

    # Assert that the utility fixed the degenerate rows
    assert not df.duplicated().any(), "Degenerate rows were not fixed by the utility."


def test_degenerate_rows_invalid_input():
    """Test that the utility correctly handles invalid input."""
    # Create random dataframe
    df = pd.DataFrame(np.random.randint(0, 100, size=(5, 3))).astype(float)

    # Manually create some degenerate rows
    df.loc[1] = df.loc[0]  # Make row 1 identical to row 0
    df.loc[3] = df.loc[2]  # Make row 3 identical to row 2

    # Insert invalid data types
    df = df.astype(object)  # to avoid pandas column dtype warnings
    df["invalid"] = "A"
    df.iloc[1, 0] = "B"

    # Add noise
    with pytest.raises(TypeError):
        add_noise_to_perturb_degenerate_rows(df)


@Settings(default_dataframe_backend="pandas")
@pytest.mark.parametrize(
    "parameter_names",
    [
        param(
            ["Categorical_1", "Num_disc_1", "Some_Setting"],
            id="fuzzy_and_exact",
        ),
        param(
            ["Categorical_1", "Switch_1", "Some_Setting"],
            id="exact_only",
        ),
        param(
            ["Num_disc_1", "Fraction_1"],
            id="fuzzy_only",
        ),
    ],
)
def test_fuzzy_dataframe_filter(searchspace, dataframe_constructor):
    """Rows fuzzily matching the right dataframe are excluded from the result."""
    left_df = searchspace.discrete.get_candidates().copy()
    selected = np.random.choice(left_df.index, 4, replace=False)
    right_df = left_df.loc[selected].reset_index(drop=True)

    # Perturb within tolerance, so the rows still count as matches
    add_parameter_noise(
        right_df,
        searchspace.discrete.parameters,
        noise_type="absolute",
        noise_level=1e-6,
    )

    left = dataframe_constructor(left_df.to_dict(orient="list"))
    right = dataframe_constructor(right_df.to_dict(orient="list"))

    tolerances = {
        p.name: p.tolerance
        for p in searchspace.discrete.parameters
        if p.is_numerical and p.is_discrete
    }
    remaining = (
        _filter_by_dataframe(
            nw.from_native(left).lazy(),
            nw.from_native(right, eager_only=True),
            tolerances,
            exclude=True,
        )
        .collect()
        .to_pandas()
        .reset_index(drop=True)
    )

    def sort_rows(df: pd.DataFrame) -> pd.DataFrame:
        cols = list(df.columns)
        return df.sort_values(cols).reset_index(drop=True)

    expected = left_df.drop(index=selected).reset_index(drop=True)
    assert_frame_equal(
        sort_rows(remaining), sort_rows(expected), check_dtype=False, check_like=True
    )


@Settings(default_dataframe_backend="pandas")
@pytest.mark.parametrize(
    "parameter_names", [["Categorical_1", "Num_disc_1", "Some_Setting"]]
)
def test_fuzzy_dataframe_filter_no_right_rows(searchspace):
    """An empty ``right`` dataframe excludes no rows of ``left``."""
    left_df = searchspace.discrete.get_candidates().copy()
    right_df = left_df.iloc[0:0]

    tolerances = {
        p.name: p.tolerance
        for p in searchspace.discrete.parameters
        if p.is_numerical and p.is_discrete
    }
    remaining = _filter_by_dataframe(
        nw.from_native(left_df), nw.from_native(right_df), tolerances, exclude=True
    )
    assert_frame_equal(remaining.to_pandas(), left_df)


@pytest.mark.parametrize("exclude", [False, True], ids=["keep", "exclude"])
@pytest.mark.parametrize("exact_column", [False, True], ids=["fuzzy", "mixed"])
def test_dataframe_filter_fuzzy_missing_values(
    exclude, exact_column, dataframe_constructor
):
    """Nulls and NaNs in fuzzy columns never match, on either side."""
    data = {
        "A": [1.0, None, float("nan"), 2.0, 1.0],
        "B": [1.0, 1.0, 1.0, 1.0, None],
        "id": [0, 1, 2, 3, 4],
    }
    matches = {"A": [1.0, None, float("nan"), 2.0], "B": [1.0, 1.0, 1.0, None]}
    if exact_column:
        data["C"] = ["x"] * 5
        matches["C"] = ["x"] * 4
    left = nw.from_native(dataframe_constructor(data), eager_only=True)
    right = nw.from_native(dataframe_constructor(matches), eager_only=True)
    result = _filter_by_dataframe(left, right, {"A": 0.25, "B": 0.25}, exclude=exclude)
    assert sorted(row[0] for row in result.select("id").rows()) == (
        [1, 2, 3, 4] if exclude else [0]
    )


@pytest.mark.parametrize("tolerances", [None, {"a": 0.1}], ids=["exact", "fuzzy"])
def test_dataframe_filter_extra_right_columns(tolerances):
    """Every right-hand column must be present on the left."""
    left = nw.from_native(pd.DataFrame({"a": [1, 2]}))
    right = nw.from_native(pd.DataFrame({"a": [1], "z": [1]}))
    with pytest.raises(ValueError, match="columns missing from the left.*z"):
        _filter_by_dataframe(left, right, tolerances)


def test_dataframe_filter_rejects_no_columns():
    """A filter must have at least one column to match."""
    left = nw.from_native(pd.DataFrame({"a": [1]}))
    right = nw.from_native(pd.DataFrame())
    with pytest.raises(ValueError, match="at least one column"):
        _filter_by_dataframe(left, right)


@pytest.mark.parametrize(
    "tolerances",
    [
        param({"d": 0.1}, id="tolerance_column_missing_everywhere"),
        param({"a": 0.1}, id="tolerance_column_missing_from_right"),
    ],
)
def test_dataframe_filter_invalid_tolerance_columns(tolerances):
    """Tolerance columns must be present in the right dataframe."""
    left = nw.from_native(pd.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]}))
    right = nw.from_native(pd.DataFrame({"b": [1]}))
    with pytest.raises(ValueError, match="Tolerance columns must be present"):
        _filter_by_dataframe(left, right, tolerances, exclude=True)


def test_measurement_singletons():
    """Correct treatment of rows with unmeasured targets."""
    df = pd.DataFrame(
        {
            "A": [np.nan, 2, 3, 4, 5],
            "B": ["a", "b", "b", "a", np.nan],
            "C": [55, 44, 33, 22, 11],
        },
        index=[123, 2, 3, 4, 5],
    )
    targets = [
        NumericalTarget(name="A"),
        BinaryTarget(name="B", success_value="a", failure_value="b"),
    ]

    # Test NaN block
    with pytest.raises(
        ValueError, match=r"Bad input in the rows with these indices: \[123, 5\]"
    ):
        handle_missing_values(df, [t.name for t in targets])

    # Test NaN removal
    df_new = handle_missing_values(df, [t.name for t in targets], drop=True)
    assert_frame_equal(df.iloc[1:-1, :], df_new)


@pytest.mark.parametrize(
    "data, warning, match",
    [
        param(
            pd.DataFrame(
                {
                    "Num_disc_1": [1.1, 2.2],
                    "Target_max": [3.3, 4.4],
                }
            ),
            None,
            "",
            id="valid_float",
        ),
        param(
            pd.DataFrame(
                {
                    "Num_disc_1": [1, 2],
                    "Target_max": [3, 4],
                }
            ),
            None,
            "",
            id="valid_int",
        ),
        param(
            pd.DataFrame(
                {
                    "Num_disc_1": [1.1, True],
                    "Target_max": [3.3, 4.4],
                }
            ),
            InputDataTypeWarning,
            "Num_disc_1",
            id="bool_in_num_parameter",
        ),
        param(
            pd.DataFrame(
                {
                    "Num_disc_1": [1.1, 2.2],
                    "Target_max": [3.3, False],
                }
            ),
            InputDataTypeWarning,
            "Target_max",
            id="bool_in_num_target",
        ),
    ],
)
def test_input_dtype(data, warning, match, parameters, targets):
    """If necessary, utility converts input dtype and raises warning."""
    with nullcontext() if warning is None else pytest.warns(warning, match=match):
        converted = normalize_input_dtypes(data, parameters + targets)
        converted = normalize_input_dtypes(data, parameters + targets)
        print(data)
        print(converted)

    # Asserts converted columns have expected dtypes
    assert pd.api.types.is_float_dtype(converted["Num_disc_1"]), (data, converted)
    assert pd.api.types.is_float_dtype(converted["Target_max"]), (data, converted)
