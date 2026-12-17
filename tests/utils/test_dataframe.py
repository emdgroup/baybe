"""Tests for dataframe utilities."""

from contextlib import nullcontext
from itertools import product
from unittest.mock import patch

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from polars.testing import assert_frame_equal as assert_polars_frame_equal
from polars.testing import assert_series_equal as assert_polars_series_equal
from pytest import param

from baybe.exceptions import InputDataTypeWarning
from baybe.targets import BinaryTarget, NumericalTarget
from baybe.utils.dataframe import (
    _df_equals,
    _df_with_backend,
    _filter_by_dataframe,
    add_noise_to_perturb_degenerate_rows,
    handle_missing_values,
    normalize_input_dtypes,
)


def test_dataframe_equality():
    """Compare all frame variants without executing lazy plans."""
    pandas = pd.DataFrame({"x": [1]})
    polars = pl.DataFrame({"x": [1]})
    lazy = polars.lazy()

    # Frames with the same label are expected to compare equal.
    variants = {
        "pandas": (pandas, "pandas original"),
        "pandas_same_native": (pandas, "pandas original"),
        "pandas_same_data": (pandas.copy(), "pandas original"),
        "pandas_other_index": (pandas.set_axis([42]), "pandas original"),
        "pandas_other_data": (pd.DataFrame({"x": [2]}), "pandas values"),
        "pandas_other_dtype": (pd.DataFrame({"x": [1.0]}), "pandas float"),
        "pandas_other_column": (pd.DataFrame({"y": [1]}), "pandas column"),
        "pandas_other_rows": (pd.DataFrame({"x": [1, 2]}), "pandas rows"),
        "polars": (polars, "polars original"),
        "polars_same_native": (polars, "polars original"),
        "polars_same_data": (pl.DataFrame({"x": [1]}), "polars original"),
        "polars_other_data": (pl.DataFrame({"x": [2]}), "polars values"),
        "polars_other_dtype": (pl.DataFrame({"x": [1.0]}), "polars float"),
        "polars_other_column": (pl.DataFrame({"y": [1]}), "polars column"),
        "polars_other_rows": (pl.DataFrame({"x": [1, 2]}), "polars rows"),
        "lazy": (lazy, "lazy shared"),
        "lazy_same_native": (lazy, "lazy shared"),
        "lazy_same_data": (pl.DataFrame({"x": [1]}).lazy(), "lazy copy"),
        "lazy_other_data": (pl.DataFrame({"x": [2]}).lazy(), "lazy values"),
        "lazy_other_dtype": (pl.DataFrame({"x": [1.0]}).lazy(), "lazy float"),
        "lazy_other_column": (pl.DataFrame({"y": [1]}).lazy(), "lazy column"),
        "lazy_other_rows": (pl.DataFrame({"x": [1, 2]}).lazy(), "lazy rows"),
    }
    variants = {
        name: (nw.from_native(frame), label)
        for name, (frame, label) in variants.items()
    }

    with (
        patch.object(nw.LazyFrame, "collect", side_effect=AssertionError),
        patch.object(pl.LazyFrame, "collect", side_effect=AssertionError),
    ):
        for left_name, right_name in product(variants, repeat=2):
            left, left_label = variants[left_name]
            right, right_label = variants[right_name]
            assert _df_equals(left, right) is (left_label == right_label), (
                left_name,
                right_name,
            )


@pytest.mark.parametrize(
    "as_frame", [param(False, id="series"), param(True, id="frame")]
)
@pytest.mark.parametrize(
    "source, expected_converted, expected_roundtrip",
    [
        param(
            pd.Series([1, 2], name="x", dtype="int64"),
            pl.Series("x", [1, 2], dtype=pl.Int64),
            None,
            id="pandas_integer",
        ),
        param(
            pl.Series("x", [1, 2], dtype=pl.Int64),
            pd.Series([1, 2], name="x", dtype="int64"),
            None,
            id="polars_integer",
        ),
        param(
            pd.Series([1, pd.NA], name="x", dtype="Int64"),
            pl.Series("x", [1, None], dtype=pl.Int64),
            pd.Series([1.0, np.nan], name="x", dtype="float64"),
            id="pandas_nullable_integer",
        ),
        param(
            pl.Series("x", [1, None], dtype=pl.Int64),
            pd.Series([1.0, np.nan], name="x", dtype="float64"),
            pl.Series("x", [1.0, None], dtype=pl.Float64),
            id="polars_nullable_integer",
        ),
        param(
            pd.Series(
                pd.Categorical(["b", None], categories=["a", "b"], ordered=True),
                name="x",
            ),
            pl.Series("x", ["b", None], dtype=pl.Categorical),
            pd.Series(pd.Categorical(["b", None], categories=["b"]), name="x"),
            id="pandas_categorical",
        ),
        param(
            pl.Series("x", ["b", None], dtype=pl.Categorical),
            pd.Series(pd.Categorical(["b", None], categories=["b"]), name="x"),
            None,
            id="polars_categorical",
        ),
    ],
)
def test_df_with_backend_roundtrip(
    as_frame, source, expected_converted, expected_roundtrip, request
):
    """Backend round trips preserve values and dtypes."""
    if as_frame:
        source = source.to_frame()
        expected_converted = expected_converted.to_frame()
        if expected_roundtrip is not None:
            expected_roundtrip = expected_roundtrip.to_frame()

    original = nw.from_native(source, allow_series=True)
    original_backend = nw.get_native_namespace(original)
    target_backend = nw.get_native_namespace(
        nw.from_native(expected_converted, allow_series=True)
    )
    assert _df_with_backend(original, original_backend) is original
    converted = _df_with_backend(original, target_backend)
    roundtrip = _df_with_backend(converted, original_backend)

    assertions = {
        pd.Series: assert_series_equal,
        pd.DataFrame: assert_frame_equal,
        pl.Series: assert_polars_series_equal,
        pl.DataFrame: assert_polars_frame_equal,
    }
    assertions[type(expected_converted)](converted.to_native(), expected_converted)
    if expected_roundtrip is not None:
        assertions[type(expected_roundtrip)](roundtrip.to_native(), expected_roundtrip)
        request.node.add_marker(
            pytest.mark.xfail(
                reason="Backend conversion loses values or dtype information",
                raises=AssertionError,
                strict=True,
            )
        )
    assertions[type(source)](roundtrip.to_native(), source)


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


@pytest.mark.parametrize("exclude", [False, True], ids=["keep", "exclude"])
def test_dataframe_filter_exact_duplicates(exclude, dataframe_constructor):
    """Matching does not multiply rows when the filter contains duplicates."""
    left = nw.from_native(dataframe_constructor({"A": [1, 1, 2, 3]}), eager_only=True)
    right = nw.from_native(dataframe_constructor({"A": [1, 1, 3]}), eager_only=True)
    result = _filter_by_dataframe(left, right, exclude=exclude)
    assert sorted(result.rows()) == ([(2,)] if exclude else [(1,), (1,), (3,)])


@pytest.mark.parametrize(
    "left_key, right_key",
    [
        param(
            pd.Series(["a", "b"], dtype="category"),
            pd.Series(["a", "z"]),
            id="pd-cat",
        ),
        param(
            pl.Series(["a", "b"], dtype=pl.Categorical),
            pl.Series(["a", "z"]),
            id="pl-cat",
        ),
        param(
            pl.Series(["a", "b"], dtype=pl.Enum(["a", "b"])),
            pl.Series(["a", "z"]),
            id="pl-enum",
        ),
    ],
)
def test_dataframe_filter_categorical_dtypes(left_key, right_key):
    """Categorical and string join keys match by value."""
    constructor = pd.DataFrame if isinstance(left_key, pd.Series) else pl.DataFrame
    left = nw.from_native(constructor({"key": left_key}))
    right = nw.from_native(constructor({"key": right_key}))
    result = _filter_by_dataframe(left, right)
    assert result.rows() == [("a",)]
    assert result.schema == left.schema
    if isinstance(left_key, pd.Series):
        assert result.to_native()["key"].dtype == left_key.dtype


def test_dataframe_filter_numeric_pandas_categorical():
    """Numeric categorical values must not match their string representations."""
    string = nw.from_native(pd.DataFrame({"key": ["1"]}))
    categorical = nw.from_native(pd.DataFrame({"key": pd.Categorical([1])}))
    assert _filter_by_dataframe(string, categorical).is_empty()


def test_dataframe_filter_mixed_numeric_keys():
    """Mixed exact and fuzzy matching retains numeric join-key alignment."""
    left = nw.from_native(pl.DataFrame({"key": [1, 2], "value": [1.0, 2.0]}))
    right = nw.from_native(pl.DataFrame({"key": [1.0], "value": [1.0]}))
    result = _filter_by_dataframe(left, right, {"value": 0.1})
    assert result.rows() == [(1.0, 1.0)]


@pytest.mark.parametrize("exclude", [False, True], ids=["keep", "exclude"])
@pytest.mark.parametrize("exact_column", [False, True], ids=["fuzzy", "mixed"])
def test_dataframe_filter_fuzzy_matching(exclude, exact_column, dataframe_constructor):
    """Match at tolerance boundaries without multiplying duplicate rows."""
    data = {"A": [0.0, 1.0, 1.0, 2.0, 3.0], "B": [0.0, 10.0, 10.0, 11.0, 10.0]}
    matches = {"A": [0.25, 1.25, 1.25, 3.0], "B": [0.25, 9.75, 9.75, 10.0]}
    if exact_column:
        data["C"] = ["a", "a", "a", "a", "b"]
        matches["C"] = ["a", "a", "a", "a"]
    frame = nw.from_native(dataframe_constructor(data), eager_only=True)
    right = nw.from_native(dataframe_constructor(matches), eager_only=True)
    result = _filter_by_dataframe(frame, right, {"A": 0.25, "B": 0.25}, exclude=exclude)
    rows = result.rows()
    expected_indices = [0, 1, 2] if exact_column else [0, 1, 2, 4]
    expected = [
        row for i, row in enumerate(frame.rows()) if (i in expected_indices) != exclude
    ]
    assert sorted(rows) == sorted(expected)


@pytest.mark.parametrize("exclude", [False, True], ids=["keep", "exclude"])
@pytest.mark.parametrize("fuzzy", [False, True], ids=["exact", "fuzzy"])
def test_dataframe_filter_no_right_rows(exclude, fuzzy, dataframe_constructor):
    """An empty right dataframe matches no rows."""
    left = nw.from_native(dataframe_constructor({"A": [1.0, 2.0]}), eager_only=True)
    result = _filter_by_dataframe(
        left, left.head(0), {"A": 0.25} if fuzzy else None, exclude=exclude
    )
    assert result.rows() == (left.rows() if exclude else [])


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
    ("left_columns", "right_columns"),
    [
        param(["b"], ["b"], id="missing-both"),
        param(["a", "b"], ["b"], id="missing-right"),
    ],
)
def test_dataframe_filter_invalid_tolerance_columns(left_columns, right_columns):
    """Columns with specified tolerances must be present in both frames."""
    left = nw.from_native(pd.DataFrame(columns=left_columns))
    right = nw.from_native(pd.DataFrame(columns=right_columns))
    with pytest.raises(ValueError, match="tolerances must be present in both.*a"):
        _filter_by_dataframe(left, right, {"a": 0.1}, exclude=True)


@pytest.mark.parametrize("side", ["left", "right"])
def test_dataframe_filter_non_numeric_tolerance(side, dataframe_constructor):
    """Fuzzy matching rejects non-numeric columns on either side."""
    left_data = {"A": ["1" if side == "left" else 1.0]}
    right_data = {"A": ["1" if side == "right" else 1.0]}
    left = nw.from_native(dataframe_constructor(left_data), eager_only=True)
    right = nw.from_native(dataframe_constructor(right_data), eager_only=True)
    frame_name = "filtered frame" if side == "left" else "matching dataframe"
    with pytest.raises(ValueError, match=f"numerical.*{frame_name}.*A"):
        _filter_by_dataframe(left, right, {"A": 0.1})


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
