"""Tests for candidate generators."""

from contextlib import nullcontext
from typing import Any

import narwhals.stable.v2 as nw
import pandas as pd
import polars as pl
import pytest
from narwhals.testing import assert_frame_equal as assert_nw_frame_equal
from pandas.testing import assert_frame_equal

from baybe.constraints import DiscreteLinearConstraint
from baybe.constraints._rowwise import _RowwiseExpression
from baybe.constraints.conditions import SubSelectionCondition
from baybe.constraints.discrete import DiscreteSelectionConstraint
from baybe.parameters import (
    CategoricalParameter,
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.searchspace.candidates import (
    CandidatesProtocol,
    NullCandidates,
    ProductCandidates,
    TableCandidates,
)
from baybe.settings import Settings, active_settings
from baybe.utils.dataframe import create_fake_input

p_disc = NumericalDiscreteParameter("disc", (1, 2))
p_disc2 = NumericalDiscreteParameter("disc2", (0, 10))
p_cat = CategoricalParameter("cat", ("a", "b", "c"))
p_cont = NumericalContinuousParameter("cont", (3, 8))
c_sum = DiscreteLinearConstraint(["disc", "disc2"], operator="<=", rhs=2)
c_sub = DiscreteSelectionConstraint(
    ["disc"], [SubSelectionCondition([1])], exclude=True
)
edf = pd.DataFrame()


def test_null_candidates():
    """NullCandidates has no parameters, is finite, and yields an empty lazy frame."""
    candidates = NullCandidates()
    candidates_ldf = candidates._to_lazy()
    candidates_df = candidates_ldf.collect()

    assert candidates.parameters == ()
    assert candidates.is_finite
    assert isinstance(candidates_ldf, nw.LazyFrame)
    assert candidates_df.shape == (0, 0)


@pytest.mark.parametrize(
    "dataframe_factory",
    [
        pytest.param(lambda pd_df: pd_df, id="pandas_eager"),
        pytest.param(pl.DataFrame, id="polars_eager"),
        pytest.param(lambda x: nw.from_native(x, eager_only=True), id="narwhals_eager"),
        pytest.param(lambda x: pl.DataFrame(x).lazy(), id="polars_lazy"),
    ],
)
def test_table_candidates_generation(dataframe_factory):
    """TableCandidates generates the expected lazy dataframe."""
    parameters = [p_disc, p_cat]
    data = pd.DataFrame({"disc": [1, 2], "cat": ["a", "b"]})
    df = dataframe_factory(data)
    candidates = TableCandidates(parameters, df)
    candidates_ldf = candidates._to_lazy()
    candidates_df = candidates_ldf.collect()

    assert candidates.is_finite
    assert isinstance(candidates_ldf, nw.LazyFrame)
    assert set(candidates_df.columns) == {p.name for p in parameters}
    assert candidates_df.shape == data.shape
    assert_frame_equal(candidates_df.to_pandas(), data)


def test_table_candidates_empty_rows():
    """TableCandidates accepts a zero-row dataframe with correct columns."""
    parameters = [p_disc, p_cat]
    empty_df = pd.DataFrame(columns=[p.name for p in parameters])
    candidates = TableCandidates(parameters, empty_df)
    candidates_df = candidates._to_lazy().collect()

    assert candidates.is_finite
    assert set(candidates_df.columns) == {p.name for p in parameters}
    assert len(candidates_df) == 0


def test_table_candidates_duplicate_rows():
    """TableCandidates raises an error when the dataframe contains duplicate rows."""
    parameters = [p_disc, p_cat]
    data = create_fake_input(parameters, [], n_rows=1)
    duplicate_data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate parameter configurations"):
        TableCandidates(parameters, duplicate_data)


@pytest.mark.parametrize(
    ("parameter", "values", "match"),
    [
        pytest.param(
            CategoricalParameter("cat", ("a", "b", "c")),
            ["a", "d"],
            "exactly match a valid choice",
            id="out_of_values",
        ),
        pytest.param(
            CategoricalParameter("cat", ("a", "b"), active_values=("a",)),
            ["a", "b"],
            "not among its active values",
            id="out_of_active",
        ),
        pytest.param(
            NumericalDiscreteParameter("disc", (0.0, 1.0), tolerance=0.1),
            [0.5, 1.5],
            "not among its active values",
            id="out_of_tolerance",
        ),
        pytest.param(
            NumericalDiscreteParameter("disc", (0.0, 1.0), tolerance=0.1),
            [0.05, 0.95],
            "not among its active values",
            id="within",
        ),
    ],
)
def test_table_candidates_reject_inactive_values(parameter, values, match):
    """Dataframe values must exactly match the active parameter values."""
    data = pd.DataFrame({parameter.name: values})
    with pytest.raises(ValueError, match=match):
        TableCandidates([parameter], data)


@pytest.mark.parametrize(
    ("parameters", "dataframe", "error"),
    [
        pytest.param([], edf, ValueError(">= 1"), id="empty_param"),
        pytest.param(None, edf, TypeError("not iterable"), id="none_param"),
        pytest.param([p_cont], edf, TypeError("be <class"), id="param_type"),
        pytest.param(p_disc, edf, TypeError("not iterable"), id="no_param_seq"),
        pytest.param([p_disc], 123, TypeError("Unsupported dataframe"), id="df_type"),
        pytest.param(
            [p_disc],
            pd.DataFrame({"x": [1]}),
            ValueError("missing columns"),
            id="missing_cols",
        ),
        pytest.param(
            [p_disc],
            pd.DataFrame({"disc": [1], "extra": [2]}),
            ValueError("not correspond"),
            id="extra_cols",
        ),
        pytest.param(
            [p_disc],
            pd.DataFrame(),
            ValueError("missing columns"),
            id="empty_rows_missing_cols",
        ),
        pytest.param(
            [p_disc],
            pd.DataFrame(columns=["disc", "extra"]),
            ValueError("not correspond"),
            id="empty_rows_extra_cols",
        ),
    ],
)
def test_table_candidates_validation(parameters, dataframe, error):
    """Incompatible parameter and dataframe inputs raise appropriate errors."""
    with pytest.raises(error.__class__, match=str(error)):
        TableCandidates(parameters, dataframe)


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ([], [[1, 0], [1, 10], [2, 0], [2, 10]]),
        ([c_sum], [[1, 0], [2, 0]]),
        ([c_sub], [[2, 0], [2, 10]]),
    ],
    ids=["no_constraint", "sum", "subselection"],
)
def test_product_candidates_generation(filters, expected):
    """ProductCandidates generates the expected lazy dataframe."""
    parameters = [p_disc, p_disc2]
    candidates = ProductCandidates(parameters, filters=filters)
    candidates_ldf = candidates._to_lazy()
    candidates_df = candidates_ldf.collect()

    assert candidates.is_finite
    assert isinstance(candidates_ldf, nw.LazyFrame)
    assert set(candidates_df.columns) == {p.name for p in parameters}
    assert_nw_frame_equal(
        candidates_df,
        nw.from_dict(
            dict(zip((parameter.name for parameter in parameters), zip(*expected))),
            backend=active_settings.default_dataframe_backend,
        ),
        check_row_order=False,
        check_dtypes=False,
    )


@pytest.mark.parametrize(
    ("parameters", "filters", "error"),
    [
        pytest.param([], (), ValueError(">= 1"), id="empty_param"),
        pytest.param(None, (), TypeError("not iterable"), id="none_param"),
        pytest.param([p_cont], (), TypeError("be <class"), id="param_type"),
        pytest.param(p_disc, (), TypeError("not iterable"), id="no_param_seq"),
        pytest.param([p_disc], None, TypeError("not iterable"), id="none_constraint"),
        pytest.param(
            [p_disc], [object()], TypeError("as 'filters'"), id="invalid_filter"
        ),
        pytest.param(
            [p_disc], [[True, False]], TypeError("as 'filters'"), id="boolean_mask"
        ),
        pytest.param(
            [p_disc2], [c_sum], ValueError("does not exist"), id="wrong_constraint"
        ),
    ],
)
def test_product_candidates_validation(parameters, filters, error):
    """Incompatible parameter and filter inputs raise appropriate errors."""
    with pytest.raises(error.__class__, match=str(error)):
        ProductCandidates(parameters, filters=filters)


def _assert_candidate_rows(
    candidates: CandidatesProtocol, expected: dict[str, list[Any]]
) -> None:
    """Assert that a candidate set contains exactly the expected rows."""
    expected_df = nw.from_dict(
        expected, backend=active_settings.default_dataframe_backend
    )
    assert_nw_frame_equal(
        candidates._to_lazy().collect(backend=nw.get_native_namespace(expected_df)),
        expected_df,
        check_row_order=False,
    )


def test_null_candidates_filter():
    """Filtering null candidates returns the sentinel itself."""
    candidates = NullCandidates()

    assert candidates.filter(nw.col("disc") == 1) is candidates
    assert candidates.filter(nw.col("disc") == 1, exclude=True) is candidates


@pytest.fixture(
    name="candidates",
    params=[
        pytest.param(ProductCandidates([p_disc, p_disc2]), id="product"),
        pytest.param(
            TableCandidates(
                [p_disc, p_disc2],
                pd.DataFrame(
                    {"disc": [1.0, 1.0, 2.0, 2.0], "disc2": [0.0, 10.0, 0.0, 10.0]}
                ),
            ),
            id="table",
        ),
    ],
)
def fixture_candidates(request):
    """Provide the same effective candidate set in both representations."""
    return request.param


@pytest.mark.parametrize("exclude", [False, True], ids=["keep", "exclude"])
@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        pytest.param(
            [nw.col("disc") == 1],
            {
                False: {"disc": [1.0, 1.0], "disc2": [0.0, 10.0]},
                True: {"disc": [2.0, 2.0], "disc2": [0.0, 10.0]},
            },
            id="expr",
        ),
        pytest.param(
            [
                nw.when(nw.col("disc") == 1)
                .then(True)
                .otherwise(nw.lit(None, dtype=nw.Boolean))
            ],
            {
                False: {"disc": [1.0, 1.0], "disc2": [0.0, 10.0]},
                True: {"disc": [2.0, 2.0], "disc2": [0.0, 10.0]},
            },
            id="nullable-expr",
        ),
        pytest.param(
            [_RowwiseExpression(["disc"], nw.col("disc") == 1)],
            {
                False: {"disc": [1.0, 1.0], "disc2": [0.0, 10.0]},
                True: {"disc": [2.0, 2.0], "disc2": [0.0, 10.0]},
            },
            id="rowwise-expr",
        ),
        pytest.param(
            [
                _RowwiseExpression(
                    ["disc"],
                    nw.when(nw.col("disc") == 1)
                    .then(True)
                    .otherwise(nw.lit(None, dtype=nw.Boolean)),
                )
            ],
            {
                False: {"disc": [1.0, 1.0], "disc2": [0.0, 10.0]},
                True: {"disc": [2.0, 2.0], "disc2": [0.0, 10.0]},
            },
            id="nullable-rowwise-expr",
        ),
        pytest.param(
            [c_sum],
            {
                False: {"disc": [1.0, 2.0], "disc2": [0.0, 0.0]},
                True: {"disc": [1.0, 2.0], "disc2": [10.0, 10.0]},
            },
            id="constraint",
        ),
        pytest.param(
            [nw.col("disc") == 1, nw.col("disc2") == 0],
            {
                False: {"disc": [1.0], "disc2": [0.0]},
                True: {"disc": [1.0, 2.0, 2.0], "disc2": [10.0, 0.0, 10.0]},
            },
            id="multiple",
        ),
    ],
)
def test_candidates_filter(candidates, filters, exclude, expected):
    """Supported filtering yields the same rows for all candidate representations."""
    warning = isinstance(candidates, ProductCandidates) and exclude and len(filters) > 1
    with (
        pytest.warns(UserWarning, match="exclude=True.*multiple filters")
        if warning
        else nullcontext()
    ):
        filtered = candidates.filter(*filters, exclude=exclude)
    _assert_candidate_rows(filtered, expected[exclude])


@Settings(default_dataframe_backend="pandas")
def test_candidates_filter_dataframe(candidates):
    """Dataframe filtering yields the same rows for all representations."""
    filter_df = nw.from_dict(
        {"disc": [1.0, 2.0], "disc2": [0.0, 10.0]},
        backend=active_settings.default_dataframe_backend,
    )
    filtered = candidates.filter(filter_df)
    _assert_candidate_rows(filtered, {"disc": [1.0, 2.0], "disc2": [0.0, 10.0]})


@pytest.mark.parametrize(
    "dataframe_factory", [pd.DataFrame, pl.DataFrame], ids=["pandas", "polars"]
)
@pytest.mark.parametrize(
    "candidate_kind", ["table", "product"], ids=["table", "product"]
)
@pytest.mark.parametrize(
    ("filter_values", "filter_dtype", "exclude", "expected"),
    [
        pytest.param([1.5], "float64", False, [], id="fractional-filter"),
        pytest.param(
            [1.5], "float64", True, [(1.0,), (2.0,)], id="fractional-complement"
        ),
        pytest.param([1.5, 2.0], "float64", False, [(2.0,)], id="exact-match"),
        pytest.param([1.5, 2.0], "float64", True, [(1.0,)], id="exact-complement"),
        pytest.param([1], "int64", False, [(1.0,)], id="integer-filter"),
    ],
)
def test_candidates_filter_mixed_numeric_dataframe(
    dataframe_factory, candidate_kind, filter_values, filter_dtype, exclude, expected
):
    """Mixed integer/float filters work across candidate representations."""
    parameter = NumericalDiscreteParameter("x", [1, 2])
    backend = "pandas" if dataframe_factory is pd.DataFrame else "polars"
    with Settings(default_dataframe_backend=backend):
        if candidate_kind == "table":
            candidates = TableCandidates(
                [parameter],
                dataframe_factory({"x": pd.Series([1, 2], dtype="int64")}),
            )
        else:
            candidates = ProductCandidates([parameter])
        filter_df = dataframe_factory(
            {"x": pd.Series(filter_values, dtype=filter_dtype)}
        )
        result = candidates.filter(filter_df, exclude=exclude)._to_lazy().collect()

    assert result.rows() == expected


@pytest.mark.parametrize("exclude", [False, True], ids=["keep", "exclude"])
@pytest.mark.parametrize(
    "filter_",
    [
        pytest.param(object(), id="unsupported_object"),
        pytest.param([True, False], id="boolean_mask"),
    ],
)
def test_candidates_filter_invalid(candidates, filter_, exclude):
    """Unsupported filter criteria raise a TypeError."""
    with pytest.raises(TypeError, match="filter"):
        candidates.filter(filter_, exclude=exclude)


@pytest.mark.parametrize(
    "filter_",
    [
        pytest.param(object(), id="unsupported_object"),
        pytest.param("disc == 1", id="string"),
        pytest.param([True, False], id="boolean_mask"),
    ],
)
def test_null_candidates_filter_invalid(filter_):
    """Unsupported filter criteria raise a TypeError instead of being ignored."""
    with pytest.raises(TypeError, match="as 'filters'"):
        NullCandidates().filter(filter_)


@pytest.mark.parametrize("exclude", [False, True], ids=["keep", "exclude"])
def test_candidates_filter_unknown_dataframe_column(candidates, exclude):
    """Dataframe filters cannot reference unknown parameters."""
    with pytest.raises(ValueError, match="do not correspond to any parameter"):
        candidates.filter(pd.DataFrame({"unknown": [1]}), exclude=exclude)


@pytest.mark.parametrize(
    "dataframe_factory",
    [
        pytest.param(pd.DataFrame, id="pandas"),
        pytest.param(pl.DataFrame, id="polars"),
    ],
)
@pytest.mark.parametrize(
    "filter_",
    [
        pytest.param(nw.col("disc"), id="non_boolean_column"),
        pytest.param(nw.col("disc") * 2, id="non_boolean_arithmetic"),
        pytest.param(nw.lit(1), id="non_boolean_literal"),
        pytest.param(nw.all(), id="multiple_columns"),
    ],
)
def test_table_candidates_filter_invalid_expression(dataframe_factory, filter_):
    """Filter expressions must evaluate to a single Boolean column."""
    candidates = TableCandidates(
        [p_disc, p_disc2], dataframe_factory({"disc": [1.0, 2.0], "disc2": [0.0, 10.0]})
    )

    with pytest.raises(TypeError, match="single Boolean column"):
        candidates.filter(filter_)


def test_product_candidates_filter_representation():
    """Supported constraint and expression filters remain symbolic."""
    candidates = ProductCandidates([p_disc, p_disc2])
    expr = nw.col("disc") == 1

    assert isinstance(candidates.filter(expr), ProductCandidates)
    assert isinstance(candidates.filter(expr, exclude=True), ProductCandidates)
    assert isinstance(candidates.filter(c_sum), ProductCandidates)
    assert isinstance(candidates.filter(c_sum, exclude=True), ProductCandidates)
