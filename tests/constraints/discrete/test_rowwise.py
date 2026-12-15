"""Tests for the row-wise expression constraint."""

import narwhals.stable.v2 as nw
import pytest
from pytest import param

from baybe.constraints._rowwise import _RowwiseExpression
from tests.constraints.discrete.utils import assert_filter, assert_partial_rejected
from tests.constraints.utils import requires_fulltest

pytestmark = requires_fulltest

##### API #####


def test_rowwise_constraint_invalid_expression():
    """The wrapped value must be a Narwhals expression."""
    with pytest.raises(TypeError, match="expression"):
        _RowwiseExpression(
            parameters=["A"], expression=True, supports_partial_schema=True
        )


@pytest.mark.parametrize(
    "expression",
    [param(nw.col("A"), id="non-boolean"), param(nw.all(), id="multiple-columns")],
)
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_rowwise_constraint_invalid_result(expression, lazy, backend):
    """An expression must produce exactly one Boolean column."""
    frame = nw.from_dict({"A": [1], "B": [2]}, backend=backend)
    constraint = _RowwiseExpression(
        parameters=["A"], expression=expression, supports_partial_schema=False
    )
    with pytest.raises(TypeError, match="single Boolean column"):
        constraint._filter(frame.lazy() if lazy else frame)


##### Behavior #####


_ROWWISE_DATA = [{"A": 1}, {"A": 2}, {"A": 3}]


@pytest.mark.parametrize(
    ("exclude", "expected_rows"),
    [
        param(False, [_ROWWISE_DATA[0]], id="keep"),
        param(True, _ROWWISE_DATA[1:], id="exclude"),
    ],
)
def test_rowwise_constraint(exclude, expected_rows, backend):
    """Treat null expression results as non-matches in both exclusion modes."""
    expression = (
        nw.when(nw.col("A") == 3)
        .then(nw.lit(None, dtype=nw.Boolean))
        .otherwise(nw.col("A") == 1)
    )
    constraint = _RowwiseExpression(
        parameters=["A"],
        expression=expression,
        exclude=exclude,
        supports_partial_schema=True,
    )
    assert_filter(constraint, _ROWWISE_DATA, expected_rows, backend)


def test_rowwise_constraint_partial_rejected(backend):
    """A row-wise expression requires all declared parameters."""
    constraint = _RowwiseExpression(
        parameters=["A"], expression=nw.col("A") == 1, supports_partial_schema=True
    )
    assert_partial_rejected(constraint, [{"B": 1}], backend)
