"""Validation tests for parameters."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import polars as pl
import pytest
from cattrs.errors import IterableValidationError
from exceptiongroup import ExceptionGroup
from pytest import param

from baybe._optional.info import CHEM_INSTALLED
from baybe.parameters.categorical import (
    CategoricalParameter,
    TaskParameter,
)
from baybe.parameters.custom import CustomDiscreteParameter
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.parameters.substance import SubstanceParameter
from baybe.parameters.validation import validate_decorrelation
from baybe.utils.interval import InfiniteIntervalError


@pytest.mark.parametrize(
    ("name", "error", "match"),
    [
        param(1, TypeError, "must be <class 'str'>", id="not_a_string"),
        param("", ValueError, "names cannot be empty", id="empty_string"),
        param("a\x00b", ValueError, "contains characters", id="nul_character"),
        param("a\ud800b", ValueError, "contains characters", id="surrogate_character"),
        param("*", ValueError, "column pattern", id="wildcard"),
        param("^a$", ValueError, "column pattern", id="regex"),
    ],
)
def test_invalid_parameter_name(name, error, match):
    """Providing an invalid parameter name raises an exception."""
    with pytest.raises(error, match=match):
        NumericalDiscreteParameter(name=name, values=[1, 2, 3])


@pytest.mark.parametrize(
    ("decorrelation", "error"),
    [
        param(1, TypeError, id="wrong_type"),
        param(1.0, ValueError, id="too_high"),
        param(0.0, ValueError, id="too_low"),
        param(float("nan"), ValueError, id="nan"),
        param(float("inf"), ValueError, id="inf"),
    ],
)
def test_invalid_decorrelation(decorrelation, error):
    """Providing an invalid decorrelation setting raises an exception."""
    with pytest.raises(error):
        validate_decorrelation(Mock(), Mock(), decorrelation)


@pytest.mark.parametrize(
    ("values", "error"),
    [
        param([1, np.inf], ValueError, id="infinity"),
        param([1, np.nan], ValueError, id="nan"),
        param([1, 1], ValueError, id="duplicates"),
        param([1], ValueError, id="only_one_value"),
        param([1, "a"], IterableValidationError, id="not_a_number"),
    ],
)
def test_invalid_values_numerical_discrete_parameter(values, error):
    """Providing invalid parameter values raises an exception."""
    with pytest.raises(error):
        NumericalDiscreteParameter(name="invalid_values", values=values)


@pytest.mark.parametrize(
    ("bounds", "error"),
    [
        param([-np.inf, np.inf], InfiniteIntervalError, id="infinite"),
        param([0, np.inf], InfiniteIntervalError, id="open_right"),
        param([-np.inf, 0], InfiniteIntervalError, id="open_left"),
        param([0, 0], ValueError, id="degenerate"),
    ],
)
def test_invalid_bounds_numerical_continuous_parameter(bounds, error):
    """Creating an unbounded parameter raises an exception."""
    with pytest.raises(error):
        NumericalContinuousParameter(name="invalid_values", bounds=bounds)


@pytest.mark.parametrize(
    ("values", "active_values", "error"),
    [
        param("ABC", None, ValueError, id="string"),
        param(["", "A"], None, ValueError, id="empty_string"),
        param(["A", "A"], None, ValueError, id="duplicates"),
        param(["A"], None, ValueError, id="only_one_value"),
        param(["A", 1], None, TypeError, id="not_a_string"),
        param(["A", "B"], [], ValueError, id="no_active_values"),
        param(["A", "B"], ["C"], ValueError, id="unknown_active_values"),
        param(["A", "B"], ["A", "A"], ValueError, id="duplicate_active_values"),
    ],
)
def test_invalid_values_categorical_parameter(values, active_values, error):
    """Providing invalid parameter values raises an exception."""
    with pytest.raises(error):
        CategoricalParameter(
            name="invalid_values", values=values, active_values=active_values
        )


def test_invalid_encoding_categorical_parameter():
    """Providing an invalid encoding raises an exception."""
    with pytest.raises(ValueError):
        CategoricalParameter(name="invalid_encoding", values=["A", "B"], encoding="enc")


@pytest.mark.parametrize(
    ("values", "active_values", "error"),
    [
        param("ABC", None, ValueError, id="string"),
        param(["", "A"], None, ValueError, id="empty_string"),
        param(["A", "A"], None, ValueError, id="duplicates"),
        param(["A"], None, ValueError, id="only_one_value"),
        param(["A", 1], None, TypeError, id="not_a_string"),
        param(["A", "B"], [], ValueError, id="no_active_values"),
        param(["A", "B"], ["C"], ValueError, id="unknown_active_values"),
        param(["A", "B"], ["A", "A"], ValueError, id="duplicate_active_values"),
    ],
)
def test_invalid_values_task_parameter(values, active_values, error):
    with pytest.raises(error):
        """Providing invalid (active) parameter values raises an exception."""
        TaskParameter(name="invalid_values", values=values, active_values=active_values)


def test_rgpe_task_parameter_requires_single_active_value():
    """The RGPE mode requires exactly one active value."""
    with pytest.raises(ValueError, match="exactly one value in 'active_values'"):
        TaskParameter(
            "task",
            ("T", "A"),
            active_values=("T", "A"),
            override_transfer_learning_mode="RGPE",
        )


@pytest.mark.skipif(
    not CHEM_INSTALLED, reason="Optional chem dependency not installed."
)
@pytest.mark.parametrize(
    ("data", "active_values", "error"),
    [
        param({"": "C", "A": "C"}, None, ValueError, id="empty_string"),
        param({"A": "C"}, None, ValueError, id="only_one_value"),
        param({"A": "C", 1: "C"}, None, TypeError, id="not_a_string"),
        param(
            {"A": "C", "B": "X", "C": "Y"}, None, ExceptionGroup, id="invalid_smiles"
        ),
        param(
            {"A": "CC", "B": "C-C", "C": "CCO", "D": "OCC"},
            None,
            ExceptionGroup,
            id="duplicate_substances",
        ),
        param({"A": "C", "B": "CC"}, [], ValueError, id="no_active_values"),
        param({"A": "C", "B": "CC"}, ["C"], ValueError, id="unknown_active_values"),
        param(
            {"A": "C", "B": "CC"}, ["A", "A"], ValueError, id="duplicate_active_values"
        ),
    ],
)
def test_invalid_data_substance_parameter(data, active_values, error):
    """Providing invalid substance data raises an exception."""
    with pytest.raises(error):
        SubstanceParameter(name="invalid_data", data=data, active_values=active_values)


@pytest.mark.skipif(
    not CHEM_INSTALLED, reason="Optional chem dependency not installed."
)
def test_invalid_encoding_substance_parameter():
    """Providing an invalid encoding raises an exception."""
    with pytest.raises(ValueError):
        SubstanceParameter(
            name="invalid_encoding", data={"A": "C", "B": "CC"}, encoding="enc"
        )


@pytest.mark.parametrize(
    ("data", "active_values"),
    [
        param(
            pd.DataFrame({"label": ["A", "B"], "x": [1, 3], "y": [2, np.nan]}),
            None,
            id="contains_nan",
        ),
        param(
            pd.DataFrame({"label": ["A", "B"], "x": [1, 3], "y": [2, np.inf]}),
            None,
            id="contains_inf",
        ),
        param(
            pd.DataFrame({"label": ["A", "A"], "x": [1, 3], "y": [2, 4]}),
            None,
            id="duplicate_labels",
        ),
        param(
            pd.DataFrame({"label": ["A"], "x": [1], "y": [2]}),
            None,
            id="wrong_label_number",
        ),
        param(
            pd.DataFrame({"label": ["A", "B"], "x": [1, 1], "y": [2, 2]}),
            None,
            id="zero_var_col",
        ),
        param(
            pd.DataFrame({"label": ["A", "B"], "x": [1, 3], "y": [2, "a"]}),
            None,
            id="wrong_type",
        ),
        param(
            pd.DataFrame({"label": ["A", 1], "x": [1, 3], "y": [2, 4]}),
            None,
            id="non_string_label",
        ),
        param(
            pd.DataFrame({"label": ["A", ""], "x": [1, 3], "y": [2, 4]}),
            None,
            id="empty_string_label",
        ),
        param(
            pd.DataFrame({"label": ["A", "B", "C"], "x": [1, 1, 3], "y": [2, 2, 4]}),
            None,
            id="duplicate_rows",
        ),
        param(
            pd.DataFrame({"label": ["A", "B"], "x": [1, 3], "y": [2, 4]}),
            [],
            id="no_active_values",
        ),
        param(
            pd.DataFrame({"label": ["A", "B"], "x": [1, 3], "y": [2, 4]}),
            ["C"],
            id="unknown_active_values",
        ),
        param(
            pd.DataFrame({"label": ["A", "B"], "x": [1, 3], "y": [2, 4]}),
            ["A", "A"],
            id="duplicate_active_values",
        ),
    ],
)
def test_invalid_data_custom_parameter(data, active_values):
    """Providing an invalid custom encoding raises an exception."""
    with pytest.raises(ValueError):
        CustomDiscreteParameter(name="label", data=data, active_values=active_values)


@pytest.mark.parametrize(
    "frame_type", [pd.DataFrame, pl.DataFrame], ids=["pandas", "polars"]
)
def test_custom_parameter_missing_label_column(frame_type):
    """The parameter name must identify a label column."""
    with pytest.raises(ValueError, match="must contain a 'mol' column"):
        CustomDiscreteParameter("mol", frame_type({"d": [1, 2]}))
