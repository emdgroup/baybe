"""Tests for LLM prompt rendering helpers."""

import pandas as pd
import pytest
from pytest import param

from baybe._optional.info import CHEM_INSTALLED, LLM_INSTALLED
from baybe.llm._rendering import _strip_empty, render_template, to_prompt_dict
from baybe.parameters import (
    CategoricalParameter,
    CustomDiscreteParameter,
    NumericalDiscreteParameter,
    TaskParameter,
)


@pytest.mark.parametrize(
    ("parameter", "expected_values"),
    [
        param(
            CategoricalParameter("Cat", ("A", "B", "C")),
            ["A", "B", "C"],
            id="categorical",
        ),
        param(
            CategoricalParameter("Cat", ("A", "B", "C"), active_values=("A", "B")),
            ["A", "B"],
            id="categorical_active_values",
        ),
        param(
            CategoricalParameter("Cat", ("A", "B", "C"), active_values=("A",)),
            ["A"],
            id="categorical_single_active_value",
        ),
        param(
            TaskParameter("Task", ("T1", "T2", "T3"), active_values=("T1",)),
            ["T1"],
            id="task_active_values",
        ),
        param(
            CustomDiscreteParameter(
                "Custom",
                pd.DataFrame({"Custom": ["L1", "L2", "L3"], "d1": [1.0, 2.0, 3.0]}),
                active_values=("L1", "L2"),
            ),
            ["L1", "L2"],
            id="custom_active_values",
        ),
        param(
            NumericalDiscreteParameter("Num", (1.0, 2.0, 3.0)),
            [1.0, 2.0, 3.0],
            id="numerical_discrete",
        ),
    ],
)
def test_to_prompt_dict(parameter, expected_values):
    """Only the active values of a parameter are shown, without encoding data."""
    serialized = to_prompt_dict(parameter)
    assert serialized["name"] == parameter.name
    assert serialized["values"] == expected_values
    assert "active_values" not in serialized
    assert "data" not in serialized


@pytest.mark.skipif(not CHEM_INSTALLED, reason="Chem dependencies not installed.")
def test_to_prompt_dict_substance():
    """Substance parameters show the SMILES of their active values only."""
    from baybe.parameters import SubstanceParameter

    parameter = SubstanceParameter(
        "Solvent",
        data={"Water": "O", "Ethanol": "CCO", "Benzene": "c1ccccc1"},
        active_values=("Water", "Ethanol"),
    )
    serialized = to_prompt_dict(parameter)
    assert serialized["values"] == ["Water", "Ethanol"]
    assert serialized["data"] == {"Water": "O", "Ethanol": "CCO"}
    assert "active_values" not in serialized


def test_strip_empty():
    """None values and (resulting) empty dictionaries are dropped recursively.

    List items are cleaned but never removed, and empty lists are kept.
    """
    serialized = {
        "none": None,
        "empty": {},
        "emptied": {"none": None},
        "nested": [{"none": None, "kept": 1}],
        "in_list": [None, {"x": None}],
        "falsy": 0,
        "empty_list": [],
    }
    assert _strip_empty(serialized) == {
        "nested": [{"kept": 1}],
        "in_list": [None, {}],
        "falsy": 0,
        "empty_list": [],
    }


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
@pytest.mark.parametrize(
    ("template", "context", "expected"),
    [
        param(
            "a\n{% if x %}\nb\n{% endif %}\nc", {"x": True}, "a\nb\nc", id="trim_blocks"
        ),
        param(
            "a\n{% if x %}\nb\n{% endif %}\nc", {"x": False}, "a\nc", id="block_omitted"
        ),
    ],
)
def test_render_template(template, context, expected):
    """Block tags leave no blank lines, and the context is applied."""
    assert render_template(template, context) == expected


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
def test_render_template_raises_on_undefined():
    """A missing variable raises instead of rendering an empty string."""
    from jinja2.exceptions import UndefinedError

    with pytest.raises(UndefinedError):
        render_template("{{ missing }}", {})
