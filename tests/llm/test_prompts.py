"""Tests for LLM prompt construction."""

import inspect
import json

import narwhals.stable.v2 as nw
import pandas as pd
import polars as pl
import pytest
from pytest import param

from baybe._optional.info import JINJA2_INSTALLED, LLM_INSTALLED
from baybe.constraints import (
    ContinuousLinearConstraint,
    DiscreteSelectionConstraint,
    SubSelectionCondition,
)
from baybe.constraints._dataframe import _DataFrameConstraint
from baybe.llm.exceptions import LLMMalformedResponseError
from baybe.objectives import (
    DesirabilityObjective,
    ParetoObjective,
    SingleTargetObjective,
)
from baybe.parameters import (
    CategoricalParameter,
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.recommenders.pure.llm._prompts import (
    _expression_to_prompt_dict,
    _sample_example_configurations,
    make_prompt,
)
from baybe.searchspace import SearchSpace
from baybe.targets import BinaryTarget, NumericalTarget
from baybe.transformations import BellTransformation
from tests.llm._mock import MEASUREMENT_EXCLUSION_MESSAGE

if not JINJA2_INSTALLED:
    pytest.skip("Jinja2 not installed.", allow_module_level=True)


_SEARCHSPACE = SearchSpace.from_product([CategoricalParameter("Cat", ("A", "B"))])
_DESCRIPTION = "Test experiment."
_T1 = NumericalTarget("yield")
_T2 = NumericalTarget("cost", minimize=True)


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
@pytest.mark.parametrize("batch_size", [1, 2], ids=["single", "batch"])
@pytest.mark.parametrize(
    "recovery",
    [None, (LLMMalformedResponseError("test error"), "bad response")],
    ids=["initial", "recovery"],
)
def test_make_prompt_batch_requirements(batch_size, recovery):
    """Initial and recovery prompts require the exact batch size and diversification."""
    prompt = make_prompt(
        batch_size=batch_size,
        searchspace=_SEARCHSPACE,
        experiment_description=_DESCRIPTION,
        recovery=recovery,
    )
    assert (
        f"Provide exactly {batch_size} distinct recommendations, no more and no fewer."
        in prompt
    )
    assert ("diversified batch" in prompt) == (batch_size > 1)


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
@pytest.mark.parametrize(
    ("objective", "expected_content"),
    [
        param(SingleTargetObjective(_T2), '"minimize": true', id="direction"),
        param(
            SingleTargetObjective(
                NumericalTarget.match_bell("pH", match_value=7.0, sigma=0.5)
            ),
            '"match_value": 7.0',
            id="match_target",
        ),
        param(
            SingleTargetObjective(
                NumericalTarget.match_bell("pH", match_value=7.0, sigma=0.5)
            ),
            f"BellTransformation: {inspect.getdoc(BellTransformation)}",
            id="transformation_docstring",
        ),
        param(
            DesirabilityObjective(
                [
                    NumericalTarget.normalized_ramp("yield", (0, 100)),
                    NumericalTarget.normalized_ramp("cost", (0, 10), descending=True),
                ],
                weights=[2, 1],
            ),
            '"weights": [2.0, 1.0]',
            id="desirability",
        ),
        param(ParetoObjective([_T1, _T2]), '"type": "ParetoObjective"', id="pareto"),
        param(
            SingleTargetObjective(
                BinaryTarget("success", success_value="yes", failure_value="no")
            ),
            '"success_value": "yes"',
            id="binary",
        ),
        param(
            SingleTargetObjective(_T1, metadata={"description": "Maximize yield"}),
            '"description": "Maximize yield"',
            id="metadata",
        ),
    ],
)
def test_make_prompt_objective(objective, expected_content):
    """The objective is included with all information relevant for optimizing."""
    prompt = make_prompt(
        batch_size=1,
        searchspace=_SEARCHSPACE,
        objective=objective,
        experiment_description=_DESCRIPTION,
    )
    assert expected_content in prompt


_ALL_OPTIONAL_SECTIONS = {
    "OPTIMIZATION OBJECTIVE",
    "TRANSFORMATIONS",
    "CONSTRAINTS",
    "ROW-BASED CANDIDATE FILTERS",
    "PREVIOUS MEASUREMENTS",
    "PENDING EXPERIMENTS",
    "WHAT WENT WRONG",
    "ORIGINAL RESPONSE",
}


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
@pytest.mark.parametrize(
    ("kwargs", "present_sections"),
    [
        param(
            {},
            set(),
            id="no_optionals",
        ),
        param(
            {
                "objective": SingleTargetObjective(
                    target=_T1,
                    metadata={"description": "Maximize yield"},
                ),
            },
            {"OPTIMIZATION OBJECTIVE", "TRANSFORMATIONS"},
            id="with_objective",
        ),
        param(
            {"objective": SingleTargetObjective(BinaryTarget("success"))},
            {"OPTIMIZATION OBJECTIVE"},
            id="with_objective_without_transformations",
        ),
        param(
            {
                "searchspace": SearchSpace.from_product(
                    [CategoricalParameter("Cat", ("A", "B", "C"))],
                    [
                        DiscreteSelectionConstraint(
                            ["Cat"], [SubSelectionCondition(["C"])], exclude=True
                        )
                    ],
                ),
            },
            {"CONSTRAINTS"},
            id="with_discrete_constraint",
        ),
        param(
            {
                "searchspace": SearchSpace.from_product(
                    [NumericalContinuousParameter("x", (0.0, 1.0))],
                    [ContinuousLinearConstraint(["x"], "<=", [1.0], 0.5)],
                ),
            },
            {"CONSTRAINTS"},
            id="with_continuous_constraint",
        ),
        param(
            {
                "measurements": pd.DataFrame({"Cat": ["A"], "yield": [42.0]}),
            },
            {"PREVIOUS MEASUREMENTS"},
            id="with_measurements",
        ),
        param(
            {
                "pending_experiments": pd.DataFrame({"Cat": ["B"]}),
            },
            {"PENDING EXPERIMENTS"},
            id="with_pending",
        ),
        param(
            {"recovery": (LLMMalformedResponseError("test error"), "bad response")},
            {"WHAT WENT WRONG", "ORIGINAL RESPONSE"},
            id="with_recovery",
        ),
        param(
            {"recovery": (LLMMalformedResponseError("test error"), None)},
            {"WHAT WENT WRONG"},
            id="with_recovery_without_response",
        ),
        param(
            {
                "measurements": pd.DataFrame(columns=["Cat", "yield"]),
            },
            set(),
            id="empty_measurements_omitted",
        ),
        param(
            {
                "pending_experiments": pd.DataFrame(columns=["Cat"]),
            },
            set(),
            id="empty_pending_omitted",
        ),
    ],
)
def test_make_prompt_optional_sections(kwargs, present_sections):
    """Optional prompt sections appear only when their arguments are provided."""
    prompt = make_prompt(
        **{
            "batch_size": 1,
            "searchspace": _SEARCHSPACE,
            "experiment_description": _DESCRIPTION,
            **kwargs,
        }
    )
    for section in present_sections:
        assert section in prompt
    for section in _ALL_OPTIONAL_SECTIONS - present_sections:
        assert section not in prompt


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
def test_make_prompt_excludes_metadata_columns():
    """Only parameter and target columns of the dataframes appear in the prompt."""
    prompt = make_prompt(
        batch_size=1,
        searchspace=_SEARCHSPACE,
        objective=SingleTargetObjective(_T1),
        measurements=pd.DataFrame(
            {"Cat": ["A"], "yield": [42.0], "BatchNr": [1], "FitNr": [1.0]}
        ),
        pending_experiments=pd.DataFrame({"Cat": ["B"], "BatchNr": [2]}),
        experiment_description=_DESCRIPTION,
    )
    assert "42.0" in prompt
    assert "BatchNr" not in prompt
    assert "FitNr" not in prompt


_DISCRETE_SS = SearchSpace.from_product(
    [
        CategoricalParameter("Cat", ("A", "B", "C")),
        NumericalDiscreteParameter("Num", (1.0, 2.0)),
    ]
)


def _get_row_filter_section(prompt: str) -> str:
    """Extract the row-based candidate filter section from a prompt."""
    if "ROW-BASED CANDIDATE FILTERS:" not in prompt:
        return ""
    start = prompt.index("ROW-BASED CANDIDATE FILTERS:")
    end = prompt.index("EXAMPLE CONFIGURATIONS:")
    return prompt[start:end]


_MIXTURE_NAMES = ["a", "b", "c"]


@pytest.mark.parametrize(
    ("searchspace", "n_expected"),
    [
        param(_DISCRETE_SS, 3, id="discrete"),
        param(
            _DISCRETE_SS.discrete.filter(
                pd.DataFrame({"Cat": ["A"]}), exclude=True
            ).to_searchspace(),
            3,
            id="dataframe_filtered",
        ),
        param(
            _DISCRETE_SS.discrete.filter(nw.col("Num") == 2.0).to_searchspace(),
            3,
            id="expression_filtered",
        ),
        param(
            SearchSpace.from_product([CategoricalParameter("Cat", ("A", "B"))]),
            2,
            id="fewer_candidates",
        ),
        param(
            SearchSpace.from_product(
                [NumericalContinuousParameter(n, (0, 100)) for n in _MIXTURE_NAMES],
                [ContinuousLinearConstraint(_MIXTURE_NAMES, "=", (1, 1, 1), 100)],
            ),
            3,
            id="continuous",
        ),
        param(
            SearchSpace.from_product(
                [
                    CategoricalParameter("Cat", ("A", "B", "C")),
                    NumericalContinuousParameter("x", (0, 1)),
                ]
            ),
            3,
            id="hybrid",
        ),
    ],
)
def test_sample_example_configurations(searchspace, n_expected):
    """The examples are configurations of the search space."""
    examples = _sample_example_configurations(searchspace)
    assert len(examples) == n_expected
    assert searchspace._get_invalid_configurations(examples).empty


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
@pytest.mark.parametrize(
    ("searchspace", "expected_section", "expected_rows", "expected_absent"),
    [
        param(
            _DISCRETE_SS.discrete.filter(
                pd.DataFrame({"Cat": ["A"], "Num": [1.0]}), exclude=True
            ).to_searchspace(),
            ["Mode: exclude", "Columns: Cat, Num"],
            ["Cat", "Num", "A", "1.0"],
            [],
            id="exclude_constraint",
        ),
        param(
            _DISCRETE_SS.discrete.filter(
                _DataFrameConstraint.from_dataframe(
                    pd.DataFrame({"Cat": ["A"], "Num": [1.0]})
                )
            ).to_searchspace(),
            ["Mode: include", "Columns: Cat, Num"],
            ["Cat", "Num", "A", "1.0"],
            [],
            id="include_constraint",
        ),
        param(
            _DISCRETE_SS.discrete.filter(pd.DataFrame({"Cat": ["B"]})).to_searchspace(),
            ["Mode: include", "Columns: Cat"],
            ["Cat", "B"],
            ["Columns: Cat, Num"],
            id="raw_dataframe",
        ),
        param(
            _DISCRETE_SS.discrete.filter(
                _DataFrameConstraint.from_dataframe(
                    pd.DataFrame({"Num": [1.0]}),
                    exclude=True,
                    tolerances={"Num": 0.1},
                )
            ).to_searchspace(),
            ["Mode: exclude", "Tolerances (absolute, per column): Num=0.1"],
            ["Num", "1.0"],
            [],
            id="tolerances",
        ),
        param(
            _DISCRETE_SS.discrete.filter(
                pd.DataFrame({"Cat": pd.Series([], dtype=object)}), exclude=True
            ).to_searchspace(),
            [],
            [],
            ["ROW-BASED CANDIDATE FILTERS"],
            id="empty_exclusion",
        ),
        param(
            _DISCRETE_SS.discrete.filter(
                _DataFrameConstraint.from_dataframe(
                    pd.DataFrame({"Cat": pd.Series([], dtype=object)}),
                    exclude=False,
                )
            ).to_searchspace(),
            ["Mode: include", "Rows:\n<no rows>"],
            [],
            [],
            id="empty_inclusion",
        ),
    ],
)
def test_make_prompt_row_filters(
    searchspace, expected_section, expected_rows, expected_absent
):
    """Dataframe-based candidate filters are rendered as row tables."""
    prompt = make_prompt(
        batch_size=1, searchspace=searchspace, experiment_description=_DESCRIPTION
    )
    section = _get_row_filter_section(prompt)
    for text in expected_section:
        assert text in section
    rows_text = section.split("Rows:\n", 1)[1] if "Rows:\n" in section else ""
    rows = [] if rows_text.strip() == "<no rows>" else rows_text.split()
    assert rows == expected_rows
    for text in expected_absent:
        assert text not in prompt


_MEASURED = pd.DataFrame({"Cat": ["A"], "Num": [1.0], "yield": [42.0]})


def _exclude(rows: dict, tolerances: dict | None = None) -> _DataFrameConstraint:
    """Create an exclusion filter from the given rows."""
    return _DataFrameConstraint.from_dataframe(
        pd.DataFrame(rows), exclude=True, tolerances=tolerances
    )


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
@pytest.mark.parametrize(
    ("filters", "measurements", "expected_rows", "expected_excluded"),
    [
        param(
            [_exclude({"Cat": ["A"], "Num": [1.0]})],
            _MEASURED,
            [],
            True,
            id="all_rows_measured",
        ),
        param(
            [_exclude({"Num": [2.0, 1.0], "Cat": ["B", "A"]})],
            _MEASURED,
            [["Num", "Cat", "2.0", "B"]],
            True,
            id="remaining_rows",
        ),
        param(
            [
                _DataFrameConstraint.from_dataframe(
                    pl.DataFrame({"Cat": ["A", "B"], "Num": [1.0, 2.0]}), exclude=True
                )
            ],
            _MEASURED,
            [["Cat", "Num", "B", "2.0"]],
            True,
            id="other_backend",
        ),
        param(
            [
                _exclude({"Cat": ["A", "B"], "Num": [1.0, 2.0]}),
                _exclude({"Cat": ["A"], "Num": [1.0]}),
            ],
            pd.DataFrame({"Cat": ["A", "B"], "Num": [1.0, 2.0]}),
            [["Cat", "Num", "A", "1.0"]],
            True,
            id="covering_and_non_covering_filter",
        ),
        param(
            [_exclude({"Cat": ["A"], "Num": [1.0]})],
            pd.DataFrame({"Cat": ["A", "B"], "Num": [1.0, 2.0]}),
            [["Cat", "Num", "A", "1.0"]],
            False,
            id="uncovered_measurement",
        ),
        param(
            [_exclude({"Cat": ["A"]})],
            _MEASURED,
            [["Cat", "A"]],
            False,
            id="partial_columns",
        ),
        param(
            [_exclude({"Cat": ["A"], "Num": [1.0]}, tolerances={"Num": 0.1})],
            _MEASURED,
            [["Cat", "Num", "A", "1.0"]],
            False,
            id="tolerance",
        ),
        param(
            [
                _DataFrameConstraint.from_dataframe(
                    pd.DataFrame({"Cat": ["A"], "Num": [1.0]})
                )
            ],
            _MEASURED,
            [["Cat", "Num", "A", "1.0"]],
            False,
            id="include",
        ),
        param(
            [pd.DataFrame({"Cat": ["A"], "Num": [1.0]})],
            _MEASURED,
            [["Cat", "Num", "A", "1.0"]],
            False,
            id="raw_dataframe",
        ),
        param(
            [_exclude({"Cat": ["A"], "Num": [1.0]})],
            None,
            [["Cat", "Num", "A", "1.0"]],
            False,
            id="no_measurements",
        ),
    ],
)
def test_make_prompt_measured_exclusions(
    filters, measurements, expected_rows, expected_excluded
):
    """Measured rows are dropped from exclusion filters covering all measurements."""
    prompt = make_prompt(
        batch_size=1,
        searchspace=_DISCRETE_SS.discrete.filter(*filters).to_searchspace(),
        measurements=measurements,
        experiment_description=_DESCRIPTION,
    )
    blocks = _get_row_filter_section(prompt).split("Rows:\n")[1:]
    assert [block.split("\n\n")[0].split() for block in blocks] == expected_rows
    assert (MEASUREMENT_EXCLUSION_MESSAGE in prompt) == expected_excluded


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
@pytest.mark.parametrize(
    ("searchspace", "expected_present", "expected_absent"),
    [
        param(
            _DISCRETE_SS.discrete.filter(nw.col("Cat") == "A").to_searchspace(),
            ['"type": "Expression"', '"include": true', "col(Cat)"],
            ["ROW-BASED CANDIDATE FILTERS"],
            id="simple",
        ),
        param(
            _DISCRETE_SS.discrete.filter(
                nw.col("Cat") == "A", exclude=True
            ).to_searchspace(),
            ["__invert__", '"include": true'],
            ["ROW-BASED CANDIDATE FILTERS"],
            id="negated",
        ),
        param(
            _DISCRETE_SS.discrete.filter(
                (nw.col("Cat") == "A").name.map(lambda n: n)
            ).to_searchspace(),
            ["This filter cannot be displayed."],
            ["0x", "name.map", "<lambda", "ROW-BASED CANDIDATE FILTERS"],
            id="opaque",
        ),
    ],
)
def test_make_prompt_expression_filters(searchspace, expected_present, expected_absent):
    """Expression filters are rendered as best-effort constraint descriptions."""
    prompt = make_prompt(
        batch_size=1, searchspace=searchspace, experiment_description=_DESCRIPTION
    )
    for text in expected_present:
        assert text in prompt
    for text in expected_absent:
        assert text not in prompt


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
def test_expression_to_prompt_dict_opaque():
    """Opaque callables are replaced by a fixed note without addresses."""
    result = _expression_to_prompt_dict(
        nw.col("Cat").map_batches(lambda s: s == "A", return_dtype=nw.Boolean())
    )
    assert result["type"] == "Expression"
    assert result["include"] is True
    assert "This filter cannot be displayed." in result["note"]
    assert "expression" not in result
    assert "0x" not in json.dumps(result)


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
def test_make_prompt_mixed_filters():
    """Constraints, expressions, and dataframe filters appear in their sections."""
    searchspace = SearchSpace.from_product(
        _DISCRETE_SS.parameters,
        [
            DiscreteSelectionConstraint(
                ["Cat"], [SubSelectionCondition(["C"])], exclude=True
            )
        ],
    )
    searchspace = (
        searchspace.discrete.filter(nw.col("Cat") == "A")
        .filter(pd.DataFrame({"Num": [1.0]}), exclude=True)
        .filter(pd.DataFrame({"Cat": ["B"]}), exclude=True)
        .to_searchspace()
    )
    prompt = make_prompt(
        batch_size=1, searchspace=searchspace, experiment_description=_DESCRIPTION
    )

    constraints_start = prompt.index("CONSTRAINTS:")
    constraints_end = prompt.index("ROW-BASED CANDIDATE FILTERS:")
    constraints_section = prompt[constraints_start:constraints_end]
    assert "DiscreteSelectionConstraint" in constraints_section
    assert "Expression" in constraints_section
    assert constraints_section.index(
        "DiscreteSelectionConstraint"
    ) < constraints_section.index("Expression")
    assert "Mode:" not in constraints_section

    row_section = _get_row_filter_section(prompt)
    assert "Expression" not in row_section
    assert row_section.count("Mode: exclude") == 2
    assert "\n\nMode: exclude" in row_section


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
@pytest.mark.parametrize(
    ("recovery_kwargs", "expected_present", "expected_absent"),
    [
        param(
            {},
            ["Recommend exactly 3 distinct new experimental conditions"],
            ["WHAT WENT WRONG", "ORIGINAL RESPONSE"],
            id="without_recovery",
        ),
        param(
            {"recovery": (LLMMalformedResponseError("test error"), "bad response")},
            [
                "WHAT WENT WRONG",
                "ORIGINAL RESPONSE",
                "bad response",
                "corrected set of exactly 3",
            ],
            ["Recommend"],
            id="with_recovery",
        ),
    ],
)
def test_full_prompt(recovery_kwargs, expected_present, expected_absent):
    """A fully populated prompt contains all sections and no template residue."""
    prompt = make_prompt(
        batch_size=3,
        searchspace=_DISCRETE_SS,
        objective=SingleTargetObjective(
            target=NumericalTarget("yield"),
            metadata={"description": "Maximize yield"},
        ),
        measurements=pd.DataFrame({"Cat": ["A"], "Num": [1.0], "yield": [42.0]}),
        pending_experiments=pd.DataFrame({"Cat": ["B"], "Num": [2.0]}),
        experiment_description="A test experiment.",
        **recovery_kwargs,
    )

    common_sections = [
        "EXPERIMENT DESCRIPTION",
        "A test experiment.",
        "OPTIMIZATION OBJECTIVE",
        "Maximize yield",
        "yield",
        "PARAMETERS",
        "EXAMPLE CONFIGURATIONS",
        "Cat",
        "Num",
        "PREVIOUS MEASUREMENTS",
        "PENDING EXPERIMENTS",
        "explanation",
        "parameters",
    ]
    for section in common_sections + expected_present:
        assert section in prompt
    for section in expected_absent:
        assert section not in prompt
    # Jinja expressions are written with inner spaces, unlike nested JSON objects
    for residue in ("{{ ", " }}", "{%", "%}"):
        assert residue not in prompt
