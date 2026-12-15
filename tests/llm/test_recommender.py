"""Tests for the LLM recommender integration."""

import warnings
from unittest.mock import MagicMock, patch

import narwhals.stable.v2 as nw
import pandas as pd
import pytest
from pytest import param

from baybe import Campaign
from baybe._optional.info import LLM_INSTALLED
from baybe.constraints import (
    DiscreteCustomConstraint,
)
from baybe.exceptions import IncompatibilityError
from baybe.llm.exceptions import (
    LLMBatchSizeError,
    LLMMalformedResponseError,
    LLMRecoveryFailedError,
    LLMSensitiveArgumentWarning,
)
from baybe.objectives import SingleTargetObjective
from baybe.parameters import CategoricalParameter
from baybe.recommenders.pure.llm._prompts import make_prompt
from baybe.recommenders.pure.llm.llm import LLMRecommender
from baybe.searchspace import SearchSpace
from baybe.targets import NumericalTarget
from baybe.transformations import (
    AdditiveTransformation,
    AffineTransformation,
    ChainedTransformation,
    CustomTransformation,
)
from tests.llm._mock import (
    MEASUREMENT_EXCLUSION_MESSAGE,
    PATCH_TARGET,
    make_continuous_searchspace,
    make_discrete_searchspace,
    make_hybrid_searchspace,
    make_objective,
    make_response_json,
    make_valid_json,
    mock_response,
    to_response_json,
)

if not LLM_INSTALLED:
    pytest.skip("LLM dependencies not installed.", allow_module_level=True)


_RECOMMENDER = LLMRecommender(
    model="test/model", experiment_description="Test experiment."
)
_OBJECTIVE = make_objective()


def _get_ith_response(mock: MagicMock, i: int = 0) -> str:
    """Return the prompt content passed to the ``i``-th model call."""
    return mock.call_args_list[i].kwargs["messages"][0]["content"]


def _get_filter_rows(prompt: str) -> list[str]:
    """Extract the row values from the row-based candidate filter section."""
    start = prompt.index("ROW-BASED CANDIDATE FILTERS:")
    end = prompt.index("EXAMPLE CONFIGURATIONS:")
    return prompt[start:end].split("Rows:\n", 1)[1].split()


@pytest.mark.parametrize(
    "searchspace_factory",
    [
        param(make_discrete_searchspace, id="discrete"),
        param(make_continuous_searchspace, id="continuous"),
        param(make_hybrid_searchspace, id="hybrid"),
    ],
)
@pytest.mark.parametrize("batch_size", [1, 3], ids=["single", "batch"])
def test_recommend_happy_path(searchspace_factory, batch_size):
    """The recommend flow returns a dataframe with correct shape.

    Value correctness is covered by the parsing tests; this test verifies
    the end-to-end flow (prompt building, model call, parsing).
    """
    searchspace = searchspace_factory()
    with patch(PATCH_TARGET) as mock:
        mock.return_value = mock_response(make_valid_json(searchspace, batch_size))
        result = _RECOMMENDER.recommend(batch_size, searchspace, _OBJECTIVE)
    assert len(result) == batch_size
    assert set(result.columns) == {p.name for p in searchspace.parameters}


@pytest.fixture(name="fixed_examples")
def fixture_fixed_examples():
    """Fix the example configurations to make prompts comparable."""
    with patch(
        "baybe.recommenders.pure.llm._prompts._sample_example_configurations",
        return_value=pd.DataFrame({"Example": [1]}),
    ):
        yield


@pytest.mark.usefixtures("fixed_examples")
def test_completion_arguments_forwarded():
    """The model, prompt, and litellm_args are forwarded to the completion call."""
    searchspace = make_discrete_searchspace()
    recommender = LLMRecommender(
        model="test/my-model",
        experiment_description="Test.",
        litellm_args={"temperature": 0.5, "max_tokens": 100},
    )
    with patch(PATCH_TARGET) as mock:
        mock.return_value = mock_response(make_valid_json(searchspace, 1))
        recommender.recommend(1, searchspace, _OBJECTIVE)

    mock.assert_called_once()
    kwargs = mock.call_args.kwargs
    assert kwargs["model"] == "test/my-model"
    expected_prompt = make_prompt(
        1, searchspace, _OBJECTIVE, experiment_description="Test."
    )
    assert kwargs["messages"] == [{"role": "user", "content": expected_prompt}]
    assert kwargs["temperature"] == 0.5
    assert kwargs["max_tokens"] == 100


def test_litellm_arg_values_hidden():
    """String representations show the names of LiteLLM args but not their values."""
    with pytest.warns(LLMSensitiveArgumentWarning):
        recommender = LLMRecommender(
            model="test/model",
            experiment_description="Test.",
            litellm_args={"api_key": "secret"},
        )
    assert "api_key" in str(recommender)
    assert "secret" not in str(recommender)
    assert "secret" not in repr(recommender)


_SEARCHSPACE = make_discrete_searchspace()


def _custom_function(x):
    """A custom torch callable."""
    return x


def _custom_validator(df):
    """A custom constraint validator."""
    return df["Num"] > 1


@pytest.mark.parametrize(
    ("searchspace", "transformation"),
    [
        param(
            SearchSpace.from_product(
                _SEARCHSPACE.parameters,
                [DiscreteCustomConstraint(["Num"], _custom_validator)],
            ),
            None,
            id="custom_constraint",
        ),
        param(
            _SEARCHSPACE,
            CustomTransformation(_custom_function),
            id="custom_transformation",
        ),
        param(
            _SEARCHSPACE,
            ChainedTransformation(
                [CustomTransformation(_custom_function), AffineTransformation(2.0)]
            ),
            id="chained_custom_transformation",
        ),
        param(
            _SEARCHSPACE,
            AdditiveTransformation(
                [CustomTransformation(_custom_function), AffineTransformation(2.0)]
            ),
            id="additive_custom_transformation",
        ),
    ],
)
def test_custom_components_rejected(searchspace, transformation):
    """Custom components are rejected before any call to the language model."""
    objective = (
        _OBJECTIVE
        if transformation is None
        else SingleTargetObjective(
            NumericalTarget("y", transformation=transformation),
            metadata=_OBJECTIVE.metadata,
        )
    )
    with patch(PATCH_TARGET) as mock:
        with pytest.raises(
            IncompatibilityError, match="Could not construct a prompt"
        ) as exc_info:
            _RECOMMENDER.recommend(1, searchspace, objective)
    assert isinstance(exc_info.value.__cause__, NotImplementedError)
    mock.assert_not_called()


@pytest.mark.parametrize("n_first", [1, 3], ids=["too_few", "too_many"])
@pytest.mark.parametrize(
    "n_recovery", [1, 2, 3], ids=["too_few_again", "corrected", "too_many_again"]
)
def test_batch_size_recovery(n_first, n_recovery):
    """A wrong batch size triggers one correction attempt with the actual counts."""
    batch_size = 2
    first_content = make_valid_json(_SEARCHSPACE, n_first)
    recovery_content = make_valid_json(_SEARCHSPACE, n_recovery)
    responses = [mock_response(first_content), mock_response(recovery_content)]
    with patch(PATCH_TARGET, side_effect=responses) as mock:
        if n_recovery == batch_size:
            result = _RECOMMENDER.recommend(batch_size, _SEARCHSPACE, _OBJECTIVE)
            assert len(result) == batch_size
        else:
            with pytest.raises(
                LLMRecoveryFailedError, match="even after a recovery attempt"
            ) as exc_info:
                _RECOMMENDER.recommend(batch_size, _SEARCHSPACE, _OBJECTIVE)
            cause = exc_info.value.__cause__
            assert isinstance(cause, LLMBatchSizeError)
            assert cause.requested == batch_size
            assert cause.received == n_recovery
    assert mock.call_count == 2
    recovery_prompt = _get_ith_response(mock, 1)
    assert f"provided {n_first} recommendation(s)" in recovery_prompt
    assert f"but exactly {batch_size} are required" in recovery_prompt
    assert first_content in recovery_prompt


@pytest.mark.usefixtures("fixed_examples")
@pytest.mark.parametrize(
    "bad_content",
    [
        param("not valid json", id="invalid_json"),
        param(None, id="empty_content"),
    ],
)
def test_recovery_prompt_content(bad_content):
    """The recovery prompt carries the full context and the error details."""
    valid_content = make_valid_json(_SEARCHSPACE, 1)
    side_effect = [mock_response(bad_content), mock_response(valid_content)]
    with patch(PATCH_TARGET, side_effect=side_effect) as mock:
        _RECOMMENDER.recommend(1, _SEARCHSPACE, _OBJECTIVE)

    prompt_kwargs = dict(
        batch_size=1,
        searchspace=_SEARCHSPACE,
        objective=_OBJECTIVE,
        experiment_description=_RECOMMENDER.experiment_description,
    )
    expected_first = make_prompt(**prompt_kwargs)
    # Only the recovery instruction of the error type enters the prompt
    expected_recovery = make_prompt(
        **prompt_kwargs,
        recovery=(LLMMalformedResponseError("Unused message."), bad_content),
    )

    actual_first = _get_ith_response(mock, 0)
    actual_recovery = _get_ith_response(mock, 1)
    assert actual_first == expected_first
    assert actual_recovery == expected_recovery


@pytest.mark.parametrize(
    ("objective", "warns"),
    [
        param(
            SingleTargetObjective(target=NumericalTarget("yield")),
            True,
            id="no_metadata",
        ),
        param(
            _OBJECTIVE,
            False,
            id="with_metadata",
        ),
    ],
)
def test_objective_metadata_warning(objective, warns):
    """A warning is raised when the objective has no metadata description."""
    searchspace = make_discrete_searchspace()
    with patch(PATCH_TARGET) as mock:
        mock.return_value = mock_response(make_valid_json(searchspace, 1))
        if warns:
            with pytest.warns(UserWarning, match="no metadata description"):
                _RECOMMENDER.recommend(1, searchspace, objective)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                _RECOMMENDER.recommend(1, searchspace, objective)


@pytest.mark.usefixtures("fixed_examples")
def test_context_stash_replacement():
    """The stashed context reflects the current call, not a previous one."""
    searchspace = make_discrete_searchspace()
    first_measurements = pd.DataFrame(
        {"Cat": ["A"], "Num": [1.0], "Solvent": ["Water"], "yield": [10.0]}
    )
    second_measurements = pd.DataFrame(
        {"Cat": ["B"], "Num": [2.0], "Solvent": ["Ethanol"], "yield": [20.0]}
    )

    with patch(PATCH_TARGET) as mock:
        mock.return_value = mock_response(make_valid_json(searchspace, 1))
        _RECOMMENDER.recommend(
            1, searchspace, _OBJECTIVE, measurements=first_measurements
        )
        _RECOMMENDER.recommend(
            1, searchspace, _OBJECTIVE, measurements=second_measurements
        )

    first_prompt = _get_ith_response(mock, 0)
    second_prompt = _get_ith_response(mock, 1)

    expected_first = make_prompt(
        1,
        searchspace,
        _OBJECTIVE,
        measurements=first_measurements,
        experiment_description=_RECOMMENDER.experiment_description,
    )
    expected_second = make_prompt(
        1,
        searchspace,
        _OBJECTIVE,
        measurements=second_measurements,
        experiment_description=_RECOMMENDER.experiment_description,
    )
    assert first_prompt == expected_first
    assert second_prompt == expected_second


def test_recommend_with_campaign():
    """Stateful recommendation through a Campaign works across iterations."""
    searchspace = make_discrete_searchspace()
    campaign = Campaign(
        searchspace=searchspace,
        objective=_OBJECTIVE,
        recommender=LLMRecommender(model="test/model", experiment_description="Test."),
        allow_recommending_already_recommended=True,
    )

    with patch(PATCH_TARGET) as mock:
        mock.return_value = mock_response(make_valid_json(searchspace, 1))
        rec1 = campaign.recommend(batch_size=1)

    rec1["yield"] = 42.0
    campaign.add_measurements(rec1)

    with patch(PATCH_TARGET) as mock:
        mock.return_value = mock_response(make_valid_json(searchspace, 1))
        campaign.recommend(batch_size=1)


def test_recommend_with_campaign_default_flags():
    """A default discrete Campaign supports repeated LLM recommendations."""
    searchspace = SearchSpace.from_product(
        [CategoricalParameter("Cat", ("A", "B", "C"))]
    )
    campaign = Campaign(
        searchspace=searchspace,
        objective=_OBJECTIVE,
        recommender=LLMRecommender(model="test/model", experiment_description="Test."),
    )
    responses = [
        mock_response(
            to_response_json([{"explanation": "Mock.", "parameters": {"Cat": value}}])
        )
        for value in "ABC"
    ]
    with patch(PATCH_TARGET, side_effect=responses) as mock:
        recs = [campaign.recommend(1) for _ in range(3)]

    assert [rec["Cat"].iloc[0] for rec in recs] == ["A", "B", "C"]
    assert mock.call_count == 3

    first_prompt = _get_ith_response(mock, 0)
    assert "ROW-BASED CANDIDATE FILTERS" not in first_prompt

    second_prompt = _get_ith_response(mock, 1)
    assert "Mode: exclude" in second_prompt
    assert _get_filter_rows(second_prompt) == ["Cat", "A"]

    third_prompt = _get_ith_response(mock, 2)
    assert _get_filter_rows(third_prompt) == ["Cat", "A", "B"]


@pytest.mark.parametrize(
    ("flags", "expected_rows"),
    [
        param({}, ["Cat", "B"], id="recommended_partially_measured"),
        param(
            {
                "allow_recommending_already_measured": False,
                "allow_recommending_already_recommended": True,
            },
            None,
            id="disallow_measured",
        ),
    ],
)
def test_recommend_with_campaign_drops_measured_filter_rows(flags, expected_rows):
    """Measured configurations are excluded via the prompt instead of filter rows."""
    campaign = Campaign(
        searchspace=SearchSpace.from_product(
            [CategoricalParameter("Cat", ("A", "B", "C"))]
        ),
        objective=_OBJECTIVE,
        recommender=LLMRecommender(model="test/model", experiment_description="Test."),
        **flags,
    )
    responses = [
        mock_response(
            to_response_json(
                [
                    {"explanation": "Mock.", "parameters": {"Cat": "A"}},
                    {"explanation": "Mock.", "parameters": {"Cat": "B"}},
                ]
            )
        ),
        mock_response(
            to_response_json([{"explanation": "Mock.", "parameters": {"Cat": "C"}}])
        ),
    ]
    with patch(PATCH_TARGET, side_effect=responses) as mock:
        measured = campaign.recommend(2).iloc[[0]].copy()
        measured["yield"] = 42.0
        campaign.add_measurements(measured)
        campaign.recommend(1)

    prompt = _get_ith_response(mock, 1)
    if expected_rows is None:
        assert "ROW-BASED CANDIDATE FILTERS" not in prompt
    else:
        assert _get_filter_rows(prompt) == expected_rows
    table = measured[["Cat", "yield"]].to_string(index=False)
    assert f"{MEASUREMENT_EXCLUSION_MESSAGE}\n{table}\n" in prompt


@pytest.mark.parametrize(
    ("filter_", "exclude", "expected_present", "expected_absent", "expected_rows"),
    [
        param(
            pd.DataFrame({"Cat": ["B"]}),
            True,
            ["Mode: exclude", "Columns: Cat"],
            [],
            ["Cat", "B"],
            id="dataframe",
        ),
        param(
            nw.col("Cat") == "B",
            False,
            ['"Expression"'],
            ["ROW-BASED CANDIDATE FILTERS"],
            None,
            id="expression",
        ),
    ],
)
def test_recommend_with_candidate_filter(
    filter_, exclude, expected_present, expected_absent, expected_rows
):
    """The recommender supports dataframe and expression candidate filters."""
    filtered = (
        make_discrete_searchspace()
        .discrete.filter(filter_, exclude=exclude)
        .to_searchspace()
    )
    with patch(PATCH_TARGET) as mock:
        mock.return_value = mock_response(make_valid_json(filtered, 1))
        result = _RECOMMENDER.recommend(1, filtered, _OBJECTIVE)

    assert len(result) == 1
    prompt = _get_ith_response(mock)
    for text in expected_present:
        assert text in prompt
    for text in expected_absent:
        assert text not in prompt
    if expected_rows is not None:
        assert _get_filter_rows(prompt) == expected_rows
    mock.assert_called_once()


def test_recommend_with_dataframe_filter_rejects_excluded_candidate():
    """An excluded candidate proposed by the model triggers a recovery query."""
    searchspace = make_discrete_searchspace()
    filtered = searchspace.discrete.filter(
        pd.DataFrame({"Cat": ["B"]}), exclude=True
    ).to_searchspace()
    blocked = make_response_json(searchspace, Cat="B")
    with patch(PATCH_TARGET) as mock:
        mock.side_effect = [
            mock_response(blocked),
            mock_response(make_valid_json(filtered, 1)),
        ]
        result = _RECOMMENDER.recommend(1, filtered, _OBJECTIVE)

    assert len(result) == 1
    assert result["Cat"].iloc[0] != "B"
    assert mock.call_count == 2
    recovery_prompt = _get_ith_response(mock, 1)
    assert "WHAT WENT WRONG" in recovery_prompt
    assert "ORIGINAL RESPONSE" in recovery_prompt
    assert blocked in recovery_prompt
