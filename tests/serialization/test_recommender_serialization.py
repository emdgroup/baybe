"""Pure recommender serialization tests."""

import pytest
from hypothesis import given

from baybe._optional.info import LLM_INSTALLED
from baybe.llm.exceptions import LLMSensitiveArgumentWarning
from baybe.recommenders.pure.base import PureRecommender
from baybe.recommenders.pure.llm.llm import LLMRecommender
from tests.hypothesis_strategies.recommenders import pure_recommenders
from tests.serialization.utils import assert_roundtrip_consistency

_LLM_KWARGS = {"model": "test/model", "experiment_description": "Test."}


@given(pure_recommenders())
def test_roundtrip(recommender: PureRecommender):
    """A serialization roundtrip yields an equivalent object for varied configs."""
    assert_roundtrip_consistency(recommender)


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
def test_llm_litellm_args_serialized_with_warning():
    """LiteLLM args warn at construction and serialization but are still serialized."""
    with pytest.warns(LLMSensitiveArgumentWarning, match="api_key"):
        recommender = LLMRecommender(**_LLM_KWARGS, litellm_args={"api_key": "secret"})
    with pytest.warns(LLMSensitiveArgumentWarning, match="api_key"):
        string = recommender.to_json()
    assert "api_key" in string
    assert "secret" in string


@pytest.mark.skipif(not LLM_INSTALLED, reason="LLM dependencies not installed.")
def test_llm_stashed_context_not_serialized():
    """Private stashed LLM fields do not appear in the serialized form."""
    recommender = LLMRecommender(model="test/model", experiment_description="Test.")
    recommender._objective = "should not be serialized"
    recommender._measurements = "should not be serialized"
    recommender._pending_experiments = "should not be serialized"

    serialized = recommender.to_dict()
    assert "_objective" not in serialized
    assert "_measurements" not in serialized
    assert "_pending_experiments" not in serialized

    roundtripped = LLMRecommender.from_dict(serialized)
    assert roundtripped._objective is None
    assert roundtripped._measurements is None
    assert roundtripped._pending_experiments is None
