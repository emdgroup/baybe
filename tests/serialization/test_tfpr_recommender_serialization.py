"""TFPR recommender serialization tests."""

import pytest
from pytest import param

from baybe.recommenders import TFPRRecommender
from baybe.serialization import converter


def test_transient_objective_not_serialized():
    """The encountered objective is not part of the serialized form."""
    recommender = TFPRRecommender()
    recommender._objective = "should not be serialized"

    dct = converter.unstructure(recommender)
    assert "_objective" not in dct
    assert converter.structure(dct, TFPRRecommender)._objective is None


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        param("_weights", {"t1": -1.0}, ">= 0", id="negative_weight"),
        param("_weights", {"t1": 0.0}, "positive", id="zero_weights"),
        param("_tolerances", {"t1": float("inf")}, "inf", id="infinite_tolerance"),
    ],
)
def test_private_ranking_settings_validated_on_deserialization(key, value, match):
    """Invalid private ranking settings are rejected during deserialization."""
    dct = converter.unstructure(TFPRRecommender()) | {key: value}
    with pytest.raises(ValueError, match=match):
        converter.structure(dct, TFPRRecommender)
