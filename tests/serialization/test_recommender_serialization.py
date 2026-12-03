"""Pure recommender serialization tests."""

from hypothesis import given

from baybe.recommenders.pure.base import PureRecommender
from tests.hypothesis_strategies.recommenders import pure_recommenders
from tests.serialization.utils import assert_roundtrip_consistency


@given(pure_recommenders())
def test_roundtrip(recommender: PureRecommender):
    """A serialization roundtrip yields an equivalent object for varied configs."""
    assert_roundtrip_consistency(recommender)
