"""Pure recommender serialization tests."""

import pytest
from hypothesis import given

from baybe.acquisition import qLogEI
from baybe.recommenders.naive import NaiveHybridSpaceRecommender
from baybe.recommenders.pure.base import PureRecommender
from baybe.recommenders.pure.bayesian.botorch import BotorchRecommender
from tests.conftest import autotestable_recommenders
from tests.hypothesis_strategies.recommenders import pure_recommenders
from tests.serialization.utils import assert_roundtrip_consistency

RECOMMENDERS = [cls() for cls in autotestable_recommenders(PureRecommender)]


@pytest.mark.parametrize(
    "recommender", RECOMMENDERS, ids=[type(r).__name__ for r in RECOMMENDERS]
)
def test_roundtrip(recommender: PureRecommender):
    """A serialization roundtrip of a pure recommender yields an equivalent object."""
    assert_roundtrip_consistency(recommender)


@given(pure_recommenders())
def test_roundtrip_varied_configurations(recommender: PureRecommender):
    """A serialization roundtrip yields an equivalent object for varied configs."""
    assert_roundtrip_consistency(recommender)


def test_nested_recommender_subclass_fields_preserved():
    """Nested recommenders keep their subclass-specific fields when serialized."""
    disc_recommender = BotorchRecommender(acquisition_function=qLogEI(), n_restarts=2)
    cont_recommender = BotorchRecommender(n_restarts=3)
    recommender = NaiveHybridSpaceRecommender(
        disc_recommender=disc_recommender, cont_recommender=cont_recommender
    )

    serialized = recommender.to_dict()
    assert serialized["disc_recommender"]["n_restarts"] == 2
    assert serialized["cont_recommender"]["n_restarts"] == 3
    assert (
        serialized["disc_recommender"]["acquisition_function"]["type"]
        == "qLogExpectedImprovement"
    )
    assert_roundtrip_consistency(recommender)
