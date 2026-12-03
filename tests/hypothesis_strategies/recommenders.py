"""Hypothesis strategies for recommenders."""

import hypothesis.strategies as st

from baybe._llm.query import RESERVED_LITELLM_KEYS
from baybe.recommenders.naive import NaiveHybridSpaceRecommender
from baybe.recommenders.pure.base import PureRecommender
from baybe.recommenders.pure.bayesian.base import BayesianRecommender
from baybe.recommenders.pure.bayesian.botorch import BotorchRecommender
from baybe.recommenders.pure.llm.llm import LLMRecommender
from baybe.recommenders.pure.nonpredictive.base import NonPredictiveRecommender
from baybe.utils.basic import get_subclasses
from baybe.utils.sampling_algorithms import DiscreteSamplingMethod
from tests.hypothesis_strategies.acquisition import acquisition_functions
from tests.hypothesis_strategies.basic import finite_floats
from tests.hypothesis_strategies.surrogates import gaussian_process_surrogates
from tests.hypothesis_strategies.symmetries import symmetries

_litellm_arg_keys = st.text(min_size=1).filter(lambda k: k not in RESERVED_LITELLM_KEYS)

_litellm_arg_values = st.one_of(
    st.integers(),
    st.floats(allow_nan=False, allow_infinity=False),
    st.booleans(),
    st.text(),
)


@st.composite
def llm_recommenders(draw: st.DrawFn):
    """Generate ``LLMRecommender`` instances with varied fields."""
    return LLMRecommender(
        model=draw(st.text(min_size=1)),
        experiment_description=draw(st.text(min_size=1)),
        litellm_args=draw(
            st.dictionaries(keys=_litellm_arg_keys, values=_litellm_arg_values)
        ),
    )


def botorch_recommenders():
    """A strategy generating ``BotorchRecommender`` instances with varied settings."""
    return st.builds(
        BotorchRecommender,
        acquisition_function=st.one_of(st.none(), acquisition_functions),
        surrogate_model=gaussian_process_surrogates(),
        symmetries=st.lists(symmetries, max_size=2).map(tuple),
        sequential_continuous=st.booleans(),
        hybrid_sampler=st.one_of(st.none(), st.sampled_from(DiscreteSamplingMethod)),
        sampling_percentage=finite_floats(min_value=0, max_value=1),
        n_restarts=st.integers(min_value=1, max_value=5),
        n_raw_samples=st.integers(min_value=1, max_value=64),
        max_n_subsets=st.integers(min_value=1, max_value=10),
    )


def _default_and_rich_branches(classes):
    """Build default and rich strategy branches for the given recommender classes."""
    branches = []
    for cls in classes:
        branches.append(st.builds(cls))  # Exact default configuration
        if rich := _RICH_RECOMMENDER_STRATEGIES.get(cls):
            branches.append(rich())  # Varied configurations
    return branches


def naive_hybrid_recommenders():
    """A strategy generating ``NaiveHybridSpaceRecommender`` instances."""
    bayesian_recommenders = get_subclasses(BayesianRecommender)
    discrete_recommenders = [
        *bayesian_recommenders,
        *get_subclasses(NonPredictiveRecommender),
    ]
    return st.builds(
        NaiveHybridSpaceRecommender,
        disc_recommender=st.one_of(_default_and_rich_branches(discrete_recommenders)),
        cont_recommender=st.one_of(_default_and_rich_branches(bayesian_recommenders)),
    )


_RECOMMENDERS_EXCLUDED_FROM_AUTOTEST = {LLMRecommender}
"""Recommenders excluded from automatic class discovery."""

_RICH_RECOMMENDER_STRATEGIES = {
    BotorchRecommender: botorch_recommenders,
    NaiveHybridSpaceRecommender: naive_hybrid_recommenders,
}
"""Strategies adding varied configurations on top of the default constructions."""


def pure_recommenders():
    """A strategy generating pure recommenders with varied configurations.

    Concrete subclasses are discovered automatically, and each contributes an exact
    default-construction branch. Classes listed in ``_RICH_RECOMMENDER_STRATEGIES``
    additionally contribute varied-configuration branches.
    """
    classes = [
        cls
        for cls in get_subclasses(PureRecommender)
        if cls not in _RECOMMENDERS_EXCLUDED_FROM_AUTOTEST
    ]

    unknown = set(_RICH_RECOMMENDER_STRATEGIES) - set(classes)
    if unknown:
        raise ValueError(
            f"Rich strategies configured for unknown recommenders: {unknown}"
        )

    return st.one_of(_default_and_rich_branches(classes))
