"""Hypothesis strategies for recommenders."""

from collections.abc import Collection

import hypothesis.strategies as st

from baybe._llm._validation import RESERVED_LITELLM_KEYS, find_secret_like_keys
from baybe._optional.info import LLM_INSTALLED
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

_litellm_arg_keys = st.text(min_size=1).filter(
    lambda k: k not in RESERVED_LITELLM_KEYS and not find_secret_like_keys({k: None})
)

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


def _get_recommender_strategy(cls: type[PureRecommender]) -> st.SearchStrategy:
    """Return the registered strategy for ``cls`` or a default-construction one."""
    if strategy := _RECOMMENDER_STRATEGIES.get(cls):
        return strategy()
    return st.builds(cls)


def _get_recommender_strategies(
    classes: Collection[type[PureRecommender]],
) -> list[st.SearchStrategy]:
    """Return strategies with registered ones first, then default constructions.

    The registered strategies follow their order in ``_RECOMMENDER_STRATEGIES``.
    """
    registered = [cls for cls in _RECOMMENDER_STRATEGIES if cls in classes]
    remaining = [cls for cls in classes if cls not in _RECOMMENDER_STRATEGIES]
    return [_get_recommender_strategy(cls) for cls in [*registered, *remaining]]


def naive_hybrid_recommenders():
    """A strategy generating ``NaiveHybridSpaceRecommender`` instances."""
    bayesian_recommenders = get_subclasses(BayesianRecommender)
    discrete_recommenders = [
        *bayesian_recommenders,
        *get_subclasses(NonPredictiveRecommender),
    ]
    return st.builds(
        NaiveHybridSpaceRecommender,
        disc_recommender=st.one_of(_get_recommender_strategies(discrete_recommenders)),
        cont_recommender=st.one_of(_get_recommender_strategies(bayesian_recommenders)),
    )


_RECOMMENDERS_EXCLUDED_FROM_AUTOTEST: set[type[PureRecommender]] = (
    set() if LLM_INSTALLED else {LLMRecommender}
)
"""Recommenders excluded from automatic class discovery.

``LLMRecommender`` is excluded when the optional LLM dependencies are unavailable.
"""

_RECOMMENDER_STRATEGIES = {
    BotorchRecommender: botorch_recommenders,
    NaiveHybridSpaceRecommender: naive_hybrid_recommenders,
}
"""Strategies for recommenders with non-trivial configurations.

The insertion order is significant: ``st.one_of`` shrinks towards the first strategy.
"""

if LLM_INSTALLED:
    _RECOMMENDER_STRATEGIES[LLMRecommender] = llm_recommenders


def pure_recommenders():
    """A strategy generating pure recommenders with varied configurations.

    Concrete subclasses are discovered automatically. Classes registered in
    ``_RECOMMENDER_STRATEGIES`` use the corresponding strategy; all remaining
    classes fall back to default construction.
    """
    classes = [
        cls
        for cls in get_subclasses(PureRecommender)
        if cls not in _RECOMMENDERS_EXCLUDED_FROM_AUTOTEST
    ]

    if unknown := set(_RECOMMENDER_STRATEGIES) - set(classes):
        raise ValueError(f"Strategies configured for unknown recommenders: {unknown}")

    return st.one_of(_get_recommender_strategies(classes))
