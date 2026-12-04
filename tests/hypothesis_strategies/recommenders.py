"""Hypothesis strategies for recommenders."""

from collections.abc import Collection, Sequence

import hypothesis.strategies as st

from baybe._llm.query import RESERVED_LITELLM_KEYS
from baybe.recommenders.naive import NaiveHybridSpaceRecommender
from baybe.recommenders.pure.base import PureRecommender
from baybe.recommenders.pure.bayesian.base import BayesianRecommender
from baybe.recommenders.pure.bayesian.botorch import BotorchRecommender
from baybe.recommenders.pure.llm.llm import LLMRecommender
from baybe.recommenders.pure.nonpredictive.base import NonPredictiveRecommender
from baybe.recommenders.pure.tfpr import TFPRRecommender
from baybe.utils.basic import get_subclasses
from baybe.utils.sampling_algorithms import DiscreteSamplingMethod
from tests.hypothesis_strategies.acquisition import acquisition_functions
from tests.hypothesis_strategies.basic import finite_floats
from tests.hypothesis_strategies.surrogates import gaussian_process_surrogates
from tests.hypothesis_strategies.symmetries import symmetries
from tests.hypothesis_strategies.targets import target_names as target_name_strategy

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


@st.composite
def tfpr_recommenders(draw: st.DrawFn, target_names: Sequence[str] | None = None):
    """Generate :class:`baybe.recommenders.pure.tfpr.TFPRRecommender`.

    Args:
        draw: Hypothesis draw object.
        target_names: Optional names of the targets for which the private ranking
            settings are drawn. If ``None``, the target names are drawn.

    Returns:
        The drawn recommender.
    """
    if target_names is None:
        target_names = draw(st.lists(target_name_strategy, min_size=2, unique=True))
    recommender = TFPRRecommender(
        optimism_lambda=draw(finite_floats(min_value=0.0, max_value=10.0)),
        top_fraction=draw(
            st.none() | finite_floats(min_value=0.0, max_value=1.0, exclude_min=True)
        ),
        dominance_threshold=draw(
            finite_floats(min_value=0.5, max_value=1.0, exclude_max=True)
        ),
    )
    weights = {n: finite_floats(min_value=0.0, max_value=10.0) for n in target_names}
    tolerances = {n: finite_floats(min_value=0.0, max_value=1.0) for n in target_names}
    recommender._weights = draw(
        st.none() | st.fixed_dictionaries(weights).filter(lambda dct: any(dct.values()))
    )
    recommender._tolerances = draw(st.none() | st.fixed_dictionaries(tolerances))
    return recommender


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


_RECOMMENDERS_EXCLUDED_FROM_AUTOTEST = {LLMRecommender}
"""Recommenders excluded from automatic class discovery."""

_RECOMMENDER_STRATEGIES = {
    BotorchRecommender: botorch_recommenders,
    NaiveHybridSpaceRecommender: naive_hybrid_recommenders,
}
"""Strategies for recommenders with non-trivial configurations.

The insertion order is significant: ``st.one_of`` shrinks towards the first strategy.
"""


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
