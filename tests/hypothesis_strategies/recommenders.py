"""Hypothesis strategies for recommenders."""

import hypothesis.strategies as st

from baybe._llm.query import RESERVED_LITELLM_KEYS
from baybe.recommenders.naive import NaiveHybridSpaceRecommender
from baybe.recommenders.pure.bayesian.botorch import BotorchRecommender
from baybe.recommenders.pure.llm.llm import LLMRecommender
from baybe.recommenders.pure.nonpredictive.clustering import (
    GaussianMixtureClusteringRecommender,
    KMeansClusteringRecommender,
    PAMClusteringRecommender,
)
from baybe.recommenders.pure.nonpredictive.sampling import (
    FPSRecommender,
    RandomRecommender,
)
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


def pure_recommenders():
    """A strategy generating pure recommenders with varied configurations.

    ``LLMRecommender`` is excluded because it requires optional dependencies and is
    covered by its own dedicated strategy, :func:`llm_recommenders`.
    """
    clustering_recommenders = st.one_of(
        st.builds(GaussianMixtureClusteringRecommender),
        st.builds(KMeansClusteringRecommender),
        st.builds(PAMClusteringRecommender),
    )
    nested_recommender = st.one_of(
        st.builds(RandomRecommender),
        st.builds(FPSRecommender),
        clustering_recommenders,
        botorch_recommenders(),
    )
    return st.one_of(
        st.builds(RandomRecommender),
        st.builds(FPSRecommender),
        clustering_recommenders,
        botorch_recommenders(),
        st.builds(
            NaiveHybridSpaceRecommender,
            disc_recommender=nested_recommender,
            cont_recommender=botorch_recommenders(),
        ),
    )
