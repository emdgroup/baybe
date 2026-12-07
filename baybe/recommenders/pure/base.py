"""Base classes for all pure recommenders."""

from __future__ import annotations

import gc
from abc import ABC
from collections.abc import Callable
from typing import Any, ClassVar, NoReturn, cast

import cattrs
import narwhals.stable.v2 as nw
from attrs import define, field
from cattrs.gen import make_dict_unstructure_fn
from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT
from typing_extensions import override

from baybe.exceptions import (
    DataFrameBackendError,
    DeprecationError,
    IncompatibilityError,
    NotEnoughPointsLeftError,
)
from baybe.objectives.base import Objective
from baybe.recommenders.base import RecommenderProtocol
from baybe.searchspace import SearchSpace
from baybe.searchspace.continuous import SubspaceContinuous
from baybe.searchspace.core import SearchSpaceType
from baybe.searchspace.discrete import SubspaceDiscrete
from baybe.serialization.core import add_type, converter
from baybe.settings import Settings
from baybe.utils.boolean import is_abstract
from baybe.utils.dataframe import _infer_backend
from baybe.utils.validation import preprocess_dataframe, validate_object_names

_DEPRECATION_ERROR_MESSAGE = (
    "The attribute '{}' is no longer available for recommenders. "
    "All 'allow_*' flags are now handled by `baybe.campaign.Campaign`."
)


# TODO: Slots are currently disabled since they also block the monkeypatching necessary
#   to use `register_hooks`. Probably, we need to update our documentation and
#   explain how to work around that before we re-enable slots.
@define(slots=False)
class PureRecommender(ABC, RecommenderProtocol):
    """Abstract base class for all pure recommenders."""

    compatibility: ClassVar[SearchSpaceType]
    """Class variable reflecting the search space compatibility."""

    supports_discrete_subset_generating_constraints: ClassVar[bool] = False
    """Class variable indicating whether the recommender supports discrete
    subset-generating constraints."""

    _deprecated_allow_repeated_recommendations: bool = field(
        alias="allow_repeated_recommendations",
        default=None,  # pyrefly: ignore[bad-assignment]
        kw_only=True,
    )
    "Deprecated! Now handled by :class:`baybe.campaign.Campaign`."

    _deprecated_allow_recommending_already_measured: bool = field(
        alias="allow_recommending_already_measured",
        default=None,  # pyrefly: ignore[bad-assignment]
        kw_only=True,
    )
    "Deprecated! Now handled by :class:`baybe.campaign.Campaign`."

    _deprecated_allow_recommending_pending_experiments: bool = field(
        alias="allow_recommending_pending_experiments",
        default=None,  # pyrefly: ignore[bad-assignment]
        kw_only=True,
    )
    "Deprecated! Now handled by :class:`baybe.campaign.Campaign`."

    def __attrs_post_init__(self) -> None:
        if (
            self._deprecated_allow_repeated_recommendations is not None
            or self._deprecated_allow_recommending_already_measured is not None
            or self._deprecated_allow_recommending_pending_experiments is not None
        ):
            raise DeprecationError(
                "Passing 'allow_*' flags to recommenders is no longer supported. "
                "These are now handled by `baybe.campaign.Campaign`. "
                "(Note: 'allow_repeated_recommendations' has been renamed to "
                "'allow_recommending_already_recommended'.)"
            )

    @property
    def allow_repeated_recommendations(self) -> NoReturn:
        """Deprecated!"""
        raise DeprecationError(
            _DEPRECATION_ERROR_MESSAGE.format("allow_repeated_recommendations")
        )

    @property
    def allow_recommending_already_measured(self) -> NoReturn:
        """Deprecated!"""
        raise DeprecationError(
            _DEPRECATION_ERROR_MESSAGE.format("allow_recommending_already_measured")
        )

    @property
    def allow_recommending_pending_experiments(self) -> NoReturn:
        """Deprecated!"""
        raise DeprecationError(
            _DEPRECATION_ERROR_MESSAGE.format("allow_recommending_pending_experiments")
        )

    @override
    def recommend(
        self,
        batch_size: int,
        searchspace: SearchSpace,
        objective: Objective | None = None,
        measurements: IntoDataFrameT | None = None,
        pending_experiments: IntoDataFrameT | None = None,
    ) -> IntoDataFrameT:
        if objective is not None:
            validate_object_names(searchspace.parameters + objective.targets)

        backend = _infer_backend(measurements, pending_experiments)

        if measurements is not None:
            measurements = preprocess_dataframe(
                measurements,
                searchspace,
                objective,
                numerical_measurements_must_be_within_tolerance=False,
            )

        if pending_experiments is not None:
            pending_experiments = preprocess_dataframe(
                pending_experiments,
                searchspace,
                numerical_measurements_must_be_within_tolerance=False,
            )

        with Settings(default_dataframe_backend=backend):
            if searchspace.type is SearchSpaceType.CONTINUOUS:
                rec = self._recommend_continuous(searchspace.continuous, batch_size)
            else:
                rec = self._recommend_with_discrete_parts(searchspace, batch_size)

        # Assert that the expected backend is used, which cannot be guaranteed using
        # static type checking but is implicitly controlled by the runtime settings
        actual = nw.Implementation.from_backend(nw.get_native_namespace(rec))
        expected = nw.Implementation.from_backend(backend)
        if actual != expected:
            raise DataFrameBackendError(
                f"The generated recommendations dataframe uses backend '{actual}' "
                f"but backend '{expected}' was expected."
            )

        # For pandas-backed results, assert that the dataframe has a default index
        if actual is nw.Implementation.PANDAS:
            import pandas as pd

            assert isinstance(rec, pd.DataFrame) and rec.index.equals(
                pd.RangeIndex(len(rec))
            ), (
                f"The generated recommendations dataframe has a non-default pandas "
                f"index. Ensure '{self.__class__.__name__}' calls "
                f"'{nw.maybe_reset_index.__name__}' before returning."
            )

        return cast(IntoDataFrameT, rec)

    def _recommend_discrete(
        self,
        subspace_discrete: SubspaceDiscrete,
        batch_size: int,
    ) -> IntoDataFrame:
        """Generate recommendations from a discrete search space.

        Args:
            subspace_discrete: The discrete subspace from which to generate
                recommendations.
            batch_size: The size of the recommendation batch.

        Raises:
            NotImplementedError: If the function is not implemented by the child class.

        Returns:
            A dataframe containing the recommendations as a subset of rows from the
            provided experimental representation.
        """
        # If this method is not implemented by a child class, try to resort to hybrid
        # recommendation (with an empty subspace) instead.
        try:
            return self._recommend_hybrid(
                searchspace=SearchSpace(discrete=subspace_discrete),
                batch_size=batch_size,
            )
        except NotImplementedError as exc:
            raise NotImplementedError(
                """Hybrid recommendation could not be used as fallback when trying to
                optimize a discrete space.
                This is probably due to your search space and recommender not being
                compatible.
                If you operate in discrete search spaces,
                ensure that you either use a discrete or a hybrid recommender."""
            ) from exc

    def _recommend_continuous(
        self,
        subspace_continuous: SubspaceContinuous,
        batch_size: int,
    ) -> IntoDataFrame:
        """Generate recommendations from a continuous search space.

        Args:
            subspace_continuous: The continuous subspace from which to generate
                recommendations.
            batch_size: The size of the recommendation batch.

        Raises:
            NotImplementedError: If the function is not implemented by the child class.

        Returns:
            A dataframe containing the recommendations as individual rows.
        """
        # If this method is not implemented by a child class, try to resort to hybrid
        # recommendation (with an empty subspace) instead.
        try:
            return self._recommend_hybrid(
                searchspace=SearchSpace(continuous=subspace_continuous),
                batch_size=batch_size,
            )
        except NotImplementedError as exc:
            raise NotImplementedError(
                """Hybrid recommendation could not be used as fallback when trying to
                optimize a continuous space.
                This is probably due to your search space and recommender not being
                compatible.
                If you operate in continuous search spaces,
                ensure that you either use a continuous or a hybrid recommender."""
            ) from exc

    def _recommend_hybrid(
        self,
        searchspace: SearchSpace,
        batch_size: int,
    ) -> IntoDataFrame:
        """Generate recommendations from a hybrid search space.

        If the recommender does not implement additional functions for discrete and
        continuous search spaces, this method is used as a fallback for those spaces
        as well.

        Args:
            searchspace: The hybrid search space from which to generate
                recommendations.
            batch_size: The size of the recommendation batch.

        Raises:
            NotImplementedError: If the function is not implemented by the child class.

        Returns:
            A dataframe containing the recommendations as individual rows.
        """
        raise NotImplementedError(
            f"A hybrid search space was provided, but the used recommender "
            f"'{self.__class__.__name__}' does not implement hybrid recommendation."
        )

    def _recommend_with_discrete_parts(
        self,
        searchspace: SearchSpace,
        batch_size: int,
    ) -> IntoDataFrame:
        """Obtain recommendations in search spaces with a discrete part.

        Convenience helper which sequentially performs the following tasks: get discrete
        candidates, generate recommendations, update metadata.

        Args:
            searchspace: The search space from which to generate recommendations.
            batch_size: The size of the recommendation batch.

        Returns:
            A dataframe containing the recommendations as individual rows.

        Raises:
            NotEnoughPointsLeftError: If there are fewer points left for potential
                recommendation than requested.
        """
        is_hybrid_space = searchspace.type is SearchSpaceType.HYBRID

        # Check discrete subset-generating constraint support
        if (
            searchspace.discrete._has_subset_structure
            and not self.supports_discrete_subset_generating_constraints
        ):
            constraint_types = {
                type(c).__name__ for c in searchspace.discrete.batch_constraints
            }
            raise IncompatibilityError(
                f"'{self.__class__.__name__}' does not support discrete "
                f"subset-generating constraints. The search space contains: "
                f"{constraint_types}."
            )

        # TODO: Introduce new flag to recommend batches larger than the search space

        # Check if enough candidates are left
        # TODO [15917]: This check is not perfectly correct.
        min_n_candidates = 1 if is_hybrid_space else batch_size
        if (
            searchspace.discrete._get_candidates().select(nw.len()).collect().item()
            < min_n_candidates
        ):
            raise NotEnoughPointsLeftError(
                f"Using the current settings, there are fewer than {min_n_candidates} "
                f"possible data points left to recommend."
            )

        # Get recommendations
        if is_hybrid_space:
            rec = self._recommend_hybrid(searchspace, batch_size)
        else:
            rec = self._recommend_discrete(searchspace.discrete, batch_size)

        # Return recommendations
        return rec


@converter.register_unstructure_hook_factory(lambda x: issubclass(x, PureRecommender))
def _(cls: type[PureRecommender]) -> Callable[[PureRecommender], dict[str, Any]]:
    """Deprecation mechanism for allow_* flags."""  # noqa: D401

    def drop_deprecated_flags(obj: PureRecommender, /) -> dict[str, Any]:
        fn = make_dict_unstructure_fn(
            cls,
            converter,
            _deprecated_allow_repeated_recommendations=cattrs.override(omit=True),
            _deprecated_allow_recommending_already_measured=cattrs.override(omit=True),
            _deprecated_allow_recommending_pending_experiments=cattrs.override(
                omit=True
            ),
        )
        if is_abstract(cls):
            fn = add_type(fn)
        return fn(obj)

    return drop_deprecated_flags


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
