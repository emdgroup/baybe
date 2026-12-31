"""Base class for all Bayesian recommenders."""

from __future__ import annotations

import gc
from abc import ABC
from typing import TYPE_CHECKING

import narwhals.stable.v2 as nw
from attrs import define, field
from attrs.converters import optional
from attrs.validators import deep_iterable, instance_of
from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT, IntoSeries
from typing_extensions import override

from baybe.acquisition import qLogEI, qLogNEHVI
from baybe.acquisition.base import AcquisitionFunction
from baybe.acquisition.utils import convert_acqf
from baybe.exceptions import IncompatibleAcquisitionFunctionError
from baybe.objectives.base import Objective
from baybe.recommenders.pure.base import PureRecommender
from baybe.searchspace import SearchSpace
from baybe.settings import Settings
from baybe.surrogates import GaussianProcessSurrogate
from baybe.surrogates.base import Surrogate, SurrogateProtocol
from baybe.symmetries.base import Symmetry
from baybe.utils.dataframe import _df_with_backend
from baybe.utils.validation import preprocess_dataframe, validate_object_names

if TYPE_CHECKING:
    from botorch.acquisition import AcquisitionFunction as BoAcquisitionFunction


def _autoreplicate(surrogate: SurrogateProtocol, /) -> SurrogateProtocol:
    """Replicates single-output surrogate models and passes through everything else."""
    if isinstance(surrogate, Surrogate) and not surrogate.supports_multi_output:
        return surrogate.replicate()
    return surrogate


@define
class BayesianRecommender(PureRecommender, ABC):
    """An abstract class for Bayesian Recommenders."""

    _surrogate_model: SurrogateProtocol = field(
        alias="surrogate_model",
        factory=GaussianProcessSurrogate,
        converter=_autoreplicate,
    )
    """The surrogate model."""

    acquisition_function: AcquisitionFunction | None = field(
        default=None, converter=optional(convert_acqf)
    )
    """The acquisition function. When omitted, a default is used."""

    symmetries: tuple[Symmetry, ...] = field(
        factory=tuple,
        converter=tuple,
        validator=deep_iterable(member_validator=instance_of(Symmetry)),
        kw_only=True,
    )
    """Symmetries triggering data augmentation during model fitting.

    For Gaussian process surrogates, symmetries can alternatively be enforced via
    :attr:`baybe.surrogates.gaussian_process.core.GaussianProcessSurrogate.symmetries`.
    """

    # TODO: The objective is currently only required for validating the recommendation
    #   context. Once multi-target support is complete, we might want to refactor
    #   the validation mechanism, e.g. by
    #   * storing only the minimal low-level information required
    #   * switching to a strategy where we catch the BoTorch exceptions
    #   * ...
    _objective: Objective | None = field(default=None, init=False, eq=False)
    """The encountered objective to be optimized."""

    _botorch_acqf = field(default=None, init=False, eq=False)
    """The induced BoTorch acquisition function."""

    @override
    @property
    def supports_partial_measurements(self) -> bool:
        """Whether the configured surrogate supports partial measurements."""
        return self._surrogate_model.supports_partial_measurements

    def _get_acquisition_function(self, objective: Objective) -> AcquisitionFunction:
        """Select the appropriate default acquisition function for the given context."""
        if self.acquisition_function is None:
            return qLogNEHVI() if objective.is_multi_output else qLogEI()
        return self.acquisition_function

    def get_surrogate(
        self,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: IntoDataFrame,
    ) -> SurrogateProtocol:
        """Get the trained surrogate model."""
        # This fit applies internal caching and does not necessarily involve computation
        self._surrogate_model.fit(searchspace, objective, measurements)
        return self._surrogate_model

    def _setup_botorch_acqf(
        self,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: IntoDataFrameT,
        pending_experiments: IntoDataFrameT | None = None,
    ) -> None:
        """Create the acquisition function for the current training data."""  # noqa: E501
        self._objective = objective
        acqf = self._get_acquisition_function(objective)

        if objective.is_multi_output and not acqf.supports_multi_output:
            raise IncompatibleAcquisitionFunctionError(
                f"You attempted to use a single-output acquisition function in a "
                f"{len(objective.targets)}-target multi-output context."
            )

        # Perform data augmentation
        backend = nw.get_native_namespace(measurements)
        for s in self.symmetries:
            measurements_pd = nw.from_native(measurements, eager_only=True).to_pandas()
            augmented = nw.from_native(
                s.augment_measurements(measurements_pd, searchspace), eager_only=True
            )
            measurements = _df_with_backend(augmented, backend).to_native()

        surrogate = self.get_surrogate(searchspace, objective, measurements)
        self._botorch_acqf = acqf.to_botorch(
            surrogate,
            searchspace,
            objective,
            measurements,
            pending_experiments,
        )

    def get_acquisition_function(
        self,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: IntoDataFrameT,
        pending_experiments: IntoDataFrameT | None = None,
    ) -> BoAcquisitionFunction:
        """Get the BoTorch acquisition function for the given recommendation context.

        For details on the method arguments, see :meth:`recommend`.
        """
        self._setup_botorch_acqf(
            searchspace, objective, measurements, pending_experiments
        )
        return self._botorch_acqf

    @override
    def recommend(
        self,
        batch_size: int,
        searchspace: SearchSpace,
        objective: Objective | None = None,
        measurements: IntoDataFrameT | None = None,
        pending_experiments: IntoDataFrameT | None = None,
    ) -> IntoDataFrameT:
        if objective is None:
            raise NotImplementedError(
                f"Recommenders of type '{BayesianRecommender.__name__}' require "
                f"that an objective is specified."
            )

        validate_object_names(searchspace.parameters + objective.targets)

        if (measurements is None) or nw.from_native(
            measurements, eager_only=True
        ).is_empty():
            raise NotImplementedError(
                f"Recommenders of type '{BayesianRecommender.__name__}' do not support "
                f"empty training data."
            )

        measurements = preprocess_dataframe(
            measurements,
            searchspace,
            objective,
            numerical_measurements_must_be_within_tolerance=False,
            allow_partial_measurements=self.supports_partial_measurements,
        )

        if pending_experiments is not None:
            pending_experiments = preprocess_dataframe(
                pending_experiments,
                searchspace,
                numerical_measurements_must_be_within_tolerance=False,
            )

        self._setup_botorch_acqf(
            searchspace, objective, measurements, pending_experiments
        )

        try:
            with Settings(preprocess_dataframes=False):
                return super().recommend(
                    batch_size=batch_size,
                    searchspace=searchspace,
                    objective=objective,
                    measurements=measurements,
                    pending_experiments=pending_experiments,
                )
        except RuntimeError as ex:
            # Search spaces with continuous components are incompatible with surrogates
            # that do not support gradient computation
            if (
                "does not have a grad_fn" in str(ex)
                and not searchspace.continuous.is_empty
            ):
                from baybe.exceptions import IncompatibleSurrogateError
                from baybe.surrogates import GaussianProcessSurrogate

                raise IncompatibleSurrogateError(
                    f"The search space contains continuous parameters, but the applied "
                    f"surrogate of type '{self._surrogate_model.__class__.__name__}' "
                    f"does not support the required gradient computation. Choose a "
                    f"surrogate that supports gradients, e.g. the "
                    f"'{GaussianProcessSurrogate.__name__}'."
                ) from ex
            else:
                raise

    def acquisition_values(
        self,
        candidates: IntoDataFrameT,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: IntoDataFrameT,
        pending_experiments: IntoDataFrameT | None = None,
        acquisition_function: AcquisitionFunction | None = None,
    ) -> IntoSeries:
        """Compute the acquisition values for the given candidates.

        Args:
            candidates: The candidate points in experimental representation.
                For details, see :meth:`baybe.surrogates.base.Surrogate.posterior`.
            searchspace:
                See :meth:`baybe.recommenders.base.RecommenderProtocol.recommend`.
            objective:
                See :meth:`baybe.recommenders.base.RecommenderProtocol.recommend`.
            measurements:
                See :meth:`baybe.recommenders.base.RecommenderProtocol.recommend`.
            pending_experiments:
                See :meth:`baybe.recommenders.base.RecommenderProtocol.recommend`.
            acquisition_function: The acquisition function to be evaluated.
                If not provided, the acquisition function of the recommender is used.

        Returns:
            A series of individual acquisition values, one for each candidate.
        """
        surrogate = self.get_surrogate(searchspace, objective, measurements)
        acqf = acquisition_function or self._get_acquisition_function(objective)
        return acqf.evaluate(
            candidates,
            surrogate,
            searchspace,
            objective,
            measurements,
            pending_experiments,
            jointly=False,
        )

    def joint_acquisition_value(  # noqa: DOC101, DOC103
        self,
        candidates: IntoDataFrameT,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: IntoDataFrameT,
        pending_experiments: IntoDataFrameT | None = None,
        acquisition_function: AcquisitionFunction | None = None,
    ) -> float:
        """Compute the joint acquisition value for the given candidate batch.

        For details on the method arguments, see :meth:`acquisition_values`.

        Returns:
            The joint acquisition value of the batch.
        """
        surrogate = self.get_surrogate(searchspace, objective, measurements)
        acqf = acquisition_function or self._get_acquisition_function(objective)
        return acqf.evaluate(
            candidates,
            surrogate,
            searchspace,
            objective,
            measurements,
            pending_experiments,
            jointly=True,
        )


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
