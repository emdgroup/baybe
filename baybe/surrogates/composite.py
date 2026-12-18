"""Composite surrogate models."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Generic, Protocol, Self, TypeVar

import narwhals.stable.v2 as nw
from attrs import define, field
from typing_extensions import override

from baybe.exceptions import IncompatibleSurrogateError, IncompleteMeasurementsError
from baybe.objectives.base import Objective
from baybe.searchspace.core import SearchSpace
from baybe.serialization import converter
from baybe.serialization.core import _TYPE_FIELD, add_type
from baybe.serialization.mixin import SerialMixin
from baybe.surrogates.base import PosteriorStatistic, SurrogateProtocol
from baybe.utils.basic import is_all_instance

if TYPE_CHECKING:
    from botorch.models.model import ModelList
    from botorch.posteriors import PosteriorList
    from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT
    from torch import Tensor

_T = TypeVar("_T")


class _SurrogateGetter(Protocol):
    """An index-based mapping from strings to surrogates."""

    def __getitem__(self, key: str, /) -> SurrogateProtocol: ...


@define
class _ReplicationMapping(Generic[_T]):
    """A wrapper class providing copies of a given template object via indexing access.

    Essentially a serializable version of ``defaultdict(lambda: deepcopy(template))``.
    """

    template: _T = field()
    """The template object to be copied upon indexing access."""

    _data: dict[Any, _T] = field(init=False, factory=dict, eq=False)
    """An internal storage keeping track of already requested copies."""

    def __getitem__(self, key: str, /) -> _T:
        """Create a new object copy upon first access."""
        if key not in self._data:
            self._data[key] = deepcopy(self.template)
        return self._data[key]


@define
class CompositeSurrogate(SerialMixin, SurrogateProtocol):
    """A class for composing multi-target surrogates from single-target surrogates."""

    # IMPROVE: Currently, the class is implemented in the most vanilla way, using only
    #   BayBE's existing interfaces. There are several ways how it can be
    #   further optimized by integrating it more directly with the underlying gpytorch
    #   models. However, this probably requires some additional code adaptations to
    #   achieve a full integration. Some future directions:
    #   * Instead of fitting the models sequentially, a parallel optimization can
    #     be done via `SumMarginalLogLikelihood`. However, a full integration would
    #     also require supporting different fitting routines (e.g. LOO)
    #   * The manual construction of the `PosteriorList` can be avoided when
    #     the posterior computation is triggered directly on the `ModelList`. However,
    #     this requires a clean integration of the necessary pre-processing steps
    #     (transformation to computational representation + scaling)
    #   * There is currently a lot of redundancy because each of the surrogates
    #     internally stores a references to the fitting context (e.g. search space,
    #     objective, ...)

    surrogates: _SurrogateGetter = field()
    """An index-based mapping from target names to single-target surrogates."""

    _modeled_quantity_names: tuple[str, ...] | None = field(
        init=False, default=None, eq=False
    )
    """The names of the quantities modeled by the surrogate outputs."""

    def __getitem__(self, key: str, /) -> SurrogateProtocol:
        """Access the surrogate for a specific quantity by its name."""
        return self.surrogates[key]

    @classmethod
    def from_replication(cls, surrogate: SurrogateProtocol) -> Self:
        """Replicate a given single-target surrogate logic for multiple targets."""
        return cls(_ReplicationMapping(surrogate))

    @property
    def _surrogates_flat(self) -> tuple[SurrogateProtocol, ...]:
        """The surrogates ordered according to the targets of the modeled objective."""
        assert self._modeled_quantity_names is not None
        return tuple(self.surrogates[t] for t in self._modeled_quantity_names)

    @override
    def fit(
        self,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: IntoDataFrame,
    ) -> None:
        # Validate all modeled quantities before any (potentially expensive) fitting
        training_data = objective._handle_missing_values(measurements)
        quantities_to_targets = objective._model_quantities_to_target_names
        empty = [
            name
            for name, data in training_data.items()
            if nw.from_native(data, eager_only=True).is_empty()
        ]
        if empty:
            affected = [t for name in empty for t in quantities_to_targets[name]]

            # Targets without any values are the actual cause. If there are none,
            # the missing values are scattered across the targets of a quantity.
            # NOTE: Missing values are identified on pandas level, consistent with
            #   the logic of `Objective._handle_missing_values`.
            measurements_pd = nw.from_native(measurements, eager_only=True).to_pandas()
            unmeasured = [t for t in affected if measurements_pd[t].isna().all()]

            # Targets entering the same model are only usable if measured jointly
            if any(len(quantities_to_targets[name]) > 1 for name in empty):
                hint = (
                    "Targets that are modeled jointly require at least one "
                    "measurement in which all of them have values."
                )
            else:
                hint = "Each of these targets requires at least one measurement."

            raise IncompleteMeasurementsError(
                f"No usable measurements are available for the targets "
                f"{unmeasured or affected}. {hint}"
            )

        for name, data in training_data.items():
            data_nw = nw.from_native(data, eager_only=True)
            targets_pre_transformed = objective._pre_transform(
                data_nw.select([t.name for t in objective.targets])
            )
            pre_transformed: nw.DataFrame = nw.concat(
                [
                    data_nw.select(searchspace.parameter_names),
                    nw.from_native(targets_pre_transformed, eager_only=True),
                ],
                how="horizontal",
            )
            quantity = next(x for x in objective._modeled_quantities if x.name == name)
            self.surrogates[name].fit(
                searchspace,
                quantity.to_objective(),
                pre_transformed.to_native(),
            )

        self._modeled_quantity_names = objective._modeled_quantity_names

    @override
    def to_botorch(self) -> ModelList:
        from botorch.models import ModelList
        from botorch.models.gpytorch import GPyTorchModel
        from botorch.models.model_list_gp_regression import ModelListGP

        models = [s.to_botorch() for s in self._surrogates_flat]
        if is_all_instance(models, GPyTorchModel):
            return ModelListGP(*models)
        return ModelList(*models)

    def posterior(self, candidates: IntoDataFrame, joint: bool = True) -> PosteriorList:
        """Compute the posterior for candidates in experimental representation.

        The (independent joint) posterior is represented as a collection of individual
        posterior models computed per target of the involved objective.
        For details, see :meth:`baybe.surrogates.base.Surrogate.posterior`.
        """
        if not all(hasattr(s, "posterior") for s in self._surrogates_flat):
            raise IncompatibleSurrogateError(
                f"'{self.__class__.__name__}' can only compute a posterior in "
                f"experimental representation if all involved surrogates offer "
                f"posteriors in experimental representation."
            )

        from botorch.posteriors import PosteriorList

        # TODO[typing]: a `has_all_attrs` typeguard similar to `is_all_instance` would
        #   be handy here but unclear if this is doable with the current typing system
        posteriors = [
            s.posterior(candidates, joint=joint)  # type: ignore[attr-defined]
            for s in self._surrogates_flat
        ]
        return PosteriorList(*posteriors)

    def _posterior_comp(self, candidates_comp: Tensor, /) -> PosteriorList:
        """Compute the posterior for candidates in computational representation.

        The (independent joint) posterior is represented as a collection of individual
        posterior models computed per target of the involved objective.
        For details, see :meth:`baybe.surrogates.base.Surrogate._posterior_comp`.
        """
        if not all(hasattr(s, "_posterior_comp") for s in self._surrogates_flat):
            raise IncompatibleSurrogateError(
                f"'{self.__class__.__name__}' can only compute a posterior in "
                f"computational representation if all involved surrogates offer "
                f"posteriors in computational representation."
            )

        from botorch.posteriors import PosteriorList

        # TODO[typing]: a `has_all_attrs` typeguard similar to `is_all_instance` would
        #   be handy here but unclear if this is doable with the current typing system
        posteriors = [s._posterior_comp(candidates_comp) for s in self._surrogates_flat]  # type: ignore[attr-defined]
        return PosteriorList(*posteriors)

    def posterior_stats(
        self,
        candidates: IntoDataFrameT,
        stats: Sequence[PosteriorStatistic] = ("mean", "std"),
    ) -> IntoDataFrameT:
        """See :meth:`baybe.surrogates.base.Surrogate.posterior_stats`."""
        if not all(hasattr(s, "posterior_stats") for s in self._surrogates_flat):
            raise IncompatibleSurrogateError(
                "Posterior statistics can only be computed if all involved surrogates "
                "offer this computation."
            )

        dfs = [
            nw.from_native(s.posterior_stats(candidates, stats), eager_only=True)  # type: ignore[attr-defined]
            for s in self._surrogates_flat
        ]

        return nw.concat(dfs, how="horizontal").to_native()


def _get_surrogate_getter_type(type: str) -> type[_SurrogateGetter]:
    """Retrieve the concrete {class}`SurrogateGetter` type from its serialized name."""
    if type == _ReplicationMapping.__name__:
        return _ReplicationMapping[SurrogateProtocol]
    elif type == "dict":
        return dict[str, SurrogateProtocol]
    else:
        raise NotImplementedError(
            f"No implementation of '{_SurrogateGetter.__name__}' found for '{type}'."
        )


def _structure_surrogate_getter(obj: dict, _) -> _SurrogateGetter:
    """Structure into the specified type."""
    container_type = _get_surrogate_getter_type(obj.pop(_TYPE_FIELD))
    return converter.structure(obj, container_type)


@add_type
def _unstructure_surrogate_getter(obj: _SurrogateGetter) -> dict:
    """Unstructure as the concrete type."""
    container_type = _get_surrogate_getter_type(type(obj).__name__)
    return converter.unstructure(obj, unstructure_as=container_type)


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()


converter.register_structure_hook_func(
    lambda t: t is _SurrogateGetter, _structure_surrogate_getter
)
converter.register_unstructure_hook_func(
    lambda t: t is _SurrogateGetter, _unstructure_surrogate_getter
)
