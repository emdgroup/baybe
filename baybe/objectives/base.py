"""Base classes for all objectives."""

from __future__ import annotations

import gc
import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Literal, overload

import narwhals.stable.v2 as nw
import pandas as pd
from attrs import define, field

from baybe.serialization.mixin import SerialMixin
from baybe.targets.base import Target
from baybe.targets.numerical import NumericalTarget
from baybe.utils.basic import is_all_instance
from baybe.utils.dataframe import (
    _copy_index,
    _df_with_backend,
    get_transform_objects,
    to_tensor,
)
from baybe.utils.dataframe import (
    handle_missing_values as df_handle_missing_values,
)
from baybe.utils.metadata import Metadata, to_metadata
from baybe.utils.validation import validate_target_input

if TYPE_CHECKING:
    import polars as pl
    from botorch.acquisition.objective import MCAcquisitionObjective, PosteriorTransform
    from narwhals.stable.v2.typing import IntoDataFrameT, IntoSeries


# TODO: Reactive slots in all classes once cached_property is supported:
#   https://github.com/python-attrs/attrs/issues/164


@define(frozen=True, slots=False)
class Objective(ABC, SerialMixin):
    """Abstract base class for all objectives."""

    is_multi_output: ClassVar[bool]
    """Class variable indicating if the objective produces multiple outputs."""

    metadata: Metadata = field(
        factory=Metadata,
        converter=lambda x: to_metadata(x, Metadata),
        kw_only=True,
    )
    """Optional metadata containing description and other information."""

    @property
    def description(self) -> str | None:
        """The description of the objective."""
        return self.metadata.description

    @property
    @abstractmethod
    def targets(self) -> tuple[Target, ...]:
        """The targets included in the objective."""

    @property
    def _modeled_quantities(self) -> tuple[Target, ...]:
        """The quantities modeled by this objective."""
        return self.targets

    @property
    def _modeled_quantity_names(self) -> tuple[str, ...]:
        """The names of the quantities returned by the pre-transformation."""
        return tuple(t.name for t in self._modeled_quantities)

    @property
    def _model_quantities_to_target_names(self) -> dict[str, list[str]]:
        """The mapping from modeled quantity names to names of the required targets."""
        return {mq.name: [mq.name] for mq in self._modeled_quantities}

    @property
    def _n_models(self) -> int:
        """The number of models used in the objective.

        Corresponds to the number of dimensions after the pre-transformation.
        """
        return len(self._modeled_quantities)

    @property
    def _is_multi_model(self) -> bool:
        """Check if the objective relies on multiple surrogate models."""
        return self._n_models > 1

    @property
    @abstractmethod
    def output_names(self) -> tuple[str, ...]:
        """The names of the outputs of the objective."""

    @property
    def n_outputs(self) -> int:
        """The number of outputs of the objective."""
        return len(self.output_names)

    @property
    @abstractmethod
    def supports_partial_measurements(self) -> bool:
        """Boolean indicating if the objective accepts partial target measurements."""

    @property
    def _oriented_targets(self) -> tuple[Target, ...]:
        """The targets with optional negation transformation for minimization."""
        return tuple(
            t.negate() if isinstance(t, NumericalTarget) and t.minimize else t
            for t in self.targets
        )

    @property
    def _full_transformation(self) -> MCAcquisitionObjective:
        """The end-to-end transformation applied, from targets to objective values."""
        return self.to_botorch()

    def _handle_missing_values(
        self, measurements: IntoDataFrameT
    ) -> dict[str, IntoDataFrameT]:
        """Handle missing values in the given measurements for each modeled quantity.

        Args:
            measurements: Data potentially containing missing values.

        Returns:
            A dictionary with one dataframe for each modeled quantity.
        """
        # TODO: The logic should be reworked. Currently, the returned dataframes contain
        #    all original columns, even those not related to the modeled quantities.
        measurements_nw = nw.from_native(measurements, eager_only=True)
        measurements_pd = measurements_nw.to_pandas()
        cleaned: dict[str, IntoDataFrameT] = {}
        for quantity, target_names in self._model_quantities_to_target_names.items():
            data_pd = df_handle_missing_values(measurements_pd, target_names, drop=True)
            cleaned[quantity] = _df_with_backend(
                nw.from_native(data_pd, eager_only=True), measurements_nw.implementation
            ).to_native()

        return cleaned

    def to_botorch(self) -> MCAcquisitionObjective:
        """Convert to BoTorch objective."""
        if not is_all_instance(targets := self._oriented_targets, NumericalTarget):
            raise NotImplementedError(
                "Conversion to BoTorch is only supported for numerical targets."
            )

        import torch
        from botorch.acquisition.multi_objective.objective import (
            GenericMCMultiOutputObjective,
        )

        return GenericMCMultiOutputObjective(
            lambda samples, X: torch.stack(
                [
                    t.transformation.to_botorch_objective()(samples[..., i])
                    for i, t in enumerate(targets)
                ],
                dim=-1,
            )
        )

    @abstractmethod
    def to_botorch_posterior_transform(self) -> PosteriorTransform:
        """Convert to BoTorch posterior transform, if possible.

        A representation as posterior transformation is only possible if Gaussianity
        is preserved by the involved operations, that is, when all targets are
        inherently numerical and their assigned transformations are affine.
        """

    def _pre_transform(
        self,
        df: IntoDataFrameT,
        /,
        *,
        allow_missing: bool = False,
        allow_extra: bool = False,
    ) -> IntoDataFrameT:
        """Pre-transform the target values prior to predictive modeling.

        For details on the method arguments, see :meth:`transform`.
        """
        # By default, we just pipe through the unmodified target values
        targets = get_transform_objects(
            df, self.targets, allow_missing=allow_missing, allow_extra=allow_extra
        )
        return (
            nw.from_native(df, eager_only=True)
            .select([t.name for t in targets])
            .to_native()
        )

    def transform(
        self,
        df: IntoDataFrameT | None = None,
        /,
        *,
        allow_missing: bool = False,
        allow_extra: bool | None = None,
        data: pd.DataFrame | None = None,
    ) -> IntoDataFrameT:
        """Evaluate the objective on the target columns of the given dataframe.

        Args:
            df: The dataframe to be transformed. The allowed columns of the dataframe
                are dictated by the ``allow_missing`` and ``allow_extra`` flags.
            allow_missing: If ``False``, each target of the objective must have
                exactly one corresponding column in the given dataframe. If ``True``,
                the dataframe may contain only a subset of target columns.
            allow_extra: If ``False``, each column present in the dataframe must
                correspond to exactly one target of the objective. If ``True``, the
                dataframe may contain additional non-target-related columns, which
                will be ignored.
                The ``None`` default value is for temporary backward compatibility only
                and will be removed in a future version.
            data: Ignore! For backward compatibility only.

        Raises:
            ValueError: If dataframes are passed to both ``df`` and ``data``.

        Returns:
            A dataframe containing the objective values for the given input dataframe.
        """
        # >>>>>>>>>> Deprecation
        if not ((df is None) ^ (data is None)):
            raise ValueError(
                "Provide the dataframe to be transformed as first positional argument."
            )

        if data is not None:
            df = data  # type: ignore[assignment]
            warnings.warn(
                "Providing the dataframe via the `data` argument is deprecated and "
                "will be removed in a future version. Please pass your dataframe "
                "as positional argument instead.",
                DeprecationWarning,
            )

        assert df is not None

        nw_df = nw.from_native(df, eager_only=True)

        if allow_extra is None:
            allow_extra = True
            if set(nw_df.columns) - {p.name for p in self.targets}:
                warnings.warn(
                    "For backward compatibility, the new `allow_extra` flag is set "
                    "to `True` when left unspecified. However, this behavior will be "
                    "changed in a future version. If you want to invoke the old "
                    "behavior, please explicitly set `allow_extra=True`.",
                    DeprecationWarning,
                )
        # <<<<<<<<<< Deprecation
        targets = get_transform_objects(
            nw_df,
            self._oriented_targets,  # <-- important to use oriented version
            allow_missing=allow_missing,
            allow_extra=allow_extra,
        )

        import torch

        with torch.no_grad():
            transformed = self._full_transformation(
                to_tensor(nw_df.select([t.name for t in targets]))
            )

        out = nw.from_numpy(
            # For 1-D transforms, we explicitly reshape to 2-D to please nw.from_numpy
            transformed.numpy().reshape(-1, len(self.output_names)),
            schema=self.output_names,
            backend=nw.get_native_namespace(nw_df),
        )

        return _copy_index(out, nw_df).to_native()

    @overload
    def identify_non_dominated_configurations(
        self,
        configurations: pd.DataFrame,
        /,
        *,
        handle_missing_targets: Literal["optimistic", "pessimistic"] = "optimistic",
    ) -> pd.Series: ...

    @overload
    def identify_non_dominated_configurations(
        self,
        configurations: pl.DataFrame,
        /,
        *,
        handle_missing_targets: Literal["optimistic", "pessimistic"] = "optimistic",
    ) -> pl.Series: ...

    def identify_non_dominated_configurations(
        self,
        configurations: IntoDataFrameT,
        /,
        *,
        handle_missing_targets: Literal["optimistic", "pessimistic"] = "optimistic",
    ) -> IntoSeries:
        """Create a Boolean mask indicating non-dominated target configurations.

        In case of duplicated non-dominated points, all duplicates are marked as
        non-dominated.

        Note:
            Non-dominated configurations can be computed for any objective type, not
            just for :class:`~baybe.objectives.pareto.ParetoObjective`.
            For more details, have a look at the corresponding
            :ref:`user guide section <components/objectives:Identifying Non-Dominated
            Configurations>`.

        Args:
            configurations: The target configurations for which the non-dominated subset
                is identified.
            handle_missing_targets: The strategy for handling configurations whose
                objective values cannot be fully computed because of missing target
                values:

                * ``"optimistic"``: Incomplete configurations are judged by their
                  available objective values only, i.e. they are considered
                  non-dominated unless another configuration is at least as good in
                  all of these values and strictly better in at least one.
                  Incomplete configurations never dominate complete ones, and
                  configurations without any objective value are always dominated.
                * ``"pessimistic"``: Incomplete configurations are always considered
                  dominated and are ignored when assessing the other configurations.

        Raises:
            ValueError: If an unknown strategy for handling missing targets is given.

        Returns:
            A Boolean series indicating which configurations are non-dominated.
        """
        import torch
        from botorch.utils.multi_objective.pareto import is_non_dominated

        if handle_missing_targets not in (options := ("optimistic", "pessimistic")):
            raise ValueError(
                f"Unknown strategy '{handle_missing_targets}' for handling missing "
                f"targets. Available options: {options}."
            )

        nw_df = nw.from_native(configurations, eager_only=True)
        validate_target_input(nw_df.to_pandas(), self.targets)

        values = to_tensor(self.transform(configurations, allow_extra=True))

        # NOTE: Missing values must not enter the BoTorch call, see
        #   https://github.com/meta-pytorch/botorch/issues/3565
        available = ~values.isnan()
        values = values.where(available, -torch.inf)
        if handle_missing_targets == "pessimistic":
            available &= available.all(dim=-1, keepdim=True)

        non_dominated = torch.zeros(len(values), dtype=torch.bool)
        # Each group of configurations with the same available objective values is
        # assessed on these values only, with missing values of other configurations
        # counting as worst possible (since all values are to be maximized)
        for pattern in available[available.any(dim=-1)].unique(dim=0):
            rows = (available == pattern).all(dim=-1)
            mask = is_non_dominated(values[:, pattern], deduplicate=False)
            non_dominated[rows] = mask[rows]

        backend = nw.get_native_namespace(nw_df)
        return _copy_index(
            nw.Series.from_numpy(
                "is_non_dominated", non_dominated.numpy(), backend=backend
            ),
            nw_df,
        ).to_native()


def to_objective(x: Target | Objective, /) -> Objective:
    """Convert a target into an objective (with objective passthrough)."""
    return x if isinstance(x, Objective) else x.to_objective()


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
