"""Base class for symmetries."""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import narwhals.stable.v2 as nw
import pandas as pd
from attrs import define

from baybe.exceptions import IncompatibleSearchSpaceError
from baybe.serialization import SerialMixin
from baybe.utils.dataframe import _df_with_backend

if TYPE_CHECKING:
    from narwhals.stable.v2.typing import IntoDataFrameT

    from baybe.searchspace import SearchSpace


@define(frozen=True)
class Symmetry(SerialMixin, ABC):
    """Abstract base class for symmetries.

    A ``Symmetry`` is a concept that can be used to configure the modeling process in
    the presence of invariances, either via data augmentation (see
    :attr:`baybe.recommenders.pure.bayesian.base.BayesianRecommender.symmetries`) or
    via invariant kernels (see
    :attr:`baybe.surrogates.gaussian_process.core.GaussianProcessSurrogate.symmetries`).
    """

    @property
    @abstractmethod
    def parameter_names(self) -> tuple[str, ...]:
        """The names of the parameters affected by the symmetry."""

    def summary(self) -> dict:
        """Return a custom summarization of the symmetry."""
        return dict(
            Type=self.__class__.__name__,
            Affected_Parameters=self.parameter_names,
        )

    def augment_measurements(
        self,
        measurements: IntoDataFrameT,
        searchspace: SearchSpace,
    ) -> IntoDataFrameT:
        """Augment the given measurements according to the symmetry.

        Args:
            measurements: The dataframe containing the measurements to be augmented.
            searchspace: The searchspace providing parameter context for augmentation.

        Returns:
            The augmented dataframe including the original measurements.
        """
        # TODO[narwhalify]: replace pandas shims

        self.validate_searchspace_context(searchspace)

        measurements_nw = nw.from_native(measurements, eager_only=True)
        measurements = measurements_nw.to_pandas()  # type: ignore[assignment]
        assert isinstance(measurements, pd.DataFrame)

        augmented = self._augment_measurements(measurements, searchspace)

        return _df_with_backend(
            nw.from_native(augmented), nw.get_native_namespace(measurements_nw)
        ).to_native()

    @abstractmethod
    def _augment_measurements(
        self,
        measurements: pd.DataFrame,
        searchspace: SearchSpace,
    ) -> pd.DataFrame:
        """Augment measurements (core logic for subclasses).

        Args:
            measurements: The dataframe containing the measurements to be augmented.
            searchspace: The searchspace providing parameter context for augmentation.

        Returns:
            The augmented dataframe including the original measurements.
        """

    def validate_searchspace_context(self, searchspace: SearchSpace) -> None:
        """Validate that the symmetry is compatible with the given searchspace.

        Args:
            searchspace: The searchspace to validate against.

        Raises:
            IncompatibleSearchSpaceError: If the symmetry affects parameters not
                present in the searchspace.
        """
        if missing := set(self.parameter_names) - set(searchspace.parameter_names):
            raise IncompatibleSearchSpaceError(
                f"The symmetry of type '{self.__class__.__name__}' was set up with the "
                f"following parameters that are not present in the search space: "
                f"{missing}."
            )


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
