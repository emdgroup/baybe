"""BoTorch acquisition adapters around a fitted multi-step network model."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import pandas as pd
from typing_extensions import override

from baybe.exceptions import IncompatibilityError
from baybe.searchspace.core import SearchSpace

if TYPE_CHECKING:
    import torch
    from botorch.models.model import Model
    from botorch.models.model import Model as _ModelBase
    from botorch.posteriors.posterior import Posterior
    from botorch.posteriors.posterior import Posterior as _PosteriorBase
    from torch import Tensor

    from baybe.objectives.base import Objective

    from .network import _MultiStepModelBase

else:
    _ModelBase = object
    _PosteriorBase = object


class _AcquisitionModelAdapterBase(_ModelBase):
    """Expose a network model without attrs recursion in stock acquisition setup.

    The adapter exposes graph outputs in objective-target order, so stock
    acquisitions consume the same columns their objective describes.

    The BoTorch :class:`~botorch.models.model.Model` base is added by
    :func:`_get_acquisition_model_adapter_class` on first use.
    """

    def __init__(self, model: MultiStepModel, output_indices: tuple[int, ...]) -> None:
        super().__init__()
        self._model = model
        self._output_indices = output_indices

    @property
    @override
    def batch_shape(self) -> torch.Size:
        """Return the unbatched parameter shape of network models."""
        import torch

        return torch.Size()

    @property
    @override
    def num_outputs(self) -> int:
        """Return the number of objective-relevant network outputs."""
        return len(self._output_indices)

    @override
    def posterior(
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform: Any = None,
    ) -> Posterior:
        """Delegate posterior computation with objective-ordered outputs."""
        indices = self._output_indices
        if output_indices is not None:
            if any(
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= len(indices)
                for index in output_indices
            ):
                raise IncompatibilityError(
                    f"Output indices must be integers in [0, {len(indices)}), "
                    f"got {output_indices}."
                )
            indices = tuple(indices[index] for index in output_indices)
        return self._model.posterior(
            X,
            output_indices=list(indices),
            observation_noise=observation_noise,
            posterior_transform=posterior_transform,
        )


@lru_cache(maxsize=1)
def _get_acquisition_model_adapter_class() -> type[_AcquisitionModelAdapterBase]:
    """Create the BoTorch acquisition adapter subclass on first use.

    Returns:
        An adapter class combining the network adapter with BoTorch's model base.
    """
    from botorch.models.model import Model

    class _AcquisitionModelAdapter(_AcquisitionModelAdapterBase, Model):
        """A BoTorch model adapter around a fitted network model."""

    _AcquisitionModelAdapter.__qualname__ = "_AcquisitionModelAdapter"
    return _AcquisitionModelAdapter


def _make_acquisition_model_adapter(model: MultiStepModel) -> Model:
    """Wrap a fitted network model for stock acquisition setup.

    Args:
        model: The fitted network model.

    Returns:
        A non-attrs BoTorch model exposing the posterior outputs in objective
        target order.
    """
    return _get_acquisition_model_adapter_class()(
        model, model.dag.objective_output_indices
    )


class _AcquisitionSurrogateAdapter:
    """Keep attrs-based acquisition collection from recursing into the model."""

    def __init__(self, model: MultiStepModel) -> None:
        self._model = model

    def to_botorch(self) -> Model:
        """Return the network model in the form required by acquisition builders.

        Returns:
            A BoTorch model exposing objective-ordered network outputs.
        """
        return _make_acquisition_model_adapter(self._model)

    def fit(
        self,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: pd.DataFrame,
    ) -> None:
        """Reject fitting through the acquisition-only adapter.

        Args:
            searchspace: The proposed search space.
            objective: The proposed objective.
            measurements: The proposed measurements.

        Raises:
            IncompatibilityError: Always; fit the network on its node data instead.
        """
        raise IncompatibilityError(
            "The acquisition adapter cannot fit the network. Fit the multi-step "
            "model on node data before constructing the acquisition."
        )


if TYPE_CHECKING:
    MultiStepModel = _MultiStepModelBase
