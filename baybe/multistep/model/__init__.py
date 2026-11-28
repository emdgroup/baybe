"""BoTorch network model over a DAG of independently fitted node models.

The model owns one node model per DAG node; a multi-output node model bundles
independently fitted models in the node's declared output order. It derives all
node input bookkeeping from the DAG itself. Network posteriors are formed by
Monte-Carlo propagation: every sample is one full network path, parent outputs
are drawn once and reused at forks, and the final outputs are returned jointly
over the q-axis. A lazy network posterior coordinates native BoTorch samplers
through the DAG, without resampling a precomputed ensemble.

Gaussian node draws remain differentiable with respect to the candidates.
Ensemble member selection is discrete; gradients through member predictions
depend on the local model (random forests, for example, detach their inputs).

The classes are ``attrs`` classes at the boundary to BoTorch. Two adjustments
are required because :class:`torch.nn.Module` owns the instance state and its
identity: attribute assignment must use the module's ``__setattr__`` so that
attrs does not install its own (``setters.NO_OP``), and acquisition-argument
collection must not recursively convert the model into a dictionary.
"""

from __future__ import annotations

import gc
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from .adapter import (
    _AcquisitionSurrogateAdapter as _AcquisitionSurrogateAdapter,
)
from .adapter import (
    _make_acquisition_model_adapter as _make_acquisition_model_adapter,
)
from .fitting import _make_local_surrogate as _make_local_surrogate
from .fitting import _MultiStepGPClassifier as _MultiStepGPClassifier
from .fitting import validate_network_measurements as validate_network_measurements
from .network import _MultiStepModelBase
from .paths import _derive_seed as _derive_seed
from .paths import _make_path_snapshot as _make_path_snapshot
from .paths import _make_terminal_path_value as _make_terminal_path_value
from .paths import _validate_path_models as _validate_path_models

if TYPE_CHECKING:
    MultiStepModel = _MultiStepModelBase


@lru_cache(maxsize=1)
def _get_model_class() -> type[_MultiStepModelBase]:
    """Create the BoTorch network model subclass on first use.

    Returns:
        A model class combining the network implementation with BoTorch's model
        interface.
    """
    from botorch.models.model import Model

    class MultiStepModel(_MultiStepModelBase, Model):
        """A BoTorch model exposing the final outputs of a DAG as a posterior.

        The model owns one node model per DAG node and composes them by forward
        sampling. Outputs from one node are independently fitted and bundled when
        needed. Descendants see the sampled outputs of their
        parents, so the resulting posterior reflects the full network
        propagation rather than independent per-node predictions. Node models
        are fitted from per-node training frames or from a complete measurement
        frame, and fitted state is published atomically. Direct :meth:`fit` calls
        always consume their supplied measurements, including after node-data fits.

        The model implements
        :class:`~baybe.surrogates.base.SurrogateProtocol`, so the stock
        recommenders consume its output posterior like any other surrogate.
        Feasibility remains a separate channel for acquisition constraints and
        hypothetical observations.
        """

    MultiStepModel.__qualname__ = "MultiStepModel"
    return MultiStepModel


def __getattr__(name: str) -> Any:
    """Load the BoTorch model class only when it is actually requested."""
    if name == "MultiStepModel":
        value = _get_model_class()
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["MultiStepModel", "validate_network_measurements"]


# Collect leftover original slotted classes processed by ``attrs.define``.
gc.collect()
