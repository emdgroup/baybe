"""Weighted-score BoTorch adapters for local multi-step actions."""

from __future__ import annotations

import gc
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

from typing_extensions import override

from baybe.exceptions import IncompatibilityError

from .base import ScoreScale, _score_actions

if TYPE_CHECKING:
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.models.model import Model
    from torch import Tensor


def _make_tensor_score_acquisition(
    *,
    model: Model,
    raw_score: Callable[[Tensor], Tensor],
    success_probability: Callable[[Tensor], Tensor],
    cost: float,
    scale: ScoreScale,
    feasibility_threshold: float = 0.0,
    allow_negative_gains: bool = False,
) -> BoAcquisitionFunction:
    """Create a lazy BoTorch adapter that weights a raw score before optimization.

    The local success probability is evaluated before the expensive raw-score
    (fantasy) computation. Candidates below the configured threshold, and
    candidates with probability exactly zero, never invoke the raw-score
    function.

    Args:
        model: The model supplied to the native BoTorch acquisition base class.
        raw_score: The differentiable, unweighted score function.
        success_probability: The differentiable local action success predictor.
        cost: Selected positive scoring cost.
        scale: Representation of the raw score.
        feasibility_threshold: Minimum positive local success probability.
        allow_negative_gains: Permit signed linear gains whose implementation
            explicitly declares them.

    Returns:
        A BoTorch acquisition function evaluating the shared weighted score.

    Raises:
        IncompatibilityError: If the threshold is invalid.
    """
    from attrs import define, setters
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.utils.transforms import t_batch_mode_transform

    if not math.isfinite(feasibility_threshold) or feasibility_threshold < 0:
        raise IncompatibilityError(
            "The local feasibility threshold must be finite and nonnegative."
        )

    @define(eq=False, repr=False, slots=False, init=False, on_setattr=setters.NO_OP)
    class _TensorScoreAcquisition(BoAcquisitionFunction):
        """Adapt a raw tensor score to shared multi-step action weighting."""

        @override
        @cast(
            "Callable[[Callable[..., Tensor]], Callable[..., Tensor]]",
            t_batch_mode_transform(expected_q=1),
        )
        def forward(self, X: Tensor) -> Tensor:
            import torch

            probabilities = success_probability(X)
            if (
                not torch.isfinite(probabilities).all()
                or (probabilities < 0).any()
                or (probabilities > 1).any()
            ):
                raise IncompatibilityError(
                    "Local success probabilities must be finite values in [0, 1]."
                )
            allowed = probabilities > 0
            if feasibility_threshold > 0:
                allowed = allowed & (probabilities >= feasibility_threshold)
            if not bool(allowed.any()):
                return torch.full(
                    probabilities.shape,
                    -torch.inf,
                    dtype=probabilities.dtype,
                    device=probabilities.device,
                )
            if bool(allowed.all()):
                return _score_actions(
                    raw_score(X),
                    probabilities,
                    cost,
                    scale=scale,
                    allow_negative_gains=allow_negative_gains,
                )

            subset = X[allowed.unsqueeze(-1).unsqueeze(-1).expand_as(X)].reshape(
                -1, 1, X.shape[-1]
            )
            scores = _score_actions(
                raw_score(subset),
                probabilities[allowed],
                cost,
                scale=scale,
                allow_negative_gains=allow_negative_gains,
            )
            result = torch.full(
                probabilities.shape,
                -torch.inf,
                dtype=scores.dtype,
                device=scores.device,
            )
            result[allowed] = scores
            return result

    return _TensorScoreAcquisition(model=model)


# Collect leftover original slotted classes processed by ``attrs.define``.
gc.collect()
