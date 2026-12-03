"""Shared acquisition contract and gain weighting for multi-step networks.

An acquisition computes an unweighted gain for one node action. This module owns
the structural contract, the supported score scales, the cost basis, and the
risk/cost weighting applied to every gain.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from attrs import evolve

from baybe.exceptions import IncompatibilityError

from ..dag import MultiStepDAG
from ..data import (
    MultiStepData,
    _ActionContext,
    _ExecutablePlan,
    _identifier_number,
    _PendingAction,
    _remaining_node_capacity,
)
from .kgfn.gain import GainScale

if TYPE_CHECKING:
    from torch import Tensor

    from ..dag import MultiStepNode
    from ..model import MultiStepModel


CostMode = Literal["node", "remaining"]
"""The existing cost value used to weight an executable action's gain."""


@runtime_checkable
class GraphAwareAcquisitionProtocol(Protocol):
    """Structural contract for acquisitions that score concrete node actions.

    Implementations prepare one global gain context per recommendation call and
    then return a raw, differentiable gain for candidate local inputs. They do
    not generate executable actions, apply costs or local success risk, optimize
    candidates, select an action, or mutate campaign state.
    """

    __slots__ = ()

    gain_scale: GainScale
    """The representation of the returned raw gain."""

    supports_signed_gains: bool
    """Whether finite negative raw gains are valid for this acquisition."""

    def validate_context(
        self, dag: MultiStepDAG, data: MultiStepData, batch_size: int
    ) -> None:
        """Validate static prerequisites before fitting models."""
        ...

    def validate_model(self, model: MultiStepModel) -> None:
        """Validate fitted-model capabilities required by this acquisition."""
        ...

    def make_gain_function(
        self,
        model: MultiStepModel,
        pending: tuple[_PendingAction, ...] = (),
    ) -> Callable[[_ActionContext, MultiStepNode, Tensor], Tensor]:
        """Prepare the global gain context and return a local node-gain function.

        The returned function accepts a node and candidate local inputs with
        shape ``(batch..., 1, d_node)`` and returns one raw gain value per
        candidate batch.
        """
        ...


ScoreScale = GainScale
"""The representation used by an acquisition function's gain."""

_PENDING_FANTASIES: int = 8
"""Pending outcome branches used when averaging a stock acquisition."""

_PENDING_FANTASY_SEED: int = 0
"""Deterministic seed for stock pending-outcome sampling."""

_N_RESTARTS: int = 10
"""Multi-start optimization restarts for continuous local inputs."""

_N_RAW_SAMPLES: int = 64
"""Raw samples used to initialize continuous local optimization."""

_OPTIMIZER_SEED: int = 0
"""Deterministic seed for continuous local optimization."""


def _get_action_cost(
    dag: MultiStepDAG, plan: _ExecutablePlan, cost_mode: CostMode
) -> float:
    """Select an existing cost basis without changing process accounting.

    Args:
        dag: The DAG containing the plan's node.
        plan: The executable action and its precomputed remaining cost.
        cost_mode: Whether to use the node cost or remaining process cost.

    Returns:
        The selected positive scoring cost.

    Raises:
        ValueError: If the cost mode is unknown.
    """
    if cost_mode == "node":
        return dag.node_by_name[plan.node].cost
    if cost_mode == "remaining":
        return plan.remaining_cost
    raise ValueError(f"Unknown cost mode: {cost_mode!r}.")


def _validate_batch_plan_capacity(
    plans: tuple[_ExecutablePlan, ...],
    pending: tuple[_PendingAction, ...],
    dag: MultiStepDAG,
    *,
    batch_size: int,
) -> None:
    """Validate the capacity and context upper bound before model fitting.

    Args:
        plans: The executable contexts available to acquisition policies.
        pending: Actions that already reserve node capacity.
        dag: The DAG containing the node capacities.
        batch_size: The number of actions requested.

    Raises:
        IncompatibilityError: If capacities and executable contexts cannot provide
            the requested number of actions.
        ValueError: If ``batch_size`` is less than one.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    available_slots = 0
    for node_name in dict.fromkeys(plan.node for plan in plans):
        node_plans = [
            plan
            for plan in plans
            if plan.node == node_name
            and _remaining_node_capacity(plan.node, pending, dag) != 0
        ]
        capacity = _remaining_node_capacity(node_name, pending, dag)
        target = batch_size if capacity is None else min(batch_size, capacity)
        available_contexts = len(node_plans)
        if any(plan.is_new for plan in node_plans):
            available_contexts = max(available_contexts, target)
        available_slots += min(available_contexts, target)

    if available_slots < batch_size:
        raise IncompatibilityError(
            f"Only {available_slots} distinct capacity-feasible executable plan "
            f"contexts are available, but batch_size={batch_size} was requested."
        )


def make_batch_plan_choices(
    plans: tuple[_ExecutablePlan, ...],
    pending: tuple[_PendingAction, ...],
    dag: MultiStepDAG,
    *,
    batch_size: int,
    first_new_id: int,
) -> tuple[_ExecutablePlan, ...]:
    """Expand new plan templates into distinct slots for acquisition batching.

    Existing experiment contexts remain individual choices. New plans are copied
    only as far as the batch size and each node's remaining capacity require.

    Args:
        plans: The current executable contexts.
        pending: Actions already reserving node capacity.
        dag: The DAG containing node capacities.
        batch_size: The requested number of actions.
        first_new_id: The first unused numeric experiment identifier.

    Returns:
        Distinct plan contexts that can be assigned to batch slots.

    Raises:
        IncompatibilityError: If the executable contexts and remaining capacities
            cannot provide the requested number of actions.
        ValueError: If ``batch_size`` is less than one or ``first_new_id`` is less
            than one.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if first_new_id < 1:
        raise ValueError("first_new_id must be at least 1.")

    expanded = [
        plan for plan in plans if _remaining_node_capacity(plan.node, pending, dag) != 0
    ]
    next_identifier = max(
        first_new_id - 1,
        *(_identifier_number(plan.experiment_id) for plan in plans),
    )
    _validate_batch_plan_capacity(plans, pending, dag, batch_size=batch_size)

    for node_name in dict.fromkeys(plan.node for plan in expanded):
        node_plans = [plan for plan in expanded if plan.node == node_name]
        existing_count = len(node_plans)
        capacity = _remaining_node_capacity(node_name, pending, dag)
        target = batch_size if capacity is None else min(batch_size, capacity)
        templates = [plan for plan in node_plans if plan.is_new]
        while len(node_plans) < target and templates:
            template = templates[(len(node_plans) - existing_count) % len(templates)]
            next_identifier += 1
            clone = evolve(template, experiment_id=f"exp-{next_identifier}")
            expanded.append(clone)
            node_plans.append(clone)
    return tuple(expanded)


def _resolve_score_scale(acquisition: object) -> ScoreScale:
    """Resolve the declared gain scale of a supported stock acquisition.

    Args:
        acquisition: The concrete BayBE acquisition function.

    Returns:
        The representation used by the acquisition's nonnegative gain.

    Raises:
        IncompatibilityError: If the acquisition does not have a supported gain
            contract.
    """
    from baybe.acquisition import (
        qExpectedImprovement,
        qLogEI,
        qLogNEHVI,
        qLogNEI,
        qLogNParEGO,
        qNEHVI,
        qNEI,
    )

    from .mrei import ModelReferenceExpectedImprovement

    if isinstance(acquisition, ModelReferenceExpectedImprovement) or isinstance(
        acquisition,
        (
            qExpectedImprovement,
            qNEI,
            qNEHVI,
        ),
    ):
        return "linear"
    if isinstance(
        acquisition,
        (
            qLogEI,
            qLogNEI,
            qLogNEHVI,
            qLogNParEGO,
        ),
    ):
        return "log"

    raise IncompatibilityError(
        f"The acquisition function '{acquisition.__class__.__name__}' does not "
        "declare a supported nonnegative gain scale for multi-step action scoring. "
        "Use a supported Monte Carlo gain acquisition."
    )


def _score_actions(
    acquisition_values: Tensor,
    success_probabilities: Tensor,
    cost: float,
    *,
    scale: ScoreScale,
    allow_negative_gains: bool = False,
) -> Tensor:
    """Apply local execution risk and cost once to acquisition gains.

    Args:
        acquisition_values: Raw acquisition gains, in linear or log form.
        success_probabilities: Local next-measurement success probabilities,
            with exactly the same shape, dtype, and device as the gains.
        cost: Selected positive scoring cost.
        scale: Representation of the raw gains.
        allow_negative_gains: Permit finite signed linear estimates for gains
            whose implementation explicitly declares them.

    Returns:
        The risk- and cost-adjusted gains. A probability of exactly zero maps to
        ``-inf`` and is therefore unselectable, with no epsilon substitution.

    Raises:
        IncompatibilityError: If values, probability, cost, scale, or shapes are
            invalid.
    """
    import torch

    if scale not in ("linear", "log"):
        raise IncompatibilityError(f"Unsupported acquisition score scale: {scale!r}.")
    if acquisition_values.shape != success_probabilities.shape:
        raise IncompatibilityError(
            "Acquisition values and success probabilities must have identical "
            f"shapes, got {tuple(acquisition_values.shape)} and "
            f"{tuple(success_probabilities.shape)}."
        )
    if (
        acquisition_values.device != success_probabilities.device
        or acquisition_values.dtype != success_probabilities.dtype
    ):
        raise IncompatibilityError(
            "Acquisition values and success probabilities must share dtype and device."
        )
    if not math.isfinite(cost) or cost <= 0:
        raise IncompatibilityError("Action cost must be finite and strictly positive.")

    if scale == "linear":
        if not torch.isfinite(acquisition_values).all():
            raise IncompatibilityError("Linear acquisition gains must be finite.")
        if not allow_negative_gains and (acquisition_values < 0).any():
            raise IncompatibilityError(
                "Linear gain acquisitions must not return negative values."
            )
        scores = acquisition_values * success_probabilities / cost
    else:
        if (
            torch.isnan(acquisition_values).any()
            or torch.isposinf(acquisition_values).any()
        ):
            raise IncompatibilityError(
                "Log acquisition gains may be finite or -inf, but not NaN or +inf."
            )
        safe_probabilities = torch.where(
            success_probabilities > 0,
            success_probabilities,
            torch.ones_like(success_probabilities),
        )
        scores = acquisition_values + safe_probabilities.log() - math.log(cost)

    return torch.where(
        success_probabilities > 0,
        scores,
        torch.full_like(scores, -torch.inf),
    )


def _reduce_score_branches(branch_values: Tensor, *, scale: ScoreScale) -> Tensor:
    """Average pending branches in the gain's own representation.

    Args:
        branch_values: Raw acquisition values with a nonempty leading branch axis.
        scale: Representation of the acquisition values.

    Returns:
        The arithmetic mean of linear gains or log of the arithmetic mean of
        log-represented gains.

    Raises:
        IncompatibilityError: If branch values are empty, malformed, or non-finite
            outside the valid ``-inf`` log-gain case.
    """
    import torch

    if branch_values.ndim < 1 or branch_values.shape[0] < 1:
        raise IncompatibilityError(
            "At least one pending acquisition branch is required."
        )
    if scale == "linear":
        if not torch.isfinite(branch_values).all():
            raise IncompatibilityError("Linear pending gains must be finite.")
        return branch_values.mean(dim=0)
    if scale == "log":
        if torch.isnan(branch_values).any() or torch.isposinf(branch_values).any():
            raise IncompatibilityError(
                "Log pending gains may be finite or -inf, but not NaN or +inf."
            )
        return torch.logsumexp(branch_values, dim=0) - math.log(branch_values.shape[0])
    raise IncompatibilityError(f"Unsupported acquisition score scale: {scale!r}.")
