"""Graph-aware action generation, optimization, and selection."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from itertools import product
from typing import TYPE_CHECKING, Any

import pandas as pd
from attrs import evolve

from baybe.exceptions import IncompatibilityError, InfeasibilityError
from baybe.parameters.base import DiscreteParameter
from baybe.parameters.numerical import NumericalContinuousParameter

from ..dag import MultiStepDAG
from ..data import (
    _ActionContext,
    _ExecutablePlan,
    _PendingAction,
    _remaining_node_capacity,
    contains_action,
)
from .base import (
    _N_RAW_SAMPLES,
    _N_RESTARTS,
    _OPTIMIZER_SEED,
    CostMode,
    GraphAwareAcquisitionProtocol,
    ScoreScale,
    _get_action_cost,
    make_batch_plan_choices,
)
from .scoring import _make_tensor_score_acquisition

if TYPE_CHECKING:
    from torch import Tensor

    from ..dag import MultiStepNode
    from ..model import MultiStepModel


def _make_node_actions(
    dag: MultiStepDAG,
    plans: tuple[_ExecutablePlan, ...],
    pending: tuple[_PendingAction, ...] = (),
) -> tuple[_ExecutablePlan, ...]:
    """Enumerate fixed local input problems from executable plans.

    Continuous own inputs stay free for optimization. Discrete own inputs and
    observed parent outputs are fixed. Each problem retains its concrete
    experiment context and the remaining cost of its continuation.

    Args:
        dag: The DAG topology.
        plans: The executable actions prepared from the current campaign state.
        pending: Already reserved actions. An identical action is not offered
            again.

    Returns:
        The local problems, in plan and input order.

    """
    problems: list[_ExecutablePlan] = []
    for plan in plans:
        name = plan.node
        node = dag.node_by_name[name]
        discrete = [
            parameter
            for parameter in node.inputs
            if isinstance(parameter, DiscreteParameter)
        ]
        for values in product(*(parameter.active_values for parameter in discrete)):
            own = dict(zip((parameter.name for parameter in discrete), values))
            fixed_inputs = {**own, **plan.inputs}
            if contains_action(pending, node=name, inputs=fixed_inputs, dag=dag):
                continue
            problems.append(evolve(plan, inputs=fixed_inputs))
    return tuple(problems)


def _exclude_pending_local_actions(
    model: MultiStepModel,
    node: MultiStepNode,
    inputs: Tensor,
    probabilities: Tensor,
    pending: tuple[_PendingAction, ...],
) -> Tensor:
    """Exclude pending local inputs before evaluating an acquisition value."""
    import torch

    columns = model.get_node_model_columns(node.name)
    index = {column: i for i, column in enumerate(columns)}
    tolerances = inputs.new_zeros(len(columns))
    for parameter in node.inputs:
        if parameter.is_numerical:
            for column in parameter.comp_rep_columns:
                tolerances[index[column]] = (
                    float(getattr(parameter, "tolerance", 0.0)) + 1e-12
                )

    for action in pending:
        if action.node != node.name:
            continue
        pending_inputs = model.transform_node_inputs(
            node.name, pd.DataFrame([dict(action.inputs)])
        ).to(inputs)
        matches = (
            (inputs - pending_inputs.reshape(*([1] * (inputs.ndim - 1)), -1))
            .abs()
            .le(tolerances)
            .all(dim=-1)
            .squeeze(-1)
        )
        probabilities = torch.where(
            matches, torch.zeros_like(probabilities), probabilities
        )
    return probabilities


def _make_feasibility_scoring_factor(
    model: MultiStepModel,
    node: MultiStepNode,
    inputs: Tensor,
) -> Tensor:
    """Return the model's joint node-success probability for local actions.

    Args:
        model: The fitted network model.
        node: The node whose local action is scored.
        inputs: Local inputs in computational representation.

    Returns:
        One success probability per local input.
    """
    return model._predict_feasibility_tensor(node.name, inputs)


def _optimize_node_actions(
    *,
    model: MultiStepModel,
    problems: tuple[_ExecutablePlan, ...],
    gain_function: Callable[[_ActionContext, MultiStepNode, Tensor], Tensor],
    gain_scale: ScoreScale,
    supports_signed_gains: bool,
    feasibility_threshold: float,
    pending: tuple[_PendingAction, ...],
    cost_mode: CostMode = "remaining",
) -> tuple[_PendingAction, Tensor] | None:
    """Optimize one action context's discrete or mixed local search.

    The fully weighted score is optimized, so both the raw gain and the local
    success probability influence the selected candidate.

    Args:
        model: The fitted network model.
        problems: The executable local problems sharing one experiment context.
        gain_function: The acquisition's raw node-gain evaluator.
        gain_scale: Representation of the raw gain.
        supports_signed_gains: Whether the acquisition may return finite negative
            linear gains.
        feasibility_threshold: Minimum local feasibility scoring factor for an
            admissible candidate.
        pending: Already reserved actions that cannot be recommended again.
        cost_mode: Whether to score with the next node's cost or the remaining
            process cost.

    Returns:
        The optimized action and its weighted tensor score, or ``None`` if every
        candidate is excluded by the local success threshold.

    Raises:
        IncompatibilityError: If the optimizer returns invalid values, a candidate
            outside the parameter bounds, or changes fixed inputs.
    """
    import torch
    from botorch.exceptions.warnings import OptimizationWarning
    from botorch.optim import optimize_acqf_discrete, optimize_acqf_mixed

    node = model.dag.node_by_name[problems[0].node]
    model_columns = model.get_node_model_columns(node.name)
    free_parameters = {
        parameter.name: parameter
        for parameter in node.inputs
        if isinstance(parameter, NumericalContinuousParameter)
    }
    local_frame = pd.DataFrame([problem.inputs for problem in problems]).assign(
        **{name: parameter.bounds.lower for name, parameter in free_parameters.items()}
    )
    choices = model.transform_node_inputs(node.name, local_frame)
    acquisition = _make_tensor_score_acquisition(
        model=model,
        raw_score=lambda inputs: gain_function(
            _ActionContext(problems[0].experiment_id, problems[0].parent_refs),
            node,
            inputs,
        ),
        success_probability=lambda inputs: _exclude_pending_local_actions(
            model,
            node,
            inputs,
            _make_feasibility_scoring_factor(model, node, inputs),
            pending,
        ),
        cost=_get_action_cost(model.dag, problems[0], cost_mode),
        scale=gain_scale,
        feasibility_threshold=feasibility_threshold,
        allow_negative_gains=supports_signed_gains,
    )

    fixed_indices = [
        index
        for index, column in enumerate(model_columns)
        if column not in free_parameters
    ]
    if free_parameters:
        bounds = torch.stack((choices.amin(dim=0), choices.amax(dim=0)))
        for name, parameter in free_parameters.items():
            bounds[:, model_columns.index(name)] = choices.new_tensor(
                (parameter.bounds.lower, parameter.bounds.upper)
            )
        fixed_features = [
            {index: row[index].item() for index in fixed_indices} for row in choices
        ]
        with torch.random.fork_rng(), warnings.catch_warnings():
            torch.manual_seed(_OPTIMIZER_SEED)
            warnings.filterwarnings(
                "error", "Candidate generation failed for", OptimizationWarning
            )
            candidate, score = optimize_acqf_mixed(
                acq_function=acquisition,
                bounds=bounds,
                q=1,
                fixed_features_list=fixed_features,
                num_restarts=_N_RESTARTS,
                raw_samples=_N_RAW_SAMPLES,
                options={"seed": _OPTIMIZER_SEED},
            )
        if not ((candidate >= bounds[0]) & (candidate <= bounds[1])).all():
            raise IncompatibilityError(
                f"The optimizer returned a candidate outside the bounds of "
                f"node '{node.name}'."
            )
    else:
        candidate, score = optimize_acqf_discrete(
            acq_function=acquisition, q=1, choices=choices
        )

    if candidate is None or score is None:
        raise IncompatibilityError(
            f"The optimizer did not return a candidate and score for node "
            f"'{node.name}'."
        )
    if torch.isnan(score).any() or torch.isposinf(score).any():
        raise IncompatibilityError(
            f"The optimizer returned an invalid score for node '{node.name}'."
        )
    if not torch.isfinite(candidate).all():
        raise IncompatibilityError(
            f"The optimizer's candidate for node '{node.name}' is not finite."
        )
    if torch.isneginf(score).all():
        return None

    matches = (choices[:, fixed_indices] == candidate[0, fixed_indices]).all(dim=-1)
    if not matches.any():
        raise IncompatibilityError(
            f"The optimizer changed fixed inputs of node '{node.name}'."
        )
    selected_problem = problems[int(matches.nonzero()[0].item())]
    selected_inputs = dict(selected_problem.inputs)
    selected_inputs.update(
        {
            name: candidate[0, model_columns.index(name)].item()
            for name in free_parameters
        }
    )
    return (
        _PendingAction(
            node=node.name,
            inputs=selected_inputs,
            parent_refs=selected_problem.parent_refs,
            experiment_id=selected_problem.experiment_id,
        ),
        score,
    )


def recommend_graph_aware(
    model: MultiStepModel,
    plans: tuple[_ExecutablePlan, ...],
    pending: tuple[_PendingAction, ...] = (),
    *,
    acquisition: GraphAwareAcquisitionProtocol,
    batch_size: int,
    feasibility_threshold: float = 1e-6,
    cost_mode: CostMode = "remaining",
    first_new_id: int = 1,
) -> list[_PendingAction]:
    """Generate a graph-aware batch by reoptimizing each pending-aware slot.

    The executable action set is derived from the plans independently of the
    acquisition. Each selected action becomes pending for the next slot, so the
    acquisition prepares its gain context and optimizes candidates again. Node
    capacity is applied before each slot's candidates are optimized.

    Args:
        model: The fitted network model.
        plans: The executable actions prepared from the current campaign state.
        pending: Already reserved actions. Their outcomes are fantasized, and an
            identical action is not offered again.
        acquisition: The graph-aware gain contract implementation.
        batch_size: The number of actions requested.
        feasibility_threshold: Minimum local feasibility scoring factor for an
            admissible candidate.
        cost_mode: The cost basis used for scoring each executable action.
        first_new_id: The first unused experiment identifier for new plans.

    Returns:
        The actions in their sequential acquisition order.

    Raises:
        IncompatibilityError: If no executable action is available, a selected
            action duplicates pending state, or the requested batch cannot be
            generated from capacity-feasible plan contexts.
        InfeasibilityError: If no executable action reaches the local success
            threshold.
    """
    plan_choices = make_batch_plan_choices(
        plans,
        pending,
        model.dag,
        batch_size=batch_size,
        first_new_id=first_new_id,
    )
    selected: list[_PendingAction] = []
    selected_contexts: set[tuple[str, str]] = set()

    for _ in range(batch_size):
        pending_now = (*pending, *selected)
        current_plans = tuple(
            plan
            for plan in plan_choices
            if (plan.experiment_id, plan.node) not in selected_contexts
            and _remaining_node_capacity(plan.node, pending_now, model.dag) != 0
        )
        problems = _make_node_actions(model.dag, current_plans, pending_now)
        if not problems:
            raise IncompatibilityError(
                "The graph-aware acquisition found no capacity-feasible local "
                "problem. Every node requires real observations for all parent "
                "inputs."
            )

        gain_function = acquisition.make_gain_function(model, pending_now)
        grouped: dict[tuple[Any, ...], list[_ExecutablePlan]] = {}
        for problem in problems:
            grouped.setdefault(
                (
                    problem.node,
                    problem.experiment_id,
                    tuple(problem.parent_refs.items()),
                    problem.remaining_cost,
                ),
                [],
            ).append(problem)

        scored: list[tuple[_PendingAction, Tensor]] = []
        for group in grouped.values():
            optimized = _optimize_node_actions(
                model=model,
                problems=tuple(group),
                gain_function=gain_function,
                gain_scale=acquisition.gain_scale,
                supports_signed_gains=acquisition.supports_signed_gains,
                feasibility_threshold=feasibility_threshold,
                pending=pending_now,
                cost_mode=cost_mode,
            )
            if optimized is not None:
                scored.append(optimized)

        if not scored:
            raise InfeasibilityError(
                "No executable action reaches the local success threshold "
                f"{feasibility_threshold}."
            )

        options: list[tuple[float, int, _PendingAction]] = []
        rejected_for_risk = False
        for index, (action, score) in enumerate(scored):
            value = float(score.detach().cpu().reshape(-1)[0])
            if math.isnan(value) or value == math.inf:
                raise IncompatibilityError(
                    f"The graph-aware acquisition returned an invalid score "
                    f"{value!r} for node '{action.node}'."
                )
            if math.isinf(value) and value < 0:
                rejected_for_risk = True
                continue
            context = (action.experiment_id, action.node)
            if context in selected_contexts:
                continue
            if contains_action(
                pending_now,
                node=action.node,
                inputs=action.inputs,
                dag=model.dag,
            ):
                continue
            if _remaining_node_capacity(action.node, pending_now, model.dag) == 0:
                continue
            options.append((value, index, action))

        if not options:
            if rejected_for_risk:
                raise InfeasibilityError(
                    "No executable action reaches the local success threshold."
                )
            raise IncompatibilityError(
                "The graph-aware acquisition returned no capacity-feasible "
                "executable action."
            )

        action = max(options, key=lambda item: (item[0], -item[1]))[2]
        selected.append(action)
        selected_contexts.add((action.experiment_id, action.node))

    return selected
