"""Stock-acquisition recommendations projected onto executable local actions."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from baybe.acquisition.base import AcquisitionFunction
from baybe.exceptions import IncompatibilityError, InfeasibilityError
from baybe.parameters.base import DiscreteParameter
from baybe.searchspace.core import SearchSpace

from ..dag import MultiStepDAG
from ..data import (
    MultiStepData,
    _ExecutablePlan,
    _identifier_number,
    _PendingAction,
)
from .base import (
    _N_RAW_SAMPLES,
    _N_RESTARTS,
    _OPTIMIZER_SEED,
    _PENDING_FANTASIES,
    _PENDING_FANTASY_SEED,
    CostMode,
    ScoreScale,
    _get_action_cost,
    _reduce_score_branches,
)
from .graph_aware import (
    _exclude_pending_local_actions,
    _make_feasibility_scoring_factor,
    select_scored_actions,
)
from .scoring import _make_tensor_score_acquisition

if TYPE_CHECKING:
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from torch import Tensor

    from ..model import MultiStepModel


def _project_candidate(
    plan: _ExecutablePlan, candidate: pd.Series, *, dag: MultiStepDAG
) -> _PendingAction:
    """Project one global configuration onto the plan's executable node.

    Args:
        plan: The executable node context.
        candidate: One global DAG configuration.
        dag: The DAG topology.

    Returns:
        The concrete local action carrying the node's own parameters and the
        plan's real parent outputs.
    """
    node = dag.node_by_name[plan.node]
    inputs = {parameter.name: candidate[parameter.name] for parameter in node.inputs}
    inputs.update(plan.inputs)
    return _PendingAction(
        node=node.name,
        inputs=inputs,
        parent_refs=plan.parent_refs,
        experiment_id=plan.experiment_id,
    )


def _make_stock_acquisition_branches(
    model: MultiStepModel,
    pending: tuple[_PendingAction, ...],
    acquisition_function: AcquisitionFunction,
    measurements: pd.DataFrame,
) -> tuple[BoAcquisitionFunction, ...]:
    """Prepare stock acquisition functions over the fitted network model."""
    from attrs import evolve

    from baybe.objectives.desirability import DesirabilityObjective

    from ..model import _AcquisitionSurrogateAdapter

    objective = model.dag.objective
    if isinstance(objective, DesirabilityObjective) and objective.as_pre_transformation:
        # The network models raw node outputs; apply every target transformation
        # and scalarization at acquisition time.
        objective = evolve(objective, as_pre_transformation=False)

    conditioned_models = model.condition_on_pending(
        pending,
        num_fantasies=_PENDING_FANTASIES,
        sampling_seed=_PENDING_FANTASY_SEED,
    )
    if not conditioned_models:
        raise IncompatibilityError(
            "Pending conditioning returned no stock acquisition branches."
        )

    return tuple(
        acquisition_function.to_botorch(
            _AcquisitionSurrogateAdapter(conditioned),
            model.dag.full_searchspace,
            objective,
            measurements,
        )
        for conditioned in conditioned_models
    )


def _stock_fixed_parameters(
    plan: _ExecutablePlan,
    experiments: Mapping[str, Any],
    data: MultiStepData,
    dag: MultiStepDAG,
) -> dict[str, Any]:
    """Return global parameters already fixed by the concrete process context."""
    if plan.is_new:
        return {}
    experiment = experiments[plan.experiment_id]
    fixed: dict[str, Any] = {}
    for node_name, ref in experiment.bindings.items():
        measurement = data.get_evaluation(dag, ref)
        for parameter in dag.node_by_name[node_name].inputs:
            fixed[parameter.name] = measurement.inputs[parameter.name]
    return fixed


def _stock_discrete_candidates(
    searchspace: SearchSpace, fixed: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Enumerate discrete global assignments compatible with a process context."""
    if searchspace.discrete.is_empty:
        return [{}]
    frame = searchspace.discrete.exp_rep
    for parameter in searchspace.discrete.parameters:
        if parameter.name not in fixed:
            continue
        value = fixed[parameter.name]
        if parameter.is_numerical:
            matches = np.isclose(
                frame[parameter.name].to_numpy(dtype=float),
                float(value),
                rtol=0.0,
                atol=float(getattr(parameter, "tolerance", 0.0)) + 1e-12,
            )
        else:
            matches = frame[parameter.name].eq(value).to_numpy(dtype=bool)
        frame = frame.loc[matches]
    return [
        {str(key): value for key, value in row.items()}
        for row in frame.to_dict("records")
    ]


def _stock_action_probability(
    model: MultiStepModel,
    plan: _ExecutablePlan,
    global_inputs: Tensor,
    pending: tuple[_PendingAction, ...],
) -> Tensor:
    """Score and gate local risk using one optimized global configuration."""
    import torch

    node = model.dag.node_by_name[plan.node]
    columns = model.get_node_model_columns(node.name)
    global_indices = {
        name: index
        for index, name in enumerate(model.dag.full_searchspace.comp_rep_columns)
    }
    history_comp: dict[str, float] = {}
    for feature in model.dag.context._features(node):
        value = plan.inputs[feature.name]
        if feature.parameter is None:
            history_comp[feature.name] = float(value)
        else:
            parameter = feature.make_parameter()
            if isinstance(parameter, DiscreteParameter):
                encoded = parameter.transform(pd.Series([value], name=parameter.name))
                history_comp.update(
                    {str(k): float(v) for k, v in encoded.iloc[0].items()}
                )
            else:
                history_comp[parameter.name] = float(value)
    local_columns: list[Tensor] = []
    for column in columns:
        if column in history_comp:
            local_columns.append(
                global_inputs.new_full(
                    (*global_inputs.shape[:-1], 1), history_comp[column]
                )
            )
        else:
            local_columns.append(
                global_inputs[..., global_indices[column]].unsqueeze(-1)
            )
    local_inputs = torch.cat(local_columns, dim=-1)
    probabilities = _make_feasibility_scoring_factor(model, node, local_inputs)

    return _exclude_pending_local_actions(
        model, node, local_inputs, probabilities, pending
    )


def _optimize_stock_context(
    *,
    model: MultiStepModel,
    plan: _ExecutablePlan,
    discrete_candidate: Mapping[str, Any],
    fixed_parameters: Mapping[str, Any],
    branches: tuple[BoAcquisitionFunction, ...],
    score_scale: ScoreScale,
    pending: tuple[_PendingAction, ...],
    feasibility_threshold: float,
    cost_mode: CostMode = "remaining",
) -> tuple[pd.Series, Tensor] | None:
    """Optimize the shared risk/cost score over one executable global context.

    Args:
        model: The fitted network model.
        plan: The executable action context.
        discrete_candidate: One valid discrete global assignment.
        fixed_parameters: Global inputs bound by the concrete process context.
        branches: Pending-conditioned stock acquisition functions.
        score_scale: The representation used by the acquisition gains.
        pending: Already reserved actions to exclude.
        feasibility_threshold: Minimum local success probability for scoring.
        cost_mode: Whether to score with the next node's cost or the remaining
            process cost.

    Returns:
        The optimized global candidate and score, or ``None`` if it is excluded.
    """
    import torch
    from botorch.exceptions.warnings import OptimizationWarning
    from botorch.optim import optimize_acqf_mixed

    searchspace = model.dag.full_searchspace
    reference = next(model.parameters())
    bounds = torch.as_tensor(searchspace.comp_rep_bounds.to_numpy(copy=True)).to(
        reference
    )
    column_index = {
        name: index for index, name in enumerate(searchspace.comp_rep_columns)
    }
    discrete = pd.DataFrame([dict(discrete_candidate)])
    discrete_comp = (
        searchspace.discrete.transform(discrete).iloc[0].to_dict()
        if not searchspace.discrete.is_empty
        else {}
    )
    fixed_features = {
        column_index[str(column)]: float(value)
        for column, value in discrete_comp.items()
    }
    fixed_features.update(
        {
            column_index[name]: float(value)
            for name, value in fixed_parameters.items()
            if name in column_index and name in searchspace.continuous.parameter_names
        }
    )

    def raw_score(inputs: Tensor) -> Tensor:
        """Average pending branches in the acquisition's declared scale."""
        return _reduce_score_branches(
            torch.stack([branch(inputs) for branch in branches]), scale=score_scale
        )

    acquisition = _make_tensor_score_acquisition(
        model=branches[0].model,
        raw_score=raw_score,
        success_probability=lambda inputs: _stock_action_probability(
            model, plan, inputs, pending
        ),
        cost=_get_action_cost(model.dag, plan, cost_mode),
        scale=score_scale,
        feasibility_threshold=feasibility_threshold,
    )

    free_continuous = [
        parameter.name
        for parameter in searchspace.continuous.parameters
        if parameter.name not in fixed_parameters
    ]
    if free_continuous:
        with torch.random.fork_rng(), warnings.catch_warnings():
            torch.manual_seed(_OPTIMIZER_SEED)
            warnings.filterwarnings(
                "error", "Candidate generation failed for", OptimizationWarning
            )
            candidate, score = optimize_acqf_mixed(
                acq_function=acquisition,
                bounds=bounds,
                q=1,
                fixed_features_list=[fixed_features],
                num_restarts=_N_RESTARTS,
                raw_samples=_N_RAW_SAMPLES,
                options={"seed": _OPTIMIZER_SEED},
            )
    else:
        candidate_3d = bounds[0].new_zeros((1, 1, bounds.shape[-1]))
        for column, value in fixed_features.items():
            candidate_3d[..., column] = value
        score = acquisition(candidate_3d)
        # ``optimize_acqf_mixed`` returns ``(q, d)``; normalize both paths.
        candidate = candidate_3d[0]

    if (
        not torch.isfinite(candidate).all()
        or torch.isnan(score).any()
        or torch.isposinf(score).any()
    ):
        raise IncompatibilityError(
            f"Stock acquisition optimization returned invalid values for node "
            f"'{plan.node}'."
        )
    if torch.isneginf(score).all():
        return None

    values = dict(discrete_candidate)
    values.update(
        {
            parameter.name: candidate[0, column_index[parameter.name]].item()
            for parameter in searchspace.continuous.parameters
        }
    )
    return pd.Series(values), score.reshape(-1)[0]


def _next_extra_identifier(
    first_new_id: int, plans: tuple[_ExecutablePlan, ...]
) -> int:
    """Return the first identifier available for additional planned actions.

    Args:
        first_new_id: The first identifier available without the plans.
        plans: The executable plans already carrying prepared identifiers.

    Returns:
        One larger than every identifier reserved by the plans or known state.
    """
    return max(
        [first_new_id]
        + [_identifier_number(plan.experiment_id) + 1 for plan in plans if plan.is_new]
    )


def recommend_stock(
    model: MultiStepModel,
    data: MultiStepData,
    experiments: Mapping[str, Any],
    plans: tuple[_ExecutablePlan, ...],
    pending: tuple[_PendingAction, ...],
    *,
    acquisition_function: AcquisitionFunction,
    score_scale: ScoreScale,
    batch_size: int,
    feasibility_threshold: float = 1e-6,
    first_new_id: int = 1,
    execution_mode: Literal["process", "functional"] = "process",
    cost_mode: CostMode = "remaining",
    call_seed: int | None = None,
) -> list[_PendingAction]:
    """Optimize stock acquisitions over executable actions using shared scoring.

    A stock acquisition retains its global-configuration semantics, while each
    executable context constrains already measured parameters and projects the
    optimized configuration onto its concrete local action. Pending fantasy
    branches, local feasibility, cost weighting, and final selection use the same
    gain and selector contracts as graph-aware acquisitions.

    This projection is an orchestration rule, not an unchanged local
    information-value acquisition.

    Args:
        model: The fitted network model.
        data: The real measurement store.
        experiments: All known experiment snapshots.
        plans: The executable node contexts.
        pending: The currently reserved local actions, whose outcomes are
            fantasized when scoring.
        acquisition_function: The resolved stock acquisition function,
            including its actual default for this objective.
        score_scale: The acquisition function's declared gain representation.
        batch_size: The number of node actions to recommend.
        feasibility_threshold: Minimum local feasibility scoring factor for an
            admissible candidate.
        first_new_id: The first identifier available for a new experiment.
        execution_mode: Whether global reference rows must be process-complete or
            may be composed from successful real references across experiments.
        cost_mode: The cost basis used for scoring each executable action.
        call_seed: Local model-reference seed from the caller. If omitted, the stock
            helper draws one from Torch's current random generator.

    Returns:
        The selected executable actions in descending score order.

    Raises:
        IncompatibilityError: If the DAG is product-free or otherwise unsupported,
            required reference measurements are unavailable, an acquisition score is
            invalid, or fewer distinct executable actions than requested exist.
        InfeasibilityError: If no candidate reaches the local success threshold.
    """
    from .mrei import ModelReferenceExpectedImprovement

    is_model_reference = isinstance(
        acquisition_function, ModelReferenceExpectedImprovement
    )

    if model.dag.product_free:
        raise IncompatibilityError(
            "Stock acquisitions do not support product-free DAGs; use the direct "
            "pKGFN policy instead."
        )

    searchspace = model.dag.full_searchspace
    if searchspace.is_constrained:
        raise IncompatibilityError(
            "Stock acquisitions do not support constrained DAG search spaces."
        )
    if not plans:
        raise IncompatibilityError("No executable node remains in any open experiment.")

    if is_model_reference:
        if call_seed is None:
            from .mrei.acquisition import _draw_model_reference_seed

            call_seed = _draw_model_reference_seed()
        branches = acquisition_function.make_botorch_branches(
            model, pending, call_seed=call_seed
        )
    else:
        measurements = data.complete_measurement_frame(
            model.dag, execution_mode=execution_mode
        )
        if measurements.empty:
            raise IncompatibilityError(
                "The selected stock acquisition requires at least one complete, "
                "reference-consistent set of real DAG measurements."
            )

        branches = _make_stock_acquisition_branches(
            model, pending, acquisition_function, measurements
        )
    next_identifier = _next_extra_identifier(first_new_id, plans)
    scored: list[tuple[_PendingAction, Tensor]] = []
    for plan in plans:
        fixed = _stock_fixed_parameters(plan, experiments, data, model.dag)
        has_new_action = False
        for discrete in _stock_discrete_candidates(searchspace, fixed):
            optimized = _optimize_stock_context(
                model=model,
                plan=plan,
                discrete_candidate=discrete,
                fixed_parameters=fixed,
                branches=branches,
                score_scale=score_scale,
                pending=pending,
                feasibility_threshold=feasibility_threshold,
                cost_mode=cost_mode,
            )
            if optimized is None:
                continue
            candidate, score = optimized
            action = _project_candidate(plan, candidate, dag=model.dag)
            if plan.is_new and has_new_action:
                action = _PendingAction(
                    node=action.node,
                    inputs=action.inputs,
                    parent_refs=action.parent_refs,
                    experiment_id=f"exp-{next_identifier}",
                )
                next_identifier += 1
            scored.append((action, score))
            has_new_action = True

    if not scored:
        raise InfeasibilityError(
            "No executable action reaches the local success threshold "
            f"{feasibility_threshold}."
        )
    return select_scored_actions(
        tuple(scored), batch_size=batch_size, pending=pending, dag=model.dag
    )
