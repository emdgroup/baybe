"""Stock-acquisition recommendations projected onto executable local actions."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

import pandas as pd
from typing_extensions import override

from baybe.acquisition.acqfs import qNegIntegratedPosteriorVariance
from baybe.acquisition.base import AcquisitionFunction
from baybe.exceptions import IncompatibilityError, InfeasibilityError
from baybe.parameters.base import DiscreteParameter
from baybe.searchspace.continuous import SubspaceContinuous
from baybe.searchspace.core import SearchSpace

from ..dag import MultiStepDAG
from ..data import (
    MultiStepData,
    _ExecutablePlan,
    _PendingAction,
    _remaining_node_capacity,
    contains_action,
)
from ..layout.configuration import (
    configuration_from_comp_rep,
    optimize_configuration_comp_rep,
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
    make_batch_plan_choices,
)
from .graph_aware import (
    _exclude_pending_local_actions,
    _make_feasibility_scoring_factor,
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


def _observed_searchspace(dag: MultiStepDAG, measurements: pd.DataFrame) -> SearchSpace:
    """Create a transformation view over observed rows, not a candidate set.

    Args:
        dag: The DAG supplying parameter definitions.
        measurements: Complete observed configurations and target values.

    Returns:
        A search space used only to transform measurement and pending rows; its
        discrete rows must never be enumerated as optimization candidates.

    Raises:
        IncompatibilityError: If no measurements are supplied.
    """
    if measurements.empty:
        raise IncompatibilityError(
            "Stock acquisition requires at least one measurement."
        )
    parameters = tuple(dag.parameter_by_name.values())
    continuous = tuple(p for p in parameters if p.is_continuous)
    if not any(p.is_discrete for p in parameters):
        return SearchSpace(continuous=SubspaceContinuous(parameters=continuous))
    return SearchSpace.from_dataframe(
        measurements.loc[:, list(dag.parameter_by_name)], parameters
    )


def _make_stock_acquisition_branches(
    model: MultiStepModel,
    pending: tuple[_PendingAction, ...],
    acquisition_function: AcquisitionFunction,
    measurements: pd.DataFrame,
) -> tuple[BoAcquisitionFunction, ...]:
    """Prepare stock acquisition functions over the fitted network model.

    Args:
        model: The fitted network model.
        pending: Reserved local actions to condition on.
        acquisition_function: The BayBE stock acquisition.
        measurements: Complete real reference measurements.

    Returns:
        One acquisition function for each pending-conditioned model.

    Raises:
        IncompatibilityError: If conditioning yields no models or measurements are
            empty.
    """
    from attrs import evolve

    from baybe.objectives.desirability import DesirabilityObjective

    from ..model import _AcquisitionSurrogateAdapter

    objective = model.dag.objective
    if isinstance(objective, DesirabilityObjective) and objective.as_pre_transformation:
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

    searchspace = _observed_searchspace(model.dag, measurements)
    return tuple(
        acquisition_function.to_botorch(
            _AcquisitionSurrogateAdapter(conditioned),
            searchspace,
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


def _stock_action_probability(
    model: MultiStepModel,
    plan: _ExecutablePlan,
    global_inputs: Tensor,
    pending: tuple[_PendingAction, ...],
) -> Tensor:
    """Score and gate local risk using one optimized global configuration.

    Args:
        model: The fitted network model.
        plan: The executable action context.
        global_inputs: Global configurations in computational representation.
        pending: Reserved actions to exclude.

    Returns:
        Local success probabilities with pending actions excluded.
    """
    import torch

    node = model.dag.node_by_name[plan.node]
    columns = model.get_node_model_columns(node.name)
    global_indices = {
        name: index
        for index, name in enumerate(model.dag._configuration_space.comp_rep_columns)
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
        fixed_parameters: Global inputs bound by the concrete process context.
        branches: Pending-conditioned stock acquisition functions.
        score_scale: The representation used by the acquisition gains.
        pending: Already reserved actions to exclude.
        feasibility_threshold: Minimum local success probability for scoring.
        cost_mode: Whether to score with the next node's cost or the remaining
            process cost.

    Returns:
        The optimized global candidate and score, or ``None`` if it is excluded.

    Raises:
        IncompatibilityError: If the optimized candidate or score is invalid.
    """
    import torch
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )

    def raw_score(inputs: Tensor) -> Tensor:
        """Average pending branches in the acquisition's declared scale.

        Args:
            inputs: Global configurations in computational representation.

        Returns:
            One aggregated acquisition score per configuration.
        """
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

    class _FiniteExcludedScores(BoAcquisitionFunction):
        """Provide finite exclusion scores to BoTorch's mixed initializer."""

        @override
        def forward(self, X: Tensor) -> Tensor:
            """Evaluate scores with excluded points mapped to a finite floor.

            Args:
                X: Global configurations in computational representation.

            Returns:
                The weighted acquisition scores, with exclusions replaced.

            Raises:
                IncompatibilityError: If a valid score is below the exclusion floor.
            """
            values = acquisition(X).to(X)
            floor = values.new_tensor(-(torch.finfo(values.dtype).max ** 0.25))
            if (torch.isfinite(values) & (values <= floor)).any():
                raise IncompatibilityError("Stock acquisition score is too small.")
            return (
                torch.where(torch.isneginf(values), floor, values)
                + X.sum(dim=(-1, -2)) * 0.0
            )

    candidate, score = optimize_configuration_comp_rep(
        model,
        _FiniteExcludedScores(model=acquisition.model),
        sampling_seed=_OPTIMIZER_SEED,
        num_restarts=_N_RESTARTS,
        raw_samples=_N_RAW_SAMPLES,
        fixed=fixed_parameters,
    )

    if (
        not torch.isfinite(candidate).all()
        or torch.isnan(score).any()
        or torch.isposinf(score).any()
    ):
        raise IncompatibilityError(
            f"Stock acquisition optimization returned invalid values for node "
            f"'{plan.node}'."
        )
    floor = score.new_tensor(-(torch.finfo(score.dtype).max ** 0.25))
    if torch.isneginf(score).all() or (score == floor).all():
        return None

    values = configuration_from_comp_rep(model.dag._configuration_space, candidate)
    return values.iloc[0], score.reshape(-1)[0]


def _make_stock_batch_acquisition(
    *,
    model: MultiStepModel,
    data: MultiStepData,
    experiments: Mapping[str, Any],
    plans: tuple[_ExecutablePlan, ...],
    pending: tuple[_PendingAction, ...],
    branches: tuple[BoAcquisitionFunction, ...],
    score_scale: ScoreScale,
    feasibility_threshold: float,
    cost_mode: CostMode,
) -> BoAcquisitionFunction:
    """Create an acquisition adapter that optimizes plans with configurations.

    Each optimizer candidate contains a categorical plan index. Mixed BoTorch
    optimization adds selected candidates to ``X_pending`` between q slots; the
    adapter uses those indices to make exhausted nodes and reused contexts
    infeasible before scoring the next candidate.

    Args:
        model: The fitted multi-step network model.
        data: The real measurement store.
        experiments: The current experiment snapshots.
        plans: The capacity-feasible plan choices for the requested batch.
        pending: Actions already reserved by the campaign.
        branches: Pending-conditioned stock acquisition functions.
        score_scale: The representation used by the acquisition gains.
        feasibility_threshold: Minimum local success probability.
        cost_mode: The cost basis used to weight each slot's incremental gain.

    Returns:
        A BoTorch acquisition over configuration codes and one plan-index dimension.
    """
    import torch
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.utils.transforms import t_batch_mode_transform

    from ..layout.configuration import _ConfigurationCodeSpace
    from .base import _score_actions

    dag = model.dag
    configuration_space = dag._configuration_space
    code_space = _ConfigurationCodeSpace.from_layout(configuration_space)
    configuration_dimension = code_space.dimension
    output_dimension = len(configuration_space.comp_rep_columns)
    plan_fixed_values: list[dict[int, float]] = []
    column_indices = {
        column: index
        for index, column in enumerate(configuration_space.comp_rep_columns)
    }
    for plan in plans:
        fixed = _stock_fixed_parameters(plan, experiments, data, dag)
        transformed = configuration_space.transform(
            pd.DataFrame([fixed]), allow_missing=True
        )
        plan_fixed_values.append(
            {
                column_indices[cast(str, column)]: float(value)
                for column, value in transformed.iloc[0].items()
            }
        )

    def decode(codes: Tensor) -> tuple[Tensor, Tensor]:
        """Decode configuration codes and apply the selected plan's fixed values."""
        plan_codes = codes[..., configuration_dimension]
        rounded_plan_codes = plan_codes.round()
        if (
            ((plan_codes - rounded_plan_codes).abs() > 1e-6).any()
            or (rounded_plan_codes < 0).any()
            or (rounded_plan_codes >= len(plans)).any()
        ):
            raise IncompatibilityError(
                "The mixed optimizer returned an invalid executable-plan code."
            )
        plan_indices = rounded_plan_codes.long()
        configurations = code_space.decode(codes[..., :configuration_dimension])
        if output_dimension == 0:
            return configurations, plan_indices

        columns: list[Tensor] = []
        for column_index in range(output_dimension):
            fixed_values = [fixed.get(column_index) for fixed in plan_fixed_values]
            if not any(value is not None for value in fixed_values):
                columns.append(configurations[..., column_index : column_index + 1])
                continue
            fixed_mask = torch.as_tensor(
                [value is not None for value in fixed_values],
                dtype=torch.bool,
                device=codes.device,
            )
            fixed_tensor = codes.new_tensor(
                [0.0 if value is None else value for value in fixed_values]
            )
            selected_mask = fixed_mask[plan_indices]
            selected_values = fixed_tensor[plan_indices]
            value = torch.where(
                selected_mask, selected_values, configurations[..., column_index]
            )
            columns.append(value.unsqueeze(-1))
        return torch.cat(columns, dim=-1), plan_indices

    def actions_from_codes(codes: Tensor) -> tuple[_PendingAction, ...]:
        """Project encoded batch candidates onto their executable local actions."""
        configurations, plan_indices = decode(codes)
        flat_configurations = configurations.reshape(
            plan_indices.numel(), output_dimension
        )
        flat_plan_indices = plan_indices.reshape(-1).tolist()
        actions: list[_PendingAction] = []
        for configuration, plan_index in zip(
            flat_configurations, flat_plan_indices, strict=True
        ):
            values = configuration_from_comp_rep(
                configuration_space, configuration.unsqueeze(0)
            ).iloc[0]
            actions.append(_project_candidate(plans[plan_index], values, dag=dag))
        return tuple(actions)

    def allowed_candidates(
        plan_indices: Tensor,
        previous_plan_indices: Tensor | None,
    ) -> Tensor:
        """Return the hard capacity and context-uniqueness mask for candidates."""
        previous_indices = (
            []
            if previous_plan_indices is None
            else previous_plan_indices.reshape(-1).tolist()
        )
        previous_contexts = set(previous_indices)
        previous_counts = Counter(plans[index].node for index in previous_indices)
        pending_counts = Counter(action.node for action in pending)

        if plan_indices.shape[-1] == 1:
            allowed_by_plan = []
            for index, plan in enumerate(plans):
                capacity = dag.node_by_name[plan.node].max_concurrent_executions
                allowed = index not in previous_contexts
                allowed = allowed and (
                    capacity is None
                    or pending_counts[plan.node] + previous_counts[plan.node] < capacity
                )
                allowed_by_plan.append(allowed)
            allowed_tensor = torch.as_tensor(
                allowed_by_plan, dtype=torch.bool, device=plan_indices.device
            )
            return allowed_tensor[plan_indices]

        q = plan_indices.shape[-1]
        rows = plan_indices.reshape(-1, q)
        row_allowed: list[bool] = []
        for row in rows.tolist():
            contexts = set(previous_contexts)
            counts = pending_counts + previous_counts
            is_allowed = True
            for index in row:
                plan = plans[index]
                capacity = dag.node_by_name[plan.node].max_concurrent_executions
                if index in contexts or (
                    capacity is not None and counts[plan.node] >= capacity
                ):
                    is_allowed = False
                    break
                contexts.add(index)
                counts[plan.node] += 1
            row_allowed.append(is_allowed)
        return (
            torch.as_tensor(row_allowed, dtype=torch.bool, device=plan_indices.device)
            .reshape(*plan_indices.shape[:-1], 1)
            .expand_as(plan_indices)
        )

    class _StockBatchAcquisition(BoAcquisitionFunction):
        """Apply plan-aware capacity and local risk to stock q-acquisition gains."""

        def __init__(self, acquisition_model: Any) -> None:
            super().__init__(model=acquisition_model)
            self.X_pending = cast(Any, None)

        @override
        @cast(
            "Callable[[Callable[..., Tensor]], Callable[..., Tensor]]",
            t_batch_mode_transform(expected_q=None),
        )
        def forward(self, X: Tensor) -> Tensor:
            scores = X.new_full(X.shape[:-2], -(torch.finfo(X.dtype).max ** 0.25))
            plan_indices = X[..., configuration_dimension].round().long()
            previous_codes = self.X_pending
            previous_indices = (
                None
                if previous_codes is None
                else previous_codes[..., configuration_dimension].round().long()
            )
            capacity_mask = allowed_candidates(plan_indices, previous_indices)
            configurations, _ = decode(X)
            previous_actions = (
                () if previous_codes is None else actions_from_codes(previous_codes)
            )
            current_pending = (*pending, *previous_actions)

            probability_columns: list[Tensor] = []
            for q_index in range(plan_indices.shape[-1]):
                slot_plan_indices = plan_indices[..., q_index]
                slot_configurations = configurations[..., q_index : q_index + 1, :]
                slot_probabilities = X.new_zeros(slot_plan_indices.shape)
                for index, plan in enumerate(plans):
                    plan_probabilities = _stock_action_probability(
                        model,
                        plan,
                        slot_configurations,
                        current_pending,
                    )
                    slot_probabilities = torch.where(
                        slot_plan_indices == index,
                        plan_probabilities,
                        slot_probabilities,
                    )
                probability_columns.append(slot_probabilities)
            probabilities = torch.stack(probability_columns, dim=-1)
            if (
                not torch.isfinite(probabilities).all()
                or (probabilities < 0).any()
                or (probabilities > 1).any()
            ):
                raise IncompatibilityError(
                    "Local success probabilities must be finite values in [0, 1]."
                )

            admissible = probabilities > 0
            if feasibility_threshold > 0:
                admissible &= probabilities >= feasibility_threshold
            admissible &= capacity_mask
            batch_admissible = admissible.all(dim=-1)
            if not bool(batch_admissible.any()):
                return scores

            selected_configurations = configurations[batch_admissible]
            raw_score = _reduce_score_branches(
                torch.stack([branch(selected_configurations) for branch in branches]),
                scale=score_scale,
            )
            selected_probabilities = probabilities[batch_admissible]
            selected_plan_indices = plan_indices[batch_admissible]
            costs = X.new_tensor(
                [_get_action_cost(dag, plan, cost_mode) for plan in plans]
            )[selected_plan_indices]

            if X.shape[-2] == 1:
                weighted_score = _score_actions(
                    raw_score,
                    selected_probabilities[..., 0],
                    1.0,
                    scale=score_scale,
                )
                selected_costs = costs[..., 0]
                if score_scale == "linear":
                    weighted_score = weighted_score / selected_costs
                else:
                    weighted_score = weighted_score - selected_costs.log()
            else:
                average_action_weight = (selected_probabilities / costs).mean(dim=-1)
                weighted_score = _score_actions(
                    raw_score,
                    average_action_weight,
                    1.0,
                    scale=score_scale,
                )

            floor = -(torch.finfo(weighted_score.dtype).max ** 0.25)
            if (
                torch.isnan(weighted_score).any()
                or torch.isposinf(weighted_score).any()
            ):
                raise IncompatibilityError(
                    "The stock acquisition returned an invalid batch score."
                )
            if (torch.isfinite(weighted_score) & (weighted_score <= floor)).any():
                raise IncompatibilityError("Stock acquisition score is too small.")
            scores[batch_admissible] = torch.where(
                torch.isfinite(weighted_score), weighted_score, floor
            )
            return scores

        @override
        def set_X_pending(self, X_pending: Tensor | None = None) -> None:
            pending_configurations = None if X_pending is None else decode(X_pending)[0]
            for branch in branches:
                branch.set_X_pending(pending_configurations)
            super().set_X_pending(X_pending)

        def actions_from_codes(self, codes: Tensor) -> tuple[_PendingAction, ...]:
            """Project encoded candidates onto their selected plans."""
            return actions_from_codes(codes)

    return _StockBatchAcquisition(branches[0].model)


def _optimize_stock_batch(
    *,
    model: MultiStepModel,
    data: MultiStepData,
    experiments: Mapping[str, Any],
    plans: tuple[_ExecutablePlan, ...],
    pending: tuple[_PendingAction, ...],
    branches: tuple[BoAcquisitionFunction, ...],
    batch_size: int,
    feasibility_threshold: float,
    first_new_id: int,
    score_scale: ScoreScale,
    cost_mode: CostMode,
) -> list[_PendingAction]:
    """Optimize a capacity-feasible stock q-batch across executable plans.

    Args:
        model: The fitted multi-step network model.
        data: The real measurement store.
        experiments: The current experiment snapshots.
        plans: Executable local node contexts.
        pending: Actions already reserving capacity.
        branches: Pending-conditioned stock acquisitions.
        batch_size: The number of node actions to recommend.
        feasibility_threshold: Minimum local success probability.
        first_new_id: The first unused numeric experiment identifier.
        score_scale: The representation used by the acquisition gains.
        cost_mode: The cost basis used to weight action gains.

    Returns:
        The actions in sequential acquisition order.

    Raises:
        IncompatibilityError: If the mixed optimizer returns invalid or
            capacity-infeasible candidates, or the requested batch cannot be
            generated from executable plan contexts.
        InfeasibilityError: If a candidate cannot satisfy the local success
            threshold.
    """
    import torch
    from botorch.optim import optimize_acqf_mixed_alternating

    from ..layout.configuration import (
        _MIXED_OPTIMIZER_SETTINGS,
        _ConfigurationCodeSpace,
        _validate_optimizer_api,
        _validated_candidate,
    )

    dag = model.dag
    plan_choices = make_batch_plan_choices(
        plans,
        pending,
        dag,
        batch_size=batch_size,
        first_new_id=first_new_id,
    )
    configuration_space = dag._configuration_space
    code_space = _ConfigurationCodeSpace.from_layout(configuration_space)
    reference = next(model.parameters())
    bounds = code_space.bounds_as_tensor(dtype=reference.dtype, device=reference.device)
    selector_bounds = reference.new_tensor([[0.0], [float(len(plan_choices) - 1)]])
    bounds = torch.cat((bounds, selector_bounds), dim=-1)
    selector_index = code_space.dimension
    cat_dims = dict(code_space.cat_dims)
    cat_dims[selector_index] = tuple(float(index) for index in range(len(plan_choices)))
    acquisition = _make_stock_batch_acquisition(
        model=model,
        data=data,
        experiments=experiments,
        plans=plan_choices,
        pending=pending,
        branches=branches,
        score_scale=score_scale,
        feasibility_threshold=feasibility_threshold,
        cost_mode=cost_mode,
    )
    _validate_optimizer_api(has_discrete_parameters=True, batch_size=batch_size)
    devices = (
        [
            reference.device.index
            if reference.device.index is not None
            else torch.cuda.current_device()
        ]
        if reference.device.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(_OPTIMIZER_SEED)
        if reference.device.type == "cuda":
            with torch.cuda.device(reference.device):
                torch.cuda.manual_seed(_OPTIMIZER_SEED)
        candidate, _ = optimize_acqf_mixed_alternating(
            acq_function=acquisition,
            bounds=bounds,
            discrete_dims=dict(code_space.discrete_dims) or None,
            cat_dims=cat_dims,
            q=batch_size,
            sequential=True,
            num_restarts=_N_RESTARTS,
            raw_samples=_N_RAW_SAMPLES,
            options=dict(_MIXED_OPTIMIZER_SETTINGS),
            fixed_features=None,
        )

    if candidate is None:
        raise IncompatibilityError(
            "The mixed stock optimizer did not return a candidate batch."
        )
    candidate = _validated_candidate(
        candidate, code_space.dimension + 1, batch_size=batch_size
    )
    candidate_codes = candidate[:, : code_space.dimension]
    code_space.validate_codes(candidate_codes)
    code_bounds = code_space.bounds_as_tensor(
        dtype=candidate.dtype, device=candidate.device
    )
    if (candidate_codes < code_bounds[0]).any() or (
        candidate_codes > code_bounds[1]
    ).any():
        raise IncompatibilityError(
            "The mixed stock optimizer returned a configuration code outside its "
            "bounds."
        )

    floor = -(torch.finfo(candidate.dtype).max ** 0.25)
    for index in range(batch_size):
        acquisition.set_X_pending(candidate[:index] if index else None)
        score = acquisition(candidate[index].unsqueeze(-2)).reshape(-1)
        if (
            score.numel() != 1
            or not torch.isfinite(score).all()
            or score.item() <= floor
        ):
            raise InfeasibilityError(
                "The stock acquisition could not generate a fully feasible batch "
                f"of {batch_size} actions at the configured local success threshold."
            )

    acquisition.set_X_pending(None)
    return cast(Any, acquisition).actions_from_codes(candidate)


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
    """Generate stock recommendations over executable local plans.

    The stock acquisition retains its global-configuration semantics, while each
    executable context constrains already measured parameters and projects the
    optimized configuration onto its concrete local action. For batches, the stock
    policy jointly optimizes configurations and executable-plan identity; each
    sequential q slot uses earlier candidates as pending and applies node capacity
    before candidate scoring. Local feasibility and cost weighting are also applied
    within this policy.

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
        first_new_id: The first unused identifier for new plan contexts created to
            fill a batch.
        execution_mode: Whether global reference rows must be process-complete or
            may be composed from successful real references across experiments.
        cost_mode: The cost basis used for scoring each executable action.
        call_seed: Local model-reference seed from the caller. If omitted, the stock
            helper draws one from Torch's current random generator.

    Returns:
        The generated executable actions in sequential acquisition order.

    Raises:
        IncompatibilityError: If the DAG is unsupported, required reference
            measurements are unavailable, an acquisition score is invalid, or the
            requested batch cannot be filled by executable plan contexts.
        InfeasibilityError: If no candidate reaches the local success threshold.
    """
    from .mrei import ModelReferenceExpectedImprovement

    if isinstance(acquisition_function, qNegIntegratedPosteriorVariance):
        raise IncompatibilityError(
            f"{type(acquisition_function).__name__} samples discrete candidates as "
            "integration points, which the observed transformation view cannot "
            "enumerate."
        )
    if not plans:
        raise IncompatibilityError("No executable node remains in any open experiment.")

    if isinstance(acquisition_function, ModelReferenceExpectedImprovement):
        if call_seed is None:
            from .mrei.acquisition import _draw_model_reference_seed

            call_seed = _draw_model_reference_seed()
        branches = acquisition_function.make_botorch_branches(
            model, pending, call_seed=call_seed, data=data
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
    if batch_size > 1:
        return _optimize_stock_batch(
            model=model,
            data=data,
            experiments=experiments,
            plans=plans,
            pending=pending,
            branches=branches,
            batch_size=batch_size,
            feasibility_threshold=feasibility_threshold,
            first_new_id=first_new_id,
            score_scale=score_scale,
            cost_mode=cost_mode,
        )

    scored: list[tuple[_PendingAction, Tensor]] = []
    for plan in plans:
        fixed = _stock_fixed_parameters(plan, experiments, data, model.dag)
        optimized = _optimize_stock_context(
            model=model,
            plan=plan,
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
        scored.append((_project_candidate(plan, candidate, dag=model.dag), score))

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
                f"The stock acquisition returned an invalid score "
                f"{value!r} for node '{action.node}'."
            )
        if math.isinf(value) and value < 0:
            rejected_for_risk = True
            continue
        if contains_action(
            pending, node=action.node, inputs=action.inputs, dag=model.dag
        ):
            continue
        if _remaining_node_capacity(action.node, pending, model.dag) == 0:
            continue
        options.append((value, index, action))

    if not options:
        if rejected_for_risk:
            raise InfeasibilityError(
                "No executable action reaches the local success threshold "
                f"{feasibility_threshold}."
            )
        raise IncompatibilityError(
            "The stock acquisition returned no capacity-feasible executable action."
        )
    return [max(options, key=lambda item: (item[0], -item[1]))[2]]
