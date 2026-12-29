"""Tests for campaign-wide pending execution capacity on multi-step nodes."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any, Literal

import pandas as pd
import pytest
import torch
from typing_extensions import override

from baybe.acquisition import qExpectedImprovement
from baybe.exceptions import IncompatibilityError
from baybe.multistep import (
    DirectPartialKnowledgeGradientFN,
    FeasibilityCondition,
    MultiStepCampaign,
    MultiStepDAG,
    MultiStepData,
    MultiStepNode,
)
from baybe.multistep import campaign as multistep_campaign
from baybe.multistep.acquisition import graph_aware as graph_aware_acquisition
from baybe.multistep.acquisition import stock as stock_acquisition
from baybe.multistep.acquisition.base import make_batch_plan_choices
from baybe.multistep.data import (
    NodeMeasurement,
    RepeatedMeasurementWarning,
    _EvaluationRef,
    _ExecutablePlan,
    _Experiment,
    _get_feasibility_label,
    _PendingAction,
    make_executable_plans,
    pending_actions,
    register_action,
)
from baybe.objectives.pareto import ParetoObjective
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.recommenders.meta.sequential import TwoPhaseMetaRecommender
from baybe.recommenders.pure.bayesian.botorch import BotorchRecommender
from baybe.targets.numerical import NumericalTarget


def _parameter(name: str) -> NumericalContinuousParameter:
    """Create a continuous parameter with a stable unit interval."""
    return NumericalContinuousParameter(name, (0.0, 1.0))


def _two_root_dag(
    *, capacity: int | None = 2, other_capacity: int | None = None
) -> MultiStepDAG:
    """Create two independent roots, one of which may have a capacity limit."""
    limited = MultiStepNode(
        name="limited",
        output="limited_output",
        inputs=(_parameter("x"),),
        max_concurrent_executions=capacity,
    )
    other = MultiStepNode(
        name="other",
        output="other_output",
        inputs=(_parameter("z"),),
        max_concurrent_executions=other_capacity,
    )
    return MultiStepDAG(
        nodes=(limited, other),
        objective=ParetoObjective(
            targets=(NumericalTarget("limited_output"), NumericalTarget("other_output"))
        ),
    )


def _single_node_dag(*, capacity: int | None = 1) -> MultiStepDAG:
    """Create a one-node DAG with optional execution capacity."""
    node = MultiStepNode(
        name="root",
        output="utility",
        inputs=(_parameter("x"),),
        max_concurrent_executions=capacity,
    )
    return MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )


def _capacity_chain_state() -> tuple[MultiStepDAG, MultiStepData]:
    """Create a chain with a full root and an executable child."""
    limited = MultiStepNode(
        name="limited",
        output="limited_output",
        inputs=(_parameter("x"),),
        max_concurrent_executions=1,
    )
    child = MultiStepNode(
        name="child",
        output="utility",
        inputs=(_parameter("z"),),
        parents=(limited,),
    )
    dag = MultiStepDAG(
        nodes=(limited, child),
        objective=NumericalTarget("utility").to_objective(),
    )
    measurement = NodeMeasurement(
        node="limited",
        inputs={"x": 0.4},
        output=0.5,
        experiment_id="exp-2",
    )
    contexts = {
        "exp-1": _Experiment(
            experiment_id="exp-1",
            pending={"limited": _pending_action("exp-1", 0.1)},
        ),
        "exp-2": _Experiment(
            experiment_id="exp-2",
            bindings={"limited": _EvaluationRef(index=0, node="limited")},
        ),
    }
    data = MultiStepData(measurements=(measurement,)).with_process_state(contexts, 2)
    data.validate(dag)
    return dag, data


class _CapacityGraphPolicy:
    """Structural graph-aware policy for recommendation dispatch tests."""

    gain_scale: Literal["linear"] = "linear"
    supports_signed_gains = False

    def validate_context(
        self, dag: MultiStepDAG, data: MultiStepData, batch_size: int
    ) -> None:
        """Accept the test DAG and requested batch."""

    def validate_model(self, model: Any) -> None:
        """Accept the test model."""

    def make_gain_function(
        self, model: Any, pending: tuple[_PendingAction, ...] = ()
    ) -> Any:
        """Provide a placeholder gain function for the structural contract."""
        return lambda *_args: None


def _pending_action(
    experiment_id: str, value: float, *, node: str = "limited"
) -> _PendingAction:
    """Create a pending action with a distinct local input."""
    input_name = "x" if node == "limited" else "z"
    return _PendingAction(
        node=node,
        inputs={input_name: value},
        experiment_id=experiment_id,
    )


def _contexts_for(*actions: _PendingAction) -> dict[str, _Experiment]:
    """Place pending actions into separate experiment contexts."""
    return {
        action.experiment_id: _Experiment(
            experiment_id=action.experiment_id,
            pending={action.node: action},
        )
        for action in actions
    }


@pytest.mark.parametrize(
    ("capacity", "expected"),
    [
        pytest.param(None, None, id="unlimited-default"),
        pytest.param(1, 1, id="one"),
        pytest.param(3, 3, id="positive-integer"),
    ],
)
def test_node_capacity_accepts_unlimited_and_positive_integers(
    capacity: int | None, expected: int | None
) -> None:
    """Accept an unlimited default or an explicit positive integer limit."""
    node = MultiStepNode(
        name="root",
        output="utility",
        inputs=(_parameter("x"),),
        max_concurrent_executions=capacity,
    )

    assert node.max_concurrent_executions == expected


@pytest.mark.parametrize(
    ("capacity", "exception"),
    [
        pytest.param(True, TypeError, id="boolean"),
        pytest.param(1.0, TypeError, id="float"),
        pytest.param(0, ValueError, id="zero"),
        pytest.param(-1, ValueError, id="negative"),
    ],
)
def test_node_capacity_rejects_nonpositive_or_noninteger_values(
    capacity: Any, exception: type[Exception]
) -> None:
    """Reject values that are not genuine positive integers."""
    with pytest.raises(exception, match="max_concurrent_executions"):
        MultiStepNode(
            name="root",
            output="utility",
            inputs=(_parameter("x"),),
            max_concurrent_executions=capacity,
        )


def test_dag_capacity_roundtrip_and_legacy_snapshot_default() -> None:
    """Preserve configured limits and load node snapshots without the field."""
    dag = _single_node_dag(capacity=2)
    snapshot = dag.to_dict()

    restored = MultiStepDAG.from_dict(snapshot)
    legacy_snapshot = deepcopy(snapshot)
    legacy_snapshot["nodes"][0].pop("max_concurrent_executions")
    restored_legacy = MultiStepDAG.from_dict(legacy_snapshot)

    assert restored.node_by_name["root"].max_concurrent_executions == 2
    assert restored_legacy.node_by_name["root"].max_concurrent_executions is None


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("process", id="process"),
        pytest.param("functional", id="functional"),
    ],
)
def test_full_node_capacity_filters_plans_across_experiments(mode: str) -> None:
    """Filter a full node while preserving plans for independent nodes."""
    dag = _two_root_dag(capacity=2)
    contexts = _contexts_for(
        _pending_action("exp-1", 0.1),
        _pending_action("exp-2", 0.2),
    )
    data = MultiStepData.empty().with_process_state(contexts, 2)
    data.validate(dag)

    plans = make_executable_plans(dag, data, contexts, mode=mode, first_new_id=3)

    assert plans
    assert {plan.node for plan in plans} == {"other"}


def test_over_capacity_pending_state_fails_validation() -> None:
    """Reject persisted pending actions that exceed their node's configured limit."""
    dag = _two_root_dag(capacity=2)
    contexts = _contexts_for(
        _pending_action("exp-1", 0.1),
        _pending_action("exp-2", 0.2),
        _pending_action("exp-3", 0.3),
    )
    data = MultiStepData.empty().with_process_state(contexts, 3)

    with pytest.raises(
        IncompatibilityError, match="exceed its max_concurrent_executions=2"
    ):
        data.validate(dag)


def test_registration_reserves_distinct_inputs_until_capacity_is_full() -> None:
    """Allow distinct actions across experiments up to the configured limit."""
    dag = _two_root_dag(capacity=2)
    data = MultiStepData.empty()
    contexts, counter = register_action(
        {},
        0,
        experiment_id="exp-1",
        node="limited",
        inputs={"x": 0.1},
        parent_refs={},
        data=data,
        dag=dag,
    )
    contexts, counter = register_action(
        contexts,
        counter,
        experiment_id="exp-2",
        node="limited",
        inputs={"x": 0.2},
        parent_refs={},
        data=data,
        dag=dag,
    )

    with pytest.raises(
        IncompatibilityError, match="reached its max_concurrent_executions=2"
    ):
        register_action(
            contexts,
            counter,
            experiment_id="exp-3",
            node="limited",
            inputs={"x": 0.3},
            parent_refs={},
            data=data,
            dag=dag,
        )

    assert len(pending_actions(contexts)) == 2


def test_registration_still_rejects_an_identical_pending_action() -> None:
    """Keep global node-and-input duplicate protection when capacity is available."""
    dag = _two_root_dag(capacity=2)
    data = MultiStepData.empty()
    contexts, counter = register_action(
        {},
        0,
        experiment_id="exp-1",
        node="limited",
        inputs={"x": 0.25},
        parent_refs={},
        data=data,
        dag=dag,
    )

    with pytest.raises(IncompatibilityError, match="An identical action"):
        register_action(
            contexts,
            counter,
            experiment_id="exp-2",
            node="limited",
            inputs={"x": 0.25},
            parent_refs={},
            data=data,
            dag=dag,
        )


def test_pending_experiment_node_pair_cannot_be_registered_twice() -> None:
    """Keep one in-flight reservation for each experiment/node pair."""
    dag = _two_root_dag(capacity=2)
    data = MultiStepData.empty()
    contexts, counter = register_action(
        {},
        0,
        experiment_id="exp-1",
        node="limited",
        inputs={"x": 0.1},
        parent_refs={},
        data=data,
        dag=dag,
    )

    with pytest.raises(IncompatibilityError, match="already has a pending action"):
        register_action(
            contexts,
            counter,
            experiment_id="exp-1",
            node="limited",
            inputs={"x": 0.2},
            parent_refs={},
            data=data,
            dag=dag,
        )


def test_batch_plan_choices_expand_new_plans_with_remaining_capacity() -> None:
    """Create distinct optimizer plan codes only for available node capacity."""
    dag = _two_root_dag(capacity=2)
    plans = (
        _ExecutablePlan(experiment_id="exp-1", node="limited", is_new=True),
        _ExecutablePlan(experiment_id="exp-2", node="other", is_new=True),
    )
    pending = (_pending_action("exp-3", 0.1),)

    choices = make_batch_plan_choices(plans, pending, dag, batch_size=2, first_new_id=4)

    assert sum(plan.node == "limited" for plan in choices) == 1
    assert sum(plan.node == "other" for plan in choices) == 2
    assert len({plan.experiment_id for plan in choices}) == len(choices)


def test_batch_plan_choices_reject_a_capacity_limited_underfilled_batch() -> None:
    """Fail before optimization when all node capacities cannot fill the batch."""
    dag = _two_root_dag(capacity=1, other_capacity=1)
    plans = (
        _ExecutablePlan(experiment_id="exp-1", node="limited", is_new=True),
        _ExecutablePlan(experiment_id="exp-2", node="other", is_new=True),
    )

    with pytest.raises(IncompatibilityError, match="Only 2 distinct capacity-feasible"):
        make_batch_plan_choices(plans, (), dag, batch_size=3, first_new_id=3)


def test_graph_aware_batch_reoptimizes_after_each_capacity_limited_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Apply node capacity before optimizing each graph-aware batch slot."""
    dag = _two_root_dag(capacity=1, other_capacity=1)
    model = SimpleNamespace(dag=dag)
    plans = (
        _ExecutablePlan(experiment_id="exp-1", node="limited", is_new=True),
        _ExecutablePlan(experiment_id="exp-2", node="other", is_new=True),
    )
    calls: list[tuple[str, tuple[_PendingAction, ...]]] = []

    def optimize(
        *,
        problems: tuple[Any, ...],
        pending: tuple[_PendingAction, ...],
        **_kwargs: Any,
    ) -> tuple[_PendingAction, torch.Tensor]:
        plan = problems[0]
        calls.append((plan.node, pending))
        name = dag.node_by_name[plan.node].inputs[0].name
        action = _PendingAction(
            node=plan.node,
            inputs={**dict(plan.inputs), name: 0.25},
            experiment_id=plan.experiment_id,
            parent_refs=plan.parent_refs,
        )
        score = torch.tensor(10.0 if plan.node == "limited" else 9.0)
        return action, score

    monkeypatch.setattr(graph_aware_acquisition, "_optimize_node_actions", optimize)

    actions = graph_aware_acquisition.recommend_graph_aware(
        model,
        plans,
        acquisition=_CapacityGraphPolicy(),
        batch_size=2,
    )

    assert [action.node for action in actions] == ["limited", "other"]
    assert [(node, len(pending)) for node, pending in calls] == [
        ("limited", 0),
        ("other", 0),
        ("other", 1),
    ]
    assert calls[0][1] == calls[1][1] == ()
    assert calls[2][1] == (actions[0],)


def test_stock_q_batch_optimizes_plan_identity_with_capacity_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the capacity constraint inside mixed q-batch acquisition scoring."""
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.optim import optimize_acqf_mixed_alternating as installed_optimizer
    from botorch.utils.transforms import t_batch_mode_transform

    dag = _two_root_dag(capacity=1, other_capacity=1)
    plans = (
        _ExecutablePlan(experiment_id="exp-1", node="limited", is_new=True),
        _ExecutablePlan(experiment_id="exp-2", node="other", is_new=True),
    )
    model = SimpleNamespace(
        dag=dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )

    class ConstantAcquisition(BoAcquisitionFunction):
        """Provide a shape-compatible stock acquisition branch."""

        def __init__(self) -> None:
            super().__init__(model=torch.nn.Identity())

        @override
        @t_batch_mode_transform(expected_q=None)
        def forward(self, X: torch.Tensor) -> torch.Tensor:
            return X.new_ones(X.shape[:-2])

    monkeypatch.setattr(
        stock_acquisition,
        "_stock_action_probability",
        lambda _model, _plan, inputs, _pending: inputs.new_ones(inputs.shape[:-2]),
    )
    calls: dict[str, Any] = {}

    def optimize_mixed(
        acq_function: Any,
        bounds: torch.Tensor,
        discrete_dims: Any = None,
        cat_dims: Any = None,
        options: Any = None,
        q: int = 1,
        raw_samples: int = 1024,
        num_restarts: int = 20,
        post_processing_func: Any = None,
        sequential: bool = True,
        fixed_features: Any = None,
        inequality_constraints: Any = None,
        equality_constraints: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exercise the plan gate as the sequential optimizer adds candidates."""
        acquisition = acq_function
        selector = next(iter(cat_dims))
        candidates = bounds[:1].expand(2, -1).clone()
        candidates[:, :selector] = bounds[:, :selector].mean(dim=0)
        candidates[0, selector] = 0.0
        candidates[1, selector] = 1.0
        repeated = candidates[:1].clone()
        acquisition.set_X_pending(candidates[:1])
        repeated_score = acquisition(repeated).reshape(-1)
        second_score = acquisition(candidates[1:2]).reshape(-1)
        acquisition.set_X_pending(None)
        joint_score = acquisition(candidates.unsqueeze(0)).reshape(-1)
        calls.update(
            q=q,
            sequential=sequential,
            selector=selector,
            cat_dims=cat_dims,
            repeated_score=repeated_score.item(),
            second_score=second_score.item(),
            joint_score=joint_score.item(),
        )
        return candidates, joint_score

    optimize_mixed.__doc__ = installed_optimizer.__doc__
    monkeypatch.setattr("botorch.optim.optimize_acqf_mixed_alternating", optimize_mixed)

    actions = stock_acquisition._optimize_stock_batch(
        model=model,
        data=MultiStepData.empty(),
        experiments={},
        plans=plans,
        pending=(),
        branches=(ConstantAcquisition(),),
        batch_size=2,
        feasibility_threshold=1e-6,
        first_new_id=3,
        score_scale="linear",
        cost_mode="remaining",
    )

    assert calls["q"] == 2
    assert calls["sequential"] is True
    assert calls["selector"] == 2
    assert calls["cat_dims"] == {2: (0.0, 1.0)}
    assert calls["repeated_score"] < -1e70
    assert calls["second_score"] > 0.0
    assert calls["joint_score"] > 0.0
    assert [action.node for action in actions] == ["limited", "other"]


@pytest.mark.parametrize(
    "recommender_path",
    [pytest.param("graph-aware", id="graph-aware"), pytest.param("stock", id="stock")],
)
@pytest.mark.parametrize(
    ("batch_size", "underfilled"),
    [
        pytest.param(2, False, id="capacity-fills-batch"),
        pytest.param(3, True, id="capacity-underfills-batch"),
    ],
)
def test_campaign_graph_and_stock_batches_apply_capacity_atomically(
    recommender_path: str,
    batch_size: int,
    underfilled: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Apply node capacity within both acquisition-owned batch policies."""
    dag = _two_root_dag(capacity=1, other_capacity=1)
    data = MultiStepData.empty().with_process_state(
        {
            "exp-1": _Experiment(experiment_id="exp-1"),
            "exp-2": _Experiment(experiment_id="exp-2"),
        },
        2,
    )
    acquisition = (
        _CapacityGraphPolicy()
        if recommender_path == "graph-aware"
        else qExpectedImprovement()
    )
    campaign = MultiStepCampaign.from_dag(
        dag, data=data, acquisition_function=acquisition
    )
    recommender = campaign.recommender.recommender
    monkeypatch.setattr(
        TwoPhaseMetaRecommender,
        "select_recommender",
        lambda self, **kwargs: recommender,
    )
    fit_calls: list[bool] = []

    def record_fit() -> None:
        fit_calls.append(True)

    monkeypatch.setattr(campaign, "_fit_node_models", record_fit)
    campaign.model = SimpleNamespace(dag=dag)

    def choose_batch(
        plans: tuple[Any, ...],
        pending: tuple[_PendingAction, ...],
        requested_batch_size: int,
    ) -> list[_PendingAction]:
        choices = make_batch_plan_choices(
            plans,
            pending,
            dag,
            batch_size=requested_batch_size,
            first_new_id=campaign._first_new_identifier(),
        )

        def make_action(node: str, value: float) -> _PendingAction:
            plan = next(choice for choice in choices if choice.node == node)
            parameter = dag.node_by_name[node].inputs[0]
            return _PendingAction(
                node=node,
                inputs={**dict(plan.inputs), parameter.name: value},
                parent_refs=plan.parent_refs,
                experiment_id=plan.experiment_id,
            )

        return [make_action("limited", 0.1), make_action("other", 0.3)][
            :requested_batch_size
        ]

    if recommender_path == "graph-aware":

        def recommend_graph_aware(
            model: Any,
            plans: tuple[Any, ...],
            pending: tuple[_PendingAction, ...],
            **kwargs: Any,
        ) -> list[_PendingAction]:
            return choose_batch(plans, pending, kwargs["batch_size"])

        monkeypatch.setattr(
            multistep_campaign, "recommend_graph_aware", recommend_graph_aware
        )
    else:
        monkeypatch.setattr(
            BotorchRecommender,
            "_get_acquisition_function",
            lambda self, objective: SimpleNamespace(
                supports_multi_output=True,
                is_analytic=False,
                supports_batching=True,
                supports_pending_experiments=True,
            ),
        )
        monkeypatch.setattr(
            multistep_campaign, "_resolve_score_scale", lambda _: "linear"
        )

        def recommend_stock(
            model: Any,
            data: MultiStepData,
            experiments: Any,
            plans: tuple[Any, ...],
            pending: tuple[_PendingAction, ...],
            **kwargs: Any,
        ) -> list[_PendingAction]:
            return choose_batch(plans, pending, kwargs["batch_size"])

        monkeypatch.setattr(multistep_campaign, "recommend_stock", recommend_stock)

    previous_data = campaign.data
    if underfilled:
        with pytest.raises(
            IncompatibilityError, match="Only 2 distinct capacity-feasible"
        ):
            campaign.recommend(batch_size=batch_size)

        assert campaign.data is previous_data
        assert campaign.data._experiment_counter == 2
        assert pending_actions(campaign.data._contexts) == ()
        assert fit_calls == []
    else:
        recommendations = campaign.recommend(batch_size=batch_size)

        assert len(recommendations) == batch_size
        assert fit_calls == [True]
        assert set(recommendations["node"]) == {"limited", "other"}
        pending = pending_actions(campaign.data._contexts)
        assert sum(action.node == "limited" for action in pending) == 1
        assert sum(action.node == "other" for action in pending) == 1


@pytest.mark.parametrize(
    "recommender_path",
    [
        pytest.param("random", id="random"),
        pytest.param("direct", id="direct"),
        pytest.param("graph-aware", id="graph-aware"),
        pytest.param("stock", id="stock"),
    ],
)
def test_campaign_recommendation_paths_filter_full_nodes(
    recommender_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use only executable plans whose node capacity is not already full."""
    dag, data = _capacity_chain_state()
    acquisition = {
        "random": qExpectedImprovement(),
        "direct": DirectPartialKnowledgeGradientFN(),
        "graph-aware": _CapacityGraphPolicy(),
        "stock": qExpectedImprovement(),
    }[recommender_path]
    campaign = MultiStepCampaign.from_dag(
        dag, data=data, acquisition_function=acquisition
    )
    selected = (
        campaign.recommender.initial_recommender
        if recommender_path == "random"
        else campaign.recommender.recommender
    )
    monkeypatch.setattr(
        TwoPhaseMetaRecommender,
        "select_recommender",
        lambda self, **kwargs: selected,
    )
    monkeypatch.setattr(campaign, "_fit_node_models", lambda: None)
    campaign.model = SimpleNamespace(dag=dag)
    received_plans: list[Any] = []

    def make_action(plan: Any) -> _PendingAction:
        node = dag.node_by_name[plan.node]
        inputs = dict(plan.inputs)
        inputs.update({parameter.name: 0.6 for parameter in node.inputs})
        return _PendingAction(
            node=plan.node,
            inputs=inputs,
            parent_refs=plan.parent_refs,
            experiment_id=plan.experiment_id,
        )

    if recommender_path == "direct":

        def recommend_direct(
            model: Any,
            plans: tuple[Any, ...],
            pending: tuple[_PendingAction, ...],
            **kwargs: Any,
        ) -> tuple[_PendingAction, dict[str, Any]]:
            received_plans.extend(plans)
            return make_action(plans[0]), {}

        monkeypatch.setattr(multistep_campaign, "recommend_direct", recommend_direct)
    elif recommender_path == "graph-aware":

        def recommend_graph_aware(
            model: Any,
            plans: tuple[Any, ...],
            pending: tuple[_PendingAction, ...],
            **kwargs: Any,
        ) -> list[_PendingAction]:
            received_plans.extend(plans)
            return [make_action(plans[0])]

        monkeypatch.setattr(
            multistep_campaign, "recommend_graph_aware", recommend_graph_aware
        )
    elif recommender_path == "stock":
        monkeypatch.setattr(
            BotorchRecommender,
            "_get_acquisition_function",
            lambda self, objective: SimpleNamespace(
                supports_multi_output=True, is_analytic=False
            ),
        )
        monkeypatch.setattr(
            multistep_campaign, "_resolve_score_scale", lambda _: "linear"
        )

        def recommend_stock(
            model: Any,
            data: MultiStepData,
            experiments: Any,
            plans: tuple[Any, ...],
            pending: tuple[_PendingAction, ...],
            **kwargs: Any,
        ) -> list[_PendingAction]:
            received_plans.extend(plans)
            return [make_action(plans[0])]

        monkeypatch.setattr(multistep_campaign, "recommend_stock", recommend_stock)

    recommendations = campaign.recommend()

    assert recommendations["node"].tolist() == ["child"]
    assert set(campaign.pending_experiments["node"]) == {"limited", "child"}
    if recommender_path != "random":
        assert {plan.node for plan in received_plans} == {"child"}


@pytest.mark.parametrize(
    "recommender_path",
    [
        pytest.param("random", id="random"),
        pytest.param("direct", id="direct"),
        pytest.param("graph-aware", id="graph-aware"),
        pytest.param("stock", id="stock"),
    ],
)
@pytest.mark.parametrize(
    "mask",
    [
        pytest.param({"available_nodes": {"limited"}}, id="node-mask"),
        pytest.param(
            {"unavailable_pairs": {("exp-2", "child")}}, id="candidate-node-mask"
        ),
    ],
)
def test_recommendation_masks_return_empty_before_scoring(
    recommender_path: str,
    mask: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return no action when either mask removes the only executable plan."""
    dag, data = _capacity_chain_state()
    acquisition = {
        "random": qExpectedImprovement(),
        "direct": DirectPartialKnowledgeGradientFN(),
        "graph-aware": _CapacityGraphPolicy(),
        "stock": qExpectedImprovement(),
    }[recommender_path]
    campaign = MultiStepCampaign.from_dag(
        dag, data=data, acquisition_function=acquisition
    )
    selected = (
        campaign.recommender.initial_recommender
        if recommender_path == "random"
        else campaign.recommender.recommender
    )
    monkeypatch.setattr(
        TwoPhaseMetaRecommender,
        "select_recommender",
        lambda self, **kwargs: selected,
    )

    def fail_if_fitted() -> None:
        raise AssertionError("Masked plans must not be scored.")

    monkeypatch.setattr(campaign, "_fit_node_models", fail_if_fitted)
    previous_data = campaign.data

    recommendations = campaign.recommend(**mask)

    assert recommendations.empty
    assert campaign.data is previous_data


@pytest.mark.parametrize(
    "mask",
    [
        pytest.param({"available_nodes": {"missing"}}, id="unknown-available-node"),
        pytest.param(
            {"unavailable_pairs": {("exp-1", "missing")}}, id="unknown-pair-node"
        ),
    ],
)
def test_recommendation_rejects_unknown_mask_nodes_before_scoring(
    mask: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate both mask forms before fitting node models."""
    campaign = MultiStepCampaign.from_dag(_two_root_dag())

    def fail_if_fitted() -> None:
        raise AssertionError("Unknown mask nodes must fail before model fitting.")

    monkeypatch.setattr(campaign, "_fit_node_models", fail_if_fitted)

    with pytest.raises(ValueError, match="(?i)unknown.*node"):
        campaign.recommend(**mask)


def test_masked_recommendation_distinguishes_campaign_exhaustion() -> None:
    """Keep the existing exhaustion error when no executable plan existed."""
    dag = _single_node_dag(capacity=1)
    data = MultiStepData.empty()
    contexts, counter = register_action(
        {},
        0,
        experiment_id="exp-1",
        node="root",
        inputs={"x": 0.25},
        parent_refs={},
        data=data,
        dag=dag,
    )
    campaign = MultiStepCampaign.from_dag(
        dag, data=data.with_process_state(contexts, counter)
    )

    with pytest.raises(
        IncompatibilityError,
        match="The random stage found no executable local action",
    ):
        campaign.recommend(available_nodes=set())


def test_random_recommendation_underfill_does_not_publish_partial_reservations() -> (
    None
):
    """Keep campaign state unchanged if capacity cannot satisfy the full batch."""
    campaign = MultiStepCampaign.from_dag(
        _single_node_dag(capacity=1), acquisition_function=qExpectedImprovement()
    )
    previous_data = campaign.data

    with pytest.raises(IncompatibilityError, match="no executable local action"):
        campaign.recommend(batch_size=2)

    assert campaign.data is previous_data
    assert campaign.pending_experiments.empty
    assert campaign.data._experiment_counter == 0


def test_capacity_exhaustion_fails_before_fitting_node_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid model fitting when all executable plans are capacity-blocked."""
    node = MultiStepNode(
        name="root",
        output="utility",
        inputs=(_parameter("x"),),
        max_concurrent_executions=1,
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    measurement = NodeMeasurement(
        node="root",
        inputs={"x": 0.5},
        output=1.0,
        experiment_id="prior",
    )
    contexts = {"exp-1": _Experiment(experiment_id="exp-1")}
    contexts, counter = register_action(
        contexts,
        0,
        experiment_id="exp-1",
        node="root",
        inputs={"x": 0.25},
        parent_refs={},
        data=MultiStepData(measurements=(measurement,)),
        dag=dag,
    )
    data = MultiStepData(measurements=(measurement,)).with_process_state(
        contexts, counter
    )
    campaign = MultiStepCampaign.from_dag(
        dag, data=data, acquisition_function=qExpectedImprovement()
    )
    recommender = campaign.recommender.recommender
    monkeypatch.setattr(
        TwoPhaseMetaRecommender,
        "select_recommender",
        lambda self, **kwargs: recommender,
    )

    def fail_if_fitting() -> None:
        raise AssertionError("Node models must not be fitted without executable plans.")

    monkeypatch.setattr(campaign, "_fit_node_models", fail_if_fitting)

    with pytest.raises(
        IncompatibilityError, match="No executable node action is available"
    ):
        campaign.recommend()


@pytest.mark.parametrize(
    ("output", "expected_success"),
    [
        pytest.param(1.0, True, id="success"),
        pytest.param(-1.0, False, id="failure"),
    ],
)
def test_accepted_measurement_releases_capacity(
    output: float, expected_success: bool
) -> None:
    """Release a reservation only after an accepted successful or failed result."""
    node = MultiStepNode(
        name="root",
        output="utility",
        inputs=(_parameter("x"),),
        feasibility_conditions=(FeasibilityCondition("utility", ">=", 0.0),),
        max_concurrent_executions=1,
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    campaign = MultiStepCampaign.from_dag(
        dag, acquisition_function=qExpectedImprovement()
    )
    contexts, counter = register_action(
        {},
        0,
        experiment_id="exp-1",
        node="root",
        inputs={"x": 0.25},
        parent_refs={},
        data=campaign.data,
        dag=dag,
    )
    campaign.data = campaign.data.with_process_state(contexts, counter)
    reservation = campaign.data

    with pytest.raises(
        IncompatibilityError, match="does not match the recommended value"
    ):
        campaign.add_measurements(
            pd.DataFrame(
                [
                    {
                        "experiment_id": "exp-1",
                        "node": "root",
                        "x": 0.75,
                        "utility": output,
                    }
                ]
            )
        )

    assert campaign.data is reservation

    with pytest.raises(
        IncompatibilityError, match="reached its max_concurrent_executions=1"
    ):
        register_action(
            contexts,
            counter,
            experiment_id="exp-2",
            node="root",
            inputs={"x": 0.75},
            parent_refs={},
            data=campaign.data,
            dag=dag,
        )

    campaign.add_measurements(
        pd.DataFrame(
            [
                {
                    "experiment_id": "exp-1",
                    "node": "root",
                    "x": 0.25,
                    "utility": output,
                }
            ]
        )
    )
    contexts, counter = register_action(
        campaign.data._contexts,
        campaign.data._experiment_counter,
        experiment_id="exp-2",
        node="root",
        inputs={"x": 0.75},
        parent_refs={},
        data=campaign.data,
        dag=dag,
    )

    assert campaign.data._contexts["exp-1"].pending == {}
    assert contexts["exp-2"].pending["root"].node == "root"
    assert (
        _get_feasibility_label(node, campaign.data.measurements[0]) is expected_success
    )


def test_discarded_repeat_measurement_releases_capacity() -> None:
    """Release capacity when repeats-disabled handling discards a duplicate result."""
    dag = _single_node_dag(capacity=1)
    prior = NodeMeasurement(
        node="root",
        inputs={"x": 0.25},
        output=1.0,
        experiment_id="prior",
    )
    campaign = MultiStepCampaign.from_dag(
        dag,
        data=MultiStepData(measurements=(prior,)),
        allow_repeats=False,
    )
    contexts, counter = register_action(
        {},
        0,
        experiment_id="exp-1",
        node="root",
        inputs={"x": 0.25},
        parent_refs={},
        data=campaign.data,
        dag=dag,
    )
    campaign.data = campaign.data.with_process_state(contexts, counter)

    with pytest.warns(RepeatedMeasurementWarning, match="repeats an already stored"):
        campaign.add_measurements(
            pd.DataFrame(
                [
                    {
                        "experiment_id": "exp-1",
                        "node": "root",
                        "x": 0.25,
                        "utility": 2.0,
                    }
                ]
            )
        )

    assert campaign.data._contexts["exp-1"].pending == {}
    next_contexts, _ = register_action(
        campaign.data._contexts,
        campaign.data._experiment_counter,
        experiment_id="exp-2",
        node="root",
        inputs={"x": 0.75},
        parent_refs={},
        data=campaign.data,
        dag=dag,
    )

    assert next_contexts["exp-2"].pending["root"].inputs == {"x": 0.75}


def test_full_configuration_reserves_capacity_only_for_executable_actions() -> None:
    """Reserve a slot on recommendation and continue only after an accepted result."""
    root = MultiStepNode(
        name="root",
        output="root_output",
        inputs=(_parameter("x"),),
        max_concurrent_executions=1,
    )
    child = MultiStepNode(
        name="child",
        output="utility",
        inputs=(_parameter("z"),),
        parents=(root,),
        max_concurrent_executions=1,
    )
    dag = MultiStepDAG(
        nodes=(root, child), objective=NumericalTarget("utility").to_objective()
    )
    campaign = MultiStepCampaign.from_dag(
        dag, acquisition_function=qExpectedImprovement()
    )
    registered = campaign.register_configuration({"x": 0.25, "z": 0.75})
    experiment_id = registered.loc[0, "experiment_id"]

    assert campaign.pending_experiments.empty
    first_action = campaign.get_next_configuration_action(experiment_id)
    assert first_action.loc[0, "node"] == "root"
    assert campaign.pending_experiments["node"].tolist() == ["root"]

    campaign.add_measurements(
        pd.DataFrame(
            [
                {
                    "experiment_id": experiment_id,
                    "node": "root",
                    "x": 0.25,
                    "root_output": 0.5,
                }
            ]
        )
    )
    next_action = campaign.get_next_configuration_action(experiment_id)

    assert next_action.loc[0, "node"] == "child"
    assert campaign.pending_experiments["node"].tolist() == ["child"]
