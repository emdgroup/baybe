"""Requirement tests for executable actions and remaining-cost accounting.

Planning turns process state into concrete next actions. The required invariants
are fixed process order, one action per concrete input, pending reservations that
are neither re-offered nor charged again, and remaining costs that cover every
still-open node of the selected process.
"""

from __future__ import annotations

import pytest

from baybe.exceptions import IncompatibilityError
from baybe.multistep import (
    FeasibilityCondition,
    MultiStepContext,
    MultiStepDAG,
    MultiStepData,
    MultiStepNode,
)
from baybe.multistep.dag import ContextMode
from baybe.multistep.data import (
    NodeMeasurement,
    _EvaluationRef,
    _Experiment,
    _PendingAction,
    experiment_is_closed,
    make_executable_plans,
    register_action,
)
from baybe.objectives.pareto import ParetoObjective
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget


def _parameter(name: str):
    """Create a continuous parameter with a stable unit interval."""
    return NumericalContinuousParameter(name, (0.0, 1.0))


def _ref(index: int, node: str) -> _EvaluationRef:
    """Create a concrete evaluation reference."""
    return _EvaluationRef(index=index, node=node)


def _make_chain(
    mode: ContextMode = ContextMode.PARENT_OUTPUTS, *, failing_root: bool = False
) -> MultiStepDAG:
    """Create ``root -> mid -> leaf`` with costs 1, 2, and 4."""
    conditions = (FeasibilityCondition("root_out", ">=", 0.0),) if failing_root else ()
    root = MultiStepNode(
        name="root",
        output="root_out",
        inputs=(_parameter("x0"),),
        cost=1.0,
        feasibility_conditions=conditions,
    )
    mid = MultiStepNode(
        name="mid",
        output="mid_out",
        inputs=(_parameter("x1"),),
        parents=(root,),
        cost=2.0,
    )
    leaf = MultiStepNode(
        name="leaf",
        output="leaf_out",
        inputs=(_parameter("x2"),),
        parents=(mid,),
        cost=4.0,
    )
    return MultiStepDAG(
        nodes=(root, mid, leaf),
        objective=NumericalTarget("leaf_out").to_objective(),
        context=MultiStepContext(mode),
    )


def _make_fork() -> MultiStepDAG:
    """Create a fork/join with costs 1, 2, 4, and 8."""
    root = MultiStepNode(
        name="root", output="root_out", inputs=(_parameter("x0"),), cost=1.0
    )
    left = MultiStepNode(
        name="left",
        output="left_out",
        inputs=(_parameter("x1"),),
        parents=(root,),
        cost=2.0,
    )
    right = MultiStepNode(
        name="right",
        output="right_out",
        inputs=(_parameter("x2"),),
        parents=(root,),
        cost=4.0,
    )
    join = MultiStepNode(
        name="join",
        output="join_out",
        inputs=(_parameter("x3"),),
        parents=(left, right),
        cost=8.0,
    )
    return MultiStepDAG(
        nodes=(root, left, right, join),
        objective=NumericalTarget("join_out").to_objective(),
    )


def _root_measurement(output: float = 1.0, experiment_id: str = "exp-1"):
    """Create a root observation for the standard chain."""
    return NodeMeasurement(
        node="root",
        inputs={"x0": 0.1},
        output=output,
        experiment_id=experiment_id,
    )


def _mid_measurement():
    """Create a mid observation bound to the standard root reference."""
    return NodeMeasurement(
        node="mid",
        inputs={"x1": 0.2, "root_out": 1.0},
        output=2.0,
        experiment_id="exp-2",
        parent_refs={"root": _ref(0, "root")},
    )


def test_empty_process_offers_only_roots() -> None:
    """No child is executable before its parent has a successful measurement."""
    dag = _make_chain()

    plans = make_executable_plans(dag, MultiStepData.empty(), {}, mode="process")

    assert [plan.node for plan in plans] == ["root"]
    plan = plans[0]
    assert plan.is_new
    assert plan.experiment_id == "exp-1"
    assert plan.inputs == {}
    assert plan.remaining_cost == pytest.approx(1.0 + 2.0 + 4.0)


def test_successful_parent_unblocks_exactly_the_next_step() -> None:
    """The child is executable; the grandchild still waits for its own parent."""
    dag = _make_chain()
    data = MultiStepData.empty().add(_root_measurement())
    contexts = {
        "exp-1": _Experiment(experiment_id="exp-1", bindings={"root": _ref(0, "root")})
    }

    plans = make_executable_plans(dag, data, contexts, mode="process", first_new_id=2)

    by_node = {plan.node: plan for plan in plans}
    assert set(by_node) == {"root", "mid"}
    assert by_node["mid"].is_new is False
    assert by_node["mid"].experiment_id == "exp-1"
    assert dict(by_node["mid"].parent_refs) == {"root": _ref(0, "root")}
    assert by_node["mid"].inputs == {"root_out": 1.0}
    assert by_node["mid"].remaining_cost == pytest.approx(2.0 + 4.0)
    assert by_node["root"].is_new is True
    assert by_node["root"].remaining_cost == pytest.approx(1.0 + 2.0 + 4.0)


def test_planning_carries_the_configured_history_features() -> None:
    """A plan resolves parent inputs as well as outputs under the active context."""
    dag = _make_chain(ContextMode.PARENT_INPUTS_OUTPUTS)
    data = MultiStepData.empty().add(_root_measurement())
    contexts = {
        "exp-1": _Experiment(experiment_id="exp-1", bindings={"root": _ref(0, "root")})
    }

    plans = make_executable_plans(dag, data, contexts, mode="process")

    mid = next(plan for plan in plans if plan.node == "mid")
    assert dict(mid.inputs) == {"x0": 0.1, "root_out": 1.0}


def test_pending_action_is_not_reoffered_and_not_charged_again() -> None:
    """A reservation keeps its sibling executable without double-charging it."""
    dag = _make_fork()
    data = MultiStepData.empty().add(_root_measurement())
    left_pending = _PendingAction(
        node="left",
        inputs={"x1": 0.2, "root_out": 1.0},
        experiment_id="exp-1",
        parent_refs={"root": _ref(0, "root")},
    )
    contexts = {
        "exp-1": _Experiment(
            experiment_id="exp-1",
            bindings={"root": _ref(0, "root")},
            pending={"left": left_pending},
        )
    }

    plans = make_executable_plans(dag, data, contexts, mode="process", first_new_id=2)

    by_node = {plan.node: plan for plan in plans}
    assert set(by_node) == {"root", "right"}
    assert by_node["right"].remaining_cost == pytest.approx(4.0 + 8.0)
    assert by_node["root"].remaining_cost == pytest.approx(1.0 + 2.0 + 4.0 + 8.0)


def test_failed_node_closes_its_process_and_only_fresh_roots_remain() -> None:
    """A failure stops the open process; other processes may start from scratch."""
    dag = _make_chain(failing_root=True)
    data = MultiStepData.empty().add(_root_measurement(output=-1.0))
    context = _Experiment(experiment_id="exp-1", bindings={"root": _ref(0, "root")})

    assert experiment_is_closed(context, dag, data)

    plans = make_executable_plans(
        dag, data, {"exp-1": context}, mode="process", first_new_id=2
    )

    assert [plan.node for plan in plans] == ["root"]
    assert plans[0].is_new
    assert plans[0].experiment_id == "exp-2"
    assert plans[0].remaining_cost == pytest.approx(1.0 + 2.0 + 4.0)


def test_independent_roots_are_offered_together() -> None:
    """Disconnected processes can start independently."""
    first = MultiStepNode(name="a", output="a_out", inputs=(_parameter("x"),), cost=2.0)
    second = MultiStepNode(
        name="b", output="b_out", inputs=(_parameter("z"),), cost=3.0
    )
    dag = MultiStepDAG(
        nodes=(first, second),
        objective=ParetoObjective(
            targets=(NumericalTarget("a_out"), NumericalTarget("b_out"))
        ),
    )

    plans = make_executable_plans(dag, MultiStepData.empty(), {}, mode="process")

    assert {plan.node for plan in plans} == {"a", "b"}
    assert all(plan.remaining_cost == pytest.approx(5.0) for plan in plans)


def test_functional_mode_offers_every_node_with_successful_parents() -> None:
    """Functional planning composes real references across experiments."""
    dag = _make_chain()
    data = MultiStepData.empty().add(_root_measurement(), _mid_measurement())

    plans = make_executable_plans(dag, data, {}, mode="functional")

    by_node = {plan.node: plan for plan in plans}
    assert set(by_node) == {"root", "mid", "leaf"}
    assert by_node["mid"].inputs == {"root_out": 1.0}
    assert by_node["mid"].remaining_cost == pytest.approx(2.0 + 4.0)
    assert by_node["leaf"].inputs == {"mid_out": 2.0}
    assert by_node["leaf"].remaining_cost == pytest.approx(4.0)


def test_unknown_execution_mode_is_rejected() -> None:
    """There is no silent fallback for an unsupported planning mode."""
    with pytest.raises(IncompatibilityError, match="Unknown execution mode"):
        make_executable_plans(_make_chain(), MultiStepData.empty(), {}, mode="bogus")


def test_register_action_reserves_the_exact_real_lineage() -> None:
    """Reservation returns new state and keeps the caller's mapping unchanged."""
    dag = _make_chain()
    data = MultiStepData.empty().add(_root_measurement())
    original = {
        "exp-1": _Experiment(experiment_id="exp-1", bindings={"root": _ref(0, "root")})
    }

    updated, counter = register_action(
        original,
        0,
        experiment_id="exp-1",
        node="mid",
        inputs={"x1": 0.2, "root_out": 1.0},
        parent_refs={"root": _ref(0, "root")},
        data=data,
        dag=dag,
    )

    assert "mid" not in original["exp-1"].pending
    action = updated["exp-1"].pending["mid"]
    assert dict(action.inputs) == {"x1": 0.2, "root_out": 1.0}
    assert dict(action.parent_refs) == {"root": _ref(0, "root")}
    assert counter == 1


def test_register_action_rejects_inconsistent_parent_lineage() -> None:
    """A reservation cannot invent or omit a concrete parent observation."""
    dag = _make_chain()
    data = MultiStepData.empty().add(_root_measurement())

    with pytest.raises(IncompatibilityError, match="uses parent outputs"):
        register_action(
            {},
            0,
            experiment_id="exp-1",
            node="mid",
            inputs={"x1": 0.2, "root_out": 9.0},
            parent_refs={"root": _ref(0, "root")},
            data=data,
            dag=dag,
        )

    with pytest.raises(IncompatibilityError, match="must reference exactly"):
        register_action(
            {},
            0,
            experiment_id="exp-1",
            node="mid",
            inputs={"x1": 0.2, "root_out": 1.0},
            parent_refs={},
            data=data,
            dag=dag,
        )


def test_identical_action_cannot_be_reserved_twice() -> None:
    """The same node and local input remain unique across all open contexts."""
    dag = _make_chain()
    data = MultiStepData.empty()
    reserved, _ = register_action(
        {},
        0,
        experiment_id="exp-1",
        node="root",
        inputs={"x0": 0.1},
        parent_refs={},
        data=data,
        dag=dag,
    )

    with pytest.raises(IncompatibilityError, match="already pending"):
        register_action(
            reserved,
            0,
            experiment_id="exp-2",
            node="root",
            inputs={"x0": 0.1},
            parent_refs={},
            data=data,
            dag=dag,
        )


def test_plan_history_values_resolve_through_the_real_lineage() -> None:
    """Included parent inputs and outputs come from the referenced observations."""
    dag = _make_chain(ContextMode.PARENT_INPUTS_OUTPUTS)
    data = MultiStepData.empty().add(_root_measurement(), _mid_measurement())

    plans = make_executable_plans(dag, data, {}, mode="functional")

    by_node = {plan.node: plan for plan in plans}
    assert by_node["mid"].inputs == {"x0": 0.1, "root_out": 1.0}
    assert by_node["leaf"].inputs == {"x1": 0.2, "mid_out": 2.0}
