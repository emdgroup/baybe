"""Requirement tests for multi-step DAG topology and validation.

The DAG is the single source of truth for process order, node identity, owned
parameters, outputs, and the objective. These tests state the required invariants
and use deliberately unsorted declarations so that declaration order cannot be
mistaken for process order.
"""

from __future__ import annotations

import pytest

from baybe.exceptions import IncompatibilityError
from baybe.multistep import MultiStepDAG, MultiStepNode
from baybe.objectives.pareto import ParetoObjective
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget


def _parameter(name: str):
    """Create a continuous parameter with a stable unit interval."""
    return NumericalContinuousParameter(name, (0.0, 1.0))


def _make_diamond() -> MultiStepDAG:
    """Create a fork/join declared in an order unrelated to process order."""
    root = MultiStepNode(name="root", output="root_out", inputs=(_parameter("x0"),))
    left = MultiStepNode(
        name="left",
        output="left_out",
        inputs=(_parameter("x1"),),
        parents=(root,),
    )
    right = MultiStepNode(
        name="right",
        output="right_out",
        inputs=(_parameter("x2"),),
        parents=(root,),
    )
    join = MultiStepNode(
        name="join",
        output="join_out",
        inputs=(_parameter("x3"),),
        parents=(left, right),
    )
    return MultiStepDAG(
        nodes=(join, right, left, root),
        objective=NumericalTarget("join_out").to_objective(),
    )


def test_process_order_lists_every_node_after_its_parents() -> None:
    """Topological order must depend on edges, never on declaration order."""
    dag = _make_diamond()
    order = dag.topological_order

    assert set(order) == {"root", "left", "right", "join"}
    for node in dag.nodes:
        for parent in node.parents:
            assert order.index(parent.name) < order.index(node.name)


def test_relationships_are_derived_from_parent_references() -> None:
    """Parents, children, ancestors, and descendants follow the directed edges."""
    dag = _make_diamond()

    assert dag.parents_of("join") == ("left", "right")
    assert set(dag.children_of("root")) == {"left", "right"}
    assert set(dag.ancestors_of("join")) == {"root", "left", "right"}
    assert set(dag.descendants_of("root")) == {"left", "right", "join"}
    assert dag.ancestors_of("root") == ()
    assert dag.descendants_of("join") == ()


def test_leaf_nodes_are_the_graph_outputs() -> None:
    """Only nodes without children produce optimizable graph outputs."""
    dag = _make_diamond()

    assert dag.leaf_nodes == ("join",)
    assert dag.final_nodes == ("join",)
    assert dag.graph_output_names == ("join_out",)
    assert dag.final_output_dim == 1
    assert dag.target_by_output == {"join_out": dag.objective.targets[0]}


def test_multi_output_node_contributes_every_declared_output() -> None:
    """A leaf that produces several columns contributes all of them in order."""
    node = MultiStepNode(
        name="root",
        output=("ap", "pv"),
        inputs=(_parameter("x"),),
    )
    dag = MultiStepDAG(
        nodes=(node,),
        objective=ParetoObjective(
            targets=(NumericalTarget("ap"), NumericalTarget("pv"))
        ),
    )

    assert dag.graph_output_names == ("ap", "pv")
    assert dag.final_output_dim == 2
    assert dag.graph_output_nodes == ("root",)


def test_objective_must_target_leaf_outputs_only() -> None:
    """An intermediate output is not a graph output and cannot be optimized."""
    root = MultiStepNode(name="root", output="root_out", inputs=(_parameter("x"),))
    leaf = MultiStepNode(
        name="leaf",
        output="leaf_out",
        inputs=(_parameter("z"),),
        parents=(root,),
    )

    with pytest.raises(IncompatibilityError, match="graph output"):
        MultiStepDAG(
            nodes=(root, leaf),
            objective=NumericalTarget("root_out").to_objective(),
        )


def test_objective_must_cover_every_leaf_by_default() -> None:
    """All leaf outputs belong to the default optimization objective."""
    root = MultiStepNode(name="root", output="root_out", inputs=(_parameter("x"),))
    left = MultiStepNode(
        name="left", output="left_out", inputs=(_parameter("a"),), parents=(root,)
    )
    right = MultiStepNode(
        name="right", output="right_out", inputs=(_parameter("b"),), parents=(root,)
    )

    with pytest.raises(IncompatibilityError, match="must include every graph output"):
        MultiStepDAG(
            nodes=(root, left, right),
            objective=NumericalTarget("left_out").to_objective(),
        )

    partial = MultiStepDAG(
        nodes=(root, left, right),
        objective=NumericalTarget("right_out").to_objective(),
        allow_partial_leaf_objective=True,
    )
    assert partial.final_target_names == ("right_out",)
    assert partial.graph_output_names == ("left_out", "right_out")
    assert partial.objective_output_indices == (1,)


def test_root_requires_an_own_input() -> None:
    """A root without inputs has no experimental degree of freedom."""
    root = MultiStepNode(name="root", output="y")

    with pytest.raises(IncompatibilityError, match="at least one input"):
        MultiStepDAG(nodes=(root,), objective=NumericalTarget("y").to_objective())


def test_duplicate_node_names_are_rejected() -> None:
    """Node names are the identity used by measurements and process state."""
    first = MultiStepNode(name="same", output="a", inputs=(_parameter("x"),))
    second = MultiStepNode(name="same", output="b", inputs=(_parameter("z"),))

    with pytest.raises(IncompatibilityError, match="duplicate node names"):
        MultiStepDAG(
            nodes=(first, second),
            objective=ParetoObjective(
                targets=(NumericalTarget("a"), NumericalTarget("b"))
            ),
        )


def test_duplicate_outputs_are_rejected() -> None:
    """Output columns must be unambiguous across the whole graph."""
    root = MultiStepNode(name="root", output="y", inputs=(_parameter("x"),))
    leaf = MultiStepNode(
        name="leaf", output="y", inputs=(_parameter("z"),), parents=(root,)
    )

    with pytest.raises(IncompatibilityError, match="output names must be unique"):
        MultiStepDAG(nodes=(root, leaf), objective=NumericalTarget("y").to_objective())


def test_incompatible_duplicate_parameter_names_are_rejected() -> None:
    """Repeated names cannot identify different experimental dimensions."""
    root = MultiStepNode(name="root", output="root_out", inputs=(_parameter("x"),))
    leaf = MultiStepNode(
        name="leaf",
        output="leaf_out",
        inputs=(NumericalContinuousParameter("x", (0.0, 2.0)),),
        parents=(root,),
    )

    with pytest.raises(IncompatibilityError, match="Parameter 'x'.*root.*leaf"):
        MultiStepDAG(
            nodes=(root, leaf),
            objective=NumericalTarget("leaf_out").to_objective(),
        )


def test_outputs_must_not_shadow_parameters_or_reserved_columns() -> None:
    """Outputs, parameters, and bookkeeping columns live in one flat namespace."""
    root = MultiStepNode(name="root", output="root_out", inputs=(_parameter("x"),))
    leaf = MultiStepNode(
        name="leaf", output="x", inputs=(_parameter("z"),), parents=(root,)
    )
    with pytest.raises(IncompatibilityError, match="must not collide"):
        MultiStepDAG(nodes=(root, leaf), objective=NumericalTarget("x").to_objective())

    reserved = MultiStepNode(name="reserved", output="node", inputs=(_parameter("z"),))
    with pytest.raises(IncompatibilityError, match="reserved"):
        MultiStepDAG(
            nodes=(reserved,), objective=NumericalTarget("node").to_objective()
        )


def test_unknown_parent_is_rejected() -> None:
    """A parent object must belong to the same DAG."""
    external = MultiStepNode(
        name="external", output="external_out", inputs=(_parameter("x"),)
    )
    child = MultiStepNode(
        name="child", output="child_out", inputs=(_parameter("z"),), parents=(external,)
    )

    with pytest.raises(IncompatibilityError, match="unknown parent"):
        MultiStepDAG(
            nodes=(child,), objective=NumericalTarget("child_out").to_objective()
        )


def test_cycles_are_rejected() -> None:
    """A process order exists only for an acyclic graph."""
    first = MultiStepNode(name="first", output="first_out", inputs=(_parameter("x"),))
    second = MultiStepNode(
        name="second", output="second_out", inputs=(_parameter("z"),), parents=(first,)
    )
    object.__setattr__(first, "parents", (second,))

    with pytest.raises(IncompatibilityError, match="cycle"):
        MultiStepDAG(
            nodes=(first, second),
            objective=NumericalTarget("second_out").to_objective(),
        )


@pytest.mark.parametrize(
    "cost",
    [0.0, -1.0, float("inf"), float("nan")],
    ids=["zero", "negative", "inf", "nan"],
)
def test_node_cost_must_be_finite_and_positive(cost: float) -> None:
    """Every execution has a strictly positive, finite cost."""
    with pytest.raises(ValueError, match="cost"):
        MultiStepNode(name="node", output="y", inputs=(_parameter("x"),), cost=cost)


def test_node_cost_defaults_to_one() -> None:
    """Without an explicit cost, one execution costs one unit."""
    node = MultiStepNode(name="node", output="y", inputs=(_parameter("x"),))

    assert node.cost == 1.0
