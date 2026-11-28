"""Requirement tests for the DAG-wide historical-feature context.

The context defines which predecessor columns a node model receives. These tests
pin the documented contract, not the current implementation: own inputs always
come first, direct parent outputs keep their names, and features from repeated
lineages are qualified per path.
"""

from __future__ import annotations

import pytest

from baybe.exceptions import IncompatibilityError
from baybe.multistep import MultiStepContext, MultiStepDAG, MultiStepNode
from baybe.multistep.dag import ContextMode
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget


def _parameter(name: str):
    """Create a continuous parameter with a stable unit interval."""
    return NumericalContinuousParameter(name, (0.0, 1.0))


def _make_chain(mode: ContextMode = ContextMode.PARENT_OUTPUTS) -> MultiStepDAG:
    """Create ``root -> mid -> leaf`` with one own input per node."""
    root = MultiStepNode(name="root", output="root_out", inputs=(_parameter("x0"),))
    mid = MultiStepNode(
        name="mid",
        output="mid_out",
        inputs=(_parameter("x1"),),
        parents=(root,),
    )
    leaf = MultiStepNode(
        name="leaf",
        output="leaf_out",
        inputs=(_parameter("x2"),),
        parents=(mid,),
    )
    return MultiStepDAG(
        nodes=(root, mid, leaf),
        objective=NumericalTarget("leaf_out").to_objective(),
        context=MultiStepContext(mode),
    )


def _make_diamond(mode: ContextMode = ContextMode.PARENT_OUTPUTS) -> MultiStepDAG:
    """Create a fork/join whose shared root is reachable through two paths."""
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
        nodes=(root, left, right, join),
        objective=NumericalTarget("join_out").to_objective(),
        context=MultiStepContext(mode),
    )


def test_default_context_is_direct_parent_outputs() -> None:
    """Without an explicit mode, only direct parent outputs are added."""
    dag = _make_chain()

    assert dag.context.mode is ContextMode.PARENT_OUTPUTS
    assert dag.context.input_names(dag.node_by_name["mid"]) == ("x1", "root_out")


def test_direct_parent_mode_uses_only_own_inputs_and_parent_outputs() -> None:
    """The default mode must not leak parent inputs or transitive outputs."""
    dag = _make_chain()

    assert dag.context.input_names(dag.node_by_name["leaf"]) == ("x2", "mid_out")


def test_parent_inputs_outputs_mode_adds_each_direct_parent_parameter() -> None:
    """``PARENT_INPUTS_OUTPUTS`` adds the tunable inputs of direct parents."""
    dag = _make_chain(ContextMode.PARENT_INPUTS_OUTPUTS)

    assert dag.context.input_names(dag.node_by_name["mid"]) == (
        "x1",
        "x0",
        "root_out",
    )
    assert dag.context.input_names(dag.node_by_name["leaf"]) == (
        "x2",
        "x1",
        "mid_out",
    )


def test_ancestor_outputs_mode_adds_transitive_outputs_only() -> None:
    """``ANCESTOR_OUTPUTS`` includes all ancestor outputs but no inputs."""
    dag = _make_chain(ContextMode.ANCESTOR_OUTPUTS)

    assert dag.context.input_names(dag.node_by_name["leaf"]) == (
        "x2",
        "mid_out",
        "root_out",
    )


def test_ancestor_inputs_outputs_mode_adds_transitive_parameters() -> None:
    """``ANCESTOR_INPUTS_OUTPUTS`` includes all ancestor inputs and outputs."""
    dag = _make_chain(ContextMode.ANCESTOR_INPUTS_OUTPUTS)

    assert dag.context.input_names(dag.node_by_name["mid"]) == (
        "x1",
        "x0",
        "root_out",
    )
    assert dag.context.input_names(dag.node_by_name["leaf"]) == (
        "x2",
        "x1",
        "mid_out",
        "x0",
        "root_out",
    )


def test_shared_ancestor_features_keep_separate_lineages() -> None:
    """A shared ancestor reached twice yields one feature pair per real path."""
    parent_only = _make_diamond(ContextMode.PARENT_OUTPUTS)
    assert parent_only.context.input_names(parent_only.node_by_name["join"]) == (
        "x3",
        "left_out",
        "right_out",
    )

    ancestor = _make_diamond(ContextMode.ANCESTOR_OUTPUTS)
    names = ancestor.context.input_names(ancestor.node_by_name["join"])

    assert names == (
        "x3",
        "left_out",
        "__history__4_left__4_root__root_out",
        "right_out",
        "__history__5_right__4_root__root_out",
    )
    assert names.count("root_out") == 0


def test_context_rejects_colliding_feature_names() -> None:
    """Generated history must not shadow a node's own input column."""
    parent = MultiStepNode(name="parent", output="shared", inputs=(_parameter("x"),))
    child = MultiStepNode(
        name="child",
        output="child_out",
        inputs=(_parameter("shared"),),
        parents=(parent,),
    )

    with pytest.raises(IncompatibilityError, match="collide"):
        MultiStepContext().input_names(child)
