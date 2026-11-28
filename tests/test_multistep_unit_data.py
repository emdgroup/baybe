"""Requirement tests for the multi-step measurement store.

The store owns real node measurements and derives per-node views on demand. The
tests cover the documented data contract: append-only immutability, validation of
real parent lineage, per-node training views, joint feasibility labels, and
complete-row views that never become a second data source.
"""

from __future__ import annotations

import pandas as pd
import pytest

from baybe.exceptions import IncompatibilityError
from baybe.multistep import (
    FeasibilityCondition,
    MultiStepDAG,
    MultiStepData,
    MultiStepNode,
)
from baybe.multistep._columns import FEASIBILITY_LABEL
from baybe.multistep.data import NodeMeasurement, _EvaluationRef
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.recommenders.pure.experimental_feasibility import (
    InfeasibleMeasurementMode,
)
from baybe.targets.numerical import NumericalTarget


def _parameter(name: str):
    """Create a continuous parameter with a stable unit interval."""
    return NumericalContinuousParameter(name, (0.0, 1.0))


def _make_chain() -> MultiStepDAG:
    """Create ``root -> mid -> leaf`` with distinct outputs and own inputs."""
    root = MultiStepNode(name="root", output="root_out", inputs=(_parameter("x0"),))
    mid = MultiStepNode(
        name="mid", output="mid_out", inputs=(_parameter("x1"),), parents=(root,)
    )
    leaf = MultiStepNode(
        name="leaf", output="leaf_out", inputs=(_parameter("x2"),), parents=(mid,)
    )
    return MultiStepDAG(
        nodes=(root, mid, leaf),
        objective=NumericalTarget("leaf_out").to_objective(),
    )


def _ref(index: int, node: str) -> _EvaluationRef:
    """Create a concrete evaluation reference."""
    return _EvaluationRef(index=index, node=node)


def _make_chain_measurements(
    experiment_id: str = "exp-1",
) -> tuple[NodeMeasurement, NodeMeasurement, NodeMeasurement]:
    """Create one consistent chain evaluation with concrete parent references."""
    return (
        NodeMeasurement(
            node="root",
            inputs={"x0": 0.1},
            output=1.0,
            experiment_id=experiment_id,
        ),
        NodeMeasurement(
            node="mid",
            inputs={"x1": 0.2, "root_out": 1.0},
            output=2.0,
            experiment_id=experiment_id,
            parent_refs={"root": _ref(0, "root")},
        ),
        NodeMeasurement(
            node="leaf",
            inputs={"x2": 0.3, "mid_out": 2.0},
            output=3.0,
            experiment_id=experiment_id,
            parent_refs={"mid": _ref(1, "mid")},
        ),
    )


def _condition_node(mode: InfeasibleMeasurementMode) -> MultiStepNode:
    """Create a node whose Boolean auxiliary column defines success."""
    options = {}
    if mode is InfeasibleMeasurementMode.DUMMY:
        options["infeasible_dummy_value"] = -999.0
    return MultiStepNode(
        name="n",
        output="y",
        inputs=(_parameter("x"),),
        feasibility_conditions=(FeasibilityCondition("ok", "is_true"),),
        infeasible_measurement_mode=mode,
        **options,
    )


def _condition_data() -> MultiStepData:
    """Create two successes, one unknown, and two failures with distinct inputs."""
    return MultiStepData.empty().add(
        NodeMeasurement(
            node="n", inputs={"x": 0.0}, output=1.0, condition_values={"ok": True}
        ),
        NodeMeasurement(
            node="n", inputs={"x": 0.75}, output=4.0, condition_values={"ok": False}
        ),
        NodeMeasurement(
            node="n", inputs={"x": 0.125}, output=1.5, condition_values={"ok": True}
        ),
        NodeMeasurement(node="n", inputs={"x": 0.5}, output=3.0),
        NodeMeasurement(
            node="n", inputs={"x": 0.25}, output=2.0, condition_values={"ok": False}
        ),
    )


def test_add_returns_a_new_append_only_store() -> None:
    """Appending measurements never mutates the previous store or its order."""
    first = _make_chain_measurements()[0]
    second = _make_chain_measurements()[1]
    empty = MultiStepData.empty()

    extended = empty.add(first, second)

    assert empty.measurements == ()
    assert tuple(measurement.node for measurement in extended.measurements) == (
        "root",
        "mid",
    )
    assert extended.add(first).measurements[-1] == first


def test_complete_chain_validates_and_derives_one_row() -> None:
    """One consistent chain evaluation yields one complete process row."""
    dag = _make_chain()
    data = MultiStepData.empty().add(*_make_chain_measurements())
    expected = {
        "x0": 0.1,
        "x1": 0.2,
        "x2": 0.3,
        "root_out": 1.0,
        "mid_out": 2.0,
        "leaf_out": 3.0,
    }

    data.validate(dag)

    assert data.is_experiment_complete(dag, "exp-1")
    assert data.assemble_complete_row(dag, "exp-1").iloc[0].to_dict() == expected
    process = data.complete_measurement_frame(dag, execution_mode="process")
    assert len(process) == 1
    assert process.loc[0, "experiment_id"] == "exp-1"
    assert process.loc[0, list(expected)].to_dict() == expected
    # The complete row is a view, not another stored observation.
    assert len(data.measurements) == 3


def test_incomplete_process_has_no_complete_row() -> None:
    """A process prefix is valid but cannot produce a complete DAG row."""
    dag = _make_chain()
    data = MultiStepData.empty().add(*_make_chain_measurements()[:2])

    data.validate(dag)

    assert not data.is_experiment_complete(dag, "exp-1")
    assert data.complete_measurement_frame(dag).empty
    with pytest.raises(IncompatibilityError, match="incomplete or failed"):
        data.assemble_complete_row(dag, "exp-1")


def test_functional_mode_composes_across_experiments() -> None:
    """Functional planning may compose a row from real references of any context."""
    dag = _make_chain()
    root, mid, leaf = _make_chain_measurements()
    root = NodeMeasurement(
        node="root", inputs={"x0": 0.1}, output=1.0, experiment_id="exp-1"
    )
    mid = NodeMeasurement(
        node="mid",
        inputs={"x1": 0.2, "root_out": 1.0},
        output=2.0,
        experiment_id="exp-2",
        parent_refs={"root": _ref(0, "root")},
    )
    leaf = NodeMeasurement(
        node="leaf",
        inputs={"x2": 0.3, "mid_out": 2.0},
        output=3.0,
        experiment_id="exp-3",
        parent_refs={"mid": _ref(1, "mid")},
    )
    data = MultiStepData.empty().add(root, mid, leaf)

    data.validate(dag)

    assert data.complete_measurement_frame(dag, execution_mode="process").empty
    functional = data.complete_measurement_frame(dag, execution_mode="functional")
    assert len(functional) == 1
    assert functional.loc[0, "experiment_id"] == "functional:root=0,mid=1,leaf=2"
    assert functional.loc[0, ["x0", "x1", "x2"]].tolist() == [0.1, 0.2, 0.3]


def test_unknown_node_is_rejected() -> None:
    """Stored measurements must name a node of the DAG."""
    data = MultiStepData.empty().add(
        NodeMeasurement(node="ghost", inputs={"x": 0.0}, output=1.0)
    )

    with pytest.raises(IncompatibilityError, match="not part of the DAG"):
        data.validate(_make_chain())


def test_duplicate_experiment_node_identity_is_rejected() -> None:
    """One experiment stores at most one observation per node."""
    dag = _make_chain()
    root = _make_chain_measurements()[0]
    data = MultiStepData.empty().add(root, root)

    with pytest.raises(IncompatibilityError, match="more than one observation"):
        data.validate(dag)


def test_history_must_match_the_referenced_parent_output() -> None:
    """A child cannot claim a parent output that the reference did not observe."""
    dag = _make_chain()
    root, mid, _ = _make_chain_measurements()
    mid = NodeMeasurement(
        node="mid",
        inputs={"x1": 0.2, "root_out": 9.0},
        output=2.0,
        experiment_id="exp-1",
        parent_refs={"root": _ref(0, "root")},
    )
    data = MultiStepData.empty().add(root, mid)

    with pytest.raises(IncompatibilityError, match="does not match"):
        data.validate(dag)


def test_process_bound_child_requires_complete_parent_references() -> None:
    """Process-bound child observations must verify every parent output."""
    dag = _make_chain()
    child = NodeMeasurement(
        node="mid",
        inputs={"x1": 0.2, "root_out": 1.0},
        output=2.0,
        experiment_id="exp-1",
    )
    with pytest.raises(IncompatibilityError, match="parent references.*incomplete"):
        MultiStepData.empty().add(child).validate(dag)

    root, valid_child, _ = _make_chain_measurements()
    MultiStepData.empty().add(root, valid_child).validate(dag)


@pytest.mark.parametrize(
    ("inputs", "reason"),
    [
        pytest.param({"root_out": 1.0}, "missing", id="missing-own-input"),
        pytest.param(
            {"x1": 0.2, "root_out": 1.0, "ghost": 0.0}, "unexpected", id="extra-column"
        ),
    ],
)
def test_node_inputs_must_match_the_model_input_columns(
    inputs: dict[str, float], reason: str
) -> None:
    """Own parameters and configured history are an exact column contract."""
    dag = _make_chain()
    root = _make_chain_measurements()[0]
    mid = NodeMeasurement(
        node="mid",
        inputs=inputs,
        output=2.0,
        experiment_id="exp-1",
        parent_refs={"root": _ref(0, "root")},
    )
    data = MultiStepData.empty().add(root, mid)

    with pytest.raises(IncompatibilityError, match="do not match its model input"):
        data.validate(dag)


def test_parent_reference_must_point_to_the_named_parent() -> None:
    """A reference to another node cannot stand in for a real parent."""
    dag = _make_chain()
    root = _make_chain_measurements()[0]
    mid = NodeMeasurement(
        node="mid",
        inputs={"x1": 0.2, "root_out": 1.0},
        output=2.0,
        experiment_id="exp-1",
        parent_refs={"root": _ref(0, "mid")},
    )
    data = MultiStepData.empty().add(root, mid)

    with pytest.raises(IncompatibilityError, match="parent reference.*invalid"):
        data.validate(dag)


def test_child_of_a_failed_ancestor_is_rejected() -> None:
    """A failed node closes its process; downstream data is inconsistent."""
    node = MultiStepNode(
        name="root",
        output="root_out",
        inputs=(_parameter("x"),),
        feasibility_conditions=(FeasibilityCondition("root_out", ">=", 0.0),),
    )
    child = MultiStepNode(
        name="child", output="child_out", inputs=(_parameter("z"),), parents=(node,)
    )
    dag = MultiStepDAG(
        nodes=(node, child), objective=NumericalTarget("child_out").to_objective()
    )
    root = NodeMeasurement(
        node="root", inputs={"x": 0.5}, output=-1.0, experiment_id="exp-1"
    )
    child_measurement = NodeMeasurement(
        node="child",
        inputs={"z": 0.5, "root_out": -1.0},
        output=2.0,
        experiment_id="exp-1",
        parent_refs={"root": _ref(0, "root")},
    )
    data = MultiStepData.empty().add(root, child_measurement)

    with pytest.raises(IncompatibilityError):
        data.validate(dag)


def test_training_view_contains_only_the_requested_node() -> None:
    """Each node is trained on its own inputs, history, and observed outputs."""
    dag = _make_chain()
    root, mid, _ = _make_chain_measurements()
    data = MultiStepData.empty().add(root, mid)

    frame = data.node_training_data(dag, "mid")

    assert tuple(frame.columns) == ("x1", "root_out", "mid_out")
    assert len(frame) == 1
    assert frame.iloc[0].to_dict() == {"x1": 0.2, "root_out": 1.0, "mid_out": 2.0}


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        pytest.param(
            InfeasibleMeasurementMode.OBSERVED,
            {0.0: 1.0, 0.75: 4.0, 0.125: 1.5, 0.5: 3.0, 0.25: 2.0},
            id="observed",
        ),
        pytest.param(
            InfeasibleMeasurementMode.EXCLUDE,
            {0.0: 1.0, 0.125: 1.5, 0.5: 3.0},
            id="exclude",
        ),
        pytest.param(
            InfeasibleMeasurementMode.DUMMY,
            {0.0: 1.0, 0.75: -999.0, 0.125: 1.5, 0.5: 3.0, 0.25: -999.0},
            id="dummy",
        ),
    ],
)
def test_failed_measurements_enter_training_according_to_the_mode(
    mode: InfeasibleMeasurementMode, expected: dict[float, float]
) -> None:
    """Failures are kept, dropped, or replaced as configured; unknowns stay real."""
    node = _condition_node(mode)
    dag = MultiStepDAG(nodes=(node,), objective=NumericalTarget("y").to_objective())

    frame = _condition_data().node_training_data(dag, "n")

    assert dict(zip(frame["x"], frame["y"])) == pytest.approx(expected)


def test_predicted_mean_replaces_failures_with_success_only_predictions() -> None:
    """PREDICTED_MEAN imputes from a model trained on successful rows only."""
    node = MultiStepNode(
        name="n",
        output="y",
        inputs=(_parameter("x"),),
        feasibility_conditions=(FeasibilityCondition("ok", "is_true"),),
        infeasible_measurement_mode=InfeasibleMeasurementMode.PREDICTED_MEAN,
    )
    dag = MultiStepDAG(nodes=(node,), objective=NumericalTarget("y").to_objective())
    successes = [
        NodeMeasurement(
            node="n",
            inputs={"x": value},
            output=2.0 * value,
            condition_values={"ok": True},
        )
        for value in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    failures = [
        NodeMeasurement(
            node="n", inputs={"x": value}, output=99.0, condition_values={"ok": False}
        )
        for value in (0.6, 0.8)
    ]
    data = MultiStepData.empty().add(*successes, *failures)

    frame = data.node_training_data(dag, "n")

    for value in (0.6, 0.8):
        imputed = frame.loc[frame["x"] == value, "y"].item()
        assert imputed == pytest.approx(2.0 * value, abs=0.2)
        assert imputed != pytest.approx(99.0)


def test_default_infeasible_measurement_mode_is_observed() -> None:
    """The default keeps a real failure output instead of inventing one."""
    node = MultiStepNode(name="n", output="y", inputs=(_parameter("x"),))

    assert node.infeasible_measurement_mode is InfeasibleMeasurementMode.OBSERVED
    assert node.infeasible_dummy_value is None


def test_joint_feasibility_label_requires_all_conditions() -> None:
    """Success requires every condition; a missing value is unknown unless failed."""
    node = MultiStepNode(
        name="n",
        output="y",
        inputs=(_parameter("x"),),
        feasibility_conditions=(
            FeasibilityCondition("y", ">=", 0.0),
            FeasibilityCondition("ok", "is_true"),
        ),
    )
    dag = MultiStepDAG(nodes=(node,), objective=NumericalTarget("y").to_objective())
    data = MultiStepData.empty().add(
        NodeMeasurement(
            node="n", inputs={"x": 0.0}, output=1.0, condition_values={"ok": True}
        ),
        NodeMeasurement(
            node="n", inputs={"x": 1.0}, output=-1.0, condition_values={"ok": True}
        ),
        NodeMeasurement(
            node="n", inputs={"x": 2.0}, output=1.0, condition_values={"ok": False}
        ),
        NodeMeasurement(node="n", inputs={"x": 3.0}, output=1.0),
        NodeMeasurement(node="n", inputs={"x": 4.0}, output=-1.0),
    )

    frame = data.node_feasibility_training_data(dag, "n").set_index("x")
    labels = frame[FEASIBILITY_LABEL]

    assert labels.loc[0.0] is True or bool(labels.loc[0.0]) is True
    assert bool(labels.loc[1.0]) is False
    assert bool(labels.loc[2.0]) is False
    assert pd.isna(labels.loc[3.0])
    assert bool(labels.loc[4.0]) is False
