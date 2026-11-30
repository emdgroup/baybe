"""Tests for synthetic descendant feasibility labels."""

from __future__ import annotations

import pandas as pd
import pytest

from baybe.exceptions import IncompatibilityError
from baybe.multistep import (
    ContextMode,
    FeasibilityCondition,
    MultiStepCampaign,
    MultiStepContext,
    MultiStepDAG,
    MultiStepData,
    MultiStepNode,
)
from baybe.multistep._columns import FEASIBILITY_LABEL
from baybe.multistep.data import NodeMeasurement, _EvaluationRef
from baybe.multistep.data.propagation import _make_propagated_feasibility_inputs
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.recommenders.pure.experimental_feasibility import InfeasibleMeasurementMode
from baybe.targets.numerical import NumericalTarget


def _make_case(
    *, numeric_condition: bool = False
) -> tuple[MultiStepDAG, MultiStepData]:
    """Create a failed root with a two-step continuation."""
    root = MultiStepNode(
        name="root",
        inputs=(NumericalContinuousParameter("x0", (0.0, 1.0)),),
        output="y0",
        feasibility_conditions=(FeasibilityCondition("ok0", "is_true"),),
        infeasible_dummy_value=-3.0,
    )
    middle = MultiStepNode(
        name="middle",
        inputs=(NumericalContinuousParameter("x1", (0.0, 1.0)),),
        output="y1",
        parents=(root,),
        feasibility_conditions=(FeasibilityCondition("ok1", "is_true"),),
        infeasible_dummy_value=-4.0,
    )
    leaf = MultiStepNode(
        name="leaf",
        inputs=(NumericalContinuousParameter("x2", (0.0, 1.0)),),
        output="y2",
        parents=(middle,),
        feasibility_conditions=(
            FeasibilityCondition("y2", ">=", 0.0)
            if numeric_condition
            else FeasibilityCondition("ok2", "is_true"),
        ),
    )
    dag = MultiStepDAG(
        nodes=(root, middle, leaf),
        objective=NumericalTarget("y2").to_objective(),
        context=MultiStepContext(ContextMode.ANCESTOR_INPUTS_OUTPUTS),
    )
    data = MultiStepData.empty().add(
        NodeMeasurement(
            node="root",
            inputs={"x0": 0.2},
            output=None,
            condition_values={"ok0": False},
        )
    )
    return dag, data


def test_propagated_inputs_use_known_history_and_configured_dummy() -> None:
    """Only descendants receive reproducible synthetic inputs and no stored rows."""
    dag, data = _make_case()
    first = _make_propagated_feasibility_inputs(
        dag, data, imputation_mode=InfeasibleMeasurementMode.DUMMY
    )
    second = _make_propagated_feasibility_inputs(
        dag, data, imputation_mode=InfeasibleMeasurementMode.DUMMY
    )

    assert set(first) == {"middle", "leaf"}
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
        assert len(first[name]) == 1
        assert first[name].iloc[0]["x0"] == 0.2
        assert first[name].iloc[0]["y0"] == -3.0
    assert first["leaf"].iloc[0]["y1"] == -4.0
    assert first["leaf"].iloc[0]["x1"] == first["middle"].iloc[0]["x1"]
    assert len(data.measurements) == 1


@pytest.mark.parametrize("numeric_condition", [False, True], ids=["boolean", "numeric"])
def test_campaign_propagates_only_classifier_labels(numeric_condition: bool) -> None:
    """A propagated failure fits classifiers but never trains output models."""
    dag, data = _make_case(numeric_condition=numeric_condition)
    campaign = MultiStepCampaign.from_dag(
        dag,
        data=data,
        propagate_failures=True,
        propagation_imputation_mode=InfeasibleMeasurementMode.DUMMY,
    )

    campaign._fit_node_models()

    for name in ("middle", "leaf"):
        classifier = campaign.model._feasibility_models[name]
        assert classifier._measurements[FEASIBILITY_LABEL].tolist() == [False]
        assert campaign.model._node_surrogates[name][
            dag.node_by_name[name].output_names[0]
        ]._measurements.empty
        features = _make_propagated_feasibility_inputs(
            dag, data, imputation_mode=InfeasibleMeasurementMode.DUMMY
        )[name]
        assert campaign.model.predict_feasibility(name, features).iloc[0] < 0.5
    assert campaign.model._node_surrogates["root"]["y0"]._measurements.empty
    assert len(campaign.data.measurements) == 1
    restored = MultiStepCampaign.from_json(campaign.to_json())
    assert restored.propagate_failures is True
    assert restored.propagation_imputation_mode is InfeasibleMeasurementMode.DUMMY


def test_failure_propagation_is_disabled_by_default() -> None:
    """The existing classifier priors remain unmodified unless explicitly enabled."""
    dag, data = _make_case()
    campaign = MultiStepCampaign.from_dag(dag, data=data)

    campaign._fit_node_models()

    assert not campaign.propagate_failures
    assert campaign.model._feasibility_models["middle"]._measurements.empty
    assert campaign.model._feasibility_models["leaf"]._measurements.empty


def test_recommend_uses_propagated_labels() -> None:
    """The opt-in mode is fitted on the normal node-recommendation path."""
    from unittest.mock import Mock

    import torch
    from attrs import evolve

    from baybe.multistep.acquisition import GraphAwareAcquisitionProtocol
    from baybe.parameters.numerical import NumericalDiscreteParameter

    dag, data = _make_case()
    root = evolve(
        dag.node_by_name["root"],
        inputs=(NumericalDiscreteParameter("x0", values=(0.2, 0.5, 0.8)),),
    )
    middle = evolve(dag.node_by_name["middle"], parents=(root,))
    leaf = evolve(dag.node_by_name["leaf"], parents=(middle,))
    dag = evolve(dag, nodes=(root, middle, leaf))
    policy = Mock(spec=GraphAwareAcquisitionProtocol)
    policy.gain_scale = "linear"
    policy.supports_signed_gains = False
    policy.make_gain_function.return_value = lambda context, node, inputs: (
        torch.ones_like(inputs[..., 0, 0])
    )
    campaign = MultiStepCampaign.from_dag(
        dag,
        data=data,
        acquisition_function=policy,
        propagate_failures=True,
        propagation_imputation_mode=InfeasibleMeasurementMode.DUMMY,
    )

    recommendation = campaign.recommend()

    assert recommendation["node"].tolist() == ["root"]
    assert campaign.model._feasibility_models["middle"]._measurements[
        FEASIBILITY_LABEL
    ].tolist() == [False]
    assert len(campaign.data.measurements) == 1


def test_failure_propagation_uses_predicted_mean_for_missing_output() -> None:
    """The existing predicted-mean mode supplies missing synthetic inputs."""
    from attrs import evolve

    dag, data = _make_case()
    root = evolve(
        dag.node_by_name["root"],
        infeasible_dummy_value=None,
    )
    middle = evolve(dag.node_by_name["middle"], parents=(root,))
    leaf = evolve(dag.node_by_name["leaf"], parents=(middle,))
    dag = evolve(dag, nodes=(root, middle, leaf))
    data = data.add(
        NodeMeasurement(
            node="root", inputs={"x0": 0.8}, output=2.0, condition_values={"ok0": True}
        ),
        NodeMeasurement(
            node="middle",
            inputs={"x0": 0.8, "x1": 0.5, "y0": 2.0},
            output=1.5,
            condition_values={"ok1": True},
        ),
    )

    frames = _make_propagated_feasibility_inputs(
        dag, data, imputation_mode=InfeasibleMeasurementMode.PREDICTED_MEAN
    )

    assert frames["middle"].iloc[0]["y0"] == pytest.approx(frames["leaf"].iloc[0]["y0"])
    assert pd.notna(frames["middle"].iloc[0]["y0"])
    assert data.measurements[0].output is None


def test_missing_output_requires_explicit_imputation() -> None:
    """Unavailable historical outputs are never silently fabricated."""
    from attrs import evolve

    dag, data = _make_case()
    root = evolve(
        dag.node_by_name["root"],
        infeasible_measurement_mode=InfeasibleMeasurementMode.OBSERVED,
        infeasible_dummy_value=None,
    )
    middle = evolve(dag.node_by_name["middle"], parents=(root,))
    leaf = evolve(dag.node_by_name["leaf"], parents=(middle,))
    dag = evolve(dag, nodes=(root, middle, leaf))

    with pytest.raises(
        IncompatibilityError, match="Configure propagation_imputation_mode"
    ):
        _make_propagated_feasibility_inputs(dag, data, imputation_mode=None)

    with pytest.raises(IncompatibilityError, match="needs dummy outputs"):
        _make_propagated_feasibility_inputs(
            dag, data, imputation_mode=InfeasibleMeasurementMode.DUMMY
        )

    with pytest.raises(IncompatibilityError, match="without a successful observed"):
        _make_propagated_feasibility_inputs(
            dag, data, imputation_mode=InfeasibleMeasurementMode.PREDICTED_MEAN
        )


def test_failed_branch_does_not_label_its_independent_sibling() -> None:
    """Only graph descendants receive a failure, including a later join."""
    root = MultiStepNode(
        name="root", output="y0", inputs=(NumericalContinuousParameter("x0", (0, 1)),)
    )
    left = MultiStepNode(
        name="left",
        output="y1",
        inputs=(NumericalContinuousParameter("x1", (0, 1)),),
        parents=(root,),
        feasibility_conditions=(FeasibilityCondition("ok1", "is_true"),),
        infeasible_dummy_value=-1,
    )
    right = MultiStepNode(
        name="right",
        output="y2",
        inputs=(NumericalContinuousParameter("x2", (0, 1)),),
        parents=(root,),
        feasibility_conditions=(FeasibilityCondition("ok2", "is_true"),),
        infeasible_dummy_value=-2,
    )
    join = MultiStepNode(
        name="join",
        output="y3",
        inputs=(NumericalContinuousParameter("x3", (0, 1)),),
        parents=(left, right),
        feasibility_conditions=(FeasibilityCondition("ok3", "is_true"),),
    )
    dag = MultiStepDAG(
        nodes=(root, left, right, join),
        objective=NumericalTarget("y3").to_objective(),
        context=MultiStepContext(ContextMode.ANCESTOR_INPUTS_OUTPUTS),
    )
    data = MultiStepData.empty().add(
        NodeMeasurement(node="root", inputs={"x0": 0.2}, output=0.4),
        NodeMeasurement(
            node="left",
            inputs={"x0": 0.2, "x1": 0.3, "y0": 0.4},
            output=None,
            condition_values={"ok1": False},
            parent_refs={"root": _EvaluationRef(index=0, node="root")},
        ),
    )

    frames = _make_propagated_feasibility_inputs(
        dag, data, imputation_mode=InfeasibleMeasurementMode.DUMMY
    )

    assert set(frames) == {"join"}
    assert frames["join"].iloc[0]["y1"] == -1
    assert frames["join"].iloc[0]["y2"] == -2
    root_features = [
        feature for feature in dag.context._features(join) if feature.source == "x0"
    ]
    assert len(root_features) == 2
    assert all(frames["join"].iloc[0][feature.name] == 0.2 for feature in root_features)
