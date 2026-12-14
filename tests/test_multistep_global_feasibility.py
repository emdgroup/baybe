"""Tests for global feasibility classification over complete DAG entries."""

from __future__ import annotations

import pandas as pd
import pytest

from baybe.exceptions import IncompatibilityError
from baybe.multistep import (
    FeasibilityCondition,
    MultiStepCampaign,
    MultiStepCampaignConfig,
    MultiStepDAG,
    MultiStepData,
    MultiStepNode,
    NodeMeasurement,
)
from baybe.multistep._columns import (
    EXPERIMENT_GROUP,
    EXPERIMENT_ID,
    FEASIBILITY_LABEL,
    MEASUREMENT_ID,
)
from baybe.multistep.data.data import _Experiment
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget


def test_dag_feasibility_training_data_labels_whole_experiments() -> None:
    """Combine node outcomes while retaining complete configuration inputs."""
    root = MultiStepNode(
        name="root",
        output="root_out",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
        feasibility_conditions=(FeasibilityCondition("root_ok", "is_true"),),
    )
    leaf = MultiStepNode(
        name="leaf",
        output="utility",
        inputs=(NumericalContinuousParameter("z", (0.0, 1.0)),),
        parents=(root,),
        feasibility_conditions=(FeasibilityCondition("leaf_ok", "is_true"),),
    )
    dag = MultiStepDAG(
        nodes=(root, leaf), objective=NumericalTarget("utility").to_objective()
    )
    data = (
        MultiStepData.empty()
        .with_process_state(
            {
                "exp-1": _Experiment(experiment_id="exp-1"),
                "exp-2": _Experiment(
                    experiment_id="exp-2", configuration={"x": 0.8, "z": 0.9}
                ),
                "exp-3": _Experiment(
                    experiment_id="exp-3", configuration={"x": 0.4, "z": 0.6}
                ),
            },
            3,
        )
        .add(
            NodeMeasurement(
                node="root",
                inputs={"x": 0.1},
                output=1.0,
                experiment_id="exp-1",
                condition_values={"root_ok": True},
            ),
            NodeMeasurement(
                node="leaf",
                inputs={"z": 0.2, "root_out": 1.0},
                output=2.0,
                experiment_id="exp-1",
                condition_values={"leaf_ok": True},
            ),
            NodeMeasurement(
                node="root",
                inputs={"x": 0.8},
                output=None,
                experiment_id="exp-2",
                condition_values={"root_ok": False},
            ),
            NodeMeasurement(
                node="root",
                inputs={"x": 0.4},
                output=1.0,
                experiment_id="exp-3",
                condition_values={"root_ok": True},
            ),
        )
    )

    frame = data.dag_feasibility_training_data(dag).set_index(EXPERIMENT_ID)

    assert frame.loc["exp-1", ["x", "z"]].to_dict() == {"x": 0.1, "z": 0.2}
    assert bool(frame.loc["exp-1", FEASIBILITY_LABEL])
    assert frame.loc["exp-2", ["x", "z"]].to_dict() == {"x": 0.8, "z": 0.9}
    assert not bool(frame.loc["exp-2", FEASIBILITY_LABEL])
    assert pd.isna(frame.loc["exp-3", FEASIBILITY_LABEL])
    assert frame[MEASUREMENT_ID].is_unique
    assert frame.loc["exp-1", MEASUREMENT_ID] == 0
    assert frame.loc["exp-2", MEASUREMENT_ID] == 2
    assert all(isinstance(group, tuple) for group in frame[EXPERIMENT_GROUP])


def test_dag_feasibility_classifier_fits_alongside_node_classifier(monkeypatch) -> None:
    """Fit and query both classifier scopes without changing local predictions."""
    node = MultiStepNode(
        name="n",
        output="y",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
        feasibility_conditions=(FeasibilityCondition("ok", "is_true"),),
    )
    dag = MultiStepDAG(nodes=(node,), objective=NumericalTarget("y").to_objective())
    campaign = MultiStepCampaign.from_dag(
        dag,
        campaign_config=MultiStepCampaignConfig(
            configuration_feasibility_scope="dag",
            n_mc_samples=8,
            num_restarts=1,
            raw_samples=1,
        ),
    )
    for x, output, label in (
        (0.0, 0.0, True),
        (0.25, 1.0, False),
        (0.75, 3.0, True),
        (1.0, 4.0, False),
    ):
        experiment_id = campaign.register_configuration({"x": x}).iloc[0][EXPERIMENT_ID]
        action = campaign.get_next_configuration_action(experiment_id)
        campaign.add_measurements(action.assign(y=output, ok=label))

    campaign._fit_node_models(include_dag_feasibility=True)
    model = campaign.model

    assert "n" in model._feasibility_models
    assert model._dag_feasibility_model is not None
    probabilities = model.predict_dag_feasibility(pd.DataFrame({"x": [0.2, 0.8]}))
    assert probabilities.index.tolist() == [0, 1]
    assert probabilities.between(0.0, 1.0).all()
    local_probabilities = model.predict_feasibility(
        "n", pd.DataFrame({"x": [0.2, 0.8]})
    )
    assert local_probabilities.between(0.0, 1.0).all()

    import torch

    from baybe.multistep.layout.configuration import make_configuration_acquisition

    references = campaign.data.complete_measurement_frame(
        campaign.dag, execution_mode="process"
    )
    acquisition = make_configuration_acquisition(
        model,
        references,
        "qLogEI",
        sampling_seed=7,
        n_mc_samples=8,
        feasibility_scope="dag",
    )
    candidate = campaign.dag._configuration_space.transform(pd.DataFrame({"x": [0.5]}))
    reference_parameter = next(model.parameters())
    candidate_tensor = torch.as_tensor(
        candidate.to_numpy(copy=True),
        dtype=reference_parameter.dtype,
        device=reference_parameter.device,
    ).unsqueeze(-2)
    score = acquisition(candidate_tensor)
    assert score.shape == torch.Size([1])
    assert torch.isfinite(score).all()

    import baybe.multistep.layout.configuration as configuration_layout

    monkeypatch.setattr(
        configuration_layout,
        "optimize_configuration",
        lambda *_args, **_kwargs: pd.DataFrame({"x": [0.5]}),
    )
    recommendation = campaign.recommend_configuration(sampling_seed=9)
    assert recommendation["x"].tolist() == [0.5]

    with pytest.raises(IncompatibilityError, match="missing configuration parameters"):
        model.predict_dag_feasibility(pd.DataFrame({"other": [0.5]}))
