"""Tests for batched full-configuration recommendations."""

from __future__ import annotations

from math import log
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from typing_extensions import override

from baybe.exceptions import (
    IncompatibilityError,
    IncompatibleAcquisitionFunctionError,
)
from baybe.multistep import (
    MultiStepCampaign,
    MultiStepDAG,
    MultiStepData,
    MultiStepNode,
    NodeMeasurement,
)
from baybe.objectives.pareto import ParetoObjective
from baybe.parameters.categorical import CategoricalParameter
from baybe.parameters.custom import CustomDiscreteParameter
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget


@pytest.fixture(name="campaign")
def fixture_campaign():
    """Create a one-node, single-objective campaign."""
    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    return MultiStepCampaign.from_dag(dag)


@pytest.fixture(name="pareto_campaign")
def fixture_pareto_campaign():
    """Create a two-objective campaign with complete real process references."""
    node = MultiStepNode(
        name="only",
        output=("target_a", "target_b"),
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    objective = ParetoObjective(
        targets=(NumericalTarget("target_a"), NumericalTarget("target_b"))
    )
    campaign = MultiStepCampaign.from_dag(MultiStepDAG((node,), objective))
    for x, target_a, target_b in (
        (0.1, 0.1, 0.9),
        (0.4, 0.7, 0.6),
        (0.7, 0.8, 0.2),
        (0.9, 0.2, 0.8),
    ):
        experiment_id = campaign.register_configuration({"x": x}).iloc[0][
            "experiment_id"
        ]
        action = campaign.get_next_configuration_action(experiment_id)
        campaign.add_measurements(action.assign(target_a=target_a, target_b=target_b))
    return campaign


def _add_measurement(campaign: MultiStepCampaign, x: float, utility: float) -> None:
    """Register and complete one real single-node process run."""
    experiment_id = campaign.register_configuration({"x": x}).iloc[0]["experiment_id"]
    action = campaign.get_next_configuration_action(experiment_id)
    campaign.add_measurements(action.assign(utility=utility))


def test_qlognehvi_optimizes_and_reserves_a_complete_q_batch(pareto_campaign):
    """Build qLogNEHVI from the DAG posterior and reserve both optimized rows."""
    recommendations = pareto_campaign.recommend_configurations(
        batch_size=2,
        acquisition_function="qLogNEHVI",
        sampling_seed=23,
        n_mc_samples=16,
        num_restarts=2,
        raw_samples=8,
    )

    assert list(recommendations.columns) == ["experiment_id", "x"]
    assert len(recommendations) == 2
    assert recommendations["experiment_id"].is_unique
    assert recommendations["x"].between(0.0, 1.0).all()
    for row in recommendations.to_dict(orient="records"):
        assert pareto_campaign.data._contexts[row["experiment_id"]].configuration == {
            "x": row["x"]
        }


def test_custom_discrete_batch_keeps_inactive_historical_levels_as_references():
    """Allow model references outside the active recommendation levels."""
    parameter = CustomDiscreteParameter(
        name="representation",
        data=pd.DataFrame(
            {"x": [0.0, 1.0, 0.4, 0.6], "y": [1.0, 0.0, 0.6, 0.4]},
            index=["history-a", "active-b", "history-c", "active-d"],
        ),
        decorrelate=False,
        active_values=("active-b", "active-d"),
    )
    node = MultiStepNode(
        name="only",
        output=("target_a", "target_b"),
        inputs=(parameter,),
    )
    dag = MultiStepDAG(
        nodes=(node,),
        objective=ParetoObjective(
            targets=(NumericalTarget("target_a"), NumericalTarget("target_b"))
        ),
    )
    measurements = MultiStepData.empty().add(
        *(
            NodeMeasurement(
                node="only",
                inputs={"representation": label},
                output={"target_a": target_a, "target_b": target_b},
                experiment_id=f"history-{index}",
            )
            for index, (label, target_a, target_b) in enumerate(
                (
                    ("history-a", 0.1, 0.9),
                    ("active-b", 0.7, 0.6),
                    ("history-c", 0.8, 0.2),
                    ("active-d", 0.2, 0.8),
                )
            )
        )
    )
    campaign = MultiStepCampaign.from_dag(dag, data=measurements)

    recommendation = campaign.recommend_configurations(
        batch_size=1,
        acquisition_function="qLogNEHVI",
        sampling_seed=29,
        n_mc_samples=16,
        num_restarts=2,
        raw_samples=8,
    )

    assert set(recommendation["representation"]).issubset({"active-b", "active-d"})
    assert len(recommendation) == 1


def test_non_batch_acquisition_is_rejected_before_fit(campaign, monkeypatch):
    """Honor the acquisition's batch capability before fitting or reserving."""

    def fail_if_fitted():
        pytest.fail("unsupported batch acquisitions must fail before fitting")

    monkeypatch.setattr(campaign, "_fit_node_models", fail_if_fitted)
    with pytest.raises(
        IncompatibleAcquisitionFunctionError, match="requested batch_size=2"
    ):
        campaign.recommend_configurations(
            batch_size=2, acquisition_function="qTS", sampling_seed=5
        )

    assert campaign.data._experiment_counter == 0
    assert not campaign.data._contexts


def test_invalid_member_does_not_partially_reserve_recommended_batch(
    campaign, monkeypatch
):
    """Validate every candidate before atomically reserving a returned batch."""
    import baybe.multistep.layout.configuration as configuration_layout

    _add_measurement(campaign, x=0.25, utility=1.0)
    monkeypatch.setattr(campaign, "_fit_node_models", lambda: None)
    monkeypatch.setattr(
        configuration_layout,
        "make_configuration_acquisition",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        configuration_layout,
        "optimize_configuration",
        lambda *args, **kwargs: pd.DataFrame({"x": [0.5, 1.5]}),
    )
    prior_data = campaign.data

    with pytest.raises(
        IncompatibilityError, match="outside the allowed values or bounds"
    ):
        campaign.recommend_configurations(
            batch_size=2,
            acquisition_function="qLogEI",
            sampling_seed=17,
            num_restarts=1,
            raw_samples=2,
        )

    assert campaign.data is prior_data
    assert campaign.data._experiment_counter == 1
    assert set(campaign.data._contexts) == {"exp-1"}


def test_mixed_optimizer_passes_q_and_decodes_pending_points(monkeypatch):
    """Use sequential mixed optimization and forward its pending comp-rep rows."""
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.optim import optimize_acqf_mixed_alternating as installed_optimizer
    from botorch.utils.transforms import t_batch_mode_transform

    from baybe.multistep.layout import optimize_configuration

    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(
            CategoricalParameter("kind", ("a", "b")),
            NumericalContinuousParameter("x", (0.0, 1.0)),
        ),
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    model = SimpleNamespace(
        dag=dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )

    class _FixedAcquisition(BoAcquisitionFunction):
        """Provide an acquisition object that records propagated pending points."""

        def __init__(self):
            super().__init__(model=torch.nn.Identity())

        @override
        @t_batch_mode_transform(expected_q=None)
        def forward(self, X: torch.Tensor) -> torch.Tensor:
            return X.new_ones(X.shape[:-2])

    acquisition = _FixedAcquisition()
    calls = {}

    def optimize_mixed(
        acq_function,
        bounds,
        discrete_dims=None,
        cat_dims=None,
        options=None,
        q=1,
        raw_samples=1024,
        num_restarts=20,
        post_processing_func=None,
        sequential=True,
        fixed_features=None,
        inequality_constraints=None,
        equality_constraints=None,
        return_acq_values=True,
    ):
        calls.update(q=q, sequential=sequential, cat_dims=cat_dims)
        assert acq_function.X_pending is None
        acq_function.set_X_pending(bounds.new_tensor([[1.0, 0.3]]))
        calls["pending"] = acquisition.X_pending.clone()
        return bounds.new_tensor([[0.0, 0.2], [1.0, 0.8]]), None

    optimize_mixed.__doc__ = installed_optimizer.__doc__
    monkeypatch.setattr("botorch.optim.optimize_acqf_mixed_alternating", optimize_mixed)
    configurations = optimize_configuration(
        model,
        acquisition,
        sampling_seed=29,
        num_restarts=1,
        raw_samples=2,
        batch_size=2,
    )

    assert calls["q"] == 2
    assert calls["sequential"] is True
    assert calls["cat_dims"] == {0: (0.0, 1.0)}
    assert torch.equal(
        calls["pending"],
        torch.tensor([[0.0, 1.0, 0.3]], dtype=torch.double),
    )
    assert configurations.to_dict(orient="records") == [
        {"kind": "a", "x": 0.2},
        {"kind": "b", "x": 0.8},
    ]


@pytest.mark.parametrize(
    ("scale", "raw_score", "expected"),
    [
        pytest.param("linear", 4.0, 2.2, id="linear-gain"),
        pytest.param("log", log(4.0), log(2.2), id="log-gain"),
    ],
)
def test_global_feasibility_weights_the_full_candidate_batch_once(
    scale, raw_score, expected
):
    """Weight a q acquisition by the joint success probability of its full batch."""
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.utils.transforms import t_batch_mode_transform

    from baybe.multistep.layout.configuration import (
        _make_feasibility_weighted_configuration_acquisition,
    )

    class _FixedAcquisition(BoAcquisitionFunction):
        """Return a constant q-batch acquisition value."""

        def __init__(self):
            super().__init__(model=torch.nn.Identity())

        @override
        @t_batch_mode_transform(expected_q=None)
        def forward(self, X: torch.Tensor) -> torch.Tensor:
            return X.new_full(X.shape[:-2], raw_score)

    calls = []

    def draw_network_outcomes(candidates, n_paths, *, sampling_seed, _sampling_cache):
        calls.append((tuple(candidates.shape), n_paths, sampling_seed))
        success = candidates.new_tensor([[[0.5, 0.2]], [[1.0, 1.0]]])
        success = success.expand(n_paths, *candidates.shape[:-1])
        outputs = candidates.new_empty((*success.shape, 1))
        return outputs, success

    model = SimpleNamespace(draw_network_outcomes=draw_network_outcomes)
    acquisition = _make_feasibility_weighted_configuration_acquisition(
        model,
        _FixedAcquisition(),
        scale,
        n_mc_samples=2,
        sampling_seed=31,
    )
    candidates = torch.tensor([[[0.25], [0.75]]], dtype=torch.double)

    assert acquisition(candidates).item() == pytest.approx(expected)
    assert calls == [((1, 2, 1), 2, 31)]


def test_dag_classifier_weights_a_full_configuration_batch() -> None:
    """Use one global classifier instead of multiplying local path estimates."""
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.utils.transforms import t_batch_mode_transform

    from baybe.multistep.layout.configuration import (
        _make_feasibility_weighted_configuration_acquisition,
    )

    class _FixedAcquisition(BoAcquisitionFunction):
        """Return a constant q-batch acquisition value."""

        def __init__(self):
            super().__init__(model=torch.nn.Identity())

        @override
        @t_batch_mode_transform(expected_q=None)
        def forward(self, X: torch.Tensor) -> torch.Tensor:
            return X.new_full(X.shape[:-2], 4.0)

    calls = []

    def predict_dag_feasibility(candidates):
        calls.append(tuple(candidates.shape))
        return candidates.new_tensor([[0.5, 0.2]]).expand(candidates.shape[:-1])

    model = SimpleNamespace(
        _predict_dag_feasibility_tensor=predict_dag_feasibility,
        draw_network_outcomes=lambda *args, **kwargs: pytest.fail(
            "DAG scope must not sample or multiply node classifiers."
        ),
    )
    acquisition = _make_feasibility_weighted_configuration_acquisition(
        model,
        _FixedAcquisition(),
        "linear",
        n_mc_samples=8,
        sampling_seed=13,
        feasibility_scope="dag",
    )
    candidates = torch.tensor([[[0.25], [0.75]]], dtype=torch.double)

    assert acquisition(candidates).item() == pytest.approx(0.4)
    assert calls == [(1, 2, 1)]
