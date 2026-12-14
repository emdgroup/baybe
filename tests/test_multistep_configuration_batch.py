"""Tests for batched full-configuration recommendations."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from math import log
from types import SimpleNamespace
from typing import Any, Literal, NoReturn, cast

import pandas as pd
import pytest
import torch
from hypothesis import given
from typing_extensions import override

from baybe.acquisition import qLogEI
from baybe.exceptions import (
    IncompatibilityError,
    IncompatibleAcquisitionFunctionError,
)
from baybe.multistep import (
    FIA,
    FeasibilityCondition,
    MultiStepCampaign,
    MultiStepCampaignConfig,
    MultiStepDAG,
    MultiStepData,
    MultiStepNode,
    NodeMeasurement,
)
from baybe.multistep._configuration_strategy import (
    _FCA05,
    _FWA,
)
from baybe.objectives.pareto import ParetoObjective
from baybe.parameters.categorical import CategoricalParameter
from baybe.parameters.custom import CustomDiscreteParameter
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget
from tests.hypothesis_strategies.multistep import (
    fia_policies,
    multi_step_campaign_configs,
)
from tests.serialization.utils import assert_roundtrip_consistency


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
    campaign = MultiStepCampaign.from_dag(
        MultiStepDAG((node,), objective),
        campaign_config=MultiStepCampaignConfig(
            configuration_acquisition_function="qLogNEHVI",
            n_mc_samples=16,
            num_restarts=2,
            raw_samples=8,
        ),
    )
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


def _legacy_fia_normalization() -> dict[str, Any]:
    """Return the retired D-17 normalization mapping for legacy snapshots."""
    return {
        "n_samples": 1024,
        "lower_quantile": 0.25,
        "median_quantile": 0.5,
        "upper_quantile": 0.75,
        "iqr_divisor": 1.349,
        "minimum_scale": 1e-6,
    }


def _fia_strategy(
    *,
    minimum_scale: float = 1e-6,
    t: int = 1,
    c: Literal["L/K"] = "L/K",
) -> FIA:
    """Build FIA from the direct settings used by the runner."""
    return FIA(c=c, minimum_scale=minimum_scale, t=t)


def _fia_campaign(
    labels: tuple[bool | None, ...],
    *,
    strategy: Any | None = None,
    configuration_acquisition_function: Any = "qLogEI",
    node_cost: float = 1.0,
    cost_mode: Literal["node", "remaining"] = "remaining",
) -> MultiStepCampaign:
    """Create real native labels, including closed unknown process entries."""
    from baybe.multistep.data.data import _Experiment

    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
        feasibility_conditions=(FeasibilityCondition("ok", "is_true"),),
        cost=node_cost,
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    measurements = tuple(
        NodeMeasurement(
            node="only",
            inputs={"x": index / max(len(labels) - 1, 1)},
            output=float(index + 1),
            experiment_id=f"exp-{index + 1}",
            condition_values={} if label is None else {"ok": label},
        )
        for index, label in enumerate(labels)
    )
    data = MultiStepData.empty().add(*measurements)
    unknown_ids = {
        f"exp-{index + 1}": _Experiment(experiment_id=f"exp-{index + 1}", closed=True)
        for index, label in enumerate(labels)
        if label is None
    }
    if unknown_ids:
        data = data.with_process_state(unknown_ids, len(labels))
    campaign_config = MultiStepCampaignConfig(
        configuration_acquisition_function=configuration_acquisition_function,
        configuration_feasibility_scope="dag" if strategy is not None else "node",
        configuration_recommendation=_FWA() if strategy is None else strategy,
        n_mc_samples=8 if strategy is not None else 512,
        num_restarts=1 if strategy is not None else 20,
        raw_samples=1 if strategy is not None else 1024,
    )
    return MultiStepCampaign.from_dag(
        dag, data=data, campaign_config=campaign_config, cost_mode=cost_mode
    )


def _install_fia_optimizer(
    campaign: MultiStepCampaign,
    monkeypatch: pytest.MonkeyPatch,
    *,
    constant_score: bool = False,
    nonfinite_extremum_score: bool = False,
    nonfinite_candidate_score: bool = False,
) -> dict[str, Any]:
    """Replace fitting and optimization while evaluating the real FIA wrapper."""
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.utils.transforms import t_batch_mode_transform

    import baybe.multistep.layout.configuration as configuration_layout
    from baybe.acquisition.acqfs import qLogExpectedImprovement

    model = campaign.model
    monkeypatch.setattr(campaign, "_fit_node_models", lambda **_: None)
    model_reference = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))
    monkeypatch.setattr(model, "parameters", lambda: iter((model_reference,)))
    monkeypatch.setattr(
        model,
        "_predict_dag_feasibility_tensor",
        lambda inputs: inputs.new_full(inputs.shape[:-1], 0.2),
    )
    calls: dict[str, Any] = {}

    class _RawAcquisition(BoAcquisitionFunction):
        """Supply finite raw qLogEI values to the FIA score wrapper."""

        def __init__(self) -> None:
            super().__init__(model=torch.nn.Identity())

        @override
        @t_batch_mode_transform(expected_q=None)
        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            if nonfinite_extremum_score and inputs.shape[0] == 3:
                return inputs.new_full(inputs.shape[:-2], torch.nan)
            if nonfinite_candidate_score and inputs.shape[0] == 1:
                return inputs.new_full(inputs.shape[:-2], torch.nan)
            if constant_score:
                return inputs.new_ones(inputs.shape[:-2])
            return inputs[..., 0, 0]

    def make_acquisition(
        _model: Any,
        _references: pd.DataFrame,
        acquisition_function: Any,
        **kwargs: Any,
    ) -> _RawAcquisition:
        assert isinstance(acquisition_function, qLogExpectedImprovement)
        calls["acquisition_options"] = kwargs
        return _RawAcquisition()

    def maximize_configuration_value(
        _model: Any,
        *,
        value: Any,
        num_restarts: int,
        raw_samples: int,
        seed: int,
        part: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        calls.setdefault("maximize", []).append((part, seed, num_restarts, raw_samples))
        probes = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.double)
        values = value(probes)
        index = values.argmax()
        return values[index].reshape(()), probes[index].unsqueeze(-2)

    def optimize_configuration(
        _model: Any, acquisition: Any, **kwargs: Any
    ) -> pd.DataFrame:
        calls["optimizer_options"] = kwargs
        candidate = torch.tensor([[[1.0]]], dtype=torch.double)
        calls["score"] = acquisition(candidate).item()
        return pd.DataFrame({"x": [1.0]})

    monkeypatch.setattr(
        configuration_layout, "make_configuration_acquisition", make_acquisition
    )
    monkeypatch.setattr(
        configuration_layout,
        "maximize_configuration_value",
        maximize_configuration_value,
    )
    monkeypatch.setattr(
        configuration_layout, "optimize_configuration", optimize_configuration
    )
    return calls


def test_qlognehvi_optimizes_and_reserves_a_complete_q_batch(pareto_campaign):
    """Build qLogNEHVI from the DAG posterior and reserve both optimized rows."""
    recommendations = pareto_campaign.recommend_configurations(
        batch_size=2, sampling_seed=23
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
    campaign = MultiStepCampaign.from_dag(
        dag,
        data=measurements,
        campaign_config=MultiStepCampaignConfig(
            configuration_acquisition_function="qLogNEHVI",
            n_mc_samples=16,
            num_restarts=2,
            raw_samples=8,
        ),
    )

    recommendation = campaign.recommend_configurations(batch_size=1, sampling_seed=29)

    assert set(recommendation["representation"]).issubset({"active-b", "active-d"})
    assert len(recommendation) == 1


def test_non_batch_acquisition_is_rejected_before_fit(campaign, monkeypatch):
    """Honor the acquisition's batch capability before fitting or reserving."""

    def fail_if_fitted():
        pytest.fail("unsupported batch acquisitions must fail before fitting")

    campaign = MultiStepCampaign.from_dag(
        campaign.dag,
        campaign_config=MultiStepCampaignConfig(
            configuration_acquisition_function="qTS"
        ),
    )
    monkeypatch.setattr(campaign, "_fit_node_models", fail_if_fitted)
    with pytest.raises(
        IncompatibleAcquisitionFunctionError, match="requested batch_size=2"
    ):
        campaign.recommend_configurations(batch_size=2, sampling_seed=5)

    assert campaign.data._experiment_counter == 0
    assert not campaign.data._contexts


def test_invalid_member_does_not_partially_reserve_recommended_batch(
    campaign, monkeypatch
):
    """Validate every candidate before atomically reserving a returned batch."""
    import baybe.multistep.layout.configuration as configuration_layout

    campaign = MultiStepCampaign.from_dag(
        campaign.dag,
        campaign_config=MultiStepCampaignConfig(num_restarts=1, raw_samples=2),
    )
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
        campaign.recommend_configurations(batch_size=2, sampling_seed=17)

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
    "selected_candidate",
    [pytest.param(0, id="reject-infeasible-result"), pytest.param(2, id="eligible")],
)
def test_global_fca_uses_mixed_optimizer_for_discrete_candidates(
    monkeypatch: pytest.MonkeyPatch,
    selected_candidate: Literal[0, 2],
) -> None:
    """Search discrete FCA candidates and reject infeasible mixed results."""
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.optim import optimize_acqf_mixed_alternating as installed_optimizer
    from botorch.utils.transforms import t_batch_mode_transform

    import baybe.multistep.layout.configuration as configuration_layout
    from baybe.acquisition.acqfs import qLogExpectedImprovement

    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(
            CategoricalParameter("kind", ("a", "b")),
            NumericalContinuousParameter("x", (0.0, 1.0)),
        ),
        feasibility_conditions=(FeasibilityCondition("ok", "is_true"),),
    )
    campaign = MultiStepCampaign.from_dag(
        MultiStepDAG((node,), NumericalTarget("utility").to_objective()),
        campaign_config=MultiStepCampaignConfig(
            configuration_feasibility_scope="dag",
            configuration_recommendation=_FCA05(),
            n_mc_samples=8,
            num_restarts=1,
            raw_samples=1,
        ),
    )
    experiment_id = campaign.register_configuration({"kind": "a", "x": 0.25}).iloc[0][
        "experiment_id"
    ]
    action = campaign.get_next_configuration_action(experiment_id)
    campaign.add_measurements(action.assign(utility=1.0, ok=True))

    model = campaign.model
    monkeypatch.setattr(campaign, "_fit_node_models", lambda **_kwargs: None)
    monkeypatch.setattr(
        model,
        "_predict_dag_feasibility_tensor",
        lambda inputs: inputs[..., -1],
    )
    model_reference = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))
    monkeypatch.setattr(model, "parameters", lambda: iter((model_reference,)))

    class _ObjectiveAcquisition(BoAcquisitionFunction):
        """Rank candidates by their continuous coordinate."""

        def __init__(self) -> None:
            super().__init__(model=torch.nn.Identity())

        @override
        @t_batch_mode_transform(expected_q=None)
        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return inputs[..., -1].mean(dim=-1)

    def make_acquisition(
        _model: Any,
        _references: pd.DataFrame,
        acquisition_function: qLogExpectedImprovement,
        **kwargs: Any,
    ) -> _ObjectiveAcquisition:
        assert isinstance(acquisition_function, qLogExpectedImprovement)
        assert kwargs["feasibility_scope"] == "dag"
        assert kwargs["_apply_fwa"] is False
        return _ObjectiveAcquisition()

    monkeypatch.setattr(
        configuration_layout, "make_configuration_acquisition", make_acquisition
    )

    def optimize_mixed(
        acq_function: BoAcquisitionFunction,
        bounds: torch.Tensor,
        discrete_dims: Mapping[int, Sequence[float]] | None = None,
        cat_dims: Mapping[int, Sequence[float]] | None = None,
        options: dict[str, Any] | None = None,
        q: int = 1,
        raw_samples: int = 1024,
        num_restarts: int = 20,
        post_processing_func: Callable[[torch.Tensor], torch.Tensor] | None = None,
        sequential: bool = True,
        fixed_features: dict[int, float] | None = None,
        inequality_constraints: (
            list[tuple[torch.Tensor, torch.Tensor, float]] | None
        ) = None,
        equality_constraints: (
            list[tuple[torch.Tensor, torch.Tensor, float]] | None
        ) = None,
        return_acq_values: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert cat_dims == {0: (0.0, 1.0)}
        assert q == 1 and sequential is True
        candidates = bounds.new_tensor([[[0.0, 0.25]], [[0.0, 0.5]], [[1.0, 0.75]]])
        scores = acq_function(candidates)
        assert scores[0].item() < 0.5
        assert scores[1].item() > 1.0
        assert scores[2].item() > scores[1].item()
        return candidates[selected_candidate], scores[
            selected_candidate : selected_candidate + 1
        ]

    optimize_mixed.__doc__ = installed_optimizer.__doc__
    monkeypatch.setattr("botorch.optim.optimize_acqf_mixed_alternating", optimize_mixed)

    if selected_candidate == 0:
        with pytest.raises(
            IncompatibilityError, match="violates a nonlinear feasibility constraint"
        ):
            campaign._recommend_configuration(sampling_seed=7)
        assert campaign.data._experiment_counter == 1
    else:
        recommendation = campaign._recommend_configuration(sampling_seed=7)
        assert recommendation[["kind", "x"]].to_dict(orient="records") == [
            {"kind": "b", "x": 0.75}
        ]


@pytest.mark.parametrize(
    ("scale", "raw_score", "expected"),
    [
        pytest.param("linear", 4.0, 1.1, id="linear-gain"),
        pytest.param("log", log(4.0), log(1.1), id="log-gain"),
    ],
)
def test_global_feasibility_weights_the_full_candidate_batch_once(
    scale, raw_score, expected
):
    """Apply joint success probability and cost in linear or log score space."""
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.utils.transforms import t_batch_mode_transform

    from baybe.multistep.layout.configuration import (
        _make_configuration_scoring_acquisition,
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
    acquisition = _make_configuration_scoring_acquisition(
        model,
        _FixedAcquisition(),
        scale,
        cost=2.0,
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
        _make_configuration_scoring_acquisition,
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
    acquisition = _make_configuration_scoring_acquisition(
        model,
        _FixedAcquisition(),
        "linear",
        cost=2.0,
        n_mc_samples=8,
        sampling_seed=13,
        feasibility_scope="dag",
    )
    candidates = torch.tensor([[[0.25], [0.75]]], dtype=torch.double)

    assert acquisition(candidates).item() == pytest.approx(0.2)
    assert calls == [(1, 2, 1)]


@pytest.mark.parametrize(
    ("candidate", "probability", "expected_failure"),
    [
        pytest.param(0.5, 0.5, False, id="inclusive-threshold"),
        pytest.param(0.49, 0.49, True, id="below-threshold"),
    ],
)
def test_global_fca_constrains_configuration_optimizer_candidates(
    monkeypatch: pytest.MonkeyPatch,
    candidate: float,
    probability: float,
    expected_failure: bool,
) -> None:
    """Exercise the inclusive qLogEI constraint with the global DAG classifier."""
    import botorch.optim as botorch_optim
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.utils.transforms import t_batch_mode_transform

    import baybe.multistep.layout.configuration as configuration_layout
    from baybe.acquisition.acqfs import qLogExpectedImprovement

    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
        feasibility_conditions=(FeasibilityCondition("ok", "is_true"),),
        cost=2.0,
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    campaign = MultiStepCampaign.from_dag(
        dag,
        campaign_config=MultiStepCampaignConfig(
            configuration_feasibility_scope="dag",
            configuration_recommendation=_FCA05(),
            n_mc_samples=8,
            num_restarts=1,
            raw_samples=1,
        ),
        cost_mode="node",
    )
    experiment_id = campaign.register_configuration({"x": 0.25}).iloc[0][
        "experiment_id"
    ]
    action = campaign.get_next_configuration_action(experiment_id)
    campaign.add_measurements(action.assign(utility=1.0, ok=True))

    prediction_calls = []

    def predict_dag_feasibility(inputs: torch.Tensor) -> torch.Tensor:
        prediction_calls.append(tuple(inputs.shape))
        return inputs.new_full(inputs.shape[:-1], probability)

    model = campaign.model

    def skip_fit(**_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(campaign, "_fit_node_models", skip_fit)
    monkeypatch.setattr(
        model, "_predict_dag_feasibility_tensor", predict_dag_feasibility
    )
    model_reference = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))

    def model_parameters() -> Iterator[torch.nn.Parameter]:
        return iter((model_reference,))

    monkeypatch.setattr(model, "parameters", model_parameters)

    class _RawAcquisition(BoAcquisitionFunction):
        """Return the unweighted qLogEI score supplied to the optimizer."""

        def __init__(self) -> None:
            super().__init__(model=torch.nn.Identity())

        @override
        @t_batch_mode_transform(expected_q=None)
        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return inputs.new_full(inputs.shape[:-2], 4.0)

    acquisition_factory_calls = []

    def make_acquisition(
        _model: Any,
        _references: pd.DataFrame,
        acquisition_function: qLogExpectedImprovement,
        **kwargs: Any,
    ) -> _RawAcquisition:
        assert isinstance(acquisition_function, qLogExpectedImprovement)
        acquisition_factory_calls.append(kwargs)
        return _RawAcquisition()

    optimizer_constraints = []

    def optimize_acqf(
        acq_function: BoAcquisitionFunction,
        bounds: torch.Tensor,
        q: int,
        num_restarts: int,
        raw_samples: int,
        options: dict[str, Any],
        nonlinear_inequality_constraints: (
            list[tuple[Callable[[torch.Tensor], torch.Tensor], bool]] | None
        ) = None,
        ic_generator: Callable[..., torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        optimizer_constraints.append(nonlinear_inequality_constraints)
        assert ic_generator is not None
        assert nonlinear_inequality_constraints is not None
        assert len(nonlinear_inequality_constraints) == 1
        assert nonlinear_inequality_constraints[0][1] is True
        assert q == num_restarts == raw_samples == 1
        point = bounds.new_tensor([[candidate]])
        expected_score = 4.0 - log(2.0)
        assert acq_function(point.unsqueeze(0)).item() == pytest.approx(expected_score)
        return point, point.new_tensor(expected_score)

    monkeypatch.setattr(
        configuration_layout, "make_configuration_acquisition", make_acquisition
    )
    monkeypatch.setattr(botorch_optim, "optimize_acqf", optimize_acqf)

    if expected_failure:
        with pytest.raises(
            IncompatibilityError, match="violates a nonlinear feasibility constraint"
        ):
            campaign._recommend_configuration(sampling_seed=7)
        assert campaign.pending_experiments.empty
    else:
        recommendation = campaign._recommend_configuration(sampling_seed=7)
        assert recommendation["x"].tolist() == [candidate]

    assert acquisition_factory_calls[0]["feasibility_scope"] == "dag"
    assert acquisition_factory_calls[0]["_apply_fwa"] is False
    assert optimizer_constraints[0] is not None
    assert prediction_calls == [(1, 1, 1)]


def test_global_fca_continuous_recommendation_satisfies_threshold() -> None:
    """Run real continuous FCA optimization with nonlinear constraints."""
    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
        feasibility_conditions=(FeasibilityCondition("ok", "is_true"),),
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    labels = (True, False, True, False, None)
    measurements = tuple(
        NodeMeasurement(
            node="only",
            inputs={"x": index / 4},
            output=float(index + 1),
            experiment_id=f"exp-{index + 1}",
            condition_values={} if label is None else {"ok": label},
        )
        for index, label in enumerate(labels)
    )
    from baybe.multistep.data.data import _Experiment

    data = (
        MultiStepData.empty()
        .add(*measurements)
        .with_process_state(
            {"exp-5": _Experiment(experiment_id="exp-5", closed=True)}, len(labels)
        )
    )
    campaign = MultiStepCampaign.from_dag(
        dag,
        data=data,
        campaign_config=MultiStepCampaignConfig(
            configuration_feasibility_scope="dag",
            configuration_recommendation=_FCA05(),
            n_mc_samples=8,
            num_restarts=2,
            raw_samples=8,
        ),
    )

    recommendation = campaign.recommend_configuration(sampling_seed=7)

    assert recommendation["x"].between(0.0, 1.0).all()
    assert recommendation["experiment_id"].tolist() == ["exp-6"]


def test_campaign_config_requires_scoring_policy() -> None:
    """Reject campaign configs that do not implement the scoring-policy interface."""
    with pytest.raises(TypeError, match="configuration scoring policy"):
        MultiStepCampaignConfig(configuration_recommendation=cast(Any, "fca"))


@given(multi_step_campaign_configs())
def test_campaign_config_hypothesis_roundtrip(configuration: MultiStepCampaignConfig):
    """Roundtrip randomized full-configuration settings through JSON."""
    assert_roundtrip_consistency(configuration)


def test_campaign_config_roundtrip_does_not_mutate_serialized_acquisition() -> None:
    """Preserve caller-owned serialized acquisition mappings during structuring."""
    configuration = MultiStepCampaignConfig(configuration_acquisition_function=qLogEI())
    serialized = configuration.to_dict()
    original = deepcopy(serialized)

    assert MultiStepCampaignConfig.from_dict(serialized) == configuration
    assert serialized == original


def test_fia_accepts_qlogei_acquisition_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accept the qLogEI acquisition object as well as its public string alias."""
    campaign = _fia_campaign(
        (True, False),
        strategy=_fia_strategy(),
        configuration_acquisition_function=qLogEI(),
    )
    _install_fia_optimizer(campaign, monkeypatch)

    recommendation = campaign.recommend_configuration(sampling_seed=7)

    assert recommendation["x"].tolist() == [1.0]


@given(fia_policies())
def test_fia_policy_hypothesis_roundtrip(policy: FIA):
    """Roundtrip randomized public FIA settings through campaign configuration."""
    assert_roundtrip_consistency(
        MultiStepCampaignConfig(
            configuration_feasibility_scope="dag",
            configuration_recommendation=policy,
        )
    )


@pytest.mark.parametrize(
    ("cost_mode", "new_cost", "continued_cost"),
    [
        pytest.param("node", 2.0, 8.0, id="next-node-cost"),
        pytest.param("remaining", 10.0, 8.0, id="remaining-process-cost"),
    ],
)
def test_configuration_scoring_uses_existing_cost_mode(
    cost_mode: Literal["node", "remaining"],
    new_cost: float,
    continued_cost: float,
) -> None:
    """Use the next executable plan's cost basis for new and resumed configs."""
    root = MultiStepNode(
        name="root",
        output="root_output",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
        cost=2.0,
    )
    terminal = MultiStepNode(
        name="terminal",
        output="utility",
        inputs=(NumericalContinuousParameter("y", (0.0, 1.0)),),
        parents=(root,),
        cost=8.0,
    )
    dag = MultiStepDAG((root, terminal), NumericalTarget("utility").to_objective())
    campaign = MultiStepCampaign.from_dag(dag, cost_mode=cost_mode)

    assert campaign._get_configuration_action_cost(None) == new_cost
    experiment_id = campaign.register_configuration({"x": 0.25, "y": 0.75}).iloc[0][
        "experiment_id"
    ]
    action = campaign.get_next_configuration_action(experiment_id)
    campaign.add_measurements(action.assign(root_output=0.5))

    assert campaign._get_configuration_action_cost(experiment_id) == continued_cost


def test_campaign_config_roundtrip_preserves_fia_policy() -> None:
    """Serialize non-default scoring settings without changing default snapshots."""
    default_campaign = _fia_campaign((True, False))
    default_snapshot = default_campaign.to_dict()
    assert "campaign_config" not in default_snapshot
    assert isinstance(
        MultiStepCampaign.from_dict(
            default_snapshot
        ).campaign_config.configuration_recommendation,
        _FWA,
    )
    fca_campaign = _fia_campaign((True, False), strategy=_FCA05())
    fca_snapshot = fca_campaign.to_dict()
    assert isinstance(
        MultiStepCampaign.from_dict(
            fca_snapshot
        ).campaign_config.configuration_recommendation,
        _FCA05,
    )
    legacy_fca_snapshot = deepcopy(fca_snapshot)
    for setting in (
        "configuration_acquisition_function",
        "configuration_feasibility_scope",
        "n_mc_samples",
        "num_restarts",
        "raw_samples",
    ):
        legacy_fca_snapshot["campaign_config"].pop(setting, None)
    legacy_fca_config = MultiStepCampaign.from_dict(legacy_fca_snapshot).campaign_config
    assert isinstance(legacy_fca_config.configuration_recommendation, _FCA05)
    assert legacy_fca_config.configuration_feasibility_scope == "dag"
    assert legacy_fca_config.configuration_acquisition_function == "qLogEI"
    assert legacy_fca_config.n_mc_samples == 512
    assert legacy_fca_config.num_restarts == 20
    assert legacy_fca_config.raw_samples == 1024

    campaign = _fia_campaign(
        (True, False),
        strategy=_fia_strategy(minimum_scale=1e-5, t=2),
    )
    serialized = campaign.to_dict()
    restored = MultiStepCampaign.from_dict(serialized)
    strategy = restored.campaign_config.configuration_recommendation
    serialized_strategy = serialized["campaign_config"]["configuration_recommendation"]

    assert isinstance(strategy, FIA)
    assert strategy.minimum_scale == 1e-5
    assert strategy.c == "L/K"
    assert strategy.t == 2
    assert serialized_strategy == {
        "type": "FIA",
        "c": "L/K",
        "minimum_scale": 1e-5,
        "t": 2,
    }

    legacy_snapshot = campaign.to_dict()
    legacy_snapshot["campaign_config"]["configuration_recommendation"] = {
        "type": "FIA1",
        "normalization": _legacy_fia_normalization(),
        "reference_seed": 13,
    }
    for setting in (
        "configuration_acquisition_function",
        "configuration_feasibility_scope",
        "n_mc_samples",
        "num_restarts",
        "raw_samples",
    ):
        legacy_snapshot["campaign_config"].pop(setting, None)
    legacy_config = MultiStepCampaign.from_dict(legacy_snapshot).campaign_config
    legacy_strategy = legacy_config.configuration_recommendation
    assert isinstance(legacy_strategy, FIA)
    assert legacy_strategy.c == "L/K"
    assert legacy_strategy.minimum_scale == 1e-6
    assert legacy_strategy.t == 1
    assert legacy_config.configuration_feasibility_scope == "dag"

    recommendation_settings = MultiStepCampaignConfig(
        configuration_acquisition_function="qEI",
        configuration_feasibility_scope="dag",
        n_mc_samples=16,
        num_restarts=2,
        raw_samples=8,
    )
    configured_campaign = MultiStepCampaign.from_dag(
        default_campaign.dag,
        data=default_campaign.data,
        campaign_config=recommendation_settings,
    )
    assert (
        MultiStepCampaign.from_dict(configured_campaign.to_dict()).campaign_config
        == recommendation_settings
    )


@pytest.mark.parametrize(
    "minimum_scale",
    [
        pytest.param(True, id="boolean"),
        pytest.param("1e-6", id="non-numeric"),
        pytest.param(-1.0, id="negative"),
        pytest.param(float("nan"), id="non-finite"),
    ],
)
def test_fia_policy_validates_minimum_scale(minimum_scale: Any) -> None:
    """Reject invalid FIA minimum qLogEI range thresholds at construction."""
    with pytest.raises(IncompatibilityError, match="minimum_scale"):
        _fia_strategy(minimum_scale=minimum_scale)


@pytest.mark.parametrize(
    ("t", "c", "error"),
    [
        pytest.param(True, "L/K", TypeError, id="boolean-exponent"),
        pytest.param(0, "L/K", ValueError, id="nonpositive-exponent"),
        pytest.param(1, "fixed", ValueError, id="unsupported-weight-rule"),
    ],
)
def test_fia_validates_formula_parameters(
    t: Any,
    c: Any,
    error: type[Exception],
) -> None:
    """Reject unsupported FIA formula and weighting inputs at construction."""
    with pytest.raises(error, match="FIA"):
        FIA(c=cast(Any, c), minimum_scale=1e-6, t=t)


@pytest.mark.parametrize(
    "strategy",
    [
        pytest.param(_FCA05(), id="fca"),
        pytest.param(_fia_strategy(), id="fia"),
    ],
)
def test_anubis_strategies_require_global_dag_scope(
    strategy: _FCA05 | FIA,
) -> None:
    """Reject incompatible strategy and scope settings during config creation."""
    with pytest.raises(ValueError, match="global-DAG feasibility settings"):
        MultiStepCampaignConfig(
            configuration_recommendation=strategy,
            configuration_feasibility_scope="node",
        )


def test_public_signature_uses_campaign_configuration() -> None:
    """Keep algorithm settings on the campaign and runtime inputs on the call."""
    from inspect import Parameter, signature

    parameters = signature(MultiStepCampaign.recommend_configuration).parameters
    assert tuple(parameters) == (
        "self",
        "sampling_seed",
        "experiment_id",
    )
    assert parameters["self"].kind is Parameter.POSITIONAL_OR_KEYWORD
    assert all(
        parameter.kind is Parameter.KEYWORD_ONLY
        for name, parameter in parameters.items()
        if name != "self"
    )
    assert tuple(parameter.default for parameter in parameters.values()) == (
        Parameter.empty,
        Parameter.empty,
        None,
    )
    assert tuple(signature(MultiStepCampaign.recommend_configurations).parameters) == (
        "self",
        "batch_size",
        "sampling_seed",
    )


@pytest.mark.parametrize(
    "t", [pytest.param(1, id="linear-weight"), pytest.param(2, id="squared-weight")]
)
@pytest.mark.parametrize(
    ("cost_mode", "node_cost"),
    [
        pytest.param("node", 2.0, id="node-cost"),
        pytest.param("remaining", 2.0, id="remaining-cost"),
    ],
)
def test_global_fia_uses_optimized_min_max_and_known_labels(
    monkeypatch: pytest.MonkeyPatch,
    t: int,
    cost_mode: Literal["node", "remaining"],
    node_cost: float,
) -> None:
    """Normalize qLogEI against optimized extrema and exclude unknown labels from c."""
    from baybe.multistep._columns import FEASIBILITY_LABEL

    campaign = _fia_campaign(
        (True, False, True, False, None, None),
        strategy=_fia_strategy(t=t),
        node_cost=node_cost,
        cost_mode=cost_mode,
    )
    labels = campaign.data.dag_feasibility_training_data(campaign.dag)[
        FEASIBILITY_LABEL
    ].tolist()
    known_labels = [label for label in labels if not pd.isna(label)]
    assert len(known_labels) == 4
    assert sum(not bool(label) for label in known_labels) == 2

    feasibility_weight = 0.5**t
    expected_score = (
        (1 - feasibility_weight) * 1.0 + feasibility_weight * 0.2
    ) / node_cost
    calls = _install_fia_optimizer(campaign, monkeypatch)

    def fail_node_path_estimate(
        _candidates: torch.Tensor, _n_paths: int, *, sampling_seed: int
    ) -> NoReturn:
        pytest.fail("DAG scope must not compose node classifier predictions.")

    monkeypatch.setattr(
        campaign.model, "draw_network_outcomes", fail_node_path_estimate
    )

    recommendation = campaign.recommend_configuration(sampling_seed=7)

    assert recommendation["x"].tolist() == [1.0]
    assert calls["score"] == pytest.approx(expected_score)
    assert [entry[0] for entry in calls["maximize"]] == [
        "FIA qLogEI maximum",
        "FIA qLogEI minimum",
    ]
    assert all(entry[2:] == (1, 1) for entry in calls["maximize"])
    assert calls["acquisition_options"]["feasibility_scope"] == "dag"
    assert calls["acquisition_options"]["_apply_fwa"] is False


def test_global_fia_fails_closed_before_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject K=0 before fitting or optimization."""
    campaign = _fia_campaign((None,), strategy=_fia_strategy())
    fit_calls = []
    monkeypatch.setattr(
        campaign,
        "_fit_node_models",
        lambda **_: fit_calls.append("fit"),
    )

    with pytest.raises(
        IncompatibilityError, match="known native feasibility label.*K > 0"
    ):
        campaign._recommend_configuration(sampling_seed=7)

    assert fit_calls == []


def test_global_fia_fails_closed_for_nonfinite_extremum_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject non-finite extremum qLogEI values before final optimization."""
    campaign = _fia_campaign((True, False), strategy=_fia_strategy())
    calls = _install_fia_optimizer(campaign, monkeypatch, nonfinite_extremum_score=True)

    with pytest.raises(
        IncompatibilityError, match="FIA qLogEI scores must be finite singleton values"
    ):
        campaign._recommend_configuration(sampling_seed=7)

    assert "optimizer_options" not in calls


def test_global_fia_fails_closed_for_nonfinite_candidate_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject non-finite candidate qLogEI values without reserving a configuration."""
    campaign = _fia_campaign((True, False), strategy=_fia_strategy())
    calls = _install_fia_optimizer(
        campaign, monkeypatch, nonfinite_candidate_score=True
    )

    with pytest.raises(
        IncompatibilityError, match="FIA qLogEI scores must be finite singleton values"
    ):
        campaign._recommend_configuration(sampling_seed=7)

    assert "score" not in calls
    assert campaign.pending_experiments.empty


def test_global_fia_fails_closed_for_nonbinary_native_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject known non-binary values in the native full-path label stream."""
    from baybe.multistep._columns import FEASIBILITY_LABEL

    campaign = _fia_campaign((True, False), strategy=_fia_strategy())
    labels = pd.DataFrame({FEASIBILITY_LABEL: [1]})
    monkeypatch.setattr(
        type(campaign.data),
        "dag_feasibility_training_data",
        lambda _data, _dag: labels,
    )
    fit_calls = []
    monkeypatch.setattr(campaign, "_fit_node_models", lambda **_: fit_calls.append(1))

    with pytest.raises(IncompatibilityError, match="native binary global-DAG"):
        campaign._recommend_configuration(sampling_seed=7)

    assert fit_calls == []


def test_global_fia_fails_closed_for_degenerate_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject an optimized qLogEI range at or below the minimum scale."""
    campaign = _fia_campaign((True, False), strategy=_fia_strategy())
    calls = _install_fia_optimizer(campaign, monkeypatch, constant_score=True)

    with pytest.raises(IncompatibilityError, match="FIA qLogEI range is degenerate"):
        campaign._recommend_configuration(sampling_seed=7)

    assert "optimizer_options" not in calls
