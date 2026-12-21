"""Tests for the opt-in latent-state sidecar in multi-step models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from baybe.exceptions import IncompatibilityError
from baybe.multistep import (
    FeasibilityCondition,
    MultiStepCampaign,
    MultiStepDAG,
    MultiStepModel,
    MultiStepNode,
)
from baybe.multistep._columns import LATENT_STATE_COLUMN
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget


def _parameter(name: str) -> NumericalContinuousParameter:
    """Create a unit-interval continuous parameter."""
    return NumericalContinuousParameter(name, (0.0, 1.0))


def _make_chain(
    *,
    use_latent_state: bool = True,
    child_surrogate=None,
    root_output: str = "y1",
    child_output: str = "y2",
) -> MultiStepDAG:
    """Create a two-node chain with optional latent state configuration."""
    root = MultiStepNode(
        name="root",
        output=root_output,
        inputs=(_parameter("x"),),
    )
    child = MultiStepNode(
        name="child",
        output=child_output,
        inputs=(_parameter("z"),),
        parents=(root,),
        **({} if child_surrogate is None else {"surrogate_model": child_surrogate}),
    )
    return MultiStepDAG(
        nodes=(root, child),
        objective=NumericalTarget(child_output).to_objective(),
        use_latent_state=use_latent_state,
    )


def _make_frame() -> pd.DataFrame:
    """Create a small deterministic complete trajectory table."""
    rng = np.random.default_rng(4)
    n_rows = 8
    x = rng.uniform(0.0, 1.0, n_rows)
    z = rng.uniform(0.0, 1.0, n_rows)
    y1 = x + 0.1 * rng.normal(size=n_rows)
    y2 = z + 0.5 * y1 + 0.2 * x + 0.1 * rng.normal(size=n_rows)
    return pd.DataFrame({"x": x, "y1": y1, "z": z, "y2": y2})


@pytest.fixture(name="latent_model")
def fixture_latent_model() -> MultiStepModel:
    """Fit a small latent-enabled two-node Gaussian network."""
    dag = _make_chain()
    model = dag.make_model()
    model.fit(None, dag.objective, _make_frame())
    return model


def test_latent_fit_adds_causal_features_only_to_non_root_nodes(
    latent_model: MultiStepModel,
) -> None:
    """The root stays observation-free while child models receive state inputs."""
    assert latent_model.get_node_model_columns("root") == ("x",)
    assert latent_model.get_node_model_columns("child") == (
        LATENT_STATE_COLUMN,
        "y1",
        "z",
    )
    assert latent_model._latent_model is not None


@pytest.mark.parametrize("node", ["root", "child"])
def test_latent_model_rejects_unsupported_pending_apis(
    latent_model: MultiStepModel, node: str
) -> None:
    """Unsupported observation-update paths fail loudly instead of ignoring states."""
    import torch

    inputs = latent_model.get_node_model_columns(node)
    tensor = latent_model.draw_network_samples(
        torch.tensor([[[0.2, 0.4]]], dtype=torch.double),
        2,
        sampling_seed=1,
    )
    assert tensor.shape == (2, 1, 1, 1)

    with pytest.raises(IncompatibilityError, match="latent states|latent-enabled"):
        latent_model.sample_node_observations(
            node,
            torch.zeros((1, 1, len(inputs)), dtype=torch.double),
            2,
            sampling_seed=1,
        )


def test_latent_paths_are_coherent_and_batch_invariant() -> None:
    """Serial and batched paths match in values, gradients, and RNG state."""
    import torch

    dag = _make_chain()
    model = dag.make_model()
    model.fit(None, dag.objective, _make_frame())
    generator = torch.Generator().manual_seed(17)
    points = torch.rand(
        2,
        3,
        len(dag.comp_rep_columns),
        dtype=torch.double,
        generator=generator,
        requires_grad=True,
    )
    ambient_state = torch.random.get_rng_state().clone()
    serial = model.draw_network_samples(points, 4, sampling_seed=11, path_batch_size=1)
    serial_gradient = torch.autograd.grad(serial.square().sum(), points)[0]
    batched = model.draw_network_samples(points, 4, sampling_seed=11, path_batch_size=4)
    batched_gradient = torch.autograd.grad(batched.square().sum(), points)[0]

    torch.testing.assert_close(batched, serial, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(batched_gradient, serial_gradient, rtol=1e-8, atol=1e-10)
    assert torch.equal(torch.random.get_rng_state(), ambient_state)
    assert torch.isfinite(serial).all()


def test_latent_causal_means_ignore_current_and_future_outputs() -> None:
    """State features for a node must only depend on earlier node outputs."""
    import torch

    from baybe.multistep.latent import (
        _build_latent_model,
        _LatentNodeParameters,
    )

    zero = torch.zeros((), dtype=torch.double)
    one = torch.ones((), dtype=torch.double)
    nodes = (
        _LatentNodeParameters(
            input_columns=("x",),
            parent_names=(),
            input_mean=torch.zeros(1, dtype=torch.double),
            input_scale=torch.ones(1, dtype=torch.double),
            output_mean=zero,
            output_scale=one,
            emission_weight=torch.tensor([1.0, 0.0], dtype=torch.double),
            emission_bias=torch.zeros((), dtype=torch.double),
            emission_std=one,
            transition_weights=(),
            transition_input_weight=torch.zeros(1, dtype=torch.double),
            transition_bias=torch.zeros((), dtype=torch.double),
            transition_std=one,
        ),
        _LatentNodeParameters(
            input_columns=("y1", "z"),
            parent_names=("root",),
            input_mean=torch.zeros(2, dtype=torch.double),
            input_scale=torch.ones(2, dtype=torch.double),
            output_mean=zero,
            output_scale=one,
            emission_weight=torch.tensor([1.0, 0.0, 0.0], dtype=torch.double),
            emission_bias=torch.zeros((), dtype=torch.double),
            emission_std=one,
            transition_weights=(one,),
            transition_input_weight=torch.zeros(2, dtype=torch.double),
            transition_bias=torch.zeros((), dtype=torch.double),
            transition_std=one,
        ),
    )
    model = _build_latent_model(("root", "child"), nodes, include_scales=True)
    raw_inputs = (
        torch.zeros((2, 1), dtype=torch.double),
        torch.zeros((2, 2), dtype=torch.double),
    )
    base = model.prior_state_means(
        raw_inputs, (torch.tensor([1.0, 2.0]), torch.tensor([10.0, 20.0]))
    )
    changed_y0 = model.prior_state_means(
        raw_inputs, (torch.tensor([3.0, 5.0]), torch.tensor([10.0, 20.0]))
    )
    changed_y1 = model.prior_state_means(
        raw_inputs, (torch.tensor([1.0, 2.0]), torch.tensor([99.0, 77.0]))
    )

    torch.testing.assert_close(base[0], torch.zeros(2, dtype=torch.double))
    assert not torch.allclose(base[1], changed_y0[1])
    torch.testing.assert_close(base[1], changed_y1[1])

    missing_y0 = model.prior_state_means(
        raw_inputs, (torch.tensor([float("nan"), 2.0]), torch.tensor([10.0, 20.0]))
    )
    assert torch.isfinite(missing_y0[1]).all()


def test_latent_state_configuration_is_graph_wide_boolean() -> None:
    """Enable one scalar state per node or disable states for the whole DAG."""
    assert _make_chain(use_latent_state=False).use_latent_state is False
    assert _make_chain(use_latent_state=True).use_latent_state is True

    with pytest.raises(TypeError, match="use_latent_state"):
        _make_chain(use_latent_state=1)


def test_latent_dag_rejects_multi_output_nodes() -> None:
    """Latent states currently require scalar-output nodes."""
    with pytest.raises(IncompatibilityError, match="scalar-output"):
        _make_chain(root_output=("y1", "y1_extra"))


def test_latent_dag_rejects_generated_feature_name_collision() -> None:
    """Configured inputs cannot shadow the generated state feature."""
    root = MultiStepNode(name="root", output="y1", inputs=(_parameter("x"),))
    child = MultiStepNode(
        name="child",
        output="y2",
        inputs=(_parameter(LATENT_STATE_COLUMN),),
        parents=(root,),
    )
    with pytest.raises(IncompatibilityError, match="generated latent-state features"):
        MultiStepDAG(
            nodes=(root, child),
            objective=NumericalTarget("y2").to_objective(),
            use_latent_state=True,
        )


def _make_branch_dag() -> MultiStepDAG:
    """Create a root with two branches that join at a scalar leaf."""
    root = MultiStepNode(
        name="root",
        output="y0",
        inputs=(_parameter("x"),),
        feasibility_conditions=(FeasibilityCondition("y0", ">=", 0.0),),
    )
    left = MultiStepNode(
        name="left", output="y1", inputs=(_parameter("z"),), parents=(root,)
    )
    right = MultiStepNode(
        name="right", output="y2", inputs=(_parameter("w"),), parents=(root,)
    )
    join = MultiStepNode(
        name="join",
        output="y3",
        inputs=(_parameter("v"),),
        parents=(left, right),
        feasibility_conditions=(FeasibilityCondition("y3", ">=", 0.0),),
    )
    return MultiStepDAG(
        nodes=(root, left, right, join),
        objective=NumericalTarget("y3").to_objective(),
        use_latent_state=True,
    )


def _make_branch_frame() -> pd.DataFrame:
    """Create deterministic complete branch-and-join trajectories."""
    rng = np.random.default_rng(8)
    n_rows = 8
    frame = pd.DataFrame(
        {
            "x": rng.uniform(0.0, 1.0, n_rows),
            "z": rng.uniform(0.0, 1.0, n_rows),
            "w": rng.uniform(0.0, 1.0, n_rows),
            "v": rng.uniform(0.0, 1.0, n_rows),
        }
    )
    frame["y0"] = frame["x"] + 0.1 * rng.normal(size=n_rows)
    frame["y1"] = frame["z"] + 0.5 * frame["y0"] + 0.1 * rng.normal(size=n_rows)
    frame["y2"] = frame["w"] - 0.3 * frame["y0"] + 0.1 * rng.normal(size=n_rows)
    frame["y3"] = frame["v"] + frame["y1"] + frame["y2"] + 0.1 * rng.normal(size=n_rows)
    return frame


def test_latent_dag_accepts_branches_joins_and_feasibility() -> None:
    """General acyclic topologies and feasibility conditions are supported."""
    dag = _make_branch_dag()

    assert dag.use_latent_state
    assert dag.topological_order == ("root", "left", "right", "join")


def test_latent_branch_join_fits_and_samples_coherently() -> None:
    """Joins receive both branch states and preserve batching and gradients."""
    import torch

    dag = _make_branch_dag()
    model = dag.make_model()
    model.fit(None, dag.objective, _make_branch_frame())
    assert model._latent_model is not None
    assert model.get_node_model_columns("root") == ("x",)
    for node_name in ("left", "right", "join"):
        assert LATENT_STATE_COLUMN in model.get_node_model_columns(node_name)
    assert model._latent_model.ancestor_indices[-1] == (0, 1, 2)

    points = torch.full(
        (2, 3, len(dag.comp_rep_columns)),
        0.4,
        dtype=torch.double,
        requires_grad=True,
    )
    serial = model.draw_network_samples(points, 4, sampling_seed=9, path_batch_size=1)
    serial_gradient = torch.autograd.grad(
        serial.square().sum(), points, retain_graph=True
    )[0]
    batched = model.draw_network_samples(points, 4, sampling_seed=9, path_batch_size=4)
    batched_gradient = torch.autograd.grad(batched.square().sum(), points)[0]

    torch.testing.assert_close(batched, serial, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(batched_gradient, serial_gradient, rtol=2e-6, atol=1e-8)
    assert torch.isfinite(serial).all()
    join_columns = model.get_node_model_columns("join")
    join_inputs = torch.full((2, 1, len(join_columns)), 0.4, dtype=torch.double)
    probabilities = model._predict_feasibility_tensor("join", join_inputs)
    assert probabilities.shape == (2,)
    assert torch.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_latent_fit_requires_complete_aligned_trajectories() -> None:
    """Partial targets fail before any node model is fitted."""
    dag = _make_chain()
    frame = _make_frame()
    frame.loc[2, "y2"] = np.nan
    model = dag.make_model()
    with pytest.raises(IncompatibilityError, match="finite"):
        model.fit(None, dag.objective, frame)


def test_latent_model_requires_fitted_sidecar() -> None:
    """Direct node-model construction cannot bypass sidecar fitting."""
    dag = _make_chain()
    with pytest.raises(IncompatibilityError, match="multi-step fitting API"):
        MultiStepModel.from_node_models(
            dag,
            {"root": object(), "child": object()},
        )


@pytest.mark.parametrize("surrogate_name", ["gp", "rf"])
def test_latent_local_models_support_gp_and_rf(surrogate_name: str) -> None:
    """Local node models remain exchangeable behind the frozen sidecar features."""
    import torch

    surrogate = None
    if surrogate_name == "rf":
        from baybe.surrogates.random_forest import RandomForestSurrogate

        surrogate = RandomForestSurrogate(
            model_params={"n_estimators": 3, "random_state": 0}
        )
    dag = _make_chain(child_surrogate=surrogate)
    model = dag.make_model()
    model.fit(None, dag.objective, _make_frame())
    points = torch.full((2, 1, len(dag.comp_rep_columns)), 0.4, dtype=torch.double)
    samples = model.draw_network_samples(points, 2, sampling_seed=3)
    assert samples.shape == (2, 2, 1, 1)
    assert torch.isfinite(samples).all()


def test_latent_campaign_rejects_no_aligned_trajectories() -> None:
    """A latent campaign without any experiment trajectory fails loudly."""
    dag = _make_chain()
    campaign = MultiStepCampaign.from_dag(dag)
    with pytest.raises(IncompatibilityError, match="trajectory"):
        campaign._fit_node_models()


@pytest.mark.parametrize(
    ("mode", "expected_root_rows"),
    [
        pytest.param(
            "OBSERVED",
            [(0.1, 1.0), (0.8, -5.0)],
            id="observed",
        ),
        pytest.param(
            "EXCLUDE",
            [(0.1, 1.0)],
            id="exclude",
        ),
        pytest.param(
            "DUMMY",
            [(0.1, 1.0), (0.8, -99.0)],
            id="dummy",
        ),
        pytest.param(
            "PREDICTED_MEAN",
            [(0.1, 1.0), (0.8, 1.0)],
            id="predicted-mean",
        ),
    ],
)
def test_latent_campaign_applies_infeasible_measurement_modes(
    mode: str, expected_root_rows: list[tuple[float, float]]
) -> None:
    """Failed trajectories enter sidecar and GP training by the node's mode."""
    from baybe.multistep import MultiStepData, NodeMeasurement
    from baybe.multistep.data import _EvaluationRef
    from baybe.recommenders.pure.experimental_feasibility import (
        InfeasibleMeasurementMode,
    )

    infeasible_mode = InfeasibleMeasurementMode[mode]
    options = (
        {"infeasible_dummy_value": -99.0}
        if infeasible_mode is InfeasibleMeasurementMode.DUMMY
        else {}
    )
    root = MultiStepNode(
        name="root",
        output="y1",
        inputs=(_parameter("x"),),
        feasibility_conditions=(FeasibilityCondition("ok", "is_true"),),
        infeasible_measurement_mode=infeasible_mode,
        **options,
    )
    child = MultiStepNode(
        name="child",
        output="y2",
        inputs=(_parameter("z"),),
        parents=(root,),
    )
    dag = MultiStepDAG(
        nodes=(root, child),
        objective=NumericalTarget("y2").to_objective(),
        use_latent_state=True,
    )
    data = MultiStepData.empty().add(
        NodeMeasurement(
            node="root",
            inputs={"x": 0.1},
            output=1.0,
            experiment_id="success",
            condition_values={"ok": True},
        ),
        NodeMeasurement(
            node="child",
            inputs={"z": 0.2, "y1": 1.0},
            output=2.0,
            experiment_id="success",
            parent_refs={"root": _EvaluationRef(index=0, node="root")},
        ),
        NodeMeasurement(
            node="root",
            inputs={"x": 0.8},
            output=-5.0,
            experiment_id="failure",
            condition_values={"ok": False},
        ),
    )
    campaign = MultiStepCampaign.from_dag(dag, data=data)

    campaign._fit_node_models()

    assert campaign.model._latent_model is not None
    assert set(campaign.model.fitted_nodes) == {"root", "child"}
    measurements = campaign.model._node_surrogates["root"]["y1"]._measurements
    assert list(zip(measurements["x"], measurements["y1"])) == pytest.approx(
        expected_root_rows
    )


def test_latent_dag_serializes_and_campaign_fits_complete_trajectories() -> None:
    """The opt-in flag round-trips and the campaign path fits complete runs."""
    from baybe import multistep

    dag = _make_chain()
    restored = MultiStepDAG.from_dict(dag.to_dict())
    assert restored.use_latent_state

    campaign = MultiStepCampaign.from_dag(dag)
    for index in range(4):
        x = index / 3
        z = 1 - x
        experiment_id = campaign.register_configuration({"x": x, "z": z}).loc[
            0, "experiment_id"
        ]

        def evaluator(action: pd.DataFrame) -> pd.DataFrame:
            """Return deterministic complete outputs for the reserved configuration."""
            if action.loc[0, "node"] == "root":
                return action.assign(y1=action.loc[0, "x"])
            return action.assign(y2=action.loc[0, "z"] + 0.5 * action.loc[0, "y1"])

        multistep.evaluate_configuration(campaign, experiment_id, evaluator)
    campaign._fit_node_models()
    assert campaign.model._latent_model is not None
    assert set(campaign.model.fitted_nodes) == {"root", "child"}
