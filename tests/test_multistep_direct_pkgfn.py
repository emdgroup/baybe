"""Focused tests for the direct finite-reference p-KGFN policy.

The tests cover the exact reduction arithmetic, reference construction, local
action encoding, deterministic local search, serialization, and small real
recommendation paths. They deliberately use small explicit profiles instead of
the released search defaults.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from baybe.exceptions import IncompatibilityError, InfeasibilityError
from baybe.multistep import (
    DirectPartialKnowledgeGradientFN,
    MultiStepDAG,
    MultiStepData,
    MultiStepNode,
    TerminalSearchProfile,
)
from baybe.multistep.acquisition.kgfn import direct as multistep_direct
from baybe.multistep.acquisition.kgfn.gain import compute_pkgfn_gain
from baybe.multistep.data import _ExecutablePlan, _PendingAction
from baybe.parameters.categorical import CategoricalParameter
from baybe.parameters.custom import CustomDiscreteParameter
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.targets.numerical import NumericalTarget


def _profile(**overrides) -> TerminalSearchProfile:
    """Return a small explicit solver profile for tests."""
    values = {
        "num_network_samples": 4,
        "sampling_seed": 0,
        "raw_samples": 10,
        "num_restarts": 2,
        "tolerance": 1e-9,
        "n_workers": 1,
    }
    return TerminalSearchProfile(**{**values, **overrides})


def test_terminal_search_profile_defaults_and_immutability():
    """The released profile defaults are exact and the value is immutable."""
    profile = TerminalSearchProfile()
    assert profile.num_network_samples == 64
    assert profile.n_workers == "auto"
    assert profile.num_ts == 10
    assert profile.num_local == 10
    assert profile.radius == 0.1
    assert profile.sampling_seed == 0
    assert profile.raw_samples == 64
    assert profile.num_restarts == 10
    assert profile.tolerance == 1e-9
    assert profile.reference_num_samples == 512
    assert profile.reference_num_restarts == 20
    assert profile.reference_raw_samples == 1024
    assert profile.ts_num_restarts_per_dim == 10
    assert profile.ts_raw_samples_per_dim == 100
    with pytest.raises(AttributeError):
        profile.optimizer_seed
    with pytest.raises(AttributeError):
        profile.raw_samples = 3


def test_terminal_search_profile_rejects_fewer_raw_samples_than_restarts():
    """A profile cannot seed more restarts than it draws raw samples."""
    with pytest.raises(ValueError, match="raw_samples"):
        TerminalSearchProfile(raw_samples=1, num_restarts=2)


def test_terminal_search_profile_rejects_short_reference_budget():
    """The reference optimizer needs at least one raw sample per restart."""
    with pytest.raises(ValueError, match="reference_raw_samples"):
        TerminalSearchProfile(reference_num_restarts=20, reference_raw_samples=19)


@pytest.mark.parametrize("n_workers", [0, -1, True, False, 1.5, None, "many"], ids=str)
def test_terminal_search_profile_rejects_invalid_worker_counts(
    n_workers: int | float | str | None,
) -> None:
    """Accept only ``'auto'`` or a positive integer process worker count."""
    with pytest.raises((TypeError, ValueError), match="n_workers"):
        TerminalSearchProfile(n_workers=n_workers)


def test_terminal_search_profile_roundtrips_the_reference_budgets():
    """Every new budget survives serialization unchanged."""
    profile = TerminalSearchProfile(
        reference_num_samples=64,
        reference_num_restarts=4,
        reference_raw_samples=8,
        ts_num_restarts_per_dim=3,
        ts_raw_samples_per_dim=7,
        n_workers=3,
    )
    assert TerminalSearchProfile.from_dict(profile.to_dict()) == profile


def test_terminal_search_profile_roundtrips_auto_worker_setting():
    """Serialize and restore the automatic worker setting."""
    profile = TerminalSearchProfile(n_workers="auto")

    assert TerminalSearchProfile.from_dict(profile.to_dict()) == profile


def test_terminal_search_profile_ignores_removed_fields():
    """Serialized payloads from the removed solver fields still deserialize."""
    payload = TerminalSearchProfile().to_dict()
    payload["optimizer_seed"] = 3
    payload["max_block_sweeps"] = 7
    payload.pop("n_workers")
    assert TerminalSearchProfile.from_dict(payload) == TerminalSearchProfile()


def test_direct_policy_rejects_stock_botorch_use():
    """The direct policy must not silently fall back to a stock acquisition."""
    policy = DirectPartialKnowledgeGradientFN()
    with pytest.raises(IncompatibilityError, match="MultiStepCampaign"):
        policy.to_botorch(None, None, None, None)


def _version_dag() -> MultiStepDAG:
    node = MultiStepNode(
        name="leaf",
        output="y",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    return MultiStepDAG(
        nodes=(node,),
        objective=NumericalTarget("y").to_objective(),
    )


def test_validate_context_rejects_botorch_before_016(monkeypatch):
    import botorch

    monkeypatch.setattr(botorch, "__version__", "0.15.1")
    with pytest.raises(IncompatibilityError, match="BoTorch >= 0.16"):
        DirectPartialKnowledgeGradientFN().validate_context(
            _version_dag(), MultiStepData.empty(), 1
        )


def test_validate_context_accepts_botorch_016(monkeypatch):
    import botorch

    monkeypatch.setattr(botorch, "__version__", "0.16.0")
    DirectPartialKnowledgeGradientFN().validate_context(
        _version_dag(), MultiStepData.empty(), 1
    )


def _action_node() -> MultiStepNode:
    return MultiStepNode(
        name="leaf",
        output="y",
        inputs=(
            NumericalContinuousParameter("x", (0.0, 1.0)),
            NumericalDiscreteParameter("d", (0.0, 2.0)),
            CategoricalParameter("c", ("a", "b")),
            CategoricalParameter("fixed", ("u", "v"), active_values=("v",)),
        ),
    )


class _ActionModel:
    def __init__(self, node: MultiStepNode) -> None:
        self.node = node
        self.layout = node._own_parameter_layout

    def transform_node_inputs(self, name, frame):
        comp = self.layout.transform(frame)
        return torch.as_tensor(
            comp.to_numpy(dtype=float, copy=True), dtype=torch.double
        )

    def get_node_model_columns(self, name):
        return self.layout.comp_rep_columns


def test_action_search_space_encodes_only_free_own_parameters():
    node = _action_node()
    layout = node._own_parameter_layout
    space = multistep_direct._ActionSearchSpace.from_layout(layout)

    assert space.dimension == 3
    assert space.continuous_dimension == 1
    assert space.cat_dims == {1: [0.0, 1.0]}
    assert space.discrete_dims == {2: [0.0, 1.0]}
    np.testing.assert_allclose(
        space.bounds,
        np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]),
    )

    point = torch.tensor([[0.25, 0.0, 1.0]], dtype=torch.double)
    assert space.decode_inputs(point, {}) == [
        {"c": "a", "d": 2.0, "fixed": "v", "x": 0.25}
    ]


def test_action_search_space_lists_all_discrete_levels():
    node = MultiStepNode(
        name="leaf",
        output="y",
        inputs=(NumericalDiscreteParameter("d", (0.0, 1.0, 2.0, 3.0)),),
    )
    space = multistep_direct._ActionSearchSpace.from_layout(node._own_parameter_layout)

    assert space.discrete_dims == {0: [0.0, 1.0, 2.0, 3.0]}


def test_action_search_space_lists_all_categorical_levels():
    node = MultiStepNode(
        name="leaf",
        output="y",
        inputs=(CategoricalParameter("c", ("a", "b", "c")),),
    )
    space = multistep_direct._ActionSearchSpace.from_layout(node._own_parameter_layout)

    assert space.cat_dims == {0: [0.0, 1.0, 2.0]}


def test_custom_discrete_parameter_is_supported_by_direct_pkgfn():
    """Use categorical action codes while preserving custom model features."""
    features = pd.DataFrame(
        {"PC1": [0.0, 1.0, 0.5], "PC2": [1.0, 0.0, 0.5]},
        index=["molecule-a", "molecule-b", "molecule-c"],
    )
    parameter = CustomDiscreteParameter("molecule_id", data=features, decorrelate=False)
    node = MultiStepNode(name="leaf", output="energy", inputs=(parameter,))
    dag = MultiStepDAG(
        nodes=(node,),
        objective=NumericalTarget("energy").to_objective(),
    )

    DirectPartialKnowledgeGradientFN().validate_context(
        dag, MultiStepData.empty(), batch_size=1
    )
    space = multistep_direct._ActionSearchSpace.from_layout(node._own_parameter_layout)
    assert space.cat_dims == {0: [0.0, 1.0, 2.0]}
    assert not space.discrete_dims

    codes = torch.arange(3, dtype=torch.double).unsqueeze(-1)
    assert space.decode_inputs(codes, {}) == [
        {"molecule_id": "molecule-a"},
        {"molecule_id": "molecule-b"},
        {"molecule_id": "molecule-c"},
    ]
    comp_rep = multistep_direct._action_comp_rep_batch(
        _ActionModel(node),
        node,
        _ExecutablePlan(experiment_id="exp-1", node="leaf", is_new=True),
        space,
        codes,
    )
    torch.testing.assert_close(
        comp_rep,
        torch.as_tensor(features.to_numpy(copy=True), dtype=torch.double),
    )


def test_decode_inputs_clamps_continuous_values_to_bounds():
    node = _action_node()
    space = multistep_direct._ActionSearchSpace.from_layout(node._own_parameter_layout)
    point = torch.tensor([[-1e-3, 0.0, 1.0], [1.0 + 1e-3, 1.0, 0.0]])

    assert space.decode_inputs(point, {}) == [
        {"c": "a", "d": 2.0, "fixed": "v", "x": 0.0},
        {"c": "b", "d": 0.0, "fixed": "v", "x": 1.0},
    ]


def test_action_comp_rep_is_one_hot_and_preserves_continuous_gradients():
    node = _action_node()
    space = multistep_direct._ActionSearchSpace.from_layout(node._own_parameter_layout)
    point = torch.tensor([[0.25, 0.0, 1.0]], dtype=torch.double)
    point.requires_grad_()

    model = _ActionModel(node)
    comp = multistep_direct._action_comp_rep_batch(
        model,
        node,
        _ExecutablePlan(experiment_id="exp-1", node="leaf", is_new=True),
        space,
        point,
    )
    columns = list(model.get_node_model_columns("leaf"))
    assert comp.shape == (1, len(columns))
    assert comp[0, columns.index("c_a")].item() == 1.0
    assert comp[0, columns.index("c_b")].item() == 0.0
    assert comp[0, columns.index("d")].item() == 2.0
    assert comp[0, columns.index("fixed_v")].item() == 1.0

    comp[0, columns.index("x")].backward()
    assert point.grad is not None
    assert point.grad[0, 0].item() == pytest.approx(1.0)


def test_action_without_free_parameters_has_zero_dimension():
    node = MultiStepNode(
        name="leaf",
        output="y",
        inputs=(CategoricalParameter("fixed", ("u", "v"), active_values=("v",)),),
    )
    space = multistep_direct._ActionSearchSpace.from_layout(node._own_parameter_layout)

    assert space.dimension == 0
    assert space.continuous_dimension == 0
    point = torch.empty((2, 0), dtype=torch.double)
    assert space.decode_inputs(point, {}) == [
        {"fixed": "v"},
        {"fixed": "v"},
    ]


def test_action_score_control_example_with_p_scaling():
    means = torch.tensor([[1.0, 4.0], [2.0, 0.0]], dtype=torch.double)
    gain = compute_pkgfn_gain(means, torch.tensor(1.0, dtype=torch.double))
    kg, score = multistep_direct._action_score(
        gain, torch.tensor(0.5, dtype=torch.double), 2.0
    )

    assert gain.item() == pytest.approx(2.0, abs=1e-12)
    assert kg.item() == pytest.approx(1.0, abs=1e-12)
    assert score.item() == pytest.approx(0.5, abs=1e-12)


def test_action_score_negative_gain_is_preserved():
    """A valid negative gain stays negative instead of being clamped."""
    from baybe.multistep.acquisition.kgfn.gain import compute_pkgfn_gain

    means = torch.tensor([[0.0, 0.5], [0.2, 0.1]], dtype=torch.double)
    gain = compute_pkgfn_gain(means, torch.tensor(1.0, dtype=torch.double))
    kg, score = multistep_direct._action_score(
        gain, torch.tensor(0.5, dtype=torch.double), 2.0
    )

    assert gain.item() == pytest.approx(-0.65)
    assert kg.item() == pytest.approx(-0.325)
    assert score.item() == pytest.approx(-0.1625)


def test_action_score_rejects_invalid_inputs():
    gain = torch.tensor([1.0], dtype=torch.double)
    with pytest.raises(IncompatibilityError, match="probability"):
        multistep_direct._action_score(
            gain, torch.tensor([1.5], dtype=torch.double), 1.0
        )
    with pytest.raises(IncompatibilityError, match="cost"):
        multistep_direct._action_score(
            gain, torch.tensor([0.5], dtype=torch.double), 0.0
        )
    with pytest.raises(IncompatibilityError, match="finite"):
        multistep_direct._action_score(
            torch.tensor([float("-inf")], dtype=torch.double),
            torch.tensor([0.5], dtype=torch.double),
            1.0,
        )


class _OptimizationModel(_ActionModel):
    def __init__(self, node: MultiStepNode) -> None:
        super().__init__(node)
        self.dag = SimpleNamespace(
            node_by_name={"leaf": node},
        )
        self._node_model = SimpleNamespace(
            batch_shape=torch.Size(),
            condition_on_observations=lambda *args, **kwargs: None,
        )

    def parameters(self):
        return iter((torch.zeros(1, dtype=torch.double),))

    def get_node_model(self, name):
        return self._node_model

    def _predict_feasibility_tensor(self, name, inputs):
        return torch.ones(inputs.shape[:-2], dtype=torch.double)


class _MultiNodeOptimizationModel:
    def __init__(self, nodes, *, excluded=()):
        self.nodes = {node.name: node for node in nodes}
        self.excluded = set(excluded)
        self.dag = SimpleNamespace(node_by_name=self.nodes)
        self._node_models = {
            name: SimpleNamespace(
                batch_shape=torch.Size(), condition_on_observations=lambda *a, **k: None
            )
            for name in self.nodes
        }

    def parameters(self):
        return iter((torch.zeros(1, dtype=torch.double),))

    def transform_node_inputs(self, name, frame):
        comp = self.nodes[name]._own_parameter_layout.transform(frame)
        return torch.as_tensor(
            comp.to_numpy(dtype=float, copy=True), dtype=torch.double
        )

    def get_node_model_columns(self, name):
        return self.nodes[name]._own_parameter_layout.comp_rep_columns

    def get_node_model(self, name):
        return self._node_models[name]

    def _predict_feasibility_tensor(self, name, inputs):
        probability = 0.0 if name in self.excluded else 1.0
        return torch.full(inputs.shape[:-2], probability, dtype=torch.double)


def _patch_direct_recommendation(monkeypatch, model):
    monkeypatch.setattr(multistep_direct, "_validate_gain_models", lambda model: None)
    monkeypatch.setattr(
        "baybe.multistep.model._validate_path_models", lambda model: None
    )
    monkeypatch.setattr(
        multistep_direct,
        "_make_paper_search_set",
        lambda *args, **kwargs: (
            torch.zeros((1, 1, 1), dtype=torch.double),
            torch.tensor(0.0, dtype=torch.double),
        ),
    )
    monkeypatch.setattr(
        multistep_direct,
        "_make_gain_context",
        lambda *args, **kwargs: multistep_direct._GainContext(
            evaluate=lambda node, inputs: torch.ones(
                inputs.shape[:-2], dtype=torch.double
            ),
            num_branches=1,
            num_references=1,
        ),
    )
    monkeypatch.setattr(multistep_direct, "_get_action_cost", lambda *args: 1.0)


def _singleton_node(name):
    return MultiStepNode(
        name=name,
        output=f"{name}_out",
        inputs=(
            CategoricalParameter(f"{name}_fixed", ("u", "v"), active_values=("v",)),
        ),
    )


def _optimize_test_action(
    model,
    gain_context,
    *,
    threshold: float = 1e-6,
    cost: float = 1.0,
    profile: TerminalSearchProfile | None = None,
    pending: tuple[_PendingAction, ...] = (),
):
    return multistep_direct._optimize_action(
        model=model,
        plan=_ExecutablePlan(experiment_id="exp-1", node="leaf", is_new=True),
        gain_context=gain_context,
        profile=profile
        or TerminalSearchProfile(
            num_network_samples=1,
            sampling_seed=0,
            raw_samples=8,
            num_restarts=2,
            tolerance=1e-6,
        ),
        feasibility_threshold=threshold,
        cost=cost,
        pending=pending,
        context_index=0,
    )


def test_recommend_direct_skips_an_excluded_singleton_context(monkeypatch):
    nodes = (_singleton_node("excluded"), _singleton_node("viable"))
    model = _MultiNodeOptimizationModel(nodes, excluded=("excluded",))
    _patch_direct_recommendation(monkeypatch, model)
    plans = tuple(
        _ExecutablePlan(experiment_id="exp-1", node=node.name, is_new=True)
        for node in nodes
    )

    action, diagnostics = multistep_direct.recommend_direct(
        model,
        plans,
        policy=DirectPartialKnowledgeGradientFN(
            search_profile=TerminalSearchProfile(n_workers=1)
        ),
    )

    assert action.node == "viable"
    assert diagnostics["selected_context_index"] == 1
    assert tuple(context["node"] for context in diagnostics["contexts"]) == ("viable",)


def test_recommend_direct_raises_infeasibility_when_all_singletons_are_excluded(
    monkeypatch,
):
    nodes = (_singleton_node("first"), _singleton_node("second"))
    model = _MultiNodeOptimizationModel(nodes, excluded=("first", "second"))
    _patch_direct_recommendation(monkeypatch, model)
    plans = tuple(
        _ExecutablePlan(experiment_id="exp-1", node=node.name, is_new=True)
        for node in nodes
    )

    with pytest.raises(InfeasibilityError, match="All executable contexts"):
        multistep_direct.recommend_direct(
            model,
            plans,
            policy=DirectPartialKnowledgeGradientFN(
                search_profile=TerminalSearchProfile(n_workers=1)
            ),
        )


def test_recommend_direct_preserves_non_singleton_optimizer_failures(monkeypatch):
    import botorch.optim
    from botorch.exceptions.errors import CandidateGenerationError

    node = MultiStepNode(
        name="continuous",
        output="y",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    model = _MultiNodeOptimizationModel((node,))
    _patch_direct_recommendation(monkeypatch, model)

    def fail_optimizer(*args, **kwargs):
        raise CandidateGenerationError("intentional test failure")

    monkeypatch.setattr(botorch.optim, "optimize_acqf", fail_optimizer)
    plan = _ExecutablePlan(experiment_id="exp-1", node=node.name, is_new=True)

    with pytest.raises(IncompatibilityError, match="local action search.*failed"):
        multistep_direct.recommend_direct(
            model,
            (plan,),
            policy=DirectPartialKnowledgeGradientFN(
                search_profile=TerminalSearchProfile(n_workers=1)
            ),
        )


def test_optimize_action_finds_mixed_local_optimum():
    node = _action_node()
    model = _OptimizationModel(node)
    layout = node._own_parameter_layout
    columns = list(layout.comp_rep_columns)
    x_index = columns.index("x")
    d_index = columns.index("d")
    c_a_index = columns.index("c_a")

    def analytic_gain(node_arg, inputs):
        comp = inputs[..., 0, :]
        x = comp[..., x_index]
        d = comp[..., d_index] / 2.0
        c_a = comp[..., c_a_index]
        return 1.0 - (x - 0.3) ** 2 + 0.5 * d + 0.25 * c_a

    context = multistep_direct._GainContext(
        evaluate=analytic_gain, num_branches=1, num_references=1
    )
    action, score, diagnostics = _optimize_test_action(model, context)

    assert action.node == "leaf"
    assert action.inputs["x"] == pytest.approx(0.3, abs=1e-2)
    assert action.inputs["d"] == 2.0
    assert action.inputs["c"] == "a"
    assert score > 0.0
    assert diagnostics["references"] == 1
    assert diagnostics["branches"] == 1
    assert np.isfinite(diagnostics["best_value"])


def test_optimize_action_reaches_middle_numerical_discrete_level():
    """A four-level discrete parameter can select an interior level."""
    node = MultiStepNode(
        name="leaf",
        output="y",
        inputs=(
            NumericalContinuousParameter("x", (0.0, 1.0)),
            NumericalDiscreteParameter("d", (0.0, 1.0, 2.0, 3.0)),
        ),
    )
    model = _OptimizationModel(node)
    columns = list(node._own_parameter_layout.comp_rep_columns)
    x_index = columns.index("x")
    d_index = columns.index("d")

    def analytic_gain(node_arg, inputs):
        comp = inputs[..., 0, :]
        raw = 1.0 - (comp[..., d_index] - 1.0) ** 2 - (comp[..., x_index] - 0.5) ** 2
        return torch.clamp(raw, min=0.0)

    context = multistep_direct._GainContext(
        evaluate=analytic_gain, num_branches=1, num_references=1
    )
    action, score, _ = _optimize_test_action(model, context)

    assert action.inputs["d"] == 1.0
    assert action.inputs["x"] == pytest.approx(0.5, abs=1e-2)
    assert score == pytest.approx(1.0, abs=1e-5)


def test_optimize_action_reaches_middle_categorical_level():
    """A three-level categorical parameter can select an interior label."""
    node = MultiStepNode(
        name="leaf",
        output="y",
        inputs=(
            NumericalContinuousParameter("x", (0.0, 1.0)),
            CategoricalParameter("c", ("a", "b", "c")),
        ),
    )
    model = _OptimizationModel(node)
    columns = list(node._own_parameter_layout.comp_rep_columns)
    x_index = columns.index("x")
    c_b_index = columns.index("c_b")

    def analytic_gain(node_arg, inputs):
        comp = inputs[..., 0, :]
        raw = comp[..., c_b_index] - (comp[..., x_index] - 0.5) ** 2
        return torch.clamp(raw, min=0.0)

    context = multistep_direct._GainContext(
        evaluate=analytic_gain, num_branches=1, num_references=1
    )
    action, score, _ = _optimize_test_action(model, context)

    assert action.inputs["c"] == "b"
    assert action.inputs["x"] == pytest.approx(0.5, abs=1e-2)
    assert score == pytest.approx(1.0, abs=1e-5)


def test_optimize_action_is_seeded_and_restores_ambient_torch_rng(monkeypatch):
    import botorch.optim

    node = MultiStepNode(
        name="leaf",
        output="y",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    model = _OptimizationModel(node)
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: inputs[..., 0, 0],
        num_branches=1,
        num_references=1,
    )

    def stochastic_optimizer(acquisition, bounds, **kwargs):
        candidate = bounds[0] + torch.rand((1, 1), dtype=bounds.dtype) * (
            bounds[1] - bounds[0]
        )
        return candidate, torch.zeros(1, dtype=candidate.dtype)

    monkeypatch.setattr(botorch.optim, "optimize_acqf", stochastic_optimizer)
    profile = TerminalSearchProfile(
        num_network_samples=1,
        sampling_seed=41,
        raw_samples=4,
        num_restarts=1,
    )
    results = []
    for ambient_seed in (3, 29):
        torch.manual_seed(ambient_seed)
        torch.rand(5)
        state_before = torch.random.get_rng_state().clone()
        action, score, _ = _optimize_test_action(model, context, profile=profile)
        state_after = torch.random.get_rng_state()
        assert torch.equal(state_after, state_before)
        results.append((action.inputs["x"], score))

    assert results[0] == pytest.approx(results[1])


def test_optimize_action_limits_continuous_restarts_to_one_per_solve(monkeypatch):
    import botorch.optim.optimize

    node = MultiStepNode(
        name="leaf",
        output="y",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    model = _OptimizationModel(node)
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: 1.0 - (inputs[..., 0, 0] - 0.3) ** 2,
        num_branches=1,
        num_references=1,
    )
    original = botorch.optim.optimize.gen_candidates_scipy
    batches = []

    def record_batch(initial_conditions, *args, **kwargs):
        batches.append(tuple(initial_conditions.shape))
        return original(initial_conditions, *args, **kwargs)

    monkeypatch.setattr(botorch.optim.optimize, "gen_candidates_scipy", record_batch)
    action, _, _ = _optimize_test_action(
        model,
        context,
        profile=TerminalSearchProfile(
            num_network_samples=1,
            sampling_seed=0,
            raw_samples=8,
            num_restarts=3,
            tolerance=1e-6,
        ),
    )

    assert action.inputs["x"] == pytest.approx(0.3, abs=1e-2)
    assert batches == [(1, 1, 1), (1, 1, 1), (1, 1, 1)]


def test_optimize_action_skips_botorch_without_free_dimensions(monkeypatch):
    import botorch.optim

    node = MultiStepNode(
        name="leaf",
        output="y",
        inputs=(CategoricalParameter("fixed", ("u", "v"), active_values=("v",)),),
    )
    model = _OptimizationModel(node)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("BoTorch was called for a dimension-free action.")

    monkeypatch.setattr(botorch.optim, "optimize_acqf", forbidden)
    monkeypatch.setattr(botorch.optim, "optimize_acqf_mixed_alternating", forbidden)
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: torch.ones(
            inputs.shape[:-2], dtype=torch.double
        ),
        num_branches=1,
        num_references=1,
    )
    action, score, _ = _optimize_test_action(
        model,
        context,
        profile=TerminalSearchProfile(
            num_network_samples=1, raw_samples=2, num_restarts=1
        ),
    )

    assert action.inputs == {"fixed": "v"}
    assert score == pytest.approx(1.0)


def test_action_scores_return_sentinel_for_excluded_points():
    node = _action_node()
    model = _OptimizationModel(node)
    space = multistep_direct._ActionSearchSpace.from_layout(node._own_parameter_layout)
    columns = list(node._own_parameter_layout.comp_rep_columns)
    x_index = columns.index("x")
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: torch.ones(
            inputs.shape[:-2], dtype=torch.double
        ),
        num_branches=1,
        num_references=1,
    )
    model._predict_feasibility_tensor = lambda name, inputs: (
        inputs[..., 0, x_index] > 0.25
    ).to(torch.double)
    scores, admissible = multistep_direct._action_scores(
        torch.tensor([[0.1, 0.0, 1.0], [0.5, 0.0, 1.0]], dtype=torch.double),
        model=model,
        node=node,
        plan=_ExecutablePlan(experiment_id="exp-1", node="leaf", is_new=True),
        space=space,
        gain_context=context,
        feasibility_threshold=1e-6,
        cost=1.0,
        pending=(),
    )

    assert not bool(admissible[0])
    assert bool(admissible[1])
    assert scores[0].item() == -torch.inf
    assert scores[1].item() == pytest.approx(1.0)


def test_action_scores_keep_a_valid_negative_score():
    """Only exclusion maps to -inf; a negative finite score stays valid."""
    node = _action_node()
    model = _OptimizationModel(node)
    space = multistep_direct._ActionSearchSpace.from_layout(node._own_parameter_layout)
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: torch.full(
            inputs.shape[:-2], -0.5, dtype=torch.double
        ),
        num_branches=1,
        num_references=1,
    )
    model._predict_feasibility_tensor = lambda name, inputs: torch.ones(
        inputs.shape[:-2], dtype=torch.double
    )
    scores, admissible = multistep_direct._action_scores(
        torch.tensor([[0.5, 0.0, 1.0]], dtype=torch.double),
        model=model,
        node=node,
        plan=_ExecutablePlan(experiment_id="exp-1", node="leaf", is_new=True),
        space=space,
        gain_context=context,
        feasibility_threshold=1e-6,
        cost=1.0,
        pending=(),
    )

    assert bool(admissible[0])
    assert scores[0].item() == pytest.approx(-0.5)


def test_optimize_action_rejects_excluded_optimizer_result(monkeypatch):
    import botorch.optim

    node = _action_node()
    model = _OptimizationModel(node)
    model._predict_feasibility_tensor = lambda name, inputs: torch.zeros(
        inputs.shape[:-2], dtype=torch.double
    )
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: torch.ones(
            inputs.shape[:-2], dtype=torch.double
        ),
        num_branches=1,
        num_references=1,
    )
    monkeypatch.setattr(
        botorch.optim,
        "optimize_acqf_mixed_alternating",
        lambda *args, **kwargs: (
            torch.tensor([[0.5, 0.0, 1.0]], dtype=torch.double),
            torch.tensor([-1.0], dtype=torch.double),
        ),
    )
    with pytest.raises(IncompatibilityError, match="not proof"):
        _optimize_test_action(model, context)


@pytest.mark.parametrize(
    "mixed",
    [
        pytest.param(False, id="continuous"),
        pytest.param(True, id="mixed"),
    ],
)
def test_optimize_action_runs_with_a_real_excluded_region(mixed):
    """The finite optimizer penalty keeps BoTorch's initializer valid.

    Before the finite-penalty adapter, the ``-inf`` sentinel reached the
    softmax in BoTorch's initialization and raised a ``RuntimeError``.
    """
    if mixed:
        node = _action_node()
    else:
        node = MultiStepNode(
            name="leaf",
            output="y",
            inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
        )
    model = _OptimizationModel(node)
    columns = list(node._own_parameter_layout.comp_rep_columns)
    x_index = columns.index("x")
    model._predict_feasibility_tensor = lambda name, inputs: (
        inputs[..., 0, x_index] > 0.25
    ).to(torch.double)

    def analytic_gain(node_arg, inputs):
        x = inputs[..., 0, x_index]
        return 1.0 - (x - 0.3) ** 2

    context = multistep_direct._GainContext(
        evaluate=analytic_gain, num_branches=1, num_references=1
    )
    torch.manual_seed(20261127)

    action, score, diagnostics = _optimize_test_action(
        model,
        context,
        profile=TerminalSearchProfile(
            num_network_samples=1,
            sampling_seed=0,
            raw_samples=32,
            num_restarts=4,
            tolerance=1e-8,
        ),
    )

    assert action.inputs["x"] > 0.25
    assert score > 0.95
    assert np.isfinite(score)
    assert diagnostics["admissible"] is True


@pytest.mark.parametrize(
    ("warning_kind", "error"),
    [
        pytest.param("optimization", "optimization warning", id="optimization"),
        pytest.param("no_retry", "optimization failure", id="no-retry"),
    ],
)
def test_optimize_action_fails_closed_on_other_optimization_failures(
    monkeypatch, warning_kind, error
):
    import warnings

    import botorch.optim
    from botorch.exceptions.warnings import OptimizationWarning

    node = _action_node()
    model = _OptimizationModel(node)

    def optimizer(*args, **kwargs):
        if warning_kind == "optimization":
            warnings.warn("bad local step", OptimizationWarning)
        else:
            warnings.warn(
                "Optimization failed in `gen_candidates_scipy`; "
                "optimization will not be retried.",
                RuntimeWarning,
            )
        return (
            torch.tensor([[0.5, 0.0, 1.0]], dtype=torch.double),
            torch.tensor([0.5], dtype=torch.double),
        )

    monkeypatch.setattr(botorch.optim, "optimize_acqf_mixed_alternating", optimizer)
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: torch.ones(
            inputs.shape[:-2], dtype=torch.double
        ),
        num_branches=1,
        num_references=1,
    )
    with pytest.raises(IncompatibilityError, match=error):
        _optimize_test_action(model, context)


def test_optimize_action_accepts_candidate_after_botorch_retry(monkeypatch):
    import warnings

    import botorch.optim

    node = _action_node()
    model = _OptimizationModel(node)

    def optimizer(*args, **kwargs):
        warnings.warn(
            "Optimization failed in `gen_candidates_scipy` with status 2; "
            "Trying again with a new set of initial conditions.",
            RuntimeWarning,
        )
        return (
            torch.tensor([[0.5, 0.0, 1.0]], dtype=torch.double),
            torch.tensor([0.5], dtype=torch.double),
        )

    monkeypatch.setattr(botorch.optim, "optimize_acqf_mixed_alternating", optimizer)
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: torch.ones(
            inputs.shape[:-2], dtype=torch.double
        ),
        num_branches=1,
        num_references=1,
    )

    with pytest.warns(RuntimeWarning, match="status 2") as caught:
        action, score, _ = _optimize_test_action(model, context)

    assert action.inputs["x"] == pytest.approx(0.5)
    assert score == pytest.approx(1.0)
    assert "node 'leaf' in experiment 'exp-1'" in str(caught[0].message)


def test_optimize_action_uses_best_candidate_after_exhausting_botorch_retry(
    monkeypatch,
):
    import warnings

    import botorch.optim.optimize
    from botorch.exceptions.warnings import OptimizationWarning

    node = MultiStepNode(
        name="leaf",
        output="y",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    model = _OptimizationModel(node)
    values = iter((0.2, 0.9, 0.4, 0.7))
    calls = 0

    def optimizer(initial_conditions, acquisition, **kwargs):
        nonlocal calls
        calls += 1
        if calls in (1, 3):
            warnings.warn(
                f"simulated SciPy warning from restart {calls}",
                OptimizationWarning,
                stacklevel=2,
            )
        candidate = torch.full_like(initial_conditions, next(values))
        return candidate, acquisition(candidate).detach()

    monkeypatch.setattr(botorch.optim.optimize, "gen_candidates_scipy", optimizer)
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: inputs[..., 0, 0],
        num_branches=1,
        num_references=1,
    )

    with pytest.warns(RuntimeWarning) as caught:
        action, score, diagnostics = _optimize_test_action(model, context)

    assert calls == 4
    assert action.inputs["x"] == pytest.approx(0.7)
    assert score == pytest.approx(0.7)
    assert diagnostics["best_value"] == pytest.approx(0.7)
    messages = [str(warning.message) for warning in caught]
    assert any("simulated SciPy warning from restart 1" in msg for msg in messages)
    assert any("Optimization failed on the second try" in msg for msg in messages)
    assert all("node 'leaf' in experiment 'exp-1'" in msg for msg in messages)


@pytest.mark.parametrize(
    ("coordinates", "mixed", "probability", "pending", "error"),
    [
        pytest.param([[float("nan")]], False, 1.0, (), "non-finite", id="nan"),
        pytest.param([[1.5]], False, 1.0, (), "outside bounds", id="bounds"),
        pytest.param(
            [[0.25], [0.75]], False, 1.0, (), "invalid candidate shape", id="batch"
        ),
        pytest.param(
            [[0.5, 0.5, 1.0]], True, 1.0, (), "non-integer", id="discrete-code"
        ),
        pytest.param([[0.5]], False, 0.0, (), "excluded action", id="infeasible"),
        pytest.param(
            [[0.5]],
            False,
            1.0,
            (_PendingAction(node="leaf", inputs={"x": 0.5}, experiment_id="other"),),
            "excluded action",
            id="pending",
        ),
    ],
)
def test_optimize_action_rejects_invalid_candidate_after_botorch_retry(
    monkeypatch, coordinates, mixed, probability, pending, error
):
    import warnings

    import botorch.optim

    node = (
        _action_node()
        if mixed
        else MultiStepNode(
            name="leaf",
            output="y",
            inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
        )
    )
    model = _OptimizationModel(node)
    model._predict_feasibility_tensor = lambda name, inputs: torch.full(
        inputs.shape[:-2], probability, dtype=torch.double
    )

    def optimizer(*args, **kwargs):
        warnings.warn("Optimization failed on the second try", RuntimeWarning)
        return torch.tensor(coordinates, dtype=torch.double), torch.ones(1)

    optimizer_name = "optimize_acqf_mixed_alternating" if mixed else "optimize_acqf"
    monkeypatch.setattr(botorch.optim, optimizer_name, optimizer)
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: torch.ones(
            inputs.shape[:-2], dtype=torch.double
        ),
        num_branches=1,
        num_references=1,
    )

    with pytest.warns(RuntimeWarning, match="second try"):
        with pytest.raises(IncompatibilityError, match=error):
            _optimize_test_action(model, context, pending=pending)


def test_optimize_action_ignores_bad_initial_candidates_warning(monkeypatch):
    import warnings

    import botorch.optim
    from botorch.exceptions.warnings import BadInitialCandidatesWarning

    node = _action_node()
    model = _OptimizationModel(node)

    def optimizer(*args, **kwargs):
        warnings.warn("bad initial candidates", BadInitialCandidatesWarning)
        return (
            torch.tensor([[0.5, 0.0, 1.0]], dtype=torch.double),
            torch.tensor([0.5], dtype=torch.double),
        )

    monkeypatch.setattr(botorch.optim, "optimize_acqf_mixed_alternating", optimizer)
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: torch.ones(
            inputs.shape[:-2], dtype=torch.double
        ),
        num_branches=1,
        num_references=1,
    )
    action, score, _ = _optimize_test_action(model, context)
    # The candidate is re-evaluated after the search; the fake gain is 1.0.
    assert score == pytest.approx(1.0)


def test_optimize_action_rejects_nonfinite_probability():
    node = _action_node()
    model = _OptimizationModel(node)
    model._predict_feasibility_tensor = lambda name, inputs: torch.full(
        inputs.shape[:-2], float("nan"), dtype=torch.double
    )
    context = multistep_direct._GainContext(
        evaluate=lambda node_arg, inputs: torch.ones(
            inputs.shape[:-2], dtype=torch.double
        ),
        num_branches=1,
        num_references=1,
    )
    with pytest.raises(IncompatibilityError, match="not finite"):
        _optimize_test_action(model, context)
