"""Tests for fixed-point loop blocks in multi-step DAGs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from baybe.exceptions import IncompatibilityError
from baybe.multistep import (
    MultiStepCampaign,
    MultiStepDAG,
    MultiStepLoopBlock,
    MultiStepLoopComponent,
    MultiStepModel,
    MultiStepNode,
)
from baybe.multistep._columns import EXPERIMENT_ID, NODE
from baybe.objectives.pareto import ParetoObjective
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget
from baybe.utils.dataframe import to_tensor


def _make_fitted_loop_model(
    *,
    max_iterations: int = 40,
    tolerance: float = 1e-9,
) -> tuple[MultiStepModel, MultiStepDAG, torch.Tensor, torch.Tensor]:
    """Fit a root-loop-leaf DAG whose loop uses an external parent output."""
    x = NumericalContinuousParameter("x", (0.0, 1.0))
    z = NumericalContinuousParameter("z", (0.0, 1.0))
    before = MultiStepNode(name="before", output="before", inputs=(x,))
    component = MultiStepLoopComponent(
        name="feedback",
        output="cycle",
        inputs=(x,),
        parent_outputs=("cycle", "before"),
    )
    loop = MultiStepLoopBlock(
        components=(component,),
        initial_state={"cycle": 0.0},
        max_iterations=max_iterations,
        tolerance=tolerance,
    )
    cycling = MultiStepNode(
        name="cycling",
        output="cycle",
        inputs=(x,),
        parents=(before,),
        loop_block=loop,
    )
    after = MultiStepNode(
        name="after", output="utility", inputs=(z,), parents=(cycling,)
    )
    dag = MultiStepDAG(
        nodes=(before, cycling, after),
        objective=NumericalTarget("utility").to_objective(),
    )

    xs = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    zs = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
    cycles = 2.0 * xs
    node_frames = {
        "before": pd.DataFrame({"x": xs, "before": xs}),
        "cycling": pd.DataFrame({"x": xs, "before": xs, "cycle": cycles}),
        "after": pd.DataFrame({"z": zs, "cycle": cycles, "utility": zs + cycles}),
    }
    model = dag.make_model()
    model.fit_node_data(node_frames)

    candidates = pd.DataFrame({"x": [0.2, 0.6], "z": [0.3, 0.4]})
    X = to_tensor(dag._configuration_space.transform(candidates)).unsqueeze(-2)
    expected = torch.tensor([0.7, 1.6], dtype=torch.double).reshape(1, 2, 1, 1)
    return model, dag, X, expected


def _make_fitted_two_output_loop_model(
    *,
    max_iterations: int = 2,
    tolerance: float = 1e-9,
) -> tuple[MultiStepModel, MultiStepDAG, torch.Tensor]:
    """Fit a two-output cycle whose fixed paths are supplied by each test."""
    x = NumericalContinuousParameter("x", (0.0, 1.0))
    component_a = MultiStepLoopComponent(
        name="a", output="a", inputs=(x,), parent_outputs=("a", "b")
    )
    component_b = MultiStepLoopComponent(
        name="b", output="b", inputs=(x,), parent_outputs=("a", "b")
    )
    loop = MultiStepLoopBlock(
        components=(component_a, component_b),
        initial_state={"a": 0.0, "b": 0.0},
        max_iterations=max_iterations,
        tolerance=tolerance,
    )
    cycling = MultiStepNode(
        name="cycling", output=("a", "b"), inputs=(x,), loop_block=loop
    )
    dag = MultiStepDAG(
        nodes=(cycling,),
        objective=ParetoObjective((NumericalTarget("a"), NumericalTarget("b"))),
    )
    values = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    model = dag.make_model()
    model.fit_node_data(
        {"cycling": pd.DataFrame({"x": values, "a": values, "b": 2.0 * values})}
    )
    candidates = pd.DataFrame({"x": [0.1, 0.3, 0.5]})
    X = to_tensor(dag._configuration_space.transform(candidates)).unsqueeze(-2)
    return model, dag, X


def _install_loop_paths(
    model: MultiStepModel,
    monkeypatch: pytest.MonkeyPatch,
    path_by_component: dict[
        str, Callable[[torch.Tensor, dict[str, int]], torch.Tensor]
    ],
    *,
    component_row_counts: list[int] | None = None,
    path_draws: list[tuple[str, int, int]] | None = None,
    path_invocations: list[tuple[str, int]] | None = None,
) -> None:
    """Install deterministic loop functions and optionally count evaluated rows."""
    from baybe.multistep.model import paths

    loop_nodes = [node for node in model.dag.nodes if node.loop_block is not None]
    assert len(loop_nodes) == 1
    loop_node = loop_nodes[0]
    assert loop_node.loop_block is not None
    path_specs: dict[
        int,
        tuple[dict[str, int], Callable[[torch.Tensor, dict[str, int]], torch.Tensor]],
    ] = {}
    component_names_by_model_id: dict[int, str] = {}
    for component in loop_node.loop_block.components:
        component_model = model.get_loop_component_model(loop_node.name, component.name)
        component_models = tuple(getattr(component_model, "models", (component_model,)))
        assert len(component_models) == 1
        columns = model.get_loop_component_model_columns(loop_node.name, component.name)
        path_specs[id(component_models[0])] = (
            {column: index for index, column in enumerate(columns)},
            path_by_component[component.name],
        )
        component_names_by_model_id[id(component_models[0])] = component.name

    def draw_fixed_path(
        component_model: Any,
        *,
        seed: int,
        prior_sampler: Any | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return one deterministic path for a loop or ordinary DAG node."""
        spec = path_specs.get(id(component_model))
        if spec is None:
            return _fixed_paths_by_input_width(
                component_model, seed=seed, prior_sampler=prior_sampler
            )
        columns, path = spec
        component_name = component_names_by_model_id[id(component_model)]
        path_identity = id(path)
        if path_draws is not None:
            path_draws.append((component_name, seed, path_identity))

        def evaluate(inputs: torch.Tensor) -> torch.Tensor:
            """Evaluate the configured test path and count its candidate rows."""
            if path_invocations is not None:
                path_invocations.append((component_name, path_identity))
            if component_row_counts is not None:
                component_row_counts.append(inputs.shape[0] * inputs.shape[-2])
            return path(inputs, columns)

        return evaluate

    monkeypatch.setattr(paths, "_draw_node_path", draw_fixed_path)


def _fixed_paths_by_input_width(
    component: Any,
    *,
    seed: int,
    prior_sampler: Any | None = None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return deterministic test paths for each node's known local layout."""
    n_features = component.train_inputs[0].shape[-1]

    if n_features == 1:
        return lambda inputs: inputs[..., 0]
    if n_features == 2:
        return lambda inputs: inputs[..., 0] + inputs[..., 1]
    if n_features == 3:
        return lambda inputs: 0.5 * inputs[..., 1] + inputs[..., 2]
    raise AssertionError(f"Unexpected test-model input width: {n_features}.")


def test_loop_posterior_uses_one_function_path_and_propagates_outer_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Solve each loop against one fixed draw and pass it to its DAG child."""
    model, _, candidates, expected = _make_fitted_loop_model()

    drawn_feature_widths: list[int] = []

    def draw_fixed_path(
        component: Any,
        *,
        seed: int,
        prior_sampler: Any | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Record each path draw and return its stable deterministic function."""
        drawn_feature_widths.append(component.train_inputs[0].shape[-1])
        return _fixed_paths_by_input_width(
            component, seed=seed, prior_sampler=prior_sampler
        )

    monkeypatch.setattr("baybe.multistep.model.paths._draw_node_path", draw_fixed_path)

    network_samples = model.draw_network_samples(
        candidates, n_paths=2, sampling_seed=13
    )
    assert len(drawn_feature_widths) == 6
    posterior_samples = model.posterior(candidates).rsample(torch.Size([2]))
    assert len(drawn_feature_widths) == 12
    expected_samples = expected.expand(2, -1, -1, -1)

    torch.testing.assert_close(network_samples, expected_samples, rtol=0.0, atol=2e-9)
    torch.testing.assert_close(posterior_samples, expected_samples, rtol=0.0, atol=2e-9)

    terminal_path = model.draw_terminal_path(candidates, sampling_seed=13)
    assert len(drawn_feature_widths) == 15
    torch.testing.assert_close(
        terminal_path, expected.reshape(2, 1), rtol=0.0, atol=2e-9
    )


def test_rootless_loop_path_fails_without_returning_partial_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report a clear error when a fixed path has no fixed point."""
    model, _, candidates, _ = _make_fitted_loop_model(max_iterations=4)
    _install_loop_paths(
        model,
        monkeypatch,
        {"feedback": lambda inputs, columns: inputs[..., columns["cycle"]] + 1.0},
    )

    with pytest.raises(IncompatibilityError, match="did not converge within 4"):
        model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)


def test_multi_component_loop_uses_each_component_model_in_one_fixed_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Solve a two-function cycle from its own component-specific model paths."""
    x = NumericalContinuousParameter("x", (0.0, 1.0))
    before = MultiStepNode(name="before", output="before", inputs=(x,))
    component_a = MultiStepLoopComponent(
        name="a",
        output="a",
        inputs=(x,),
        parent_outputs=("b", "before"),
    )
    component_b = MultiStepLoopComponent(
        name="b", output="b", inputs=(x,), parent_outputs=("a",)
    )
    loop = MultiStepLoopBlock(
        components=(component_a, component_b),
        initial_state={"a": 0.0, "b": 0.0},
    )
    cycling = MultiStepNode(
        name="cycling",
        output=("a", "b"),
        inputs=(x,),
        parents=(before,),
        loop_block=loop,
    )
    dag = MultiStepDAG(
        nodes=(before, cycling),
        objective=ParetoObjective((NumericalTarget("a"), NumericalTarget("b"))),
    )

    xs = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    a_values = 1.35 / 0.875 * xs
    b_values = xs + 0.5 * a_values
    model = dag.make_model()
    model.fit_node_data(
        {
            "before": pd.DataFrame({"x": xs, "before": xs}),
            "cycling": pd.DataFrame(
                {"x": xs, "before": xs, "a": a_values, "b": b_values}
            ),
        }
    )
    path_functions: dict[
        int,
        tuple[
            tuple[str, ...],
            Callable[[dict[str, torch.Tensor]], torch.Tensor],
        ],
    ] = {
        id(model.get_node_model("before")): (
            model.get_node_model_columns("before"),
            lambda features: features["x"],
        ),
        id(model.get_loop_component_model("cycling", "a")): (
            model.get_loop_component_model_columns("cycling", "a"),
            lambda features: (
                features["x"] + 0.25 * features["b"] + 0.1 * features["before"]
            ),
        ),
        id(model.get_loop_component_model("cycling", "b")): (
            model.get_loop_component_model_columns("cycling", "b"),
            lambda features: features["x"] + 0.5 * features["a"],
        ),
    }
    drawn_models: list[int] = []

    def draw_fixed_path(
        component: Any,
        *,
        seed: int,
        prior_sampler: Any | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Choose a known contractive affine path for each component model."""
        drawn_models.append(id(component))
        columns, function = path_functions[id(component)]

        def evaluate(inputs: torch.Tensor) -> torch.Tensor:
            """Evaluate the path by its retained model-feature names."""
            features = {
                column: inputs[..., index] for index, column in enumerate(columns)
            }
            return function(features)

        return evaluate

    monkeypatch.setattr("baybe.multistep.model.paths._draw_node_path", draw_fixed_path)
    candidates = pd.DataFrame({"x": [0.2, 0.6]})
    X = to_tensor(dag._configuration_space.transform(candidates)).unsqueeze(-2)
    samples = model.draw_network_samples(X, n_paths=1, sampling_seed=17)
    expected = (
        torch.stack(
            (
                torch.tensor([1.35 / 0.875 * value for value in candidates["x"]]),
                torch.tensor(
                    [value + 0.5 * 1.35 / 0.875 * value for value in candidates["x"]]
                ),
            ),
            dim=-1,
        )
        .to(samples)
        .reshape(1, 2, 1, 2)
    )

    assert set(drawn_models) == set(path_functions)
    assert len(drawn_models) == len(path_functions)
    torch.testing.assert_close(samples, expected, rtol=0.0, atol=2e-6)


def test_loop_measurement_is_atomic_and_releases_child_after_complete_result() -> None:
    """Reject partial loop outputs and schedule successors only after full results."""
    x = NumericalContinuousParameter("x", (0.0, 1.0))
    z = NumericalContinuousParameter("z", (0.0, 1.0))
    before = MultiStepNode(name="before", output="before", inputs=(x,))
    component_a = MultiStepLoopComponent(
        name="a", output="a", inputs=(x,), parent_outputs=("b", "before")
    )
    component_b = MultiStepLoopComponent(
        name="b", output="b", inputs=(x,), parent_outputs=("a",)
    )
    loop = MultiStepLoopBlock(
        components=(component_a, component_b),
        initial_state={"a": 0.0, "b": 0.0},
    )
    cycling = MultiStepNode(
        name="cycling",
        output=("a", "b"),
        inputs=(x,),
        parents=(before,),
        loop_block=loop,
    )
    after = MultiStepNode(
        name="after", output="utility", inputs=(z,), parents=(cycling,)
    )
    dag = MultiStepDAG(
        nodes=(before, cycling, after),
        objective=NumericalTarget("utility").to_objective(),
    )
    campaign = MultiStepCampaign.from_dag(dag)
    experiment_id = campaign.register_configuration({"x": 0.4, "z": 0.2}).iloc[0][
        EXPERIMENT_ID
    ]

    before_action = campaign.get_next_configuration_action(experiment_id)
    before_measurement = before_action.copy()
    before_measurement["before"] = 0.4
    campaign.add_measurements(before_measurement)
    loop_action = campaign.get_next_configuration_action(experiment_id)
    assert loop_action.iloc[0][NODE] == "cycling"

    partial_measurement = loop_action.copy()
    partial_measurement["a"] = 0.5
    with pytest.raises(IncompatibilityError, match="without all outputs"):
        campaign.add_measurements(partial_measurement)
    assert len(campaign.data.measurements) == 1
    pd.testing.assert_frame_equal(
        campaign.get_next_configuration_action(experiment_id), loop_action
    )

    complete_measurement = loop_action.copy()
    complete_measurement["a"] = 0.5
    complete_measurement["b"] = 0.3
    campaign.add_measurements(complete_measurement)
    after_action = campaign.get_next_configuration_action(experiment_id)
    assert after_action.iloc[0][NODE] == "after"
    assert after_action.iloc[0]["a"] == 0.5
    assert after_action.iloc[0]["b"] == 0.3


def test_loop_dag_roundtrip_and_legacy_node_serialization() -> None:
    """Serialize the configured loop and omit the new field on ordinary nodes."""
    x = NumericalContinuousParameter("x", (0.0, 1.0))
    before = MultiStepNode(name="before", output="before", inputs=(x,))
    component = MultiStepLoopComponent(
        name="feedback",
        output="cycle",
        inputs=(x,),
        parent_outputs=("cycle", "before"),
    )
    loop = MultiStepLoopBlock(components=(component,), initial_state={"cycle": 0.0})
    cycling = MultiStepNode(
        name="cycling",
        output="cycle",
        inputs=(x,),
        parents=(before,),
        loop_block=loop,
    )
    dag = MultiStepDAG(
        nodes=(before, cycling),
        objective=NumericalTarget("cycle").to_objective(),
    )
    restored = MultiStepDAG.from_dict(dag.to_dict())

    assert restored.nodes[1].loop_block is not None
    assert restored.nodes[1].loop_block.output_names == ("cycle",)
    assert "loop_block" not in dag.to_dict()["nodes"][0]


def test_loop_block_must_represent_one_directed_cycle() -> None:
    """Reject disconnected component graphs and singleton blocks without feedback."""
    x = NumericalContinuousParameter("x", (0.0, 1.0))
    first = MultiStepLoopComponent(
        name="first",
        output="first_output",
        inputs=(x,),
        parent_outputs=("second_output",),
    )
    second = MultiStepLoopComponent(
        name="second",
        output="second_output",
        inputs=(x,),
        parent_outputs=("second_output",),
    )
    with pytest.raises(IncompatibilityError, match="strongly connected"):
        MultiStepLoopBlock(
            components=(first, second),
            initial_state={"first_output": 0.0, "second_output": 0.0},
        )

    no_feedback = MultiStepLoopComponent(
        name="single", output="output", inputs=(x,), parent_outputs=()
    )
    with pytest.raises(IncompatibilityError, match="feed at least one of its own"):
        MultiStepLoopBlock(components=(no_feedback,), initial_state={"output": 0.0})


def test_broyden_solves_noncontractive_fixed_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Solve a noncontractive fixed path with two Broyden updates."""
    model, dag, candidates, _ = _make_fitted_loop_model(
        max_iterations=2, tolerance=1e-9
    )
    component_row_counts: list[int] = []
    _install_loop_paths(
        model,
        monkeypatch,
        {
            "feedback": lambda inputs, columns: (
                3.0 * inputs[..., columns["cycle"]] - inputs[..., columns["x"]]
            )
        },
        component_row_counts=component_row_counts,
    )

    samples = model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)
    x_index = dag._configuration_space.comp_rep_columns.index("x")
    z_index = dag._configuration_space.comp_rep_columns.index("z")
    expected = (
        candidates[..., x_index].reshape(-1) / 2.0
        + candidates[..., z_index].reshape(-1)
    ).reshape(1, -1, 1, 1)

    torch.testing.assert_close(samples, expected.to(samples), rtol=0.0, atol=1e-9)
    assert component_row_counts == [2, 1, 1, 1, 1]


def test_broyden_candidate_input_gradients_remain_connected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate the analytic candidate derivative through the returned root."""
    from botorch.settings import propagate_grads

    model, dag, candidates, _ = _make_fitted_loop_model(
        max_iterations=2, tolerance=1e-9
    )
    _install_loop_paths(
        model,
        monkeypatch,
        {
            "feedback": lambda inputs, columns: (
                3.0 * inputs[..., columns["cycle"]] - inputs[..., columns["x"]]
            )
        },
    )
    inputs = candidates.detach().clone().requires_grad_(True)
    with propagate_grads(True):
        samples = model.draw_network_samples(inputs, n_paths=1, sampling_seed=13)
    (gradient,) = torch.autograd.grad(samples.sum(), inputs)

    x_index = dag._configuration_space.comp_rep_columns.index("x")
    z_index = dag._configuration_space.comp_rep_columns.index("z")
    expected = torch.zeros_like(gradient)
    expected[..., x_index] = 0.5
    expected[..., z_index] = 1.0
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(gradient, expected, rtol=1e-8, atol=1e-8)


def test_broyden_accepts_initial_state_root_without_solving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return an initial-state root before solving or forming a secant update."""
    model, _, candidates, _ = _make_fitted_loop_model(max_iterations=2)
    _install_loop_paths(
        model,
        monkeypatch,
        {"feedback": lambda inputs, columns: inputs[..., columns["cycle"]]},
    )

    def fail_solve(*args: Any, **kwargs: Any) -> Any:
        """Fail if an already-converged state reaches the direction solve."""
        pytest.fail("An initial-state root must not require a linear solve.")

    monkeypatch.setattr(torch.linalg, "solve_ex", fail_solve)
    samples = model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)

    assert samples.shape == (1, 2, 1, 1)


def test_broyden_batched_candidates_converge_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep an initial root fixed while batching updates for another candidate."""
    model, dag, candidates, _ = _make_fitted_loop_model(
        max_iterations=2, tolerance=1e-9
    )
    x_index = dag._configuration_space.comp_rep_columns.index("x")
    z_index = dag._configuration_space.comp_rep_columns.index("z")
    candidates = candidates.clone()
    candidates[:, 0, x_index] = torch.tensor([0.0, 0.4], dtype=candidates.dtype)
    component_row_counts: list[int] = []
    _install_loop_paths(
        model,
        monkeypatch,
        {
            "feedback": lambda inputs, columns: (
                3.0 * inputs[..., columns["cycle"]] - inputs[..., columns["x"]]
            )
        },
        component_row_counts=component_row_counts,
    )

    samples = model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)
    expected = (
        candidates[..., z_index].reshape(-1)
        + candidates[..., x_index].reshape(-1) / 2.0
    ).reshape(1, 2, 1, 1)

    assert samples.shape == (1, 2, 1, 1)
    torch.testing.assert_close(samples, expected.to(samples), rtol=0.0, atol=1e-9)
    assert component_row_counts == [2, 1, 1]


def test_broyden_scipy_primary_calls_are_bounded_per_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the library solver once per candidate with bounded full-step work."""
    from scipy import optimize

    model, dag, candidates = _make_fitted_two_output_loop_model(
        max_iterations=2, tolerance=1e-9
    )
    component_row_counts: list[int] = []
    _install_loop_paths(
        model,
        monkeypatch,
        {
            "a": lambda inputs, columns: (
                3.0 * inputs[..., columns["a"]] - inputs[..., columns["x"]]
            ),
            "b": lambda inputs, columns: (
                3.0 * inputs[..., columns["b"]] - 2.0 * inputs[..., columns["x"]]
            ),
        },
        component_row_counts=component_row_counts,
    )
    original_root = optimize.root
    solver_calls: list[dict[str, Any]] = []

    def count_root_calls(function: Any, initial_state: Any, **kwargs: Any) -> Any:
        """Count function evaluations while delegating to SciPy unchanged."""
        evaluations = 0

        def count_evaluation(state: Any) -> Any:
            nonlocal evaluations
            evaluations += 1
            return function(state)

        result = original_root(count_evaluation, initial_state, **kwargs)
        solver_calls.append(
            {
                "evaluations": evaluations,
                "initial_state": initial_state.copy(),
                **kwargs,
            }
        )
        return result

    monkeypatch.setattr(optimize, "root", count_root_calls)
    samples = model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)
    x_index = dag._configuration_space.comp_rep_columns.index("x")
    x_values = candidates[..., x_index].reshape(-1)
    expected = torch.stack((x_values / 2.0, x_values), dim=-1).reshape(1, 3, 1, 2)

    assert samples.shape == (1, 3, 1, 2)
    torch.testing.assert_close(samples, expected.to(samples), rtol=0.0, atol=1e-9)
    assert len(solver_calls) == len(candidates)
    assert all(call["method"] == "broyden1" for call in solver_calls)
    assert all(call["options"]["line_search"] is None for call in solver_calls)
    assert all(call["options"]["maxiter"] == 2 for call in solver_calls)
    assert all(call["evaluations"] <= 1 + 2 for call in solver_calls)
    assert component_row_counts == [3, 3] + [1] * (2 * 3 * 2)


def test_broyden_primary_success_uses_absolute_max_residual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the largest coordinate residual, not an average or iterate change."""
    model, dag, candidates = _make_fitted_two_output_loop_model(
        max_iterations=1, tolerance=0.5
    )
    _install_loop_paths(
        model,
        monkeypatch,
        {
            "a": lambda inputs, columns: 2.0 * inputs[..., columns["a"]] + 0.6,
            "b": lambda inputs, columns: 2.0 * inputs[..., columns["b"]] + 0.2,
        },
    )

    samples = model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)
    expected = torch.tensor([-0.6, -0.2], dtype=samples.dtype).reshape(1, 1, 1, 2)
    expected = expected.expand(1, len(candidates), 1, 2)

    torch.testing.assert_close(samples, expected, rtol=0.0, atol=1e-9)


def test_broyden_retry_restarts_from_best_finite_state_on_same_path_with_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reset retry history at the best state without redrawing its path."""
    from botorch.settings import propagate_grads

    from baybe.multistep.model import paths

    model, dag, candidates, _ = _make_fitted_loop_model(
        max_iterations=1, tolerance=1e-9
    )
    state_history: list[torch.Tensor] = []
    path_draws: list[tuple[str, int, int]] = []
    path_invocations: list[tuple[str, int]] = []

    def retry_path(inputs: torch.Tensor, columns: dict[str, int]) -> torch.Tensor:
        """Give the primary and reset-history retry a differentiable scalar root."""
        x = inputs[..., columns["x"]]
        state = inputs[..., columns["cycle"]]
        state_history.append(state.detach().clone())
        residual = state.square() / (3.0 * x) + state / 6.0 - x
        return state + residual

    _install_loop_paths(
        model,
        monkeypatch,
        {"feedback": retry_path},
        path_draws=path_draws,
        path_invocations=path_invocations,
    )
    original_make_path_node_model = paths._make_path_node_model
    loop_path_model_ids: set[int] = set()

    def record_path_model(
        fixed_paths: tuple[Any, ...],
        output_names: tuple[str, ...],
        node_name: str,
        *,
        allow_nonfinite: bool = False,
    ) -> Any:
        """Retain the one fixed loop component model for identity checks."""
        path_model = original_make_path_node_model(
            fixed_paths,
            output_names,
            node_name,
            allow_nonfinite=allow_nonfinite,
        )
        if node_name == "cycling::feedback":
            loop_path_model_ids.add(id(path_model))
        return path_model

    monkeypatch.setattr(paths, "_make_path_node_model", record_path_model)
    original_sample_node_posterior = paths._sample_node_posterior
    component_model_samples: list[tuple[int, int]] = []

    def record_component_sample(
        component_model: Any, inputs: torch.Tensor, sampling_seed: int, **kwargs: Any
    ) -> torch.Tensor:
        """Record the component-model identity and unchanged sampler seed."""
        if id(component_model) in loop_path_model_ids:
            component_model_samples.append((id(component_model), sampling_seed))
        return original_sample_node_posterior(
            component_model, inputs, sampling_seed, **kwargs
        )

    monkeypatch.setattr(paths, "_sample_node_posterior", record_component_sample)
    original_solve_ex = torch.linalg.solve_ex
    solve_matrices: list[torch.Tensor] = []

    def record_solve_ex(
        matrix: torch.Tensor, right_hand_side: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Record each direct-Jacobian matrix while preserving Torch behavior."""
        solve_matrices.append(matrix.detach().clone())
        return original_solve_ex(matrix, right_hand_side, **kwargs)

    monkeypatch.setattr(torch.linalg, "solve_ex", record_solve_ex)
    inputs = candidates.detach().clone().requires_grad_(True)
    with propagate_grads(True):
        samples = model.draw_network_samples(inputs, n_paths=1, sampling_seed=13)
    (gradient,) = torch.autograd.grad(samples.sum(), inputs)

    x_index = dag._configuration_space.comp_rep_columns.index("x")
    z_index = dag._configuration_space.comp_rep_columns.index("z")
    expected_gradient = torch.zeros_like(gradient)
    expected_gradient[..., x_index] = 1.5
    expected_gradient[..., z_index] = 1.0
    torch.testing.assert_close(gradient, expected_gradient, rtol=1e-8, atol=1e-8)

    x_values = inputs[..., x_index].detach().reshape(-1)
    expected_states = (
        torch.zeros_like(x_values),
        x_values[:1],
        x_values[1:],
        1.5 * x_values[:1],
        1.5 * x_values[1:],
        1.5 * x_values,
    )
    assert len(state_history) == len(expected_states)
    for observed, expected_state in zip(state_history, expected_states, strict=True):
        torch.testing.assert_close(observed.reshape(-1), expected_state)
    assert len(path_draws) == 1
    assert path_draws[0][0] == "feedback"
    assert len({path_identity for _, path_identity in path_invocations}) == 1
    assert len(path_invocations) == len(state_history)
    assert len(component_model_samples) == len(state_history)
    assert len({model_id for model_id, _ in component_model_samples}) == 1
    assert len({seed for _, seed in component_model_samples}) == 1
    assert len(solve_matrices) == 1
    torch.testing.assert_close(
        solve_matrices[0], (7.0 / 6.0) * torch.ones_like(solve_matrices[0])
    )


def test_broyden_retry_rejects_nonfinite_full_step_and_accepts_next_damping_rung(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a nonfinite alpha=1 trial and accept the finite alpha=1/2 root."""
    model, dag, candidates, _ = _make_fitted_loop_model(
        max_iterations=1, tolerance=1e-9
    )
    state_history: list[torch.Tensor] = []

    def piecewise_path(inputs: torch.Tensor, columns: dict[str, int]) -> torch.Tensor:
        """Return residuals -1, -1/2, NaN, and 0 at the specified states."""
        state = inputs[..., columns["cycle"]]
        state_history.append(state.detach().clone())
        residual = torch.ones_like(state)
        residual = torch.where(state == 0.0, -torch.ones_like(state), residual)
        residual = torch.where(state == 1.0, torch.full_like(state, -0.5), residual)
        residual = torch.where(
            state == 1.5, torch.full_like(state, float("nan")), residual
        )
        residual = torch.where(state == 1.25, torch.zeros_like(state), residual)
        return state + residual

    _install_loop_paths(model, monkeypatch, {"feedback": piecewise_path})

    samples = model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)
    z_index = dag._configuration_space.comp_rep_columns.index("z")
    expected = candidates[..., z_index].reshape(1, -1, 1, 1) + 1.25

    torch.testing.assert_close(samples, expected.to(samples), rtol=0.0, atol=1e-9)
    expected_states = (0.0, 1.0, 1.0, 1.5, 1.25, 1.5, 1.25)
    assert len(state_history) == len(expected_states)
    torch.testing.assert_close(state_history[0], torch.zeros_like(state_history[0]))
    for observed, value in zip(state_history[1:], expected_states[1:], strict=True):
        torch.testing.assert_close(observed, torch.full_like(observed, value))


def test_broyden_nonfinite_initial_residual_fails_before_solving_or_retrying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail immediately when the initial state has no finite residual pair."""
    model, _, candidates, _ = _make_fitted_loop_model(max_iterations=2)
    component_row_counts: list[int] = []
    path_draws: list[tuple[str, int, int]] = []
    _install_loop_paths(
        model,
        monkeypatch,
        {
            "feedback": lambda inputs, columns: torch.full_like(
                inputs[..., columns["cycle"]], float("nan")
            )
        },
        component_row_counts=component_row_counts,
        path_draws=path_draws,
    )

    def fail_solve(*args: Any, **kwargs: Any) -> Any:
        """Fail if a nonfinite initial residual reaches a direction solve."""
        pytest.fail("A nonfinite initial residual must not reach solve_ex.")

    monkeypatch.setattr(torch.linalg, "solve_ex", fail_solve)
    with pytest.raises(IncompatibilityError, match="non-finite initial residual"):
        model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)

    assert component_row_counts == [len(candidates)]
    assert len(path_draws) == 1


def test_broyden_strict_shape_error_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate a malformed fixed-path output shape on its first evaluation."""
    model, _, candidates, _ = _make_fitted_loop_model(max_iterations=2)
    component_row_counts: list[int] = []
    _install_loop_paths(
        model,
        monkeypatch,
        {
            "feedback": lambda inputs, columns: inputs[..., columns["cycle"]].unsqueeze(
                -1
            )
        },
        component_row_counts=component_row_counts,
    )

    with pytest.raises(IncompatibilityError, match="returned shape"):
        model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)

    assert component_row_counts == [len(candidates)]


def test_broyden_strict_feature_error_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep unresolved component features as a structural, non-retryable error."""
    model, _, candidates, _ = _make_fitted_loop_model(max_iterations=2)
    component_row_counts: list[int] = []
    _install_loop_paths(
        model,
        monkeypatch,
        {"feedback": lambda inputs, columns: inputs[..., columns["cycle"]]},
        component_row_counts=component_row_counts,
    )
    monkeypatch.setattr(
        model.__class__,
        "get_loop_component_model_columns",
        lambda self, node_name, component_name: ("missing-feature",),
    )

    with pytest.raises(IncompatibilityError, match="features.*incomplete"):
        model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)

    assert component_row_counts == []


def test_broyden_strict_model_exception_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate a callback model error instead of converting it into a retry."""
    model, _, candidates, _ = _make_fitted_loop_model(max_iterations=2)
    component_row_counts: list[int] = []

    def failing_model(inputs: torch.Tensor, columns: dict[str, int]) -> torch.Tensor:
        """Raise after the cached initial residual reaches SciPy's callback."""
        state = inputs[..., columns["cycle"]]
        if (state != 0.0).any():
            raise ValueError("deterministic callback model failure")
        return state + 1.0

    _install_loop_paths(
        model,
        monkeypatch,
        {"feedback": failing_model},
        component_row_counts=component_row_counts,
    )

    with pytest.raises(ValueError, match="deterministic callback model failure"):
        model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)

    assert component_row_counts == [len(candidates), 1]


def test_broyden_nonconvergent_path_restarts_from_best_finite_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restart SciPy Broyden once from the earliest tied finite state."""
    from scipy import optimize

    model, _, candidates, _ = _make_fitted_loop_model(max_iterations=2, tolerance=1e-9)
    component_row_counts: list[int] = []
    path_draws: list[tuple[str, int, int]] = []
    path_invocations: list[tuple[str, int]] = []

    def constant_residual(
        inputs: torch.Tensor, columns: dict[str, int]
    ) -> torch.Tensor:
        """Leave every finite iterate at the same nonzero residual."""
        return inputs[..., columns["cycle"]] + 1.0

    _install_loop_paths(
        model,
        monkeypatch,
        {"feedback": constant_residual},
        component_row_counts=component_row_counts,
        path_draws=path_draws,
        path_invocations=path_invocations,
    )
    original_root = optimize.root
    solver_calls: list[dict[str, Any]] = []

    def record_root_calls(function: Any, initial_state: Any, **kwargs: Any) -> Any:
        """Record each independent primary and retry invocation."""
        result = original_root(function, initial_state, **kwargs)
        solver_calls.append({"initial_state": initial_state.copy(), **kwargs})
        return result

    monkeypatch.setattr(optimize, "root", record_root_calls)
    with pytest.raises(
        IncompatibilityError,
        match="Broyden solver.*did not converge.*2 primary updates",
    ):
        model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)

    assert len(solver_calls) == 2 * len(candidates)
    assert [call["options"]["line_search"] for call in solver_calls] == [
        None,
        None,
        "armijo",
        "armijo",
    ]
    for call in solver_calls:
        np.testing.assert_array_equal(call["initial_state"], np.array([0.0]))
    assert len(path_draws) == 1
    assert len({path_identity for _, path_identity in path_invocations}) == 1
    assert component_row_counts[0] == len(candidates)
    assert all(row_count == 1 for row_count in component_row_counts[1:])


def test_broyden_nonfinite_trial_retries_only_its_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep a healthy primary candidate while retrying a nonfinite trial row."""
    from scipy import optimize

    model, dag, candidates, _ = _make_fitted_loop_model(
        max_iterations=2, tolerance=1e-9
    )
    x_index = dag._configuration_space.comp_rep_columns.index("x")
    z_index = dag._configuration_space.comp_rep_columns.index("z")
    candidates = candidates.clone()
    candidates[:, 0, x_index] = torch.tensor([0.2, 0.4], dtype=candidates.dtype)
    component_row_counts: list[int] = []
    path_draws: list[tuple[str, int, int]] = []
    path_invocations: list[tuple[str, int]] = []

    def one_nonfinite_trial(
        inputs: torch.Tensor, columns: dict[str, int]
    ) -> torch.Tensor:
        """Make only the first candidate's full primary step nonfinite."""
        state = inputs[..., columns["cycle"]]
        x = inputs[..., columns["x"]]
        mapped = 3.0 * state - x
        return torch.where(
            (x == 0.2) & (state == x), torch.full_like(mapped, float("nan")), mapped
        )

    _install_loop_paths(
        model,
        monkeypatch,
        {"feedback": one_nonfinite_trial},
        component_row_counts=component_row_counts,
        path_draws=path_draws,
        path_invocations=path_invocations,
    )
    original_root = optimize.root
    solver_calls: list[dict[str, Any]] = []

    def record_root_calls(function: Any, initial_state: Any, **kwargs: Any) -> Any:
        """Record which independent candidate enters each attempt."""
        result = original_root(function, initial_state, **kwargs)
        solver_calls.append({"initial_state": initial_state.copy(), **kwargs})
        return result

    monkeypatch.setattr(optimize, "root", record_root_calls)
    samples = model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)
    x_values = candidates[..., x_index].reshape(-1)
    z_values = candidates[..., z_index].reshape(-1)
    expected = (z_values + x_values / 2.0).reshape(1, -1, 1, 1)

    torch.testing.assert_close(samples, expected.to(samples), rtol=0.0, atol=1e-9)
    assert len(solver_calls) == 3
    assert [call["options"]["line_search"] for call in solver_calls] == [
        None,
        None,
        "armijo",
    ]
    np.testing.assert_array_equal(solver_calls[-1]["initial_state"], np.array([0.0]))
    assert component_row_counts[0] == len(candidates)
    assert all(row_count == 1 for row_count in component_row_counts[1:])
    assert len(path_draws) == 1
    assert len({path_identity for _, path_identity in path_invocations}) == 1


def test_broyden_overflow_preserves_finite_best_state_for_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the finite initial state when SciPy's secant update overflows."""
    model, _, candidates, _ = _make_fitted_loop_model(max_iterations=1, tolerance=1e-9)
    component_row_counts: list[int] = []
    _install_loop_paths(
        model,
        monkeypatch,
        {"feedback": lambda inputs, columns: inputs[..., columns["cycle"]] + 1e200},
        component_row_counts=component_row_counts,
    )

    with pytest.raises(
        IncompatibilityError,
        match="primary attempt: SciPy Broyden update overflowed",
    ):
        model.draw_network_samples(candidates, n_paths=1, sampling_seed=13)

    assert component_row_counts[0] == len(candidates)
    assert all(row_count == 1 for row_count in component_row_counts[1:])


def test_broyden_scipy_work_is_bounded_across_paths_and_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bound SciPy evaluations and component rows for P/C/N/m/M dimensions."""
    from scipy import optimize

    from baybe.multistep.model import paths

    model, _, candidates = _make_fitted_two_output_loop_model(
        max_iterations=2, tolerance=0.5
    )
    component_count = 2
    candidate_count = 3
    path_count = 2
    max_iterations = 2
    component_row_counts: list[int] = []
    loop_node = model.dag.node_by_name["cycling"]
    assert loop_node.loop_block is not None
    loop_components: dict[int, tuple[str, dict[str, int]]] = {}
    for component in loop_node.loop_block.components:
        component_model = model.get_loop_component_model("cycling", component.name)
        component_models = tuple(getattr(component_model, "models", (component_model,)))
        columns = model.get_loop_component_model_columns("cycling", component.name)
        column_indices = {column: index for index, column in enumerate(columns)}
        for component_model in component_models:
            loop_components[id(component_model)] = (component.name, column_indices)

    path_index = 0
    path_draws: list[tuple[int, str]] = []

    def draw_budget_path(
        component_model: Any,
        *,
        seed: int,
        prior_sampler: Any | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Draw one solvable path followed by one constant-residual path."""
        nonlocal path_index
        component_name, columns = loop_components[id(component_model)]
        if component_name == "a":
            path_index += 1
        path_draws.append((path_index, component_name))

        def evaluate(inputs: torch.Tensor) -> torch.Tensor:
            """Count component rows and return the path for this network draw."""
            component_row_counts.append(inputs.shape[0] * inputs.shape[-2])
            state = inputs[..., columns[component_name]]
            if path_index == 1:
                offset = 10.0 if component_name == "a" else 20.0
                return 3.0 * state - offset * inputs[..., columns["x"]]
            return state + 1.0

        return evaluate

    monkeypatch.setattr(paths, "_draw_node_path", draw_budget_path)
    original_root = optimize.root
    solver_calls: list[dict[str, Any]] = []

    def count_root_calls(function: Any, initial_state: Any, **kwargs: Any) -> Any:
        """Count SciPy evaluations while leaving its Broyden solver intact."""
        evaluations = 0

        def count_evaluation(state: Any) -> Any:
            nonlocal evaluations
            evaluations += 1
            return function(state)

        result = original_root(count_evaluation, initial_state, **kwargs)
        solver_calls.append(
            {
                "evaluations": evaluations,
                "initial_state": initial_state.copy(),
                **kwargs,
            }
        )
        return result

    monkeypatch.setattr(optimize, "root", count_root_calls)
    with pytest.raises(IncompatibilityError, match="did not converge within 2"):
        model.draw_network_samples(candidates, n_paths=path_count, sampling_seed=13)

    assert path_draws == [(1, "a"), (1, "b"), (2, "a"), (2, "b")]
    assert len(solver_calls) == candidate_count * (1 + 2)
    primary_calls = solver_calls[: candidate_count * path_count]
    retry_calls = solver_calls[candidate_count * path_count :]
    assert all(call["options"]["line_search"] is None for call in primary_calls)
    assert all(call["options"]["line_search"] == "armijo" for call in retry_calls)
    assert all(call["evaluations"] <= 1 + max_iterations for call in primary_calls)
    assert all(call["evaluations"] <= 1 + 10 * max_iterations for call in retry_calls)

    map_calls = len(component_row_counts) // component_count
    max_map_calls = path_count * (
        1 + candidate_count * (max_iterations + 10 * max_iterations)
    )
    max_component_rows = (
        path_count
        * component_count
        * candidate_count
        * (1 + max_iterations + 10 * max_iterations)
    )
    assert len(component_row_counts) % component_count == 0
    assert map_calls <= max_map_calls
    assert sum(component_row_counts) <= max_component_rows
    assert component_row_counts[:2] == [candidate_count] * component_count
    first_path_calls = 1 + candidate_count * max_iterations
    second_path_initial = component_count * first_path_calls
    assert (
        component_row_counts[second_path_initial : second_path_initial + 2]
        == [candidate_count] * component_count
    )
    assert all(count == 1 for count in component_row_counts[2:second_path_initial])
    assert all(count == 1 for count in component_row_counts[second_path_initial + 2 :])


def test_broyden_path_atomicity_rejects_partial_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail the complete network call when a later path cannot find a root."""
    from baybe.multistep.model import paths

    model, _, candidates = _make_fitted_two_output_loop_model(
        max_iterations=2, tolerance=1e-9
    )
    loop_node = model.dag.node_by_name["cycling"]
    assert loop_node.loop_block is not None
    loop_components: dict[int, tuple[str, dict[str, int]]] = {}
    for component in loop_node.loop_block.components:
        component_model = model.get_loop_component_model("cycling", component.name)
        component_models = tuple(getattr(component_model, "models", (component_model,)))
        columns = model.get_loop_component_model_columns("cycling", component.name)
        column_indices = {column: index for index, column in enumerate(columns)}
        for component_model in component_models:
            loop_components[id(component_model)] = (component.name, column_indices)
    path_index = 0
    path_draws: list[tuple[int, str]] = []
    original_draw_path = paths._draw_node_path

    def draw_mixed_paths(
        component_model: Any,
        *,
        seed: int,
        prior_sampler: Any | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Draw one solvable path, then one constant-residual path."""
        nonlocal path_index
        component_info = loop_components.get(id(component_model))
        if component_info is None:
            return original_draw_path(
                component_model, seed=seed, prior_sampler=prior_sampler
            )
        component_name, columns = component_info
        if component_name == "a":
            path_index += 1
        path_draws.append((path_index, component_name))
        if path_index == 1:
            if component_name == "a":
                return lambda inputs: (
                    3.0 * inputs[..., columns["a"]] - inputs[..., columns["x"]]
                )
            return lambda inputs: (
                3.0 * inputs[..., columns["b"]] - 2.0 * inputs[..., columns["x"]]
            )
        output_name = component_name
        return lambda inputs: inputs[..., columns[output_name]] + 1.0

    monkeypatch.setattr(paths, "_draw_node_path", draw_mixed_paths)

    with pytest.raises(IncompatibilityError, match="Broyden solver.*did not converge"):
        model.draw_network_samples(candidates, n_paths=2, sampling_seed=13)

    assert path_index == 2
    assert path_draws == [(1, "a"), (1, "b"), (2, "a"), (2, "b")]


def test_loop_block_has_no_solver_selector_and_preserves_iteration_defaults() -> None:
    """Expose one loop method while preserving its convergence settings."""
    x = NumericalContinuousParameter("x", (0.0, 1.0))
    component = MultiStepLoopComponent(
        name="feedback", output="cycle", inputs=(x,), parent_outputs=("cycle",)
    )
    loop = MultiStepLoopBlock(components=(component,), initial_state={"cycle": 0.0})

    assert not hasattr(loop, "solver")
    assert "solver" not in loop.to_dict()
    assert loop.tolerance == 1e-6
    assert loop.max_iterations == 100

    with pytest.raises(TypeError, match="solver"):
        MultiStepLoopBlock(
            components=(component,),
            initial_state={"cycle": 0.0},
            solver="jacobi",  # type: ignore[call-arg]  # No solver selector remains.
        )


def test_ordinary_dag_does_not_enter_the_loop_solver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep ordinary DAGs outside loop dispatch and reject nonfinite paths."""
    from baybe.multistep.model import paths

    x = NumericalContinuousParameter("x", (0.0, 1.0))
    node = MultiStepNode(name="ordinary", output="utility", inputs=(x,))
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    values = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    model = dag.make_model()
    model.fit_node_data({"ordinary": pd.DataFrame({"x": values, "utility": values})})
    candidates = pd.DataFrame({"x": [0.2, 0.6]})
    X = to_tensor(dag._configuration_space.transform(candidates)).unsqueeze(-2)

    def fail_loop_solver(*args: Any, **kwargs: Any) -> Any:
        """Fail if ordinary DAG propagation enters loop-specific dispatch."""
        pytest.fail("An ordinary DAG must not enter the loop solver.")

    def draw_linear_path(
        component_model: Any,
        *,
        seed: int,
        prior_sampler: Any | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return an exact identity path for the ordinary scalar node."""
        return lambda inputs: inputs[..., 0]

    monkeypatch.setattr(paths, "_solve_loop_block_path", fail_loop_solver)
    monkeypatch.setattr(paths, "_draw_node_path", draw_linear_path)
    samples = model.draw_terminal_path(X, sampling_seed=13)
    expected = X[..., 0]

    assert samples.shape == (len(candidates), 1)
    torch.testing.assert_close(samples, expected.to(samples), rtol=0.0, atol=1e-9)

    def draw_nonfinite_path(
        component_model: Any,
        *,
        seed: int,
        prior_sampler: Any | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return a nonfinite ordinary path for the strict-validation check."""
        return lambda inputs: torch.full_like(inputs[..., 0], float("nan"))

    monkeypatch.setattr(paths, "_draw_node_path", draw_nonfinite_path)
    with pytest.raises(IncompatibilityError, match="returned nonfinite values"):
        model.draw_terminal_path(X, sampling_seed=13)
