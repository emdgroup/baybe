"""Regression tests for seeded, batched Gaussian network paths."""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

from baybe.exceptions import IncompatibilityError
from baybe.multistep import MultiStepDAG, MultiStepModel, MultiStepNode
from baybe.multistep.acquisition.kgfn.gain import _make_gain_context
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget


@pytest.fixture(name="network")
def fixture_network(request: pytest.FixtureRequest) -> MultiStepModel:
    """Create frozen Gaussian models for scalar, fork/join, and multi-output DAGs."""
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms.outcome import (
        ChainedOutcomeTransform,
        Log,
        Standardize,
    )

    kind = request.param
    root = MultiStepNode(
        name="root",
        output=("first", "second") if kind in ("multi-output", "transformed") else "y",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    nodes = [root]
    if kind != "single":
        child = MultiStepNode(
            name="child",
            output="utility",
            inputs=(NumericalContinuousParameter("z", (0.0, 1.0)),),
            parents=(root,),
        )
        nodes.append(child)
        if kind == "fork-join":
            other = MultiStepNode(
                name="other",
                output="other_value",
                inputs=(NumericalContinuousParameter("w", (0.0, 1.0)),),
                parents=(root,),
            )
            join = MultiStepNode(
                name="join",
                output="final_value",
                inputs=(NumericalContinuousParameter("v", (0.0, 1.0)),),
                parents=(child, other),
            )
            nodes.extend((other, join))
    dag = MultiStepDAG(
        nodes=tuple(nodes),
        objective=NumericalTarget(nodes[-1].output_names[0]).to_objective(),
    )
    models = {}
    for node in nodes:
        width = len(dag.context.input_names(node))
        train_x = torch.linspace(0.0, 1.0, 4, dtype=torch.double).unsqueeze(-1)
        train_x = train_x.expand(-1, width).clone()
        components = tuple(
            SingleTaskGP(
                train_x,
                1.0 + (index + 1) * train_x[:, :1],
                **(
                    {
                        "outcome_transform": ChainedOutcomeTransform(
                            log=Log(), standardize=Standardize(m=1)
                        )
                    }
                    if kind == "transformed" and node is root and index == 0
                    else {}
                ),
            )
            for index in range(len(node.output_names))
        )
        models[node.name] = (
            components[0] if len(components) == 1 else ModelListGP(*components)
        )
    model = MultiStepModel.from_node_models(dag, models)
    model.requires_grad_(False)
    return model


@pytest.mark.parametrize(
    "network",
    ["single", "chain", "fork-join", "multi-output", "transformed"],
    indirect=True,
)
@pytest.mark.parametrize("path_batch_size", [2, 5], ids=["with-remainder", "one-block"])
def test_batched_network_paths_match_serial_values_and_gradients(
    network: MultiStepModel, path_batch_size: int
) -> None:
    """Preserve joint q draws, node/output seeds, shared ancestors, and gradients."""
    generator = torch.Generator().manual_seed(17)
    points = torch.rand(
        2,
        3,
        2,
        len(network.dag.comp_rep_columns),
        dtype=torch.double,
        generator=generator,
        requires_grad=True,
    )
    ambient_state = torch.random.get_rng_state().clone()
    serial = network.draw_network_samples(points, 5, sampling_seed=11)
    serial_gradient = torch.autograd.grad(serial.square().sum(), points)[0]
    batched = network.draw_network_samples(
        points, 5, sampling_seed=11, path_batch_size=path_batch_size
    )
    batched_gradient = torch.autograd.grad(batched.square().sum(), points)[0]

    torch.testing.assert_close(batched, serial, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(batched_gradient, serial_gradient, rtol=1e-8, atol=1e-10)
    assert torch.equal(torch.random.get_rng_state(), ambient_state)


@pytest.mark.parametrize("network", ["chain", "multi-output"], indirect=True)
@pytest.mark.parametrize("fantasy_node", ["root", "child"])
@pytest.mark.parametrize("with_pending", [False, True], ids=["no-pending", "pending"])
def test_batched_gain_matches_serial_values_and_gradients(
    network: MultiStepModel, fantasy_node: str, with_pending: bool
) -> None:
    """Preserve gain gradients with node and optional pending fantasies."""
    from baybe.multistep.data.data import _PendingAction

    generator = torch.Generator().manual_seed(23)
    references = torch.rand(
        3, 1, len(network.dag.comp_rep_columns), dtype=torch.double, generator=generator
    )
    node = network.dag.node_by_name[fantasy_node]
    inputs = torch.rand(
        2,
        1,
        len(network.get_node_model_columns(node.name)),
        dtype=torch.double,
        generator=generator,
        requires_grad=True,
    )
    pending = (
        (
            _PendingAction(
                node="root",
                inputs={"x": 0.35},
                experiment_id="pending-root",
            ),
        )
        if with_pending
        else ()
    )
    pending_transform = (
        patch.object(
            network,
            "transform_node_inputs",
            return_value=torch.tensor([[0.35]], dtype=torch.double),
        )
        if with_pending
        else nullcontext()
    )
    results = []
    with pending_transform:
        for batch_size in (1, 2):
            context = _make_gain_context(
                network,
                pending,
                references,
                num_fantasies=2,
                num_network_samples=5,
                sampling_seed=7,
                baseline=torch.tensor(0.5, dtype=torch.double),
                network_sample_batch_size=batch_size,
            )
            gain = context.evaluate(node, inputs)
            gradient = torch.autograd.grad(gain.sum(), inputs)[0]
            results.append((gain, gradient))

    for batched, serial in zip(results[1], results[0], strict=True):
        torch.testing.assert_close(batched, serial, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("network", ["chain"], indirect=True)
def test_batched_network_paths_reduce_posterior_calls(network: MultiStepModel) -> None:
    """Evaluate a node once per block instead of once per path."""
    points = torch.full((2, 1, 2), 0.3, dtype=torch.double)
    root_model = network.get_node_model("root")
    with patch.object(root_model, "posterior", wraps=root_model.posterior) as posterior:
        network.draw_network_samples(points, 5, sampling_seed=0, path_batch_size=2)
    assert posterior.call_count == 3


@pytest.mark.parametrize("network", ["single"], indirect=True)
@pytest.mark.parametrize("path_batch_size", [0, -1, True, 1.5], ids=str)
def test_network_paths_reject_invalid_batch_sizes(
    network: MultiStepModel, path_batch_size: int | float
) -> None:
    """Invalid batching settings fail rather than silently switching strategies."""
    with pytest.raises(ValueError, match="path_batch_size.*positive integer"):
        network.draw_network_samples(
            torch.zeros((1, 1, 1), dtype=torch.double),
            2,
            path_batch_size=path_batch_size,
        )


def test_batched_network_paths_reject_unsupported_posteriors() -> None:
    """Non-Gaussian native samplers must not silently use a different draw."""
    from botorch.models.deterministic import GenericDeterministicModel

    root = MultiStepNode(
        name="root",
        output="y",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    dag = MultiStepDAG(nodes=(root,), objective=NumericalTarget("y").to_objective())
    model = MultiStepModel.from_node_models(
        dag, {"root": GenericDeterministicModel(lambda x: x)}
    )
    with pytest.raises(IncompatibilityError, match="native normal.*samplers"):
        model.draw_network_samples(
            torch.zeros((1, 1, 1), dtype=torch.double), 2, path_batch_size=2
        )
