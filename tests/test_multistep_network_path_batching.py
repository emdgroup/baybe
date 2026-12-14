"""Regression tests for seeded, batched Gaussian network paths."""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

from baybe.exceptions import IncompatibilityError
from baybe.multistep import (
    FeasibilityCondition,
    MultiStepDAG,
    MultiStepModel,
    MultiStepNode,
)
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
        output=(
            ("first", "second")
            if kind in ("multi-output", "transformed", "batched-multi")
            else "y"
        ),
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    nodes = [root]
    if kind != "single":
        child = MultiStepNode(
            name="child",
            output="utility",
            inputs=(NumericalContinuousParameter("z", (0.0, 1.0)),),
            parents=(root,),
            feasibility_conditions=(
                (FeasibilityCondition("ok", "is_true"),) if kind == "feasible" else ()
            ),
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
        if kind == "batched-multi" and node is root:
            models[node.name] = SingleTaskGP(
                train_x, torch.cat((1.0 + train_x[:, :1], 1.0 + 2 * train_x[:, :1]), -1)
            )
        else:
            models[node.name] = (
                components[0] if len(components) == 1 else ModelListGP(*components)
            )
    model = MultiStepModel.from_node_models(dag, models)
    model.requires_grad_(False)
    return model


@pytest.mark.parametrize(
    "network",
    ["single", "chain", "fork-join", "multi-output", "transformed", "batched-multi"],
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
    serial = network.draw_network_samples(
        points, 5, sampling_seed=11, path_batch_size=1
    )
    serial_gradient = torch.autograd.grad(serial.square().sum(), points)[0]
    batched = network.draw_network_samples(
        points, 5, sampling_seed=11, path_batch_size=path_batch_size
    )
    batched_gradient = torch.autograd.grad(batched.square().sum(), points)[0]

    torch.testing.assert_close(batched, serial, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(batched_gradient, serial_gradient, rtol=1e-8, atol=1e-10)
    assert torch.equal(torch.random.get_rng_state(), ambient_state)


@pytest.mark.parametrize(
    "network",
    ["chain", "fork-join", "multi-output", "transformed", "batched-multi"],
    indirect=True,
)
def test_default_network_draws_batch_without_changing_joint_samples_or_gradients(
    network: MultiStepModel,
) -> None:
    """Batch ordinary network draws while preserving the explicit serial result."""
    generator = torch.Generator().manual_seed(17)
    points = torch.rand(
        2,
        2,
        len(network.dag.comp_rep_columns),
        dtype=torch.double,
        generator=generator,
        requires_grad=True,
    )
    root = network.get_node_model("root")
    ambient_state = torch.random.get_rng_state().clone()
    with patch.object(root, "posterior", wraps=root.posterior) as posterior:
        serial = network.draw_network_samples(
            points, 5, sampling_seed=11, path_batch_size=1
        )
    assert posterior.call_count == 5
    serial_gradient = torch.autograd.grad(serial.square().sum(), points)[0]
    with patch.object(root, "posterior", wraps=root.posterior) as posterior:
        batched = network.draw_network_samples(points, 5, sampling_seed=11)
    batched_gradient = torch.autograd.grad(batched.square().sum(), points)[0]

    torch.testing.assert_close(batched, serial, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(batched_gradient, serial_gradient, rtol=1e-8, atol=1e-10)
    assert torch.equal(torch.random.get_rng_state(), ambient_state)
    assert posterior.call_count == 1


@pytest.mark.parametrize(
    "network",
    ["chain", "fork-join", "multi-output", "transformed", "batched-multi"],
    indirect=True,
)
def test_network_botorch_sampler_batches_joint_draws(
    network: MultiStepModel,
) -> None:
    """Stock acquisition samplers match serial joint q draws and their gradients."""
    from botorch.sampling.get_sampler import get_sampler

    generator = torch.Generator().manual_seed(23)
    points = torch.rand(
        2,
        2,
        len(network.dag.comp_rep_columns),
        dtype=torch.double,
        generator=generator,
        requires_grad=True,
    )
    serial = network.draw_network_samples(
        points, 5, sampling_seed=11, path_batch_size=1
    )
    serial_gradient = torch.autograd.grad(serial.square().sum(), points)[0]
    network_posterior = network.posterior(points)
    sampler = get_sampler(network_posterior, torch.Size([5]), seed=11)
    root = network.get_node_model("root")
    with patch.object(root, "posterior", wraps=root.posterior) as posterior:
        batched = sampler(network_posterior)
    batched_gradient = torch.autograd.grad(batched.square().sum(), points)[0]

    torch.testing.assert_close(batched, serial, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(batched_gradient, serial_gradient, rtol=1e-8, atol=1e-10)
    assert posterior.call_count == 1


@pytest.mark.parametrize("network", ["chain"], indirect=True)
def test_mrei_uses_batched_network_draws(network: MultiStepModel) -> None:
    """The MREI sampling path is accelerated without changing utility or gradients."""
    from baybe.multistep.acquisition.mrei.acquisition import _draw_final_utility_samples

    points = torch.full((2, 1, 2), 0.3, dtype=torch.double, requires_grad=True)
    serial = network.draw_network_samples(
        points, 5, sampling_seed=11, path_batch_size=1
    )
    serial_gradient = torch.autograd.grad(serial.square().sum(), points)[0]
    root = network.get_node_model("root")
    with patch.object(root, "posterior", wraps=root.posterior) as posterior:
        utilities = _draw_final_utility_samples(
            network, points, n_samples=5, sampling_seed=11
        )
    gradient = torch.autograd.grad(utilities.square().sum(), points)[0]

    torch.testing.assert_close(utilities, serial[..., 0], rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(gradient, serial_gradient, rtol=1e-8, atol=1e-10)
    assert posterior.call_count == 1


@pytest.mark.parametrize("network", ["feasible"], indirect=True)
@pytest.mark.parametrize("duplicate", [False, True], ids=["distinct-q", "duplicate-q"])
def test_network_feasibility_outcomes_batch_with_path_weights(
    network: MultiStepModel, monkeypatch: pytest.MonkeyPatch, duplicate: bool
) -> None:
    """Keep conditional path weights and their gradients when batching outcomes."""
    monkeypatch.setattr(network, "_has_feasibility_prediction", lambda _name: True)
    monkeypatch.setattr(
        network,
        "_predict_feasibility_tensor",
        lambda _name, inputs: inputs[..., -1].sigmoid(),
    )
    values = (
        [[[0.3, 0.3], [0.3, 0.3]], [[0.3, 0.3], [0.3, 0.3]]]
        if duplicate
        else [[[0.2, 0.3], [0.6, 0.7]], [[0.4, 0.8], [0.7, 0.1]]]
    )
    points = torch.tensor(values, dtype=torch.double, requires_grad=True)
    serial, serial_weights = network._draw_network_samples(
        points, 5, sampling_seed=11, include_feasibility=True, path_batch_size=1
    )
    serial_gradient = torch.autograd.grad(
        serial.square().sum() + serial_weights.sum(), points
    )[0]
    root = network.get_node_model("root")
    with patch.object(root, "posterior", wraps=root.posterior) as posterior:
        batched, weights = network.draw_network_outcomes(points, 5, sampling_seed=11)
    gradient = torch.autograd.grad(batched.square().sum() + weights.sum(), points)[0]

    torch.testing.assert_close(batched, serial, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(weights, serial_weights, rtol=1e-9, atol=1e-11)
    # Identical q points amplify roundoff in the jittered covariance factorization.
    torch.testing.assert_close(
        gradient,
        serial_gradient,
        rtol=2e-7 if duplicate else 1e-8,
        atol=5e-8 if duplicate else 1e-10,
    )
    assert posterior.call_count == 1


@pytest.mark.parametrize("network", ["chain"], indirect=True)
@pytest.mark.parametrize("duplicate", [False, True], ids=["distinct-q", "duplicate-q"])
def test_network_sampler_batches_pending_fantasies(
    network: MultiStepModel, duplicate: bool
) -> None:
    """Batch joint paths from an actually pending-conditioned network model."""
    from botorch.sampling.get_sampler import get_sampler

    from baybe.multistep.data.data import _PendingAction

    pending = (
        _PendingAction(node="root", inputs={"x": 0.35}, experiment_id="pending"),
    )
    with patch.object(
        network,
        "transform_node_inputs",
        return_value=torch.tensor([[0.35]], dtype=torch.double),
    ):
        (fantasy,) = network.condition_on_pending(
            pending, num_fantasies=1, sampling_seed=7
        )
    values = (
        [[[0.3, 0.3], [0.3, 0.3]], [[0.3, 0.3], [0.3, 0.3]]]
        if duplicate
        else [[[0.2, 0.3], [0.6, 0.7]], [[0.4, 0.8], [0.7, 0.1]]]
    )
    points = torch.tensor(values, dtype=torch.double, requires_grad=True)
    serial = fantasy.draw_network_samples(
        points, 5, sampling_seed=11, path_batch_size=1
    )
    serial_gradient = torch.autograd.grad(serial.square().sum(), points)[0]
    network_posterior = fantasy.posterior(points)
    sampler = get_sampler(network_posterior, torch.Size([5]), seed=11)
    root = fantasy.get_node_model("root")
    with patch.object(root, "posterior", wraps=root.posterior) as posterior:
        batched = sampler(network_posterior)
    gradient = torch.autograd.grad(batched.square().sum(), points)[0]

    torch.testing.assert_close(batched, serial, rtol=1e-9, atol=1e-11)
    # Identical q points amplify roundoff in the jittered covariance factorization.
    torch.testing.assert_close(
        gradient,
        serial_gradient,
        rtol=2e-7 if duplicate else 1e-8,
        atol=5e-8 if duplicate else 1e-10,
    )
    assert posterior.call_count == 1


@pytest.mark.parametrize("network", ["chain"], indirect=True)
def test_mrei_reuses_random_bases_for_different_candidates(
    network: MultiStepModel,
) -> None:
    """Reevaluate each candidate, but do not regenerate its fixed random bases."""
    from botorch.sampling.normal import draw_sobol_normal_samples

    from baybe.multistep.acquisition.mrei import MREI
    from baybe.multistep.acquisition.mrei.acquisition import (
        _compute_model_reference,
        _derive_acquisition_seed,
    )
    from baybe.multistep.model import _derive_seed

    acquisition = MREI(reference="mean", n_network_samples=5, n_reference_points=2)
    reference = _compute_model_reference(acquisition, network, call_seed=17)
    (branch,) = acquisition.make_botorch_branches(network, (), call_seed=17)
    inputs = [
        torch.full((2, 1, 2), value, dtype=torch.double, requires_grad=True)
        for value in (0.2, 0.7)
    ]
    ambient_state = torch.random.get_rng_state().clone()
    with (
        patch("torch.randint", wraps=torch.randint) as random_integers,
        patch(
            "botorch.sampling.normal.draw_sobol_normal_samples",
            wraps=draw_sobol_normal_samples,
        ) as normal_bases,
    ):
        first = branch(inputs[0])
        first_gradient = torch.autograd.grad(first.sum(), inputs[0])[0]
        first_counts = (random_integers.call_count, normal_bases.call_count)
        second = branch(inputs[1])
        second_gradient = torch.autograd.grad(second.sum(), inputs[1])[0]
        second_counts = (random_integers.call_count, normal_bases.call_count)

    ei_seed = _derive_seed(17, "model-reference-ei", "independent-ei-samples-0")
    assert ei_seed != _derive_acquisition_seed(
        acquisition, 17, "mean-reference-network-samples"
    )
    for points, actual, gradient in zip(
        inputs, (first, second), (first_gradient, second_gradient), strict=True
    ):
        samples = network.draw_network_samples(
            points, 5, sampling_seed=ei_seed, path_batch_size=1
        )
        expected = (samples[..., 0] - reference).clamp_min(0).mean(dim=0).squeeze(-1)
        expected_gradient = torch.autograd.grad(expected.sum(), points)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-8, atol=1e-10)
    assert torch.equal(torch.random.get_rng_state(), ambient_state)
    assert first_counts[0] > 0 and first_counts[1] > 0
    assert second_counts == first_counts


@pytest.mark.parametrize("network", ["chain"], indirect=True)
def test_mrei_max_mean_reference_reuses_network_bases(
    network: MultiStepModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reevaluate max-mean candidates without redrawing their random bases."""
    from botorch.sampling.normal import draw_sobol_normal_samples

    from baybe.multistep.acquisition.mrei import MREI
    from baybe.multistep.acquisition.mrei import acquisition as mrei

    acquisition = MREI(reference="max_mean", n_network_samples=5)
    points = [
        torch.full((2, 2), value, dtype=torch.double, requires_grad=True)
        for value in (0.2, 0.7)
    ]
    results = []

    def maximize(model, *, value, **kwargs):
        for candidate in points:
            score = value(candidate)
            gradient = torch.autograd.grad(score.sum(), candidate)[0]
            results.append((score, gradient, normal_bases.call_count))
        return results[-1][0].max(), points[-1][:1]

    monkeypatch.setattr(mrei, "maximize_configuration_value", maximize)
    with patch(
        "botorch.sampling.normal.draw_sobol_normal_samples",
        wraps=draw_sobol_normal_samples,
    ) as normal_bases:
        mrei._compute_model_reference(acquisition, network, call_seed=17)

    seed = mrei._derive_acquisition_seed(
        acquisition, 17, "max-mean-reference-network-samples"
    )
    for candidate, (actual, gradient, _) in zip(points, results, strict=True):
        samples = network.draw_network_samples(
            candidate.unsqueeze(-2), 5, sampling_seed=seed, path_batch_size=1
        )
        expected = samples[..., 0].mean(dim=0).squeeze(-1)
        expected_gradient = torch.autograd.grad(expected.sum(), candidate)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-8, atol=1e-10)
    assert results[0][2] > 0
    assert results[1][2] == results[0][2]


@pytest.mark.parametrize(
    ("network", "uses_iid"),
    [
        pytest.param("chain", False, id="chain"),
        pytest.param("multi-output", False, id="multi-output"),
        pytest.param("transformed", True, id="transformed"),
        pytest.param("batched-multi", False, id="batched-multi"),
    ],
    indirect=["network"],
)
@pytest.mark.parametrize("transformed", [False, True], ids=["raw", "transformed"])
def test_stock_sampler_reuses_bases_and_recreates_them_when_q_changes(
    network: MultiStepModel, uses_iid: bool, transformed: bool
) -> None:
    """Reuse stock sampler bases while preserving changed candidates and joint q."""
    from botorch.posteriors.transformed import TransformedPosterior
    from botorch.sampling.get_sampler import get_sampler
    from botorch.sampling.normal import draw_sobol_normal_samples

    inputs = [
        torch.full((2, q, 2), value, dtype=torch.double, requires_grad=True)
        for value, q in ((0.2, 1), (0.7, 1), (0.4, 2), (0.6, 2))
    ]

    def make_posterior(points: torch.Tensor):
        posterior = network.posterior(points)
        return (
            TransformedPosterior(posterior, lambda samples: samples * 2)
            if transformed
            else posterior
        )

    sampler = get_sampler(make_posterior(inputs[0]), torch.Size([5]), seed=11)
    results = []
    counts = []
    with (
        patch(
            "botorch.sampling.normal.draw_sobol_normal_samples",
            wraps=draw_sobol_normal_samples,
        ) as normal_bases,
        patch("torch.randn", wraps=torch.randn) as iid_bases,
    ):
        for points in inputs:
            values = sampler(make_posterior(points))
            gradient = torch.autograd.grad(values.square().sum(), points)[0]
            results.append((values, gradient))
            counts.append((normal_bases.call_count, iid_bases.call_count))

    for points, (actual, gradient) in zip(inputs, results, strict=True):
        expected = network.draw_network_samples(
            points, 5, sampling_seed=11, path_batch_size=1
        )
        if transformed:
            expected = 2 * expected
        expected_gradient = torch.autograd.grad(expected.square().sum(), points)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-8, atol=1e-10)
    assert counts[0][0] > 0
    if uses_iid:
        assert counts[0][1] > 0
    assert counts[1] == counts[0]
    assert counts[2][0] > counts[1][0]
    if counts[0][1]:
        assert counts[2][1] > counts[1][1]
    assert counts[3] == counts[2]


@pytest.mark.parametrize("network", ["chain"], indirect=True)
def test_stock_sampler_reuses_bases_only_for_compatible_models_and_dtypes(
    network: MultiStepModel,
) -> None:
    """Keep candidate-dependent results fresh across models, ranks, and dtypes."""
    from copy import deepcopy

    from botorch.sampling.get_sampler import get_sampler
    from botorch.sampling.normal import draw_sobol_normal_samples

    other = MultiStepModel.from_node_models(
        network.dag,
        {
            name: deepcopy(network.get_node_model(name))
            for name in network.dag.topological_order
        },
    )
    with torch.no_grad():
        other.get_node_model("root").mean_module.constant.add_(0.6)
    float_other = MultiStepModel.from_node_models(
        other.dag,
        {
            name: deepcopy(other.get_node_model(name))
            for name in other.dag.topological_order
        },
    ).float()
    sampler = get_sampler(
        network.posterior(torch.full((2, 1, 2), 0.3, dtype=torch.double)),
        torch.Size([5]),
        seed=11,
    )
    results = []

    def evaluate(model: MultiStepModel, points: torch.Tensor) -> None:
        with patch(
            "botorch.sampling.normal.draw_sobol_normal_samples",
            wraps=draw_sobol_normal_samples,
        ) as normal_bases:
            actual = sampler(model.posterior(points))
            gradient = torch.autograd.grad(actual.square().sum(), points)[0]
        expected = model.draw_network_samples(
            points, 5, sampling_seed=11, path_batch_size=1
        )
        expected_gradient = torch.autograd.grad(expected.square().sum(), points)[0]
        tolerance = 2e-4 if points.dtype == torch.float32 else 1e-8
        torch.testing.assert_close(
            actual, expected, rtol=tolerance, atol=tolerance * 0.01
        )
        torch.testing.assert_close(
            gradient, expected_gradient, rtol=tolerance, atol=tolerance * 0.01
        )
        results.append((actual.detach(), normal_bases.call_count))

    evaluate(
        network, torch.full((2, 1, 2), 0.3, dtype=torch.double, requires_grad=True)
    )
    evaluate(other, torch.full((2, 1, 2), 0.3, dtype=torch.double, requires_grad=True))
    evaluate(
        other, torch.full((2, 3, 1, 2), 0.3, dtype=torch.double, requires_grad=True)
    )
    evaluate(other, torch.full((2, 1, 2), 0.3, dtype=torch.double, requires_grad=True))
    evaluate(
        float_other, torch.full((2, 1, 2), 0.3, dtype=torch.float, requires_grad=True)
    )
    evaluate(
        float_other, torch.full((2, 1, 2), 0.7, dtype=torch.float, requires_grad=True)
    )

    assert not torch.allclose(results[0][0], results[1][0])
    assert [count > 0 for _, count in results] == [
        True,
        False,
        True,
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("network", ["single"], indirect=True)
def test_stock_sampler_preserves_custom_distribution_dispatch(
    network: MultiStepModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing node models must not reuse a different native sampler."""
    from typing import Any

    from botorch.models import SingleTaskGP
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from botorch.sampling.get_sampler import GetSampler, get_sampler
    from botorch.sampling.normal import IIDNormalSampler, SobolQMCNormalSampler
    from gpytorch.distributions import MultivariateNormal

    class _CustomNormal(MultivariateNormal):
        pass

    class _CustomGP(SingleTaskGP):
        def posterior(self, X: torch.Tensor, **kwargs: Any) -> GPyTorchPosterior:
            original = super().posterior(X, **kwargs).distribution
            return GPyTorchPosterior(
                _CustomNormal(original.mean, original.lazy_covariance_matrix)
            )

    def custom_sampler(
        posterior: GPyTorchPosterior, sample_shape: torch.Size, seed: int | None = None
    ) -> IIDNormalSampler | SobolQMCNormalSampler:
        sampler = (
            IIDNormalSampler if posterior.mean.mean() < 1.6 else SobolQMCNormalSampler
        )
        return sampler(sample_shape, seed=seed)

    train_x = torch.linspace(0.0, 1.0, 4, dtype=torch.double).unsqueeze(-1)
    custom_model = MultiStepModel.from_node_models(
        network.dag, {"root": _CustomGP(train_x, 1.0 + train_x)}
    )
    points = [
        torch.tensor(values, dtype=torch.double, requires_grad=True)
        for values in (
            [[[0.2], [0.7]], [[0.1], [0.8]]],
            [[[0.8], [0.9]], [[0.7], [0.95]]],
        )
    ]
    with monkeypatch.context() as patcher:
        patcher.setitem(GetSampler.funcs, (_CustomNormal,), custom_sampler)
        patcher.setattr(GetSampler, "_cache", {})
        sampler = get_sampler(network.posterior(points[0]), torch.Size([5]), seed=11)
        sampler(network.posterior(points[0]))
        for candidate in points:
            actual = sampler(custom_model.posterior(candidate))
            gradient = torch.autograd.grad(actual.square().sum(), candidate)[0]
            expected = custom_model.draw_network_samples(
                candidate, 5, sampling_seed=11, path_batch_size=1
            )
            expected_gradient = torch.autograd.grad(expected.square().sum(), candidate)[
                0
            ]
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
            torch.testing.assert_close(
                gradient, expected_gradient, rtol=1e-8, atol=1e-10
            )


@pytest.mark.parametrize("network", ["chain"], indirect=True)
@pytest.mark.parametrize("path_batch_size", [1, 2], ids=["serial", "batched"])
def test_network_base_cache_keeps_seeds_and_candidates_independent(
    network: MultiStepModel, path_batch_size: int
) -> None:
    """Reuse bases for a returned seed, never values from previous candidates."""
    from botorch.sampling.normal import draw_sobol_normal_samples

    from baybe.multistep.model.paths import _NetworkSamplingCache

    cache = _NetworkSamplingCache()
    results = []
    ambient_state = torch.random.get_rng_state().clone()
    for seed, value in ((11, 0.2), (37, 0.7), (11, 0.3)):
        points = torch.full((2, 1, 2), value, dtype=torch.double, requires_grad=True)
        with patch(
            "botorch.sampling.normal.draw_sobol_normal_samples",
            wraps=draw_sobol_normal_samples,
        ) as normal_bases:
            actual = network.draw_network_samples(
                points,
                5,
                sampling_seed=seed,
                path_batch_size=path_batch_size,
                _sampling_cache=cache,
            )
            gradient = torch.autograd.grad(actual.square().sum(), points)[0]
        expected = network.draw_network_samples(
            points, 5, sampling_seed=seed, path_batch_size=1
        )
        expected_gradient = torch.autograd.grad(expected.square().sum(), points)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-8, atol=1e-10)
        results.append((actual.detach(), normal_bases.call_count))

    assert [count > 0 for _, count in results] == [True, True, False]
    assert not torch.allclose(results[0][0], results[2][0])
    assert torch.equal(torch.random.get_rng_state(), ambient_state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("network", ["chain"], indirect=True)
def test_stock_sampler_recreates_bases_when_device_changes(
    network: MultiStepModel,
) -> None:
    """A sampler used on another device keeps the correct random bases there."""
    from copy import deepcopy

    from botorch.sampling.get_sampler import get_sampler
    from botorch.sampling.normal import draw_sobol_normal_samples

    gpu_model = MultiStepModel.from_node_models(
        network.dag,
        {
            name: deepcopy(network.get_node_model(name))
            for name in network.dag.topological_order
        },
    ).cuda()
    cpu_points = torch.full((2, 1, 2), 0.3, dtype=torch.double)
    sampler = get_sampler(network.posterior(cpu_points), torch.Size([5]), seed=11)
    counts = []
    for model, device in ((network, "cpu"), (gpu_model, "cuda"), (network, "cpu")):
        points = cpu_points.to(device).detach().requires_grad_(True)
        with patch(
            "botorch.sampling.normal.draw_sobol_normal_samples",
            wraps=draw_sobol_normal_samples,
        ) as normal_bases:
            actual = sampler(model.posterior(points))
            gradient = torch.autograd.grad(actual.square().sum(), points)[0]
        expected = model.draw_network_samples(
            points, 5, sampling_seed=11, path_batch_size=1
        )
        expected_gradient = torch.autograd.grad(expected.square().sum(), points)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-6, atol=1e-8)
        counts.append(normal_bases.call_count)

    assert [count > 0 for count in counts] == [True, True, False]


@pytest.mark.parametrize("network", ["chain"], indirect=True)
@pytest.mark.parametrize("with_pending", [False, True], ids=["no-pending", "pending"])
def test_pkgfn_reuses_network_and_fantasy_bases(
    network: MultiStepModel, with_pending: bool
) -> None:
    """Redraw neither network nor fantasy bases for new candidate inputs."""
    from botorch.sampling.normal import draw_sobol_normal_samples

    from baybe.multistep.data.data import _PendingAction

    references = torch.tensor([[[0.2, 0.3]], [[0.7, 0.8]]], dtype=torch.double)
    pending = (
        (_PendingAction(node="root", inputs={"x": 0.35}, experiment_id="pending"),)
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
    with pending_transform:
        context = _make_gain_context(
            network,
            pending,
            references,
            num_fantasies=2,
            num_network_samples=5,
            sampling_seed=7,
            baseline=torch.tensor(0.5, dtype=torch.double),
            network_sample_batch_size=2,
        )
        fresh_context = _make_gain_context(
            network,
            pending,
            references,
            num_fantasies=2,
            num_network_samples=5,
            sampling_seed=7,
            baseline=torch.tensor(0.5, dtype=torch.double),
            network_sample_batch_size=1,
        )
    points = [
        torch.full((2, 1, 1), value, dtype=torch.double, requires_grad=True)
        for value in (0.2, 0.7)
    ]
    node = network.dag.node_by_name["root"]
    results = []
    with (
        patch("torch.randint", wraps=torch.randint) as random_integers,
        patch(
            "botorch.sampling.normal.draw_sobol_normal_samples",
            wraps=draw_sobol_normal_samples,
        ) as normal_bases,
    ):
        for candidate in points:
            value = context.evaluate(node, candidate)
            gradient = torch.autograd.grad(value.sum(), candidate)[0]
            results.append(
                (value, gradient, random_integers.call_count, normal_bases.call_count)
            )

    for candidate, (actual, gradient, _, _) in zip(points, results, strict=True):
        expected = fresh_context.evaluate(node, candidate)
        expected_gradient = torch.autograd.grad(expected.sum(), candidate)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-8, atol=1e-10)
    assert results[0][2] > 0 and results[0][3] > 0
    assert results[1][2:] == results[0][2:]


@pytest.mark.parametrize("network", ["chain"], indirect=True)
def test_pkgfn_reference_search_reuses_network_bases(
    network: MultiStepModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the seeded reference bases while evaluating new search points."""
    from botorch.sampling.normal import draw_sobol_normal_samples

    from baybe.multistep.acquisition.kgfn import references
    from baybe.multistep.acquisition.kgfn.config import TerminalSearchProfile
    from baybe.multistep.acquisition.kgfn.gain import (
        compute_terminal_means_from_network_samples,
    )

    profile = TerminalSearchProfile(
        reference_num_samples=5,
        reference_num_restarts=1,
        reference_raw_samples=2,
        network_sample_batch_size=2,
    )
    points = [
        torch.full((2, 2), value, dtype=torch.double, requires_grad=True)
        for value in (0.2, 0.7)
    ]
    results = []

    def maximize(model, *, value, **kwargs):
        for candidate in points:
            score = value(candidate)
            gradient = torch.autograd.grad(score.sum(), candidate)[0]
            results.append((score, gradient, normal_bases.call_count))
        return results[-1][0].max(), points[-1][:1].unsqueeze(-2)

    monkeypatch.setattr(references, "maximize_configuration_value", maximize)
    with patch(
        "botorch.sampling.normal.draw_sobol_normal_samples",
        wraps=draw_sobol_normal_samples,
    ) as normal_bases:
        references._terminal_mean_max(network, profile, part="baseline")

    seed = references._derive_seed(profile.sampling_seed, "baseline")
    for candidate, (actual, gradient, _) in zip(points, results, strict=True):
        samples = network.draw_network_samples(
            candidate.unsqueeze(-2), 5, sampling_seed=seed, path_batch_size=1
        )
        expected = compute_terminal_means_from_network_samples(network.dag, samples)
        expected_gradient = torch.autograd.grad(expected.sum(), candidate)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-8, atol=1e-10)
    assert results[0][2] > 0
    assert results[1][2] == results[0][2]


@pytest.mark.parametrize("network", ["feasible"], indirect=True)
@pytest.mark.parametrize("with_pending", [False, True], ids=["no-pending", "pending"])
def test_feasibility_acquisition_reuses_random_bases(
    network: MultiStepModel, monkeypatch: pytest.MonkeyPatch, with_pending: bool
) -> None:
    """Reuse network bases while recomputing candidate-dependent path weights."""
    from botorch.acquisition.acquisition import AcquisitionFunction
    from botorch.sampling.normal import draw_sobol_normal_samples

    from baybe.multistep.layout.configuration import (
        _make_configuration_scoring_acquisition,
    )

    monkeypatch.setattr(network, "_has_feasibility_prediction", lambda _name: True)
    monkeypatch.setattr(
        network, "_predict_feasibility_tensor", lambda _name, x: x[..., -1].sigmoid()
    )

    class _RawAcquisition(AcquisitionFunction):
        def forward(self, X: torch.Tensor) -> torch.Tensor:
            return X.sum(dim=(-1, -2)) + 3.0

    acquisition = _make_configuration_scoring_acquisition(
        network,
        _RawAcquisition(torch.nn.Identity()),
        "linear",
        cost=1.0,
        n_mc_samples=5,
        sampling_seed=11,
    )
    if with_pending:
        acquisition.set_X_pending(torch.tensor([[0.5, 0.5]], dtype=torch.double))
    points = [
        torch.full((2, 1, 2), value, dtype=torch.double, requires_grad=True)
        for value in (0.2, 0.7)
    ]
    results = []
    with (
        patch("torch.randint", wraps=torch.randint) as random_integers,
        patch(
            "botorch.sampling.normal.draw_sobol_normal_samples",
            wraps=draw_sobol_normal_samples,
        ) as normal_bases,
    ):
        for candidate in points:
            value = acquisition(candidate)
            gradient = torch.autograd.grad(value.sum(), candidate)[0]
            results.append(
                (value, gradient, random_integers.call_count, normal_bases.call_count)
            )
        if with_pending:
            acquisition.set_X_pending(None)
            no_pending = acquisition(points[0])
            no_pending_gradient = torch.autograd.grad(no_pending.sum(), points[0])[0]
            no_pending_counts = (random_integers.call_count, normal_bases.call_count)
            acquisition.set_X_pending(torch.tensor([[0.5, 0.5]], dtype=torch.double))
            restored = acquisition(points[0])
            restored_gradient = torch.autograd.grad(restored.sum(), points[0])[0]
            restored_counts = (random_integers.call_count, normal_bases.call_count)

    for candidate, (actual, gradient, _, _) in zip(points, results, strict=True):
        candidates = candidate
        if with_pending:
            pending = candidate.new_tensor([[0.5, 0.5]]).unsqueeze(0).expand(2, -1, -1)
            candidates = torch.cat((pending, candidate), dim=-2)
        _, weights = network._draw_network_samples(
            candidates, 5, sampling_seed=11, include_feasibility=True, path_batch_size=1
        )
        expected = (candidate.sum(dim=(-1, -2)) + 3.0) * weights.prod(dim=-1).mean(
            dim=0
        )
        expected_gradient = torch.autograd.grad(expected.sum(), candidate)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-8, atol=1e-10)
    assert results[0][2] > 0 and results[0][3] > 0
    assert results[1][2:] == results[0][2:]
    if with_pending:
        _, weights = network._draw_network_samples(
            points[0], 5, sampling_seed=11, include_feasibility=True, path_batch_size=1
        )
        expected = (points[0].sum(dim=(-1, -2)) + 3.0) * weights.prod(dim=-1).mean(
            dim=0
        )
        expected_gradient = torch.autograd.grad(expected.sum(), points[0])[0]
        torch.testing.assert_close(no_pending, expected, rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(
            no_pending_gradient, expected_gradient, rtol=1e-8, atol=1e-10
        )
        torch.testing.assert_close(restored, results[0][0], rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(
            restored_gradient, results[0][1], rtol=1e-8, atol=1e-10
        )
        assert no_pending_counts[1] > results[1][3]
        assert restored_counts == no_pending_counts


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


@pytest.mark.parametrize(
    "network", ["chain", "multi-output", "transformed", "batched-multi"], indirect=True
)
@pytest.mark.parametrize(
    ("path_batch_size", "n_paths"),
    [pytest.param(2, 5, id="explicit"), pytest.param(None, 17, id="automatic")],
)
def test_batched_paths_reuse_only_path_independent_posteriors(
    network: MultiStepModel, path_batch_size: int | None, n_paths: int
) -> None:
    """Evaluate a root once per candidate while reevaluating dependent nodes."""
    generator = torch.Generator().manual_seed(31)
    points = [
        torch.rand(
            2,
            2,
            len(network.dag.comp_rep_columns),
            generator=generator,
            dtype=torch.double,
            requires_grad=True,
        )
        for _ in range(2)
    ]
    expected = []
    for candidate in points:
        samples = network.draw_network_samples(
            candidate, n_paths, sampling_seed=11, path_batch_size=1
        )
        gradient = torch.autograd.grad(samples.square().sum(), candidate)[0]
        expected.append((samples, gradient))

    root = network.get_node_model("root")
    child = network.get_node_model("child")
    ambient_state = torch.random.get_rng_state().clone()
    with (
        patch.object(root, "posterior", wraps=root.posterior) as root_posterior,
        patch.object(child, "posterior", wraps=child.posterior) as child_posterior,
    ):
        for candidate, (serial, serial_gradient) in zip(points, expected, strict=True):
            actual = network.draw_network_samples(
                candidate, n_paths, sampling_seed=11, path_batch_size=path_batch_size
            )
            gradient = torch.autograd.grad(actual.square().sum(), candidate)[0]
            torch.testing.assert_close(actual, serial, rtol=1e-9, atol=1e-11)
            torch.testing.assert_close(gradient, serial_gradient, rtol=1e-8, atol=1e-10)

    block_size = 16 if path_batch_size is None else path_batch_size
    assert root_posterior.call_count == 2
    assert child_posterior.call_count == 2 * ((n_paths + block_size - 1) // block_size)
    assert torch.equal(torch.random.get_rng_state(), ambient_state)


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


def test_automatic_network_paths_keep_unsupported_posteriors_serial() -> None:
    """Deterministic node models keep their native serial sampler by default."""
    from botorch.models.deterministic import GenericDeterministicModel
    from botorch.sampling.get_sampler import get_sampler

    root = MultiStepNode(
        name="root", output="y", inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),)
    )
    dag = MultiStepDAG(nodes=(root,), objective=NumericalTarget("y").to_objective())
    node_model = GenericDeterministicModel(lambda x: x)
    model = MultiStepModel.from_node_models(dag, {"root": node_model})
    points = torch.tensor([[[0.25], [0.75]]], dtype=torch.double)
    ambient_state = torch.random.get_rng_state().clone()
    with patch.object(node_model, "posterior", wraps=node_model.posterior) as posterior:
        samples = model.draw_network_samples(points, 5, sampling_seed=11)
    assert posterior.call_count == 5
    network_posterior = model.posterior(points)
    sampler = get_sampler(network_posterior, torch.Size([5]), seed=11)
    torch.testing.assert_close(samples, sampler(network_posterior))
    torch.testing.assert_close(samples, points.expand(5, *points.shape))
    assert torch.equal(torch.random.get_rng_state(), ambient_state)


@pytest.mark.parametrize("network", ["chain"], indirect=True)
@pytest.mark.parametrize("component", ["input-transform", "mean"])
def test_automatic_network_paths_keep_custom_gp_components_serial(
    network: MultiStepModel, component: str
) -> None:
    """Custom GP components may depend on batch axes, which path batching changes."""
    from botorch.models.transforms.input import InputTransform
    from gpytorch.means import Mean

    class _BatchDependentTransform(InputTransform):
        transform_on_train = False
        transform_on_eval = True
        transform_on_fantasize = True

        def transform(self, X: torch.Tensor) -> torch.Tensor:
            return X - 0.1 * X.mean(dim=0, keepdim=True)

    class _BatchDependentMean(Mean):
        def forward(self, X: torch.Tensor) -> torch.Tensor:
            values = X[..., 0]
            return values - 0.1 * values.mean(dim=0, keepdim=True)

    child = network.get_node_model("child")
    if component == "input-transform":
        child.input_transform = _BatchDependentTransform()
    else:
        child.mean_module = _BatchDependentMean()
    network.eval()
    points = torch.tensor(
        [[[0.2, 0.3]], [[0.8, 0.7]]], dtype=torch.double, requires_grad=True
    )
    serial = network.draw_network_samples(
        points, 5, sampling_seed=11, path_batch_size=1
    )
    serial_gradient = torch.autograd.grad(serial.square().sum(), points)[0]
    root = network.get_node_model("root")
    with patch.object(root, "posterior", wraps=root.posterior) as posterior:
        automatic = network.draw_network_samples(points, 5, sampling_seed=11)
    gradient = torch.autograd.grad(automatic.square().sum(), points)[0]

    torch.testing.assert_close(automatic, serial, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(gradient, serial_gradient, rtol=1e-8, atol=1e-10)
    assert posterior.call_count == 5


def test_model_list_network_outputs_sample_independently() -> None:
    """Independent output posteriors must not share the same random base samples."""
    from botorch.models import ModelList, SingleTaskGP
    from botorch.posteriors.posterior_list import PosteriorList

    parameter = NumericalContinuousParameter("x", (0.0, 1.0))
    node = MultiStepNode(
        name="root",
        output=("first", "second"),
        inputs=(parameter,),
    )
    dag = MultiStepDAG(
        nodes=(node,),
        objective=NumericalTarget("first").to_objective(),
        allow_partial_leaf_objective=True,
    )
    train_x = torch.linspace(0.0, 1.0, 4, dtype=torch.double).unsqueeze(-1)
    train_y = torch.sin(4.0 * train_x)
    node_model = ModelList(
        SingleTaskGP(train_x, train_y), SingleTaskGP(train_x, train_y)
    )
    model = MultiStepModel.from_node_models(dag, {"root": node_model})
    points = torch.tensor([[[0.3]]], dtype=torch.double)
    assert isinstance(node_model.posterior(points), PosteriorList)

    samples = model.draw_network_samples(points, 256, sampling_seed=11)

    assert samples.shape == (256, 1, 1, 2)
    first = samples[..., 0].reshape(-1)
    second = samples[..., 1].reshape(-1)
    assert not torch.allclose(first, second)
    first_normalized = (first - first.mean()) / first.std()
    second_normalized = (second - second.mean()) / second.std()
    correlation = torch.corrcoef(torch.stack([first_normalized, second_normalized]))
    assert abs(correlation[0, 1].item()) < 0.5
