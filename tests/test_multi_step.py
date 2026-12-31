"""Tests for multi-step fitting and acquisition."""

from contextlib import nullcontext
from typing import Any
from unittest.mock import patch

import pandas as pd
import polars as pl
import pytest
import torch
from attrs import define, field
from typing_extensions import override

from baybe.acquisition import qEI
from baybe.exceptions import (
    IncompatibleSurrogateError,
    KernelCompositionWarning,
)
from baybe.kernels import RBFKernel
from baybe.objectives.desirability import DesirabilityObjective
from baybe.objectives.pareto import ParetoObjective
from baybe.objectives.single import SingleTargetObjective
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.searchspace import SearchSpace
from baybe.surrogates import (
    GaussianProcessSurrogate,
    MeanPredictionSurrogate,
)
from baybe.surrogates.gaussian_process.presets import GaussianProcessPreset
from baybe.surrogates.multi_step import MultiStepNode, MultiStepSurrogate
from baybe.symmetries import MirrorSymmetry
from baybe.targets.numerical import NumericalTarget
from baybe.utils.dataframe import to_tensor


def test_multi_step_transforms_objective_outputs_only():
    """Transform a modeled target but keep intermediate parent values raw."""
    searchspace = NumericalDiscreteParameter("x", [0, 1, 2]).to_searchspace()
    objective = DesirabilityObjective(
        [NumericalTarget("target_1"), NumericalTarget("target_2")],
        scalarizer="MEAN",
        require_normalization=False,
        as_pre_transformation=True,
    )
    objective_output = objective._modeled_quantity_names[0]
    measurements = pd.DataFrame(
        {
            "x": [0, 1, 2],
            "intermediate": [10.0, 20.0, 30.0],
            "target_1": [2.0, 3.0, 4.0],
            "target_2": [4.0, 5.0, 6.0],
        }
    )
    models = [MeanPredictionSurrogate(), MeanPredictionSurrogate()]
    chain = MultiStepSurrogate(
        [
            MultiStepNode("intermediate", models[0], parameters=("x",)),
            MultiStepNode(
                objective_output,
                models[1],
                parameters=("x",),
                parent_outputs=("intermediate",),
            ),
        ]
    )
    captured = []

    def capture_fit(self, context):
        train_x, train_y = self._make_training_data(
            context.searchspace, context.objective, context.measurements, context.node
        )
        captured.append((train_x.clone(), train_y.clone()))

    with patch.object(MeanPredictionSurrogate, "_fit_multi_step", capture_fit):
        chain.fit(searchspace, objective, measurements)

    torch.testing.assert_close(
        captured[0][1].squeeze(-1),
        torch.tensor([10.0, 20.0, 30.0], dtype=captured[0][1].dtype),
    )
    torch.testing.assert_close(
        captured[1][0],
        torch.tensor(
            [[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]],
            dtype=captured[1][0].dtype,
        ),
    )
    torch.testing.assert_close(
        captured[1][1].squeeze(-1),
        torch.tensor([3.0, 4.0, 5.0], dtype=captured[1][1].dtype),
    )


@pytest.mark.parametrize(
    ("parameters", "parent_outputs", "message"),
    [
        pytest.param((), (), "requires at least one parameter", id="no-inputs"),
        pytest.param(("x", "x"), (), "duplicate parameters", id="duplicate-parameters"),
        pytest.param(
            (), ("parent", "parent"), "duplicate parent outputs", id="duplicate-parents"
        ),
        pytest.param(
            ("target",), (), "own output as an input", id="output-as-parameter"
        ),
        pytest.param((), ("target",), "own output as an input", id="output-as-parent"),
        pytest.param(
            ("x",),
            ("x",),
            "both a parameter and a parent output",
            id="overlapping-inputs",
        ),
    ],
)
def test_multi_step_node_rejects_ambiguous_inputs(parameters, parent_outputs, message):
    """Reject invalid parameter and parent-output combinations at construction."""
    with pytest.raises(ValueError, match=message):
        MultiStepNode(
            "target",
            MeanPredictionSurrogate(),
            parameters=parameters,
            parent_outputs=parent_outputs,
        )


@pytest.mark.parametrize(
    "preset",
    [pytest.param(preset, id=preset.value.lower()) for preset in GaussianProcessPreset],
)
def test_parent_only_gp_rejects_configured_components_before_training(preset):
    """Do not silently ignore configured GP components for parent-only inputs."""
    searchspace = NumericalDiscreteParameter("x", [0, 1]).to_searchspace()
    objective = SingleTargetObjective(NumericalTarget("target"))
    chain = MultiStepSurrogate(
        [
            MultiStepNode("intermediate", MeanPredictionSurrogate(), parameters=("x",)),
            MultiStepNode(
                "target",
                GaussianProcessSurrogate.from_preset(preset),
                parent_outputs=("intermediate",),
            ),
        ]
    )
    with patch.object(MeanPredictionSurrogate, "_fit") as fit:
        with pytest.raises(
            IncompatibleSurrogateError, match="configured GP components"
        ):
            chain.fit(
                searchspace,
                objective,
                pd.DataFrame(
                    {"x": [0, 1], "intermediate": [1.0, 2.0], "target": [2.0, 3.0]}
                ),
            )
    fit.assert_not_called()


@pytest.mark.parametrize(
    "parameters", [pytest.param((), id="parent-only"), pytest.param(("x",), id="mixed")]
)
def test_multi_step_gp_fits(parameters):
    """Fit a GP with measured parent inputs without mocking model optimization."""
    searchspace = NumericalDiscreteParameter("x", [0, 1, 2]).to_searchspace()
    objective = SingleTargetObjective(NumericalTarget("target"))
    model = GaussianProcessSurrogate()
    chain = MultiStepSurrogate(
        [
            MultiStepNode("intermediate", MeanPredictionSurrogate(), parameters=("x",)),
            MultiStepNode(
                "target", model, parameters=parameters, parent_outputs=("intermediate",)
            ),
        ]
    )
    chain.fit(
        searchspace,
        objective,
        pd.DataFrame(
            {"x": [0, 1, 2], "intermediate": [1.0, 2.0, 3.0], "target": [2.0, 4.0, 5.0]}
        ),
    )

    posterior = chain.to_botorch().posterior(torch.tensor([[1.0]], dtype=torch.double))
    samples = posterior.rsample(torch.Size([2]))
    assert samples.shape == (2, 1, 1)
    assert torch.isfinite(samples).all()


@pytest.mark.parametrize(
    "parameters", [pytest.param((), id="parent-only"), pytest.param(("x",), id="mixed")]
)
def test_gp_scales_multiple_parent_dimensions(parameters):
    """Scale each parent dimension and apply the parent kernel to both."""
    from gpytorch.kernels import MaternKernel
    from gpytorch.priors import GammaPrior

    searchspace = NumericalDiscreteParameter("x", [0, 1]).to_searchspace()
    model = GaussianProcessSurrogate()
    chain = MultiStepSurrogate(
        [
            MultiStepNode("a", MeanPredictionSurrogate(), parameters=("x",)),
            MultiStepNode("b", MeanPredictionSurrogate(), parameters=("x",)),
            MultiStepNode(
                "target", model, parameters=parameters, parent_outputs=("a", "b")
            ),
        ]
    )
    measurements = pd.DataFrame(
        {"x": [0, 1], "a": [10.0, 20.0], "b": [100.0, 500.0], "target": [1.0, 2.0]}
    )
    with patch("botorch.fit.fit_gpytorch_mll"):
        chain.fit(
            searchspace, SingleTargetObjective(NumericalTarget("target")), measurements
        )

    gp = model._model
    assert gp is not None
    parent_transform = (
        gp.input_transform["parents"] if parameters else gp.input_transform
    )
    assert parent_transform.learn_coefficients
    if parameters:
        assert not gp.input_transform["searchspace"].learn_coefficients
    gp.input_transform.eval()
    scaled = gp.input_transform(gp.train_inputs[0])
    torch.testing.assert_close(scaled[:, -2:], scaled.new_tensor([[0, 0], [1, 1]]))
    outside = gp.train_inputs[0][1:].clone()
    outside[:, -2:] = outside.new_tensor([30, 900])
    scaled_outside = gp.input_transform(outside)
    torch.testing.assert_close(scaled_outside[:, -2:], scaled.new_tensor([[2, 2]]))
    parent_kernel = gp.covar_module.kernels[-1] if parameters else gp.covar_module
    assert parent_kernel.ard_num_dims == 2
    if parameters:
        assert parent_kernel.active_dims.tolist() == [1, 2]
    else:
        assert parent_kernel.active_dims.tolist() == [0, 1]
    from baybe.surrogates.gaussian_process.presets.baybe import BayBEKernelFactory

    reference_space = SearchSpace.from_product(
        [NumericalContinuousParameter(name, (0.0, 1.0)) for name in ("x", "y")]
    )
    reference = BayBEKernelFactory()(
        reference_space,
        SingleTargetObjective(NumericalTarget("target")),
        measurements,
    )
    assert isinstance(parent_kernel, MaternKernel)
    assert isinstance(parent_kernel.lengthscale_prior, GammaPrior)
    assert parent_kernel.lengthscale_prior.rate.item() == pytest.approx(
        reference.lengthscale_prior.rate.item()
    )


@pytest.mark.parametrize(
    "parameters", [pytest.param((), id="parent-only"), pytest.param(("x",), id="mixed")]
)
def test_gp_does_not_normalize_nearly_constant_parent_inputs(parameters):
    """Do not stretch nearly identical parent values across the unit interval."""
    searchspace = NumericalDiscreteParameter("x", [0, 1]).to_searchspace()
    model = GaussianProcessSurrogate()
    chain = MultiStepSurrogate(
        [
            MultiStepNode("intermediate", MeanPredictionSurrogate(), parameters=("x",)),
            MultiStepNode(
                "target", model, parameters=parameters, parent_outputs=("intermediate",)
            ),
        ]
    )
    parents = [1.0, 1.0 + 1e-10]
    chain.fit(
        searchspace,
        SingleTargetObjective(NumericalTarget("target")),
        pd.DataFrame({"x": [0, 1], "intermediate": parents, "target": [1.0, 2.0]}),
    )

    assert model._model is not None
    inputs = model._model.train_inputs[0]
    expected = inputs.new_tensor(parents)
    assert expected[0] != expected[1]
    transform = model._model.input_transform.eval()
    torch.testing.assert_close(transform(inputs)[:, -1], expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "inputs",
    [
        pytest.param("parents", id="parent-only"),
        pytest.param("mixed", id="parent-and-searchspace"),
        pytest.param("searchspace", id="searchspace-only"),
    ],
)
def test_multi_step_gp_with_raw_gpytorch_kernel(inputs):
    """Use a raw kernel for search-space inputs and reject parent-only usage."""
    from gpytorch.kernels import MaternKernel
    from gpytorch.kernels import RBFKernel as GPyTorchRBFKernel

    searchspace = NumericalContinuousParameter("x", (0.0, 1.0)).to_searchspace()
    objective = SingleTargetObjective(NumericalTarget("target"))
    measurements = pd.DataFrame(
        {"x": [0.0, 0.5, 1.0], "a": [1.0, 2.0, 3.0], "target": [1.0, 3.0, 2.0]}
    )
    kernel = GPyTorchRBFKernel()
    model = GaussianProcessSurrogate(kernel_or_factory=kernel)
    nodes = []
    if inputs != "searchspace":
        nodes.append(MultiStepNode("a", MeanPredictionSurrogate(), parameters=("x",)))
    nodes.append(
        MultiStepNode(
            "target",
            model,
            parameters=("x",) if inputs != "parents" else (),
            parent_outputs=("a",) if inputs != "searchspace" else (),
        )
    )
    chain = MultiStepSurrogate(nodes)

    if inputs == "parents":
        with (
            patch.object(MeanPredictionSurrogate, "_fit") as fit,
            pytest.raises(IncompatibleSurrogateError, match="configured GP components"),
        ):
            chain.fit(searchspace, objective, measurements)
        fit.assert_not_called()
        return

    with (
        pytest.warns(KernelCompositionWarning, match="separate BayBE default kernel")
        if inputs == "mixed"
        else nullcontext()
    ):
        chain.fit(searchspace, objective, measurements)

    assert model._model is not None
    if inputs == "searchspace":
        ordinary = GaussianProcessSurrogate(kernel_or_factory=GPyTorchRBFKernel())
        ordinary.fit(searchspace, objective, measurements)
        candidates = torch.tensor([[0.25], [0.75]], dtype=torch.double)
        actual = model.to_botorch().posterior(candidates)
        expected = ordinary.to_botorch().posterior(candidates)
        torch.testing.assert_close(actual.mean, expected.mean)
        torch.testing.assert_close(actual.variance, expected.variance)
    else:
        parameter_kernel, parent_kernel = model._model.covar_module.kernels
        assert isinstance(parameter_kernel, GPyTorchRBFKernel)
        assert parameter_kernel.active_dims.tolist() == [0]
        assert isinstance(parent_kernel, MaternKernel)
        assert parent_kernel.active_dims.tolist() == [1]
        assert kernel.active_dims is None
        points = torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]], dtype=torch.double)
        covariance = model._model.covar_module(points).to_dense()
        assert covariance[0, 1] < covariance[0, 0]
        assert covariance[0, 2] < covariance[0, 0]


def test_invalid_later_node_fails_before_fitting_earlier_nodes():
    """Validate every node before triggering any potentially expensive fit."""
    searchspace = NumericalDiscreteParameter("x", [0, 1]).to_searchspace()
    objective = SingleTargetObjective(NumericalTarget("target"))
    measurements = pd.DataFrame(
        {"x": [0, 1], "intermediate": [1.0, 2.0], "target": [3.0, 4.0]}
    )
    chain = MultiStepSurrogate(
        [
            MultiStepNode("intermediate", MeanPredictionSurrogate(), parameters=("x",)),
            MultiStepNode(
                "target",
                MeanPredictionSurrogate(),
                parameters=("unknown",),
                parent_outputs=("intermediate",),
            ),
        ]
    )

    with (
        patch.object(MeanPredictionSurrogate, "_fit_multi_step") as fit,
        patch.object(
            SearchSpace, "from_product", wraps=SearchSpace.from_product
        ) as make,
    ):
        with pytest.raises(ValueError, match=r"has no parameters named \['unknown'\]"):
            chain.fit(searchspace, objective, measurements)

    fit.assert_not_called()
    make.assert_not_called()


@pytest.mark.parametrize(
    ("missing_column", "node_output"),
    [
        pytest.param("intermediate", "intermediate", id="intermediate"),
        pytest.param("target", "target", id="target"),
    ],
)
def test_missing_measurement_column_fails_before_fitting(missing_column, node_output):
    """Reject missing node measurements before training any node."""
    chain = MultiStepSurrogate(
        [
            MultiStepNode("intermediate", MeanPredictionSurrogate(), parameters=("x",)),
            MultiStepNode(
                "target", MeanPredictionSurrogate(), parent_outputs=("intermediate",)
            ),
        ]
    )
    measurements = pd.DataFrame(
        {"x": [0, 1], "intermediate": [1.0, 2.0], "target": [3.0, 4.0]}
    ).drop(columns=missing_column)

    with (
        patch.object(MeanPredictionSurrogate, "_fit") as fit,
        pytest.raises(
            ValueError,
            match=(
                f"Node '{node_output}'.*unknown measurement columns.*{missing_column}"
            ),
        ),
    ):
        chain.fit(
            NumericalDiscreteParameter("x", [0, 1]).to_searchspace(),
            NumericalTarget("target").to_objective(),
            measurements,
        )
    fit.assert_not_called()


@pytest.mark.parametrize(
    ("outputs", "parents"),
    [
        pytest.param(("a",), ((),), id="single-node"),
        pytest.param(
            ("root", "middle", "target"),
            ((), ("root",), ("middle",)),
            id="chain",
        ),
        pytest.param(
            ("root", "left", "right"),
            ((), ("root",), ("root",)),
            id="branch-multiple-outputs",
        ),
        pytest.param(
            ("left", "right", "target"),
            ((), (), ("left", "right")),
            id="multiple-inputs-merge",
        ),
        pytest.param(
            ("root", "target", "independent"),
            ((), ("root",), ()),
            id="independent-node",
        ),
        pytest.param(
            ("target", "right", "left", "root"),
            (("left", "right"), ("root",), ("root",), ()),
            id="diamond",
        ),
        pytest.param(
            ("a", "b", "c", "d", "e", "f", "g"),
            ((), ("a",), ("b",), (), ("d",), ("e",), ("c", "f")),
            id="parallel-chains",
        ),
    ],
)
@pytest.mark.parametrize("reverse", [False, True], ids=["ordered", "reversed"])
def test_multi_step_topological_order(outputs, parents, reverse):
    """Sort arbitrary node orders so that parents precede their children."""
    nodes = tuple(
        MultiStepNode(
            name,
            MeanPredictionSurrogate(),
            parameters=("x",) if not p else (),
            parent_outputs=p,
        )
        for name, p in zip(outputs, parents)
    )
    if reverse:
        nodes = nodes[::-1]
    chain = MultiStepSurrogate(nodes)

    assert chain.nodes == nodes
    ordered = chain.topological_nodes
    assert len(ordered) == len(nodes)
    assert {node.output for node in ordered} == set(outputs)
    indices = {node.output: i for i, node in enumerate(ordered)}
    assert all(
        indices[parent] < indices[node.output]
        for node in ordered
        for parent in node.parent_outputs
    )


@pytest.mark.parametrize(
    ("outputs", "parents", "message"),
    [
        pytest.param(("a",), (("missing",),), "unknown parent outputs", id="unknown"),
        pytest.param(("a", "b"), (("b",), ("a",)), "cycle", id="two-node-cycle"),
        pytest.param(
            ("root", "a", "b", "c"),
            ((), ("root", "c"), ("a",), ("b",)),
            "cycle",
            id="connected-cycle",
        ),
        pytest.param(
            ("root", "a", "b", "c"),
            ((), ("b",), ("c",), ("a",)),
            "cycle",
            id="disconnected-cycle",
        ),
        pytest.param(("a", "a"), ((), ()), "modeled more than once", id="duplicate"),
    ],
)
def test_multi_step_rejects_invalid_graph(outputs, parents, message):
    """Reject missing parents, cycles, and duplicate outputs at construction."""
    nodes = [
        MultiStepNode(
            name, MeanPredictionSurrogate(), parameters=("x",), parent_outputs=p
        )
        for name, p in zip(outputs, parents)
    ]
    with pytest.raises(ValueError, match=message):
        MultiStepSurrogate(nodes)


def test_multi_step_rejects_empty_graph():
    """A multi-step surrogate must contain at least one node."""
    with pytest.raises(ValueError, match="nodes.*>= 1"):
        MultiStepSurrogate([])


@pytest.mark.parametrize("backend", [pd, pl], ids=["pandas", "polars"])
def test_multi_step_fits_each_node_with_its_complete_measurements(backend):
    """Select complete rows per node, independently of unrelated missing values."""
    data = pd.DataFrame(
        {
            "x": [0, 1, 2, 3],
            "a": [1.0, 2.0, 3.0, float("nan")],
            "b": [2.0, float("nan"), 6.0, 8.0],
            "target": [10.0, 1000.0, 30.0, 50.0],
            "unused": [float("nan")] * 4,
        }
    )
    chain = MultiStepSurrogate(
        [
            MultiStepNode("a", MeanPredictionSurrogate(), parameters=("x",)),
            MultiStepNode("b", MeanPredictionSurrogate(), parent_outputs=("a",)),
            MultiStepNode("target", MeanPredictionSurrogate(), parent_outputs=("b",)),
        ]
    )
    with patch.object(
        MeanPredictionSurrogate,
        "_fit_multi_step",
        autospec=True,
        side_effect=MeanPredictionSurrogate._fit_multi_step,
    ) as fit:
        chain.fit(
            NumericalDiscreteParameter("x", [0, 1, 2, 3]).to_searchspace(),
            NumericalTarget("target").to_objective(),
            backend.DataFrame(data),
        )

    training_data = {
        call.args[1].node.output: call.args[1]
        .measurements.to_pandas()
        .reset_index(drop=True)
        for call in fit.call_args_list
    }
    expected_training_data = {
        "a": pd.DataFrame({"x": [0, 1, 2], "a": [1.0, 2.0, 3.0]}),
        "b": pd.DataFrame({"a": [1.0, 3.0], "b": [2.0, 6.0]}),
        "target": pd.DataFrame({"b": [2.0, 6.0, 8.0], "target": [10.0, 30.0, 50.0]}),
    }
    assert training_data.keys() == expected_training_data.keys()
    for output, expected in expected_training_data.items():
        pd.testing.assert_frame_equal(training_data[output], expected)

    for node, expected in zip(chain.nodes, (2.0, 4.0, 30.0)):
        posterior = node.surrogate.to_botorch().posterior(
            torch.zeros(1, 1, dtype=torch.double)
        )
        torch.testing.assert_close(
            posterior.mean, torch.tensor([[expected]], dtype=torch.double)
        )


def test_multi_step_fits_are_cached_and_keep_only_required_columns():
    """Reuse identical node fits and discard unrelated measurement columns."""
    searchspace = NumericalDiscreteParameter("x", [0, 1]).to_searchspace()
    objective = SingleTargetObjective(NumericalTarget("target"))
    measurements = pd.DataFrame(
        {
            "x": [0, 1],
            "intermediate": [10.0, 20.0],
            "target": [1.0, 2.0],
            "unused": [99.0, 98.0],
        }
    )
    first = MeanPredictionSurrogate()
    second = MeanPredictionSurrogate()
    chain = MultiStepSurrogate(
        [
            MultiStepNode("intermediate", first, parameters=("x",)),
            MultiStepNode(
                "target",
                second,
                parameters=("x",),
                parent_outputs=("intermediate",),
            ),
        ]
    )

    with patch.object(MeanPredictionSurrogate, "_fit") as fit:
        chain.fit(searchspace, objective, measurements)
        chain.fit(searchspace, objective, measurements)
        assert fit.call_count == 2

        changed = measurements.assign(intermediate=[11.0, 21.0])
        chain.fit(searchspace, objective, changed)
        assert fit.call_count == 4

    assert first._measurements is not None
    assert second._measurements is not None
    assert "unused" not in first._measurements.columns
    assert "unused" not in second._measurements.columns


def test_multi_step_single_target_nodes_support_multi_output_objectives():
    """Treat each multi-step node as its own scalar model."""
    searchspace = NumericalDiscreteParameter("x", [0, 1]).to_searchspace()
    objective = ParetoObjective([NumericalTarget("first"), NumericalTarget("second")])
    measurements = pd.DataFrame(
        {"x": [0, 1], "first": [1.0, 2.0], "second": [3.0, 4.0]}
    )
    model = MeanPredictionSurrogate()
    chain = MultiStepSurrogate([MultiStepNode("first", model, parameters=("x",))])

    chain.fit(searchspace, objective, measurements)

    with patch.object(MeanPredictionSurrogate, "to_botorch") as to_botorch:
        with pytest.raises(IncompatibleSurrogateError, match="objective quantities"):
            chain.to_botorch()
        to_botorch.assert_not_called()
    assert model._objective is None
    with pytest.raises(RuntimeError, match="fitted to a specific context"):
        _ = model.to_botorch().num_outputs


def test_multi_step_botorch_model_projects_full_inputs_to_each_node():
    """Project search-space inputs and sampled parent outputs to each node."""
    from botorch.sampling.get_sampler import get_sampler

    @define
    class InputRecordingSurrogate(MeanPredictionSurrogate):
        """Record the transformed node inputs used for posterior evaluation."""

        _seen_inputs: torch.Tensor | None = field(init=False, default=None, eq=False)

        @override
        def _posterior(self, candidates_comp_scaled: torch.Tensor, /) -> Any:
            self._seen_inputs = candidates_comp_scaled.clone()
            return super()._posterior(candidates_comp_scaled)

    searchspace = SearchSpace.from_product(
        [
            NumericalDiscreteParameter("d", [0, 1]),
            NumericalContinuousParameter("x", (0.0, 1.0)),
            NumericalContinuousParameter("z", (1.0, 3.0)),
            NumericalContinuousParameter("unused", (0.0, 1.0)),
        ]
    )
    objective = SingleTargetObjective(NumericalTarget("target"))
    first = InputRecordingSurrogate()
    second = InputRecordingSurrogate()
    third = InputRecordingSurrogate()
    chain = MultiStepSurrogate(
        [
            MultiStepNode("intermediate", first, parameters=("z", "d")),
            MultiStepNode(
                "other", second, parameters=("x",), parent_outputs=("intermediate",)
            ),
            MultiStepNode(
                "target",
                third,
                parameters=("x",),
                parent_outputs=("other", "intermediate"),
            ),
        ]
    )
    chain.fit(
        searchspace,
        objective,
        pd.DataFrame(
            {
                "x": [0.0, 1.0],
                "d": [0, 1],
                "z": [1.0, 3.0],
                "unused": [0.1, 0.9],
                "intermediate": [10.0, 20.0],
                "other": [30.0, 40.0],
                "target": [100.0, 200.0],
            }
        ),
    )

    model = chain.to_botorch()
    assert not hasattr(chain.nodes[0], "to_botorch")
    assert model.num_outputs == 1
    full_inputs = to_tensor(
        searchspace.transform(
            pd.DataFrame({"d": [1], "x": [0.25], "z": [2.5], "unused": [0.5]})
        )
    )
    posterior = model.posterior(full_inputs)

    sampler = get_sampler(posterior, sample_shape=torch.Size([1]), seed=1)
    assert sampler(posterior).shape == (1, 1, 1)
    with pytest.raises(ValueError, match="input dimensions"):
        model.posterior(full_inputs[..., :-1])
    assert first._seen_inputs is not None
    assert second._seen_inputs is not None
    assert third._seen_inputs is not None
    torch.testing.assert_close(
        first._seen_inputs, torch.tensor([[[1.0, 0.75]]], dtype=full_inputs.dtype)
    )
    assert second._seen_inputs.shape == (1, 1, 2)
    assert third._seen_inputs.shape == (1, 1, 3)
    assert second._seen_inputs[..., 0].item() == pytest.approx(0.25)
    assert third._seen_inputs[..., 0].item() == pytest.approx(0.25)
    torch.testing.assert_close(second._seen_inputs[..., 1], third._seen_inputs[..., 2])


def test_overrides_and_symmetries_exclude_parent_dimensions():
    """Keep overrides and symmetries bound to search-space inputs."""
    searchspace = NumericalContinuousParameter(
        "x", (0.0, 1.0), override_kernel=RBFKernel()
    ).to_searchspace()
    objective = SingleTargetObjective(NumericalTarget("target"))
    model = GaussianProcessSurrogate(symmetries=(MirrorSymmetry("x", 0.5),))
    chain = MultiStepSurrogate(
        [
            MultiStepNode(
                "intermediate", GaussianProcessSurrogate(), parameters=("x",)
            ),
            MultiStepNode(
                "target", model, parameters=("x",), parent_outputs=("intermediate",)
            ),
        ]
    )
    measurements = pd.DataFrame(
        {"x": [0.0, 1.0], "intermediate": [10.0, 20.0], "target": [1.0, 2.0]}
    )
    with (
        patch("botorch.fit.fit_gpytorch_mll"),
        pytest.warns(KernelCompositionWarning, match="separate BayBE default kernel"),
    ):
        chain.fit(searchspace, objective, measurements)

    gp = model._model
    assert gp is not None
    kernel = gp.covar_module
    assert type(kernel.kernels[0]).__name__ == "MirrorInvariantKernel"
    points = torch.tensor([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8]], dtype=torch.double)
    covariance = kernel(points).to_dense()
    torch.testing.assert_close(covariance[0, 0], covariance[0, 1])
    assert covariance[0, 2] < covariance[0, 0]


def test_multi_step_sampling_and_qei():
    """Match multi-step samples and qEI against the individual GP posteriors."""
    from botorch.sampling.get_sampler import get_sampler
    from botorch.sampling.normal import SobolQMCNormalSampler

    searchspace = NumericalContinuousParameter("x", (0.0, 1.0)).to_searchspace()
    objective = SingleTargetObjective(NumericalTarget("target"))
    measurements = pd.DataFrame(
        {
            "x": [0.0, 0.3, 0.7, 1.0],
            "a": [0.0, 0.8, -0.2, 0.6],
            "b": [0.0, 0.1, 0.7, 1.1],
            "target": [0.1, 0.8, 0.35, 0.6],
        }
    )
    root, middle, child = (GaussianProcessSurrogate() for _ in range(3))
    chain = MultiStepSurrogate(
        [
            MultiStepNode("a", root, parameters=("x",)),
            MultiStepNode("b", middle, parameters=("x",), parent_outputs=("a",)),
            MultiStepNode(
                "target", child, parameters=("x",), parent_outputs=("a", "b")
            ),
        ]
    )
    chain.fit(searchspace, objective, measurements)

    def reference_samples(points, base_samples):
        """Sample each GP explicitly, passing the sampled parents to its children."""
        batch_size, q, _ = points.shape
        base_samples = base_samples.expand(-1, batch_size, -1, -1)
        sample_shape = torch.Size([base_samples.shape[0]])
        a_posterior = root.to_botorch().posterior(points)
        a = a_posterior.rsample_from_base_samples(sample_shape, base_samples[..., 0])
        x = points.expand(a.shape)
        b_inputs = torch.cat([x, a], dim=-1).reshape(-1, q, 2)
        b_posterior = middle.to_botorch().posterior(b_inputs)
        b = b_posterior.rsample_from_base_samples(
            torch.Size(), base_samples[..., 1].reshape(-1, q)
        ).reshape(a.shape)
        target_inputs = torch.cat([x, a, b], dim=-1).reshape(-1, q, 3)
        target_posterior = child.to_botorch().posterior(target_inputs)
        return target_posterior.rsample_from_base_samples(
            torch.Size(), base_samples[..., 2].reshape(-1, q)
        ).reshape(a.shape)

    acquisition = qEI().to_botorch(chain, searchspace, objective, measurements)
    acquisition.sampler = SobolQMCNormalSampler(sample_shape=torch.Size([256]), seed=1)
    candidates = torch.tensor(
        [[[0.2], [0.8]], [[0.2], [0.8]]], dtype=torch.double, requires_grad=True
    )
    value = acquisition(candidates)
    samples = acquisition.get_posterior_samples(acquisition.model.posterior(candidates))
    assert samples.shape == torch.Size([256, 2, 2, 1])
    base_samples = acquisition.sampler.base_samples
    assert base_samples is not None
    expected = reference_samples(candidates, base_samples)
    torch.testing.assert_close(samples, expected)
    torch.testing.assert_close(samples[:, 0], samples[:, 1])
    assert samples.std() > 0

    training_inputs = to_tensor(
        searchspace.transform(measurements, allow_extra=True)
    ).unsqueeze(-2)
    training_posterior = chain.to_botorch().posterior(training_inputs)
    training_sampler = get_sampler(training_posterior, torch.Size([512]), seed=0)
    training_samples = training_sampler(training_posterior)
    assert training_sampler.base_samples is not None
    expected_training_samples = reference_samples(
        training_inputs, training_sampler.base_samples
    )
    torch.testing.assert_close(training_samples, expected_training_samples)
    baseline = expected_training_samples.mean(dim=0).max()
    torch.testing.assert_close(
        acquisition.best_f.to(baseline), baseline, rtol=1e-6, atol=1e-7
    )
    improvement = (expected.squeeze(-1) - acquisition.best_f).clamp_min(0)
    expected_value = improvement.max(dim=-1).values.mean(dim=0)
    torch.testing.assert_close(value, expected_value)
    torch.testing.assert_close(value[0], value[1])
    assert (value > 0).all()
    expected_gradient = torch.autograd.grad(
        expected_value.sum(), candidates, retain_graph=True
    )[0]
    gradient = torch.autograd.grad(value.sum(), candidates)[0]
    torch.testing.assert_close(gradient, expected_gradient)
    assert torch.isfinite(gradient).all()


def test_multi_step_unordered_nodes_return_outputs_in_objective_order():
    """Keep output ordering separate from topological node ordering."""
    chain = MultiStepSurrogate(
        [
            MultiStepNode(
                "second", MeanPredictionSurrogate(), parent_outputs=("root",)
            ),
            MultiStepNode("first", MeanPredictionSurrogate(), parent_outputs=("root",)),
            MultiStepNode("root", MeanPredictionSurrogate(), parameters=("x",)),
        ]
    )
    chain.fit(
        NumericalDiscreteParameter("x", [0, 1]).to_searchspace(),
        ParetoObjective([NumericalTarget("first"), NumericalTarget("second")]),
        pd.DataFrame(
            {
                "x": [0, 1],
                "root": [1.0, 2.0],
                "first": [10.0, 10.0],
                "second": [100.0, 100.0],
            }
        ),
    )
    posterior = chain.to_botorch().posterior(torch.tensor([[0.5]], dtype=torch.double))
    torch.testing.assert_close(
        posterior.mean,
        torch.tensor([[10.0, 100.0]], dtype=torch.double),
        atol=0.1,
        rtol=0,
    )
