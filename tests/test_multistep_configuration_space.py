"""Tests for factorized multi-step configuration layouts."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from baybe.exceptions import IncompatibilityError
from baybe.multistep import MultiStepDAG, MultiStepModel, MultiStepNode
from baybe.multistep.layout import _ConfigurationSpace
from baybe.parameters.categorical import CategoricalParameter, TaskParameter
from baybe.parameters.enum import CategoricalEncoding
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
    _FixedNumericalContinuousParameter,
)
from baybe.searchspace.core import SearchSpace
from baybe.targets.numerical import NumericalTarget


@pytest.fixture(name="mixed_dag")
def fixture_mixed_dag():
    """Create an unsorted mixed-parameter DAG with categorical encoding."""
    node = MultiStepNode(
        name="root",
        output="utility",
        inputs=(
            NumericalContinuousParameter("z_cont", (2.0, 5.0)),
            CategoricalParameter("category", ("b", "a")),
            NumericalDiscreteParameter("d_disc", (0.0, 2.0, 4.0)),
            NumericalContinuousParameter("a_cont", (-1.0, 1.0)),
        ),
    )
    return MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )


def _make_fit_parameters() -> tuple:
    """Mixed parameters covering categorical, numerical discrete, and continuous."""
    return (
        CategoricalParameter(
            "category", ("a", "b", "c"), encoding=CategoricalEncoding.OHE
        ),
        NumericalDiscreteParameter("level", (0.0, 0.5, 1.0)),
        NumericalContinuousParameter("amount", (0.0, 2.0)),
    )


def _make_fit_frame(*, extra: bool = False) -> pd.DataFrame:
    """Experimental rows for the mixed fit-parameter set."""
    frame = pd.DataFrame(
        {
            "category": ["a", "b", "c", "a"],
            "level": [0.0, 0.5, 1.0, 0.0],
            "amount": [0.1, 0.9, 1.5, 2.0],
        }
    )
    return frame.assign(unrelated=[1, 2, 3, 4]) if extra else frame


def test_fit_surface_matches_real_searchspace() -> None:
    """The unified layout exposes the GP fit surface with the same values."""
    parameters = _make_fit_parameters()
    layout = _ConfigurationSpace.from_parameters(parameters)
    space = SearchSpace.from_product(parameters)

    assert layout.comp_rep_columns == space.comp_rep_columns
    assert_frame_equal(layout.scaling_bounds, space.scaling_bounds)
    assert layout.task_idx is None
    assert layout.n_tasks == 1
    assert layout.discrete.parameters == space.discrete.parameters

    frame = _make_fit_frame(extra=True)
    assert_frame_equal(
        layout.transform(frame, allow_extra=True),
        space.transform(frame, allow_extra=True),
    )


def test_fit_constructor_rejects_task_parameters_but_from_dag_does_not() -> None:
    """The strict fit path rejects task parameters; the DAG path stays permissive."""
    task = TaskParameter("task", values=("a", "b"))
    with pytest.raises(IncompatibilityError, match="TaskParameter"):
        _ConfigurationSpace.from_parameters((task,))

    permissive = _ConfigurationSpace(parameters=(task,))
    assert permissive.task_idx == 0
    assert permissive.n_tasks == 2


def test_configuration_space_matches_small_product(mixed_dag):
    """Keep the old product's transform, order, and bounds exactly."""
    layout = _ConfigurationSpace.from_dag(mixed_dag)
    product = SearchSpace.from_product(
        [parameter for node in mixed_dag.nodes for parameter in node.inputs]
    )
    frame = pd.DataFrame(
        {
            "z_cont": [2.5, 4.0],
            "category": ["a", "b"],
            "d_disc": [0.0, 4.0],
            "a_cont": [0.0, -0.5],
        }
    )

    assert layout.parameter_names == tuple(
        parameter.name for node in mixed_dag.nodes for parameter in node.inputs
    )
    assert layout.comp_rep_columns == product.comp_rep_columns
    assert_frame_equal(layout.transform(frame), product.transform(frame))
    assert_frame_equal(layout.bounds, product.comp_rep_bounds)
    layout.validate(frame.iloc[0].to_dict())


def test_sampling_is_factorized_and_seeded(mixed_dag):
    """Sample each owned parameter reproducibly without product enumeration."""
    layout = _ConfigurationSpace.from_dag(mixed_dag)

    first = layout.sample(sampling_seed=31)
    second = layout.sample(sampling_seed=31)

    assert_frame_equal(first, second)
    assert len(first) == 1
    row = first.iloc[0]
    assert -1.0 <= row["a_cont"] <= 1.0
    assert 2.0 <= row["z_cont"] <= 5.0
    assert row["d_disc"] in (0.0, 2.0, 4.0)
    assert row["category"] in ("a", "b")


def test_parameterless_node_and_empty_layout_have_one_sample_row():
    """Keep parameterless nodes and zero-dimensional layouts well-defined."""
    root = MultiStepNode(
        name="root",
        output="intermediate",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    terminal = MultiStepNode(name="terminal", output="utility", parents=(root,))
    dag = MultiStepDAG(
        nodes=(root, terminal), objective=NumericalTarget("utility").to_objective()
    )
    layout = _ConfigurationSpace.from_dag(dag)
    empty_layout = _ConfigurationSpace.from_dag(SimpleNamespace(parameter_by_name={}))

    assert layout.parameter_names == ("x",)
    assert empty_layout.sample(sampling_seed=0).shape == (1, 0)
    assert empty_layout.transform(pd.DataFrame(index=[0])).shape == (1, 0)


def test_transform_accepts_out_of_range_continuous_values():
    """Transform continuous values permissively, matching the legacy layout."""
    layout = _ConfigurationSpace(
        parameters=(NumericalContinuousParameter("x", (0.0, 1.0)),)
    )
    frame = pd.DataFrame({"x": [-0.5, 1.5]})

    transformed = layout.transform(frame)

    assert transformed["x"].tolist() == [-0.5, 1.5]


def test_transform_rejects_duplicate_parameter_columns():
    """Reject ambiguous experimental input columns before encoding."""
    layout = _ConfigurationSpace(
        parameters=(NumericalContinuousParameter("x", (0.0, 1.0)),)
    )
    frame = pd.DataFrame([[0.2, 0.8]], columns=["x", "x"])

    with pytest.raises(IncompatibilityError, match="unique"):
        layout.transform(frame)


def test_network_posterior_avoids_global_product(monkeypatch):
    """Use factorized comp-rep columns for posterior validation and gradients."""
    import torch
    from botorch.models import SingleTaskGP

    parameter = NumericalContinuousParameter("x", (0.0, 1.0))
    node = MultiStepNode(name="root", output="utility", inputs=(parameter,))
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    node_model = SingleTaskGP(
        train_X=torch.tensor([[0.0], [1.0]], dtype=torch.double),
        train_Y=torch.tensor([[0.0], [1.0]], dtype=torch.double),
    )
    model = MultiStepModel.from_node_models(dag, {"root": node_model})
    product_columns = SearchSpace.from_product(node.inputs).comp_rep_columns
    model.__dict__["_full_comp_rep_index"] = {
        column: index for index, column in enumerate(product_columns)
    }
    reference_candidates = torch.tensor([[[0.25]], [[0.75]]], dtype=torch.double)
    reference_candidates.requires_grad_(True)
    reference_posterior = model.posterior(reference_candidates)
    reference_gradient = torch.autograd.grad(
        reference_posterior.mean.sum(), reference_candidates
    )[0]
    del model.__dict__["_full_comp_rep_index"]

    monkeypatch.setattr(
        SearchSpace,
        "from_product",
        lambda *args, **kwargs: pytest.fail("global product was accessed"),
    )
    candidates = torch.tensor([[[0.25]], [[0.75]]], dtype=torch.double)
    candidates.requires_grad_(True)

    posterior = model.posterior(candidates)
    gradient = torch.autograd.grad(posterior.mean.sum(), candidates)[0]

    assert tuple(posterior.mean.shape) == (2, 1, 1)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(posterior.mean, reference_posterior.mean)
    torch.testing.assert_close(posterior.variance, reference_posterior.variance)
    torch.testing.assert_close(gradient, reference_gradient)


def test_network_posterior_supports_fixed_numerical_continuous_parameter():
    """Preserve generic posterior bounds for an existing fixed continuous input."""
    import torch
    from botorch.models import SingleTaskGP

    parameter = _FixedNumericalContinuousParameter(name="x", value=0.5)
    node = MultiStepNode(name="root", output="utility", inputs=(parameter,))
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    with pytest.raises(IncompatibilityError, match="unsupported"):
        dag._configuration_space.validate_numerical_parameters()

    node_model = SingleTaskGP(
        train_X=torch.tensor([[0.5], [0.5]], dtype=torch.double),
        train_Y=torch.tensor(
            [[-0.7071067811865476], [0.7071067811865476]], dtype=torch.double
        ),
        outcome_transform=None,
    )

    model = MultiStepModel.from_node_models(dag, {"root": node_model})
    posterior = model.posterior(torch.tensor([[[0.5]]], dtype=torch.double))

    assert tuple(posterior.mean.shape) == (1, 1, 1)
    assert torch.isfinite(posterior.mean).all()
