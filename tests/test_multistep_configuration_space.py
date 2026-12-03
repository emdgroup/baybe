"""Tests for factorized multi-step configuration layouts."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from baybe.exceptions import IncompatibilityError
from baybe.multistep import MultiStepDAG, MultiStepModel, MultiStepNode
from baybe.multistep.layout import _ConfigurationSpace
from baybe.multistep.layout.configuration import _ConfigurationCodeSpace
from baybe.objectives.pareto import ParetoObjective
from baybe.parameters.categorical import CategoricalParameter, TaskParameter
from baybe.parameters.custom import CustomDiscreteParameter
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


def test_fit_and_optimization_support_custom_discrete_parameters() -> None:
    """Fit custom vectors as features and optimize their labels as categories."""
    import torch

    parameter = CustomDiscreteParameter(
        name="representation",
        data=pd.DataFrame(
            {"x": [0.0, 1.0, 0.4], "y": [1.0, 0.0, 0.6]},
            index=["mol-a", "mol-b", "mol-c"],
        ),
        decorrelate=False,
        active_values=("mol-a", "mol-c"),
    )
    layout = _ConfigurationSpace.from_parameters((parameter,))

    frame = pd.DataFrame({"representation": ["mol-c", "mol-a"]})
    code_space = _ConfigurationCodeSpace.from_layout(layout)
    decoded = code_space.decode(torch.tensor([[0.0], [1.0]], dtype=torch.double))
    expected = parameter.comp_df.loc[list(parameter.active_values)].to_numpy(copy=True)

    layout.validate_optimization_parameters()
    assert layout.comp_rep_columns == parameter.comp_rep_columns
    assert_frame_equal(
        layout.transform(frame), parameter.transform(frame["representation"])
    )
    assert code_space.cat_dims == {0: (0.0, 1.0)}
    assert code_space.discrete_dims == {}
    torch.testing.assert_close(decoded, torch.as_tensor(expected))


def test_feature_projection_keeps_parent_and_local_rows() -> None:
    """Project model dimensions without changing shared candidate identity."""
    from baybe.multistep.data import _make_local_fit_context

    parameter = CustomDiscreteParameter(
        name="candidate",
        data=pd.DataFrame(
            {"tga": [0.0, 0.0, 1.0], "dsc": [10.0, 20.0, 30.0]},
            index=["candidate-a", "candidate-b", "candidate-c"],
        ),
        decorrelate=False,
    )
    parent = MultiStepNode(name="tga1", output="tga_1pct", inputs=(parameter,))
    child = MultiStepNode(
        name="tga50",
        output="tga_50pct",
        inputs=(parameter,),
        parents=(parent,),
        model_feature_columns=("candidate_tga",),
    )
    dag = MultiStepDAG(
        nodes=(parent, child),
        objective=NumericalTarget("tga_50pct").to_objective(),
    )
    inputs = pd.DataFrame(
        {
            "candidate": ["candidate-a", "candidate-b", "candidate-c"],
            "tga_1pct": [120.0, 150.0, 180.0],
        }
    )

    layout = _make_local_fit_context(dag.context, child, inputs)
    transformed = layout.transform(inputs)

    assert layout.comp_rep_columns == ("candidate_tga", "tga_1pct")
    assert transformed.to_numpy().tolist() == [
        [0.0, 120.0],
        [0.0, 150.0],
        [1.0, 180.0],
    ]
    assert layout.bounds.to_numpy().tolist() == [[0.0, 120.0], [1.0, 180.0]]
    restored = MultiStepDAG.from_json(dag.to_json())
    assert restored.node_by_name["tga50"].model_feature_columns == ("candidate_tga",)


def test_node_feature_projection_rejects_columns_not_owned_by_the_node() -> None:
    """Reject a projection that cannot be resolved against node parameters."""
    parameter = CustomDiscreteParameter(
        name="candidate",
        data=pd.DataFrame(
            {"x": [0.0, 1.0], "y": [1.0, 0.0]},
            index=["candidate-a", "candidate-b"],
        ),
        decorrelate=False,
    )
    node = MultiStepNode(
        name="root",
        output="utility",
        inputs=(parameter,),
        model_feature_columns=("candidate_missing",),
    )

    with pytest.raises(IncompatibilityError, match="not generated by its own inputs"):
        MultiStepDAG(nodes=(node,), objective=NumericalTarget("utility").to_objective())


def test_node_feature_projection_reaches_regression_and_feasibility_models() -> None:
    """Fit each node on its selected dimensions and reuse them for feasibility."""
    from baybe.multistep import FeasibilityCondition, MultiStepData, NodeMeasurement

    labels = [f"candidate-{index}" for index in range(8)]
    parameter = CustomDiscreteParameter(
        name="candidate",
        data=pd.DataFrame(
            {
                "tga": [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
                "dsc": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                "identity_guard": [float(index) for index in range(8)],
            },
            index=labels,
        ),
        decorrelate=False,
    )
    tga = MultiStepNode(
        name="tga",
        output="tga_y",
        inputs=(parameter,),
        model_feature_columns=("candidate_tga",),
        feasibility_conditions=(FeasibilityCondition("tga_y", ">=", 1.0),),
    )
    dsc = MultiStepNode(
        name="dsc",
        output="dsc_y",
        inputs=(parameter,),
        model_feature_columns=("candidate_dsc",),
    )
    dag = MultiStepDAG(
        nodes=(tga, dsc),
        objective=ParetoObjective((NumericalTarget("tga_y"), NumericalTarget("dsc_y"))),
    )
    tga_outputs = [0.1, 0.4, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2]
    dsc_outputs = [2.2, 1.9, 1.6, 1.3, 1.0, 0.7, 0.4, 0.1]
    data = MultiStepData.empty().add(
        *(
            measurement
            for label, tga_output, dsc_output in zip(
                labels, tga_outputs, dsc_outputs, strict=True
            )
            for measurement in (
                NodeMeasurement(
                    node="tga", inputs={"candidate": label}, output=tga_output
                ),
                NodeMeasurement(
                    node="dsc", inputs={"candidate": label}, output=dsc_output
                ),
            )
        )
    )
    node_frames = {
        node.name: data.node_training_data(dag, node.name) for node in dag.nodes
    }
    feasibility_frames = {"tga": data.node_feasibility_training_data(dag, "tga")}
    model = MultiStepModel(dag=dag, num_network_samples=4, sampling_seed=3)

    model.fit_node_data(node_frames, feasibility_frames=feasibility_frames)

    assert model.get_node_model_columns("tga") == ("candidate_tga",)
    assert model.get_node_model_columns("dsc") == ("candidate_dsc",)
    classifier = model._feasibility_models["tga"]
    assert classifier._searchspace.comp_rep_columns[0] == "candidate_tga"
    assert len(classifier._searchspace.comp_rep_columns) == 2
    probability = model.predict_feasibility("tga", pd.DataFrame({"candidate": labels}))
    assert probability.between(0.0, 1.0).all()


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


def test_identical_parameter_names_share_one_dag_dimension() -> None:
    """Equivalent root inputs share a global dimension but remain node-local."""
    first_parameter = CategoricalParameter("shared", ("a", "b"))
    second_parameter = CategoricalParameter("shared", ("a", "b"))
    first = MultiStepNode(name="first", output="first_out", inputs=(first_parameter,))
    second = MultiStepNode(
        name="second", output="second_out", inputs=(second_parameter,)
    )
    dag = MultiStepDAG(
        nodes=(second, first),
        objective=ParetoObjective(
            targets=(NumericalTarget("second_out"), NumericalTarget("first_out"))
        ),
    )

    layout = _ConfigurationSpace.from_dag(dag)
    assert tuple(dag.parameter_by_name) == ("shared",)
    assert dag.parameter_by_name["shared"] is second_parameter
    assert layout.parameters == (second_parameter,)
    assert layout.parameter_names == ("shared",)
    assert layout.comp_rep_columns == ("shared_a", "shared_b")
    assert second.inputs == (second_parameter,)
    assert first.inputs == (first_parameter,)
    assert second._own_parameter_layout.parameters == (second_parameter,)
    assert first._own_parameter_layout.parameters == (first_parameter,)

    transformed = layout.transform(pd.DataFrame({"shared": ["a", "b"]}))
    assert transformed.columns.tolist() == ["shared_a", "shared_b"]
    assert transformed.to_numpy().tolist() == [[1.0, 0.0], [0.0, 1.0]]

    restored = MultiStepDAG.from_json(dag.to_json())
    assert tuple(restored.parameter_by_name) == ("shared",)
    assert restored._configuration_space.comp_rep_columns == (
        "shared_a",
        "shared_b",
    )


@pytest.mark.parametrize(
    "second_parameter",
    [
        pytest.param(CategoricalParameter("shared", ("a", "c")), id="different-values"),
        pytest.param(
            CategoricalParameter(
                "shared", ("a", "b"), encoding=CategoricalEncoding.INT
            ),
            id="different-encoding",
        ),
        pytest.param(
            NumericalContinuousParameter("shared", (0.0, 1.0)),
            id="different-type",
        ),
    ],
)
def test_incompatible_repeated_parameters_report_name_and_nodes(
    second_parameter: CategoricalParameter | NumericalContinuousParameter,
) -> None:
    """Do not merge same-name definitions that differ in values or semantics."""
    first = MultiStepNode(
        name="first",
        output="first_out",
        inputs=(CategoricalParameter("shared", ("a", "b")),),
    )
    second = MultiStepNode(
        name="second", output="second_out", inputs=(second_parameter,)
    )

    with pytest.raises(IncompatibilityError, match="Parameter 'shared'.*first.*second"):
        MultiStepDAG(
            nodes=(first, second),
            objective=ParetoObjective(
                targets=(NumericalTarget("first_out"), NumericalTarget("second_out"))
            ),
        )


def test_continuous_parameter_bounds_must_match_exactly() -> None:
    """Do not use Interval's approximate equality to merge parameter bounds."""
    first = MultiStepNode(
        name="first",
        output="first_out",
        inputs=(NumericalContinuousParameter("shared", (0.0, 1.0)),),
    )
    second = MultiStepNode(
        name="second",
        output="second_out",
        inputs=(NumericalContinuousParameter("shared", (0.0, 1.0 + 1e-9)),),
    )

    with pytest.raises(IncompatibilityError, match="Parameter 'shared'.*first.*second"):
        MultiStepDAG(
            nodes=(first, second),
            objective=ParetoObjective(
                targets=(NumericalTarget("first_out"), NumericalTarget("second_out"))
            ),
        )


def test_unique_parameter_order_remains_node_and_input_ordered() -> None:
    """Unique names keep established experimental and computational ordering."""
    continuous = NumericalContinuousParameter("amount", (0.0, 1.0))
    categorical = CategoricalParameter("category", ("a", "b"))
    first = MultiStepNode(name="first", output="first_out", inputs=(continuous,))
    second = MultiStepNode(name="second", output="second_out", inputs=(categorical,))
    dag = MultiStepDAG(
        nodes=(first, second),
        objective=ParetoObjective(
            targets=(NumericalTarget("first_out"), NumericalTarget("second_out"))
        ),
    )

    assert tuple(dag.parameter_by_name) == ("amount", "category")
    assert dag._configuration_space.parameter_names == ("amount", "category")
    assert dag.comp_rep_columns == ("category_a", "category_b", "amount")


def test_strict_parameter_layout_still_rejects_duplicate_names() -> None:
    """Deduplication is confined to the DAG boundary."""
    first = NumericalContinuousParameter("shared", (0.0, 1.0))
    second = NumericalContinuousParameter("shared", (0.0, 1.0))

    with pytest.raises(IncompatibilityError, match="unique.*duplicates"):
        _ConfigurationSpace.from_parameters((first, second))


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
