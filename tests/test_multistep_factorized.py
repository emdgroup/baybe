"""Functional tests for the product-free factorized input layout.

The tests use small local fixtures. The only parameter product in this module is the
small ``SearchSpace.from_product`` oracle used for parity checks; the product-free
paths are additionally instrumented so that no product builder can be invoked.
"""

from __future__ import annotations

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from baybe.exceptions import IncompatibilityError
from baybe.multistep import MultiStepContext, MultiStepDAG, MultiStepNode
from baybe.multistep.layout import _ConfigurationSpace, _fit_layout_surrogate
from baybe.objectives.single import SingleTargetObjective
from baybe.parameters.categorical import CategoricalParameter
from baybe.parameters.enum import CategoricalEncoding
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.searchspace.continuous import SubspaceContinuous
from baybe.searchspace.core import SearchSpace
from baybe.searchspace.discrete import SubspaceDiscrete
from baybe.targets.numerical import NumericalTarget


def _make_mixed_parameters() -> tuple:
    """Parameters covering continuous, numerical, OHE, and INT inputs."""
    return (
        NumericalContinuousParameter("continuous", bounds=(0.0, 2.0)),
        NumericalDiscreteParameter("discrete", values=(0.0, 0.25, 1.0)),
        CategoricalParameter(
            "categorical_ohe",
            values=("a", "b", "c"),
            encoding=CategoricalEncoding.OHE,
        ),
        CategoricalParameter(
            "categorical_int",
            values=("x", "y"),
            encoding=CategoricalEncoding.INT,
        ),
    )


def _make_mixed_rows() -> pd.DataFrame:
    """Representative experimental rows for the mixed parameter set."""
    return pd.DataFrame(
        {
            "continuous": [0.5, 1.5, 2.0, 0.0, 1.0],
            "discrete": [0.25, 1.0, 0.0, 0.25, 1.0],
            "categorical_ohe": ["b", "c", "a", "b", "c"],
            "categorical_int": ["y", "x", "y", "x", "y"],
        }
    )


def _target_values() -> list[float]:
    """Deterministic target values for the mixed row frame."""
    return [0.0, 0.3, -0.2, 0.9, 0.5]


@pytest.fixture(name="mixed_parameters")
def fixture_mixed_parameters() -> tuple:
    """Parameters covering continuous, uneven numerical, OHE, and INT inputs."""
    return _make_mixed_parameters()


@pytest.fixture(name="mixed_rows")
def fixture_mixed_rows() -> pd.DataFrame:
    """Representative experimental rows for the mixed parameter fixture."""
    return _make_mixed_rows()


def _make_single_node_dag(parameters: tuple, *, output: str = "y") -> MultiStepDAG:
    """Build a one-node DAG from the given parameters."""
    node = MultiStepNode(name="root", output=output, inputs=parameters)
    return MultiStepDAG(
        nodes=(node,),
        objective=SingleTargetObjective(NumericalTarget(output)),
    )


def _forbid_product_builders(monkeypatch) -> list[tuple]:
    """Instrument every parameter product builder to record and fail."""
    calls: list[tuple] = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("A parameter product builder was called.")

    monkeypatch.setattr(SearchSpace, "from_product", forbidden)
    monkeypatch.setattr(SubspaceDiscrete, "from_product", forbidden)
    monkeypatch.setattr(SubspaceContinuous, "from_product", forbidden)
    return calls


def _legacy_fit_context(
    context: MultiStepContext, node: MultiStepNode, frame: pd.DataFrame
):
    """Build a small real search space as an independent legacy fit oracle.

    Args:
        context: The DAG's history policy.
        node: The node whose local context is reconstructed.
        frame: The local training rows.

    Returns:
        The equivalent product-backed local search space.
    """
    from baybe.multistep.data.data import _make_local_parameters

    return SearchSpace.from_product(_make_local_parameters(context, node, frame))


def _seed_deterministic_fit() -> None:
    """Reproduce the same random stream before every paired fit."""
    import random

    import numpy as np
    import torch

    torch.manual_seed(11)
    random.seed(11)
    np.random.seed(11)


def _assert_tensors_close(actual, expected) -> None:
    """Compare tensors with the project-wide parity tolerance."""
    import torch

    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-6)


def _spy_folds(monkeypatch, *modules) -> dict[str, list[int]]:
    """Track the current train/test positions while the cross-fit iterates folds."""
    from baybe.multistep.model import fitting

    state: dict[str, list[int]] = {"train": [], "test": []}
    original = fitting._make_grouped_folds

    def fold_iter(*args, **kwargs):
        for train_positions, test_positions in original(*args, **kwargs):
            state["train"] = list(train_positions)
            state["test"] = list(test_positions)
            yield train_positions, test_positions

    for module in modules:
        monkeypatch.setattr(module, "_make_grouped_folds", fold_iter)
    return state


def test_layout_matches_small_real_searchspace(mixed_parameters, mixed_rows):
    """The layout reproduces the real small search space exactly."""
    old = SearchSpace.from_product(mixed_parameters)
    new = _ConfigurationSpace.from_parameters(mixed_parameters)
    assert new.parameter_names == old.parameter_names
    assert new.comp_rep_columns == old.comp_rep_columns
    assert_frame_equal(new.scaling_bounds, old.scaling_bounds)
    assert_frame_equal(new.transform(mixed_rows), old.transform(mixed_rows))


@pytest.mark.parametrize(
    "encoding",
    [CategoricalEncoding.OHE, CategoricalEncoding.INT],
    ids=["ohe", "int"],
)
def test_layout_complete_columns_and_bounds_for_inactive_levels(encoding):
    """Inactive levels keep their comp-rep columns and scaling bounds."""
    parameter = CategoricalParameter(
        "c",
        values=("a", "b", "c"),
        active_values=("b",),
        encoding=encoding,
    )
    old = SearchSpace.from_product((parameter,))
    new = _ConfigurationSpace.from_parameters((parameter,))

    assert new.comp_rep_columns == old.comp_rep_columns
    assert_frame_equal(new.scaling_bounds, old.scaling_bounds)
    assert tuple(old.discrete.exp_rep["c"]) == ("b",)
    assert new.active_levels("c") == ("b",)

    if encoding is CategoricalEncoding.OHE:
        assert new.comp_rep_columns == ("c_a", "c_b", "c_c")
        assert new.scaling_bounds.loc["max", "c_a"] == 1.0
        assert new.scaling_bounds.loc["min", "c_c"] == 0.0
    else:
        assert new.comp_rep_columns == ("c",)
        assert new.scaling_bounds.loc["min", "c"] == 0.0
        assert new.scaling_bounds.loc["max", "c"] == 2.0


def test_product_free_dag_allows_parent_only_non_root_node():
    """A non-root node may rely entirely on parent outputs."""
    x0 = NumericalContinuousParameter("x0", bounds=(0.0, 1.0))
    root = MultiStepNode(name="root", output="root_out", inputs=(x0,))
    child = MultiStepNode(name="child", output="child_out", parents=(root,))
    dag = MultiStepDAG(
        nodes=(root, child),
        objective=SingleTargetObjective(NumericalTarget("child_out")),
    )

    assert dag._configuration_space.parameter_names == ("x0",)
    assert child._own_parameter_layout.comp_rep_columns == ()


def test_dag_allows_inactive_levels():
    """Declared active levels are retained by the layout."""
    parameter = CategoricalParameter("c", values=("a", "b", "c"), active_values=("b",))

    dag = _make_single_node_dag((parameter,))
    assert dag._configuration_space.active_levels("c") == ("b",)
    assert dag._configuration_space.comp_rep_columns == ("c_a", "c_b", "c_c")


def test_dag_and_campaign_omit_product_free_in_serialization():
    """Serialized DAGs, including nested DAGs, omit the removed flag."""
    from baybe.multistep.campaign import MultiStepCampaign

    dag = _make_single_node_dag((NumericalContinuousParameter("x0", (0.0, 1.0)),))
    dag_specs = dag.to_dict()
    assert "product_free" not in dag_specs

    campaign_specs = MultiStepCampaign(dag=dag).to_dict()
    assert "product_free" not in campaign_specs["dag"]


def _make_large_parameter_set() -> tuple[NumericalDiscreteParameter, ...]:
    """Create 20 ten-level discrete parameters whose product is ``10**20``."""
    levels = tuple(float(level) for level in range(10))
    return tuple(
        NumericalDiscreteParameter(f"parameter_{index:02d}", values=levels)
        for index in range(20)
    )


def test_product_free_dag_construction_never_builds_parameter_product(monkeypatch):
    """A 20x10 product-free DAG must not invoke any product builder."""
    calls = _forbid_product_builders(monkeypatch)

    parameters = _make_large_parameter_set()
    dag = _make_single_node_dag(parameters)

    assert calls == []
    assert dag._configuration_space.parameter_names == tuple(
        parameter.name for parameter in parameters
    )
    assert dag._configuration_space.comp_rep_columns == tuple(
        parameter.name for parameter in parameters
    )
    assert dag._configuration_space.n_tasks == 1


_GP_PRESETS = [
    pytest.param(None, id="default"),
    "baybe",
    "botorch",
    "chen",
    "edbo",
    "edbo_smoothed",
    "hvarfner",
]


@pytest.mark.parametrize("preset", _GP_PRESETS)
def test_gp_layout_fit_matches_real_searchspace_preset(
    preset, mixed_parameters, mixed_rows
):
    """The default GP and every built-in preset fit identically on the layout."""
    from baybe.surrogates.gaussian_process.core import GaussianProcessSurrogate
    from baybe.utils.dataframe import to_tensor

    frame = mixed_rows.assign(y=_target_values())
    objective = NumericalTarget("y").to_objective()
    old = SearchSpace.from_product(mixed_parameters)
    layout = _ConfigurationSpace.from_parameters(mixed_parameters)

    def make_surrogate():
        if preset is None:
            return GaussianProcessSurrogate()
        return GaussianProcessSurrogate.from_preset(preset.upper())

    legacy, free = make_surrogate(), make_surrogate()
    _seed_deterministic_fit()
    legacy.fit(old, objective, frame)
    _seed_deterministic_fit()
    _fit_layout_surrogate(free, layout, objective, frame)

    assert_frame_equal(
        layout.transform(frame, allow_extra=True),
        old.transform(frame, allow_extra=True),
    )
    assert free._searchspace is layout

    expected = legacy._posterior_comp(
        to_tensor(old.transform(frame, allow_extra=True)).unsqueeze(-2)
    )
    actual = free._posterior_comp(
        to_tensor(layout.transform(frame, allow_extra=True)).unsqueeze(-2)
    )
    _assert_tensors_close(actual.mean, expected.mean)
    _assert_tensors_close(actual.variance, expected.variance)

    expected_state = legacy._model.state_dict()
    actual_state = free._model.state_dict()
    assert actual_state.keys() == expected_state.keys()
    for key, value in expected_state.items():
        _assert_tensors_close(actual_state[key], value)


def test_classifier_layout_prior_and_fit_match_real_searchspace(
    mixed_parameters, mixed_rows
):
    """The feasibility classifier prior and posterior match the real space."""
    from baybe.multistep.model import _MultiStepGPClassifier
    from baybe.targets.binary import BinaryTarget
    from baybe.utils.dataframe import to_tensor

    frame = mixed_rows.assign(ok=[True, False, True, True, False])
    objective = BinaryTarget(
        "ok", success_value=True, failure_value=False
    ).to_objective()
    old = SearchSpace.from_product(mixed_parameters)
    layout = _ConfigurationSpace.from_parameters(mixed_parameters)

    legacy_prior, free_prior = _MultiStepGPClassifier(), _MultiStepGPClassifier()
    legacy_prior.initialize_prior(old, objective)
    free_prior.initialize_prior(layout, objective)
    assert free_prior._searchspace is layout

    legacy, free = _MultiStepGPClassifier(), _MultiStepGPClassifier()
    _seed_deterministic_fit()
    legacy.fit(old, objective, frame)
    _seed_deterministic_fit()
    _fit_layout_surrogate(free, layout, objective, frame)
    assert free._searchspace is layout

    candidates = _make_mixed_rows()
    expected_prior = legacy_prior.posterior_probabilities(
        to_tensor(old.transform(candidates)).unsqueeze(-2)
    )
    actual_prior = free_prior.posterior_probabilities(
        to_tensor(layout.transform(candidates)).unsqueeze(-2)
    )
    _assert_tensors_close(actual_prior, expected_prior)

    expected = legacy.posterior_probabilities(
        to_tensor(old.transform(candidates)).unsqueeze(-2)
    )
    actual = free.posterior_probabilities(
        to_tensor(layout.transform(candidates)).unsqueeze(-2)
    )
    _assert_tensors_close(actual, expected)


def _make_condition_case(mode):
    """Build the mixed success/failure dataset used by the legacy tests."""
    from baybe.multistep.dag import FeasibilityCondition
    from baybe.multistep.data import MultiStepData, NodeMeasurement
    from baybe.recommenders.pure.experimental_feasibility import (
        InfeasibleMeasurementMode,
    )

    x0 = NumericalContinuousParameter("x0", bounds=(0.0, 1.0))
    options = {}
    if mode is InfeasibleMeasurementMode.DUMMY:
        options["infeasible_dummy_value"] = -999.0
    node = MultiStepNode(
        name="n",
        output="y",
        inputs=(x0,),
        feasibility_conditions=(FeasibilityCondition(column="ok", operator="is_true"),),
        infeasible_measurement_mode=mode,
        **options,
    )
    dag = MultiStepDAG(
        nodes=(node,),
        objective=SingleTargetObjective(NumericalTarget("y")),
    )
    data = MultiStepData.empty().add(
        NodeMeasurement(
            node="n", inputs={"x0": 0.75}, output=4.0, condition_values={"ok": False}
        ),
        NodeMeasurement(
            node="n", inputs={"x0": 0.0}, output=1.0, condition_values={"ok": True}
        ),
        NodeMeasurement(node="n", inputs={"x0": 0.5}, output=3.0),
        NodeMeasurement(
            node="n", inputs={"x0": 0.125}, output=1.5, condition_values={"ok": True}
        ),
        NodeMeasurement(
            node="n", inputs={"x0": 0.25}, output=2.0, condition_values={"ok": False}
        ),
    )
    return dag, data


@pytest.mark.parametrize(
    "mode_name",
    ["OBSERVED", "EXCLUDE", "DUMMY", "PREDICTED_MEAN"],
)
def test_product_free_node_training_data_matches_legacy(mode_name, monkeypatch):
    """All failure modes keep their rows, order, and predicted values."""
    import torch

    import baybe.multistep.data.data as data_module
    from baybe.recommenders.pure.experimental_feasibility import (
        InfeasibleMeasurementMode,
    )

    mode = InfeasibleMeasurementMode[mode_name]
    legacy_dag, data = _make_condition_case(mode)
    free_dag, _ = _make_condition_case(mode)

    with monkeypatch.context() as legacy:
        legacy.setattr(data_module, "_make_local_fit_context", _legacy_fit_context)
        torch.manual_seed(3)
        expected = data.node_training_data(legacy_dag, "n")

    calls = _forbid_product_builders(monkeypatch)
    torch.manual_seed(3)
    actual = data.node_training_data(free_dag, "n")

    assert calls == []
    assert_frame_equal(actual, expected, atol=1e-8, rtol=1e-6)


def _make_product_free_model_case():
    """Build a single-node product-free DAG with successes and failures."""
    from baybe.multistep.dag import FeasibilityCondition
    from baybe.multistep.data import MultiStepData, NodeMeasurement
    from baybe.recommenders.pure.experimental_feasibility import (
        InfeasibleMeasurementMode,
    )

    node = MultiStepNode(
        name="n",
        output="y",
        inputs=_make_mixed_parameters(),
        feasibility_conditions=(FeasibilityCondition(column="ok", operator="is_true"),),
        infeasible_measurement_mode=InfeasibleMeasurementMode.PREDICTED_MEAN,
    )
    dag = MultiStepDAG(
        nodes=(node,),
        objective=SingleTargetObjective(NumericalTarget("y")),
    )
    rows = _make_mixed_rows().assign(y=_target_values())
    data = MultiStepData.empty().add(
        *(
            NodeMeasurement(
                node="n",
                inputs=row.drop(labels=["y"]).to_dict(),
                output=row["y"],
                condition_values={"ok": index % 3 != 1},
            )
            for index, row in rows.iterrows()
        )
    )
    return dag, data


def test_product_free_model_fit_avoids_products_and_evaluates(monkeypatch):
    """A real product-free fit builds no product and yields usable predictions."""
    import torch

    from baybe.multistep.model import MultiStepModel
    from baybe.utils.dataframe import to_tensor

    dag, data = _make_product_free_model_case()
    node_frames = {
        node.name: data.node_training_data(dag, node.name) for node in dag.nodes
    }
    feasibility_frames = {
        node.name: data.node_feasibility_training_data(dag, node.name)
        for node in dag.nodes
        if node.feasibility_conditions
    }
    model = MultiStepModel(dag=dag, num_network_samples=4, sampling_seed=7)

    calls = _forbid_product_builders(monkeypatch)
    model.fit_node_data(
        node_frames, allow_partial=True, feasibility_frames=feasibility_frames
    )

    assert calls == []
    surrogate = model._node_surrogates["n"]["y"]
    assert isinstance(surrogate._searchspace, _ConfigurationSpace)
    classifier = model._feasibility_models["n"]
    assert isinstance(classifier._searchspace, _ConfigurationSpace)
    assert model._feasibility_feature_names["n"] == {}

    layout = _ConfigurationSpace.from_parameters(_make_mixed_parameters())
    candidates = to_tensor(layout.transform(_make_mixed_rows())).unsqueeze(0)

    with torch.no_grad():
        posterior = model.get_node_model("n").posterior(candidates)
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()

    probabilities = model.predict_feasibility("n", _make_mixed_rows())
    assert probabilities.between(0.0, 1.0).all()


def test_product_free_network_fits_random_forest_and_returns_posterior(monkeypatch):
    """A real product-free node fit accepts a protocol-compatible forest."""
    import torch

    from baybe.multistep.model import MultiStepModel
    from baybe.surrogates.random_forest import RandomForestSurrogate
    from baybe.utils.dataframe import to_tensor

    parameter = NumericalContinuousParameter("x", bounds=(0.0, 1.0))
    node = MultiStepNode(
        name="root",
        output="y",
        inputs=(parameter,),
        surrogate_model=RandomForestSurrogate(
            model_params={"n_estimators": 8, "random_state": 0}
        ),
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=SingleTargetObjective(NumericalTarget("y"))
    )
    frame = pd.DataFrame(
        {"x": [0.05, 0.2, 0.45, 0.7, 0.95], "y": [0.1, 0.5, 0.2, 0.8, 0.6]}
    )
    model = MultiStepModel(dag=dag)
    calls = _forbid_product_builders(monkeypatch)

    model.fit_node_data({"root": frame})

    assert calls == []
    surrogate = model._node_surrogates["root"]["y"]
    assert isinstance(surrogate._searchspace, _ConfigurationSpace)
    posterior = surrogate.posterior(frame.drop(columns="y"))
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()

    layout = _ConfigurationSpace.from_parameters((parameter,))
    node_posterior = model.get_node_model("root").posterior(
        to_tensor(layout.transform(frame.drop(columns="y"))).unsqueeze(0)
    )
    assert torch.isfinite(node_posterior.mean).all()
    assert torch.isfinite(node_posterior.variance).all()


def test_product_free_network_fits_one_random_forest_observation():
    """The network uses an RF's regular fit for one real cold-start row."""
    import torch

    from baybe.multistep.model import MultiStepModel
    from baybe.surrogates.random_forest import RandomForestSurrogate
    from baybe.utils.dataframe import to_tensor

    parameter = NumericalContinuousParameter("x", bounds=(0.0, 1.0))
    node = MultiStepNode(
        name="root",
        output="y",
        inputs=(parameter,),
        surrogate_model=RandomForestSurrogate(
            model_params={"n_estimators": 8, "random_state": 0}
        ),
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=SingleTargetObjective(NumericalTarget("y"))
    )
    frame = pd.DataFrame({"x": [0.4], "y": [0.7]})
    model = MultiStepModel(dag=dag)

    model._fit_node_data_with_priors({"root": frame}, {})

    surrogate = model._node_surrogates["root"]["y"]
    assert surrogate._measurements.equals(frame)
    posterior = surrogate.posterior(frame.drop(columns="y"))
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()

    layout = _ConfigurationSpace.from_parameters((parameter,))
    node_posterior = model.get_node_model("root").posterior(
        to_tensor(layout.transform(frame.drop(columns="y"))).unsqueeze(0)
    )
    assert torch.isfinite(node_posterior.mean).all()
    assert torch.isfinite(node_posterior.variance).all()


def test_product_free_network_fits_one_gp_observation():
    """The regular one-point GP fit standardizes outputs."""
    import torch

    from baybe.multistep.model import MultiStepModel

    parameter = NumericalContinuousParameter("x", bounds=(0.0, 1.0))
    dag = _make_single_node_dag((parameter,))
    frame = pd.DataFrame({"x": [0.4], "y": [-5.77]})
    model = MultiStepModel(dag=dag)

    model.fit(None, dag.objective, frame)

    surrogate = model._node_surrogates["root"]["y"]
    assert surrogate._measurements.equals(frame)
    assert model.fitted_nodes == ("root",)
    torch.testing.assert_close(
        surrogate.to_botorch().outcome_transform.means,
        torch.tensor([[-5.77]], dtype=torch.double),
    )


def _make_oof_classifier_case(mode):
    """Build numeric-output feasibility data with real success and failure rows."""
    from baybe.multistep.dag import FeasibilityCondition
    from baybe.multistep.data import MultiStepData, NodeMeasurement

    x0 = NumericalContinuousParameter("x0", bounds=(0.0, 1.0))

    def make_dag():
        node = MultiStepNode(
            name="n",
            output="y",
            inputs=(x0,),
            feasibility_conditions=(
                FeasibilityCondition(column="y", operator=">=", threshold=1.0),
            ),
            infeasible_measurement_mode=mode,
        )
        return MultiStepDAG(
            nodes=(node,),
            objective=SingleTargetObjective(NumericalTarget("y")),
        )

    data = MultiStepData.empty().add(
        *(
            NodeMeasurement(node="n", inputs={"x0": value}, output=output)
            for value, output in [
                (0.1, 2.0),
                (0.15, 0.5),
                (0.2, 2.5),
                (0.35, 1.5),
                (0.5, 3.0),
                (0.6, 0.8),
                (0.65, 2.2),
                (0.8, 4.0),
            ]
        )
    )
    return make_dag(), make_dag(), data


@pytest.mark.parametrize(
    "mode_name", ["OBSERVED", "PREDICTED_MEAN"], ids=["observed", "predicted-mean"]
)
def test_product_free_cross_fitted_classifier_matches_legacy(mode_name, monkeypatch):
    """The out-of-fold numeric features and classifier match the real space."""
    import math

    import torch

    import baybe.multistep.data.data as data_module
    import baybe.multistep.model.fitting as model_fitting
    import baybe.multistep.model.network as model_network
    from baybe.multistep.model import MultiStepModel
    from baybe.recommenders.pure.experimental_feasibility import (
        InfeasibleMeasurementMode,
    )

    mode = InfeasibleMeasurementMode[mode_name]
    legacy_dag, free_dag, data = _make_oof_classifier_case(mode)
    frame = data.node_feasibility_training_data(free_dag, "n")

    legacy_model = MultiStepModel(dag=legacy_dag)
    free_model = MultiStepModel(dag=free_dag)

    real_feasibility_context = model_network._make_feasibility_searchspace

    def legacy_feasibility_context(*args):
        """Recreate the old feature context for the independent oracle."""
        layout, names = real_feasibility_context(*args)
        return SearchSpace.from_product(layout.parameters), names

    with monkeypatch.context() as legacy:
        legacy.setattr(data_module, "_make_local_fit_context", _legacy_fit_context)
        legacy.setattr(model_network, "_make_local_fit_context", _legacy_fit_context)
        legacy.setattr(
            model_network, "_make_feasibility_searchspace", legacy_feasibility_context
        )
        torch.manual_seed(5)
        expected, expected_names = legacy_model._fit_cross_fitted_classifier(
            legacy_dag.nodes[0], frame
        )

    auxiliary_fits: list[tuple] = []
    real_predicted_mean_rows = model_fitting._predicted_mean_rows
    fold_state = _spy_folds(monkeypatch, model_fitting, model_network)

    def record_predicted_mean(dag, node, successes, failures):
        rows = real_predicted_mean_rows(dag, node, successes, failures)
        auxiliary_fits.append(
            (
                successes,
                failures,
                rows,
                list(fold_state["train"]),
                list(fold_state["test"]),
            )
        )
        return rows

    calls = _forbid_product_builders(monkeypatch)
    monkeypatch.setattr(model_fitting, "_predicted_mean_rows", record_predicted_mean)
    torch.manual_seed(5)
    actual, actual_names = free_model._fit_cross_fitted_classifier(
        free_dag.nodes[0], frame
    )

    assert calls == []
    assert actual_names == expected_names
    assert free_model._feasibility_models == {}
    assert actual._searchspace is not None
    assert isinstance(actual._searchspace, _ConfigurationSpace)

    if mode is InfeasibleMeasurementMode.PREDICTED_MEAN:
        assert auxiliary_fits
        for successes, failures, rows, train, test in auxiliary_fits:
            train_values = set(frame.iloc[train]["x0"])
            test_values = set(frame.iloc[test]["x0"])
            used_values = {inputs["x0"] for inputs, _ in successes}
            used_values |= {inputs["x0"] for inputs in failures}
            assert successes
            assert failures
            assert all(values["y"] >= 1.0 for _, values in successes)
            assert used_values <= train_values
            assert used_values.isdisjoint(test_values)
            assert len(rows) == len(failures)
            assert all(math.isfinite(row["y"]) for row in rows)
    else:
        assert auxiliary_fits == []

    expected_state = expected._model.state_dict()
    actual_state = actual._model.state_dict()
    assert actual_state.keys() == expected_state.keys()
    for key, value in expected_state.items():
        _assert_tensors_close(actual_state[key], value)


def _make_two_output_oof_case():
    """Build a numerically conditioned two-output node with finite observations."""
    from baybe.multistep.dag import FeasibilityCondition
    from baybe.multistep.data import MultiStepData, NodeMeasurement
    from baybe.objectives.pareto import ParetoObjective

    x0 = NumericalContinuousParameter("x0", bounds=(0.0, 1.0))
    node = MultiStepNode(
        name="n",
        output=("a", "b"),
        inputs=(x0,),
        feasibility_conditions=(
            FeasibilityCondition(column="a", operator=">=", threshold=1.0),
            FeasibilityCondition(column="b", operator=">=", threshold=1.0),
        ),
    )
    dag = MultiStepDAG(
        nodes=(node,),
        objective=ParetoObjective(targets=(NumericalTarget("a"), NumericalTarget("b"))),
    )
    values = [
        (0.05, 2.0, 2.0),
        (0.15, 1.5, 1.8),
        (0.25, 0.5, 1.4),
        (0.35, 1.2, 0.6),
        (0.45, 2.5, 2.2),
        (0.55, 0.8, 1.9),
        (0.65, 1.8, 1.1),
        (0.75, 1.1, 1.3),
    ]
    data = MultiStepData.empty().add(
        *(
            NodeMeasurement(
                node="n",
                inputs={"x0": x0_value},
                output={"a": a_value, "b": b_value},
            )
            for x0_value, a_value, b_value in values
        )
    )
    return node, dag, data.node_feasibility_training_data(dag, "n")


def _make_partial_output_predicted_mean_case():
    """Build a PREDICTED_MEAN node whose successful row misses one output."""
    from baybe.multistep.dag import FeasibilityCondition
    from baybe.multistep.data import MultiStepData, NodeMeasurement
    from baybe.objectives.pareto import ParetoObjective
    from baybe.recommenders.pure.experimental_feasibility import (
        InfeasibleMeasurementMode,
    )

    x0 = NumericalContinuousParameter("x0", bounds=(0.0, 1.0))
    node = MultiStepNode(
        name="n",
        output=("a", "b"),
        inputs=(x0,),
        feasibility_conditions=(
            FeasibilityCondition(column="a", operator=">=", threshold=1.0),
        ),
        infeasible_measurement_mode=InfeasibleMeasurementMode.PREDICTED_MEAN,
    )
    dag = MultiStepDAG(
        nodes=(node,),
        objective=ParetoObjective(targets=(NumericalTarget("a"), NumericalTarget("b"))),
    )
    data = MultiStepData.empty().add(
        NodeMeasurement(node="n", inputs={"x0": 0.1}, output={"a": 2.0, "b": 2.0}),
        NodeMeasurement(node="n", inputs={"x0": 0.2}, output={"a": 2.5}),
        NodeMeasurement(node="n", inputs={"x0": 0.3}, output={"a": 3.0, "b": 3.0}),
        NodeMeasurement(node="n", inputs={"x0": 0.4}, output={"a": 0.0, "b": 1.0}),
    )
    return dag, data


def _lower_tail_probability(node, output_name, posterior):
    """Compute P(Y >= lower) for an output conditioned only from below."""
    import torch

    thresholds = [
        condition.threshold
        for condition in node.feasibility_conditions
        if condition.column == output_name
        and condition.operator == ">="
        and condition.threshold is not None
    ]
    mean = posterior.mean[..., 0]
    standard_deviation = posterior.variance[..., 0].clamp_min(0.0).sqrt()
    normal = torch.distributions.Normal(mean, standard_deviation)
    lower = max(thresholds)
    return 1.0 - normal.cdf(torch.as_tensor(lower, dtype=mean.dtype))


def test_product_free_multi_output_oof_uses_each_local_output(monkeypatch):
    """Both numerically conditioned outputs produce correct finite OOF features."""
    import numpy as np
    import torch

    import baybe.multistep.model.fitting as model_fitting
    import baybe.multistep.model.network as model_network
    from baybe.multistep.model import MultiStepModel
    from baybe.utils.dataframe import to_tensor

    node, dag, raw = _make_two_output_oof_case()
    model = MultiStepModel(dag=dag)

    fold_state = _spy_folds(monkeypatch, model_fitting, model_network)

    fits: list[dict] = []
    original_surrogate = model_fitting._make_local_surrogate

    def surrogate_spy(
        node_object, fit_context, target, measurements, label, template=None
    ):
        surrogate = original_surrogate(
            node_object, fit_context, target, measurements, label, template
        )
        fits.append(
            {
                "label": label,
                "train": list(fold_state["train"]),
                "test": list(fold_state["test"]),
                "measurements": measurements.copy(),
                "surrogate": surrogate,
                "fit_context": fit_context,
            }
        )
        return surrogate

    records: list[dict] = []
    original_probability = model_fitting._interval_probability

    def probability_spy(node_object, output_name, posterior, **kwargs):
        result = original_probability(node_object, output_name, posterior, **kwargs)
        records.append(
            {
                "output": output_name,
                "train": list(fold_state["train"]),
                "test": list(fold_state["test"]),
                "posterior": posterior,
                "values": result.detach().clone(),
            }
        )
        return result

    calls = _forbid_product_builders(monkeypatch)
    for module in (model_fitting, model_network):
        monkeypatch.setattr(module, "_make_local_surrogate", surrogate_spy)
        monkeypatch.setattr(module, "_interval_probability", probability_spy)
    _seed_deterministic_fit()

    classifier, feature_names = model._fit_cross_fitted_classifier(node, raw)

    assert calls == []
    assert feature_names.keys() == {"a", "b"}
    assert isinstance(classifier._searchspace, _ConfigurationSpace)
    assert classifier._model is not None
    assert records
    assert {record["output"] for record in records} == {"a", "b"}

    expected: dict[str, dict[int, float]] = {"a": {}, "b": {}}
    for record in records:
        posterior = record["posterior"]
        assert posterior.mean.shape[-1] == 1
        assert record["values"].numel() == len(record["test"])
        analytic = _lower_tail_probability(node, record["output"], posterior)
        torch.testing.assert_close(
            record["values"].reshape(-1),
            analytic.reshape(-1),
            atol=1e-8,
            rtol=1e-6,
        )

        # The posterior must stem from the local model fitted on this fold's
        # output-specific training data, not merely from any passed posterior.
        matches = [
            fit
            for fit in fits
            if fit["label"] == record["output"]
            and fit["train"] == record["train"]
            and fit["test"] == record["test"]
        ]
        assert len(matches) == 1
        fit = matches[0]
        train_frame = raw.iloc[fit["train"]]
        assert list(fit["measurements"].columns) == ["x0", fit["label"]]
        assert fit["measurements"]["x0"].tolist() == train_frame["x0"].tolist()
        assert (
            fit["measurements"][fit["label"]].tolist()
            == train_frame[fit["label"]].tolist()
        )
        test_inputs = raw.iloc[fit["test"]][["x0"]]
        refreshed = (
            fit["surrogate"]
            .to_botorch()
            .posterior(
                to_tensor(fit["fit_context"].transform(test_inputs)).unsqueeze(-2)
            )
        )
        _assert_tensors_close(refreshed.mean, posterior.mean)
        _assert_tensors_close(refreshed.variance, posterior.variance)

        for position, value in zip(
            record["test"], record["values"].reshape(-1).tolist()
        ):
            expected[record["output"]][position] = value

    measurements = classifier._measurements
    for output_name, feature_name in feature_names.items():
        values = measurements[feature_name].to_numpy(dtype=float)
        assert np.isfinite(values).all()
        assert ((values >= 0.0) & (values <= 1.0)).all()
        for position, value in expected[output_name].items():
            assert np.isclose(values[position], value, atol=1e-8, rtol=1e-6)

    # The records cover every row exactly once per output.
    assert set(expected["a"]) == set(range(len(raw)))
    assert set(expected["b"]) == set(range(len(raw)))


def test_predicted_mean_oof_partial_success_respects_path_filter(monkeypatch):
    """The OOF path drops NaN partial successes."""
    import numpy as np

    from baybe.multistep.model import MultiStepModel

    dag, data = _make_partial_output_predicted_mean_case()
    frame = data.node_feasibility_training_data(dag, "n")
    model = MultiStepModel(dag=dag)
    calls = _forbid_product_builders(monkeypatch)
    classifier, feature_names = model._fit_cross_fitted_classifier(dag.nodes[0], frame)
    assert calls == []
    assert set(feature_names) == {"a"}
    assert np.isfinite(classifier._measurements.to_numpy(dtype=float)).all()


@pytest.mark.parametrize("n_observations", [0, 1])
def test_local_surrogate_layout_matches_real_searchspace(
    n_observations, mixed_parameters, mixed_rows
):
    """Zero-row priors and one-row fits match on both fit contexts."""
    from baybe.multistep.model import _make_local_surrogate
    from baybe.utils.dataframe import to_tensor

    node = MultiStepNode(name="n", output="y", inputs=mixed_parameters)
    dag = MultiStepDAG(
        nodes=(node,),
        objective=SingleTargetObjective(NumericalTarget("y")),
    )
    frame = mixed_rows.assign(y=_target_values()).iloc[:n_observations]
    target = NumericalTarget("y")
    legacy_context = SearchSpace.from_product(dag.context._parameters(node))
    layout = _ConfigurationSpace.from_parameters(dag.context._parameters(node))

    _seed_deterministic_fit()
    legacy = _make_local_surrogate(node, legacy_context, target, frame, "y")
    _seed_deterministic_fit()
    free = _make_local_surrogate(node, layout, target, frame, "y")

    assert legacy._searchspace is legacy_context
    assert free._searchspace is layout

    expected_state = legacy._model.state_dict()
    actual_state = free._model.state_dict()
    assert actual_state.keys() == expected_state.keys()
    for key, value in expected_state.items():
        _assert_tensors_close(actual_state[key], value)

    if n_observations == 1:
        assert getattr(free.to_botorch(), "outcome_transform", None) is not None
        assert free._measurements.equals(frame)
    else:
        assert getattr(free.to_botorch(), "outcome_transform", None) is None

    candidates = mixed_rows
    expected = legacy._posterior_comp(
        to_tensor(legacy_context.transform(candidates)).unsqueeze(-2)
    )
    actual = free._posterior_comp(to_tensor(layout.transform(candidates)).unsqueeze(-2))
    _assert_tensors_close(actual.mean, expected.mean)
    _assert_tensors_close(actual.variance, expected.variance)


def _make_public_fit_rows() -> pd.DataFrame:
    """Complete single-node DAG evaluation rows for the mixed parameter set."""
    return _make_mixed_rows().assign(y=_target_values())


def _make_public_fit_oracle(parameters, monkeypatch):
    """Create a legacy oracle fitted on the same complete rows."""
    import baybe.multistep.model.network as model_network
    from baybe.multistep.model import MultiStepModel

    rows = _make_public_fit_rows()
    legacy_dag = _make_single_node_dag(parameters)
    legacy_space = SearchSpace.from_product(parameters)
    oracle = MultiStepModel(dag=legacy_dag, num_network_samples=4, sampling_seed=7)
    with monkeypatch.context() as legacy:
        legacy.setattr(model_network, "_make_local_fit_context", _legacy_fit_context)
        _seed_deterministic_fit()
        oracle.fit(None, legacy_dag.objective, rows)
    return oracle, legacy_space, rows


@pytest.mark.parametrize("searchspace_kind", ["none", "real"])
def test_product_free_public_fit_avoids_products_and_matches_oracle(
    searchspace_kind, monkeypatch
):
    """``fit(None, ...)`` and a pre-built real space fit without any product."""
    from baybe.multistep.model import MultiStepModel
    from baybe.utils.dataframe import to_tensor

    parameters = _make_mixed_parameters()
    oracle, legacy_space, rows = _make_public_fit_oracle(parameters, monkeypatch)
    free_dag = _make_single_node_dag(parameters)
    layout = _ConfigurationSpace.from_parameters(parameters)
    provided = SearchSpace.from_product(parameters)
    model = MultiStepModel(dag=free_dag, num_network_samples=4, sampling_seed=7)

    calls = _forbid_product_builders(monkeypatch)
    _seed_deterministic_fit()
    model.fit(
        None if searchspace_kind == "none" else provided, free_dag.objective, rows
    )

    assert calls == []
    surrogate = model._node_surrogates["root"]["y"]
    assert surrogate._searchspace == layout

    expected = oracle.get_node_model("root").posterior(
        to_tensor(legacy_space.transform(rows, allow_extra=True)).unsqueeze(0)
    )
    actual = model.get_node_model("root").posterior(
        to_tensor(layout.transform(rows, allow_extra=True)).unsqueeze(0)
    )
    _assert_tensors_close(actual.mean, expected.mean)
    _assert_tensors_close(actual.variance, expected.variance)


def test_fitted_local_inputs_accept_out_of_range_historical_feature():
    """Fitted node transforms accept historical features beyond training bounds."""
    from baybe.multistep.model import MultiStepModel

    x0 = NumericalContinuousParameter("x0", bounds=(0.0, 1.0))
    x1 = NumericalContinuousParameter("x1", bounds=(0.0, 1.0))
    parent = MultiStepNode(name="parent", output="parent_out", inputs=(x0,))
    child = MultiStepNode(
        name="child", output="child_out", inputs=(x1,), parents=(parent,)
    )
    dag = MultiStepDAG(
        nodes=(parent, child),
        objective=SingleTargetObjective(NumericalTarget("child_out")),
    )
    parent_frame = pd.DataFrame({"x0": [0.1, 0.5, 0.9], "parent_out": [1.0, 2.0, 3.0]})
    child_frame = pd.DataFrame(
        {
            "x1": [0.1, 0.5, 0.9],
            "parent_out": [1.0, 2.0, 3.0],
            "child_out": [10.0, 20.0, 30.0],
        }
    )
    model = MultiStepModel(dag=dag)
    model.fit_node_data({"parent": parent_frame, "child": child_frame})

    fit_context = model._get_node_surrogate_searchspace("child")
    bounds = fit_context.scaling_bounds["parent_out"]
    assert bounds["min"] == 1.0
    assert bounds["max"] == 3.0

    inputs = pd.DataFrame({"x1": [0.5], "parent_out": [100.0]})
    transformed = model.transform_node_inputs("child", inputs)

    feature_index = fit_context.comp_rep_columns.index("parent_out")
    assert transformed[..., feature_index].item() == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("history_values", "expected_history_bounds"),
    [
        pytest.param([0.5], (-0.5, 1.5), id="exactly_constant"),
        pytest.param(
            [0.5, 0.50000001],
            (-0.499999995, 1.500000005),
            id="difference_1e-8",
        ),
        pytest.param(
            [0.5, 0.5000001],
            (-0.49999995, 1.50000005),
            id="near_constant",
        ),
        pytest.param(
            [-1000.0001, -1000.0],
            (-1500.000075, -500.000025),
            id="negative_large_center",
        ),
        pytest.param([0.5, 0.50001], (0.5, 0.50001), id="above_tolerance"),
        pytest.param([], (0.0, 1.0), id="empty"),
    ],
)
def test_local_history_bounds_expand_only_for_near_constant_spans(
    history_values, expected_history_bounds
):
    """Only nearly constant derived history spans receive widened local bounds."""
    from baybe.multistep.data.data import _make_local_parameters

    x0 = NumericalContinuousParameter("x0", bounds=(0.0, 1.0))
    x1 = NumericalContinuousParameter("x1", bounds=(0.0, 1.0))
    parent = MultiStepNode(name="parent", output="parent_out", inputs=(x0,))
    child = MultiStepNode(
        name="child", output="child_out", inputs=(x1,), parents=(parent,)
    )
    dag = MultiStepDAG(
        nodes=(parent, child),
        objective=SingleTargetObjective(NumericalTarget("child_out")),
    )
    frame = pd.DataFrame(
        {
            "x1": [0.5] * len(history_values),
            "parent_out": history_values,
        }
    )

    parameters = _make_local_parameters(dag.context, child, frame)
    by_name = {parameter.name: parameter for parameter in parameters}

    child_bounds = by_name["x1"].bounds
    assert (child_bounds.lower, child_bounds.upper) == (0.0, 1.0)
    history_bounds = by_name["parent_out"].bounds
    assert (
        history_bounds.lower,
        history_bounds.upper,
    ) == pytest.approx(expected_history_bounds, rel=0.0, abs=1e-12)


def test_near_constant_history_uses_stable_gp_scaling():
    """A small historical span must not blow up later child-model inputs."""
    import torch

    from baybe.multistep.model import MultiStepModel

    x0 = NumericalContinuousParameter("x0", bounds=(0.0, 1.0))
    x1 = NumericalContinuousParameter("x1", bounds=(0.0, 1.0))
    parent = MultiStepNode(name="parent", output="parent_out", inputs=(x0,))
    child = MultiStepNode(
        name="child", output="child_out", inputs=(x1,), parents=(parent,)
    )
    dag = MultiStepDAG(
        nodes=(parent, child),
        objective=SingleTargetObjective(NumericalTarget("child_out")),
    )
    parent_frame = pd.DataFrame({"x0": [0.1, 0.9], "parent_out": [0.5, 0.50000001]})
    child_frame = pd.DataFrame(
        {
            "x1": [0.1, 0.9],
            "parent_out": [0.5, 0.50000001],
            "child_out": [1.0, 2.0],
        }
    )
    model = MultiStepModel(dag=dag)
    _seed_deterministic_fit()
    model.fit_node_data({"parent": parent_frame, "child": child_frame})

    inputs = model.transform_node_inputs(
        "child", pd.DataFrame({"x1": [0.5], "parent_out": [0.6]})
    )
    node_model = model.get_node_model("child")
    node_model.eval()
    scaled = node_model.input_transform(inputs)
    columns = model.get_node_model_columns("child")
    assert scaled[0, columns.index("x1")].item() == pytest.approx(0.5)
    assert scaled[0, columns.index("parent_out")].item() == pytest.approx(0.55)
    posterior = node_model.posterior(inputs.unsqueeze(0))
    assert torch.isfinite(posterior.mean).all()
    assert torch.isfinite(posterior.variance).all()


def test_near_constant_latent_bounds_remain_unchanged():
    """History-only scaling must not change the separate latent feature policy."""
    from baybe.multistep.data.data import _make_local_parameters

    node = MultiStepNode(
        name="root",
        output="y",
        inputs=(NumericalContinuousParameter("x", bounds=(0.0, 1.0)),),
    )
    dag = MultiStepDAG(nodes=(node,), objective=NumericalTarget("y").to_objective())
    frame = pd.DataFrame({"x": [0.1, 0.9], "latent": [0.5, 0.50000001]})

    parameters = _make_local_parameters(dag.context, node, frame, ("latent",))
    latent = next(parameter for parameter in parameters if parameter.name == "latent")
    assert latent.bounds.to_tuple() == (0.5, 0.50000001)


@pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_local_latent_features_must_remain_finite(value):
    """History scaling must not bypass latent-feature validation."""
    from baybe.multistep.data.data import _make_local_parameters

    node = MultiStepNode(
        name="root",
        output="y",
        inputs=(NumericalContinuousParameter("x", bounds=(0.0, 1.0)),),
    )
    dag = MultiStepDAG(nodes=(node,), objective=NumericalTarget("y").to_objective())
    frame = pd.DataFrame({"x": [0.5], "latent": [value]})

    with pytest.raises(IncompatibilityError, match="Latent feature 'latent'.*finite"):
        _make_local_parameters(dag.context, node, frame, ("latent",))


def test_second_product_free_fit_copies_the_retained_surrogate():
    """A refit deep-copies the retained fitted surrogate instead of crashing."""
    from baybe.multistep.model import MultiStepModel

    x0 = NumericalContinuousParameter("x0", bounds=(0.0, 1.0))
    node = MultiStepNode(name="root", output="y", inputs=(x0,))
    dag = MultiStepDAG(
        nodes=(node,),
        objective=NumericalTarget("y").to_objective(),
    )
    frame = pd.DataFrame({"x0": [0.1, 0.5, 0.9], "y": [1.0, 2.0, 3.0]})

    model = MultiStepModel(dag=dag)
    model.fit_node_data({"root": frame})
    model.fit_node_data({"root": frame})

    assert "y" in model._node_surrogates["root"]


def test_product_free_actions_use_active_levels_and_real_parents():
    """New actions use active levels while historical parent levels stay valid."""
    from baybe.multistep import ContextMode, MultiStepContext
    from baybe.multistep.data import (
        MultiStepData,
        NodeMeasurement,
        _EvaluationRef,
        register_action,
    )

    parent_level = CategoricalParameter("p", values=("lo", "hi"), active_values=("hi",))
    own_level = CategoricalParameter("c", values=("a", "b"), active_values=("a",))
    parent = MultiStepNode(name="parent", output="parent_out", inputs=(parent_level,))
    child = MultiStepNode(
        name="child", output="child_out", inputs=(own_level,), parents=(parent,)
    )
    dag = MultiStepDAG(
        nodes=(parent, child),
        objective=SingleTargetObjective(NumericalTarget("child_out")),
        context=MultiStepContext(ContextMode.PARENT_INPUTS_OUTPUTS),
    )
    ref = _EvaluationRef(index=0, node="parent")
    historical_parent = NodeMeasurement(
        node="parent",
        inputs={"p": "lo"},
        output=1.5,
        experiment_id="exp-1",
    )
    data = MultiStepData.empty().add(historical_parent)
    data.validate(dag)

    contexts: dict = {}
    with pytest.raises(IncompatibilityError, match="not an active level"):
        register_action(
            contexts,
            0,
            experiment_id="exp-2",
            node="child",
            inputs={"c": "b", "p": "lo", "parent_out": 1.5},
            parent_refs={"parent": ref},
            data=data,
            dag=dag,
        )
    assert contexts == {}

    contexts, _ = register_action(
        contexts,
        0,
        experiment_id="exp-2",
        node="child",
        inputs={"c": "a", "p": "lo", "parent_out": 1.5},
        parent_refs={"parent": ref},
        data=data,
        dag=dag,
    )
    pending = contexts["exp-2"].pending["child"]
    assert dict(pending.inputs) == {"c": "a", "p": "lo", "parent_out": 1.5}
    assert dict(pending.parent_refs) == {"parent": ref}
    assert pending.parent_refs["parent"] is ref


def _make_direct_predicted_mean_refit_case():
    """Build two roots where the second uses PREDICTED_MEAN and a numeric condition."""
    from baybe.multistep.dag import FeasibilityCondition
    from baybe.multistep.data import MultiStepData, NodeMeasurement
    from baybe.objectives.pareto import ParetoObjective
    from baybe.recommenders.pure.experimental_feasibility import (
        InfeasibleMeasurementMode,
    )

    x0 = NumericalContinuousParameter("x0", bounds=(0.0, 1.0))
    x1 = NumericalContinuousParameter("x1", bounds=(0.0, 1.0))
    first = MultiStepNode(name="first", output="y1", inputs=(x0,))
    second = MultiStepNode(
        name="second",
        output="y2",
        inputs=(x1,),
        feasibility_conditions=(
            FeasibilityCondition(column="y2", operator=">=", threshold=1.0),
        ),
        infeasible_measurement_mode=InfeasibleMeasurementMode.PREDICTED_MEAN,
    )
    dag = MultiStepDAG(
        nodes=(first, second),
        objective=ParetoObjective(
            targets=(NumericalTarget("y1"), NumericalTarget("y2"))
        ),
    )
    data = MultiStepData.empty().add(
        NodeMeasurement(node="first", inputs={"x0": 0.1}, output=1.0),
        NodeMeasurement(node="first", inputs={"x0": 0.5}, output=2.0),
        NodeMeasurement(node="first", inputs={"x0": 0.9}, output=3.0),
        NodeMeasurement(node="second", inputs={"x1": 0.1}, output=2.0),
        NodeMeasurement(node="second", inputs={"x1": 0.3}, output=3.0),
        NodeMeasurement(node="second", inputs={"x1": 0.5}, output=4.0),
        NodeMeasurement(node="second", inputs={"x1": 0.7}, output=5.0),
    )
    return dag, data


def test_product_free_campaign_predicted_mean_fit_avoids_products(monkeypatch):
    """A valid multi-node PREDICTED_MEAN campaign fit passes without products."""
    import baybe.multistep.data.data as data_module
    from baybe.multistep.campaign import MultiStepCampaign
    from baybe.multistep.data import NodeMeasurement

    dag, data = _make_direct_predicted_mean_refit_case()
    data = data.add(NodeMeasurement(node="second", inputs={"x1": 0.9}, output=0.0))
    campaign = MultiStepCampaign(dag=dag, data=data)
    product_calls = _forbid_product_builders(monkeypatch)

    auxiliary_calls: list[tuple] = []
    original = data_module._predicted_mean_rows

    def counting(*args, **kwargs):
        auxiliary_calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(data_module, "_predicted_mean_rows", counting)

    campaign._fit_node_models()

    assert auxiliary_calls
    assert product_calls == []
    for args, _ in auxiliary_calls:
        successes, failures = args[2], args[3]
        assert successes
        assert failures
        assert all(values["y2"] >= 1.0 for _, values in successes)
    assert set(campaign.model._node_surrogates) == {"first", "second"}
    assert set(campaign.model._feasibility_models) == {"second"}
    for surrogates in campaign.model._node_surrogates.values():
        for surrogate in surrogates.values():
            assert isinstance(surrogate._searchspace, _ConfigurationSpace)
