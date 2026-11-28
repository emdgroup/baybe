"""Happy-path smoke tests for the multi-step package boundaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from baybe.multistep import MultiStepDAG, MultiStepNode
from baybe.multistep.dag import MultiStepContext
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget


@pytest.fixture(name="dag")
def fixture_dag():
    """Create a two-node chain with one input per node."""
    root = MultiStepNode(
        name="root",
        output="root_output",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    child = MultiStepNode(
        name="child",
        output="utility",
        inputs=(NumericalContinuousParameter("z", (0.0, 1.0)),),
        parents=(root,),
    )
    return MultiStepDAG(
        nodes=(root, child),
        objective=NumericalTarget("utility").to_objective(),
        product_free=True,
    )


def test_dag_happy_path_exposes_topology_and_context_inputs(dag):
    """The DAG orders its nodes and exposes the parent output as a child feature."""
    assert dag.topological_order == ("root", "child")
    assert dag.final_nodes == ("child",)
    assert dag.node_by_name["child"].inputs[0].name == "z"
    assert MultiStepContext().input_names(dag.node_by_name["child"]) == (
        "z",
        "root_output",
    )


def test_layout_happy_path_transforms_a_valid_configuration(dag):
    """A valid configuration validates and maps to the factorized comp-rep."""
    layout = dag._configuration_space
    configuration = {"x": 0.25, "z": 0.75}

    layout.validate(configuration)
    transformed = layout.transform(pd.DataFrame([configuration]))

    assert tuple(transformed.columns) == layout.comp_rep_columns
    assert tuple(layout.scaling_bounds.columns) == layout.comp_rep_columns
    assert transformed.shape == (1, len(layout.comp_rep_columns))
    assert np.isfinite(transformed.to_numpy()).all()


def test_data_happy_path_plans_the_next_executable_node(dag):
    """An empty store offers exactly the root as the first fresh action."""
    from baybe.multistep.data import MultiStepData, make_executable_plans

    data = MultiStepData.empty()
    plans = make_executable_plans(dag, data, data._contexts, mode="process")

    assert [plan.node for plan in plans] == ["root"]
    assert plans[0].is_new
    # A fresh plan must complete the whole process, so both nodes are charged.
    assert plans[0].remaining_cost == pytest.approx(2.0)


def test_campaign_happy_path_advances_from_root_to_child(dag):
    """A normal campaign run recommends the root first and the child next."""
    from baybe.multistep import (
        MREI,
        MultiStepCampaign,
        MultiStepData,
        NodeMeasurement,
    )

    data = MultiStepData.empty().add(
        NodeMeasurement(node="root", inputs={"x": 0.0}, output=0.0),
        NodeMeasurement(node="root", inputs={"x": 1.0}, output=1.0),
    )
    # MREI is a stock acquisition, which the product-free contract reserves for
    # the direct pKGFN policy, so this boundary test uses the legacy search-space
    # path with the same node topology.
    stock_dag = MultiStepDAG(nodes=dag.nodes, objective=dag.objective)
    campaign = MultiStepCampaign.from_dag(stock_dag, acquisition_function=MREI())
    campaign.data = data

    root_action = campaign.recommend()

    assert root_action["node"].tolist() == ["root"]
    assert root_action["x"].between(0.0, 1.0).all()

    campaign.add_measurements(root_action.assign(root_output=0.5))
    child_action = campaign.recommend()

    assert child_action["node"].tolist() == ["child"]
    assert child_action["root_output"].tolist() == [0.5]
