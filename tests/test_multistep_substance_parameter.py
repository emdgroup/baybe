"""Tests for substance parameters in product-free multi-step layouts."""

import pandas as pd
import pytest
import torch
from pandas.testing import assert_frame_equal

from baybe._optional.info import CHEM_INSTALLED
from baybe.multistep import MultiStepContext, MultiStepDAG, MultiStepNode
from baybe.multistep.acquisition.kgfn.direct import (
    DirectPartialKnowledgeGradientFN,
    _ActionSearchSpace,
)
from baybe.multistep.dag import ContextMode
from baybe.multistep.data import MultiStepData
from baybe.multistep.layout.configuration import (
    _ConfigurationCodeSpace,
    _ConfigurationSpace,
)
from baybe.objectives.single import SingleTargetObjective
from baybe.parameters import SubstanceParameter
from baybe.parameters.enum import SubstanceEncoding
from baybe.targets.numerical import NumericalTarget


@pytest.mark.skipif(
    not CHEM_INSTALLED, reason="Optional chem dependency not installed."
)
def test_product_free_layout_preserves_substance_fingerprint_features():
    """Fit layouts and discrete choices use molecular descriptors, not labels."""
    parameter = SubstanceParameter(
        "molecule_id",
        data={"ethane": "CC", "methane": "C", "methanol": "CO"},
        encoding=SubstanceEncoding.ECFP,
        decorrelate=False,
    )
    rows = pd.DataFrame({"molecule_id": list(parameter.active_values)})

    layout = _ConfigurationSpace.from_parameters((parameter,))
    expected = parameter.transform(rows["molecule_id"])
    assert layout.comp_rep_columns == parameter.comp_rep_columns
    assert layout.comp_rep_columns != ("molecule_id",)
    assert_frame_equal(layout.transform(rows), expected)

    code_space = _ConfigurationCodeSpace.from_layout(layout)
    assert code_space.cat_dims == {
        0: tuple(float(index) for index in range(len(parameter.active_values)))
    }
    assert not code_space.discrete_dims
    codes = torch.arange(len(parameter.active_values), dtype=torch.double).unsqueeze(-1)
    torch.testing.assert_close(
        code_space.decode(codes),
        torch.as_tensor(expected.to_numpy(copy=True), dtype=torch.double),
    )


@pytest.mark.skipif(
    not CHEM_INSTALLED, reason="Optional chem dependency not installed."
)
def test_multistep_surrogate_fits_on_substance_fingerprint_features():
    """The fitted node model uses fingerprint columns rather than molecule IDs."""
    from baybe.multistep.model import MultiStepModel

    parameter = SubstanceParameter(
        "molecule_id",
        data={"ethane": "CC", "methane": "C", "methanol": "CO"},
        encoding=SubstanceEncoding.ECFP,
        decorrelate=False,
    )
    node = MultiStepNode(name="root", output="energy", inputs=(parameter,))
    dag = MultiStepDAG(
        nodes=(node,),
        objective=SingleTargetObjective(NumericalTarget("energy")),
    )
    measurements = pd.DataFrame(
        {
            "molecule_id": list(parameter.active_values),
            "energy": [1.0, 2.0, 3.0],
        }
    )

    model = MultiStepModel(dag=dag, num_network_samples=2, sampling_seed=1)
    model.fit(None, dag.objective, measurements)

    searchspace = model._node_surrogates["root"]["energy"]._searchspace
    assert searchspace.comp_rep_columns == parameter.comp_rep_columns
    assert searchspace.comp_rep_columns != ("molecule_id",)


@pytest.mark.skipif(
    not CHEM_INSTALLED, reason="Optional chem dependency not installed."
)
def test_multistep_dag_accepts_substance_input_and_inherits_it_as_context():
    """The child context retains the parent's substance descriptor parameter."""
    molecule = SubstanceParameter(
        "molecule_id",
        data={"ethane": "CC", "methane": "C", "methanol": "CO"},
        encoding=SubstanceEncoding.ECFP,
        decorrelate=False,
    )
    root = MultiStepNode(name="proxy", output="proxy_value", inputs=(molecule,))
    child = MultiStepNode(
        name="experiment", output="experimental_value", parents=(root,)
    )
    dag = MultiStepDAG(
        nodes=(root, child),
        objective=SingleTargetObjective(NumericalTarget("experimental_value")),
        context=MultiStepContext(ContextMode.PARENT_INPUTS_OUTPUTS),
    )

    assert dag.context.input_names(child) == ("molecule_id", "proxy_value")
    assert dag.parameter_by_name["molecule_id"] is molecule
    assert dag._configuration_space.comp_rep_columns == molecule.comp_rep_columns
    molecule_context = [
        feature
        for feature in dag.context._features(child)
        if feature.source == "molecule_id"
    ]
    assert len(molecule_context) == 1
    assert molecule_context[0].parameter is molecule

    policy = DirectPartialKnowledgeGradientFN()
    policy.validate_context(dag, data=MultiStepData.empty(), batch_size=1)
    action_space = _ActionSearchSpace.from_layout(dag._configuration_space)
    assert action_space.cat_dims == {0: [0.0, 1.0, 2.0]}
    assert not action_space.discrete_dims
