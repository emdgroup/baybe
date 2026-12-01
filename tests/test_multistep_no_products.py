"""Every multi-step policy works without constructing a parameter product."""

from __future__ import annotations

import pytest
import torch

import baybe.multistep.acquisition.stock as acquisition_stock
from baybe.acquisition import qExpectedImprovement
from baybe.multistep import (
    DirectPartialKnowledgeGradientFN,
    ModelReferenceExpectedImprovement,
    MultiStepCampaign,
    MultiStepDAG,
    MultiStepData,
    MultiStepModel,
    MultiStepNode,
    NodeMeasurement,
)
from baybe.multistep.acquisition.kgfn.config import TerminalSearchProfile
from baybe.multistep.data import _EvaluationRef
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.targets.numerical import NumericalTarget


def _dag() -> MultiStepDAG:
    """Create a mixed-parameter two-node chain.

    Returns:
        The DAG with a root and a leaf.
    """
    root = MultiStepNode(
        name="root",
        output=("y", "z"),
        inputs=(
            NumericalDiscreteParameter("a", (0.0, 1.0, 2.0)),
            NumericalContinuousParameter("b", (0.0, 1.0)),
        ),
    )
    leaf = MultiStepNode(
        name="leaf",
        output="utility",
        inputs=(
            NumericalDiscreteParameter("c", (0.0, 1.0)),
            NumericalContinuousParameter("d", (0.0, 1.0)),
        ),
        parents=(root,),
    )
    return MultiStepDAG(
        nodes=(root, leaf),
        objective=NumericalTarget("utility").to_objective(),
    )


def _complete_design(n: int) -> list[dict[str, float]]:
    """Create complete configurations spanning both nodes.

    Args:
        n: Number of configurations.

    Returns:
        Parameter values for both nodes in each configuration.
    """
    return [
        {"a": float(i % 3), "b": i / 2, "c": float(i % 2), "d": i / 2} for i in range(n)
    ]


def _outputs(n: int) -> list[dict[str, float]]:
    """Create matching root and leaf outputs.

    Args:
        n: Number of output bundles.

    Returns:
        Output values for both nodes in each configuration.
    """
    return [
        {"y": float(i), "z": float(i) + 0.5, "utility": float(i) + 1.0}
        for i in range(n)
    ]


@pytest.mark.parametrize(
    "policy_factory",
    [
        qExpectedImprovement,
        lambda: ModelReferenceExpectedImprovement(
            reference="mean", n_reference_points=8, n_network_samples=8
        ),
        lambda: DirectPartialKnowledgeGradientFN(
            num_fantasies=1,
            search_profile=TerminalSearchProfile(
                num_network_samples=2,
                sampling_seed=0,
                raw_samples=2,
                num_restarts=1,
                reference_num_samples=4,
                reference_num_restarts=2,
                reference_raw_samples=4,
                ts_num_restarts_per_dim=1,
                ts_raw_samples_per_dim=2,
                num_ts=1,
                num_local=1,
                n_workers=1,
            ),
        ),
    ],
    ids=["stock-qei", "mrei-mean", "direct-pkgfn"],
)
# BoTorch forwards its alternating-optimizer tolerance to SciPy's L-BFGS-B options.
@pytest.mark.filterwarnings(
    "ignore:Unknown solver options.*tol:scipy.optimize.OptimizeWarning"
)
def test_policy_recommends_without_building_a_product(monkeypatch, policy_factory):
    from baybe.searchspace.continuous import SubspaceContinuous
    from baybe.searchspace.core import SearchSpace
    from baybe.searchspace.discrete import SubspaceDiscrete

    def forbidden(*args, **kwargs):
        raise AssertionError("a parameter product was constructed")

    monkeypatch.setattr(SearchSpace, "from_product", classmethod(forbidden))
    monkeypatch.setattr(SubspaceDiscrete, "from_product", classmethod(forbidden))
    monkeypatch.setattr(SubspaceContinuous, "from_product", classmethod(forbidden))
    monkeypatch.setattr(acquisition_stock, "_N_RESTARTS", 2)
    monkeypatch.setattr(acquisition_stock, "_N_RAW_SAMPLES", 8)

    torch.manual_seed(0)
    policy = policy_factory()
    campaign = MultiStepCampaign.from_dag(_dag(), acquisition_function=policy)
    if isinstance(policy, qExpectedImprovement):
        # Keep the smoke test cheap: the default network path count is 512.
        campaign.__dict__["model"] = MultiStepModel(campaign.dag, num_network_samples=8)
    measurements = []
    for i, (design, output) in enumerate(zip(_complete_design(3), _outputs(3))):
        experiment_id = f"exp-{i + 1}"
        measurements.extend(
            (
                NodeMeasurement(
                    node="root",
                    inputs={"a": design["a"], "b": design["b"]},
                    output={"y": output["y"], "z": output["z"]},
                    experiment_id=experiment_id,
                ),
                NodeMeasurement(
                    node="leaf",
                    inputs={
                        "c": design["c"],
                        "d": design["d"],
                        "y": output["y"],
                        "z": output["z"],
                    },
                    output=output["utility"],
                    experiment_id=experiment_id,
                    parent_refs={"root": _EvaluationRef(index=2 * i, node="root")},
                ),
            )
        )
    campaign.data = MultiStepData.empty().add(*measurements)

    recommendation = campaign.recommend()

    assert len(recommendation) == 1
    assert recommendation["node"].tolist() == ["root"]
