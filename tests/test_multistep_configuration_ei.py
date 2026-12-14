"""Tests for ordinary Monte Carlo EI over complete multi-step configurations."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from baybe._optional.info import CHEM_INSTALLED
from baybe.acquisition import qExpectedImprovement
from baybe.exceptions import IncompatibilityError, IncompatibleAcquisitionFunctionError
from baybe.multistep import (
    FeasibilityCondition,
    MultiStepCampaign,
    MultiStepCampaignConfig,
    MultiStepDAG,
    MultiStepNode,
)
from baybe.multistep.layout import (
    make_comp_rep_acquisition,
    optimize_configuration,
    optimize_configuration_comp_rep,
)
from baybe.parameters.categorical import CategoricalParameter
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.targets.numerical import NumericalTarget


@pytest.fixture(name="mixed_parameters")
def fixture_mixed_parameters():
    """Create numerical discrete and continuous parameters."""
    return (
        NumericalDiscreteParameter("choice", (0.0, 1.0, 2.0)),
        NumericalContinuousParameter("x", (0.0, 1.0)),
    )


def test_configuration_layout_samples_n_rows_without_global_rng(mixed_parameters):
    """Sample independent rows without advancing the global Torch RNG."""
    from baybe.multistep.layout import _ConfigurationSpace

    space = _ConfigurationSpace.from_parameters(mixed_parameters)
    torch_state = torch.random.get_rng_state()

    frame = space.sample(sampling_seed=7, n_rows=32)

    assert list(frame.columns) == list(space.parameter_names)
    assert len(frame) == 32
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    for parameter in space.parameters:
        if parameter.is_discrete:
            assert set(frame[parameter.name]) <= set(parameter.active_values)
        else:
            assert (
                frame[parameter.name]
                .between(parameter.bounds.lower, parameter.bounds.upper)
                .all()
            )


@pytest.mark.parametrize("seed", [7, 19], ids=["seed-7", "seed-19"])
def test_configuration_layout_samples_only_active_discrete_levels(seed):
    """Exclude inactive categorical levels from every sampled configuration."""
    from baybe.multistep.layout import _ConfigurationSpace

    parameter = CategoricalParameter("kind", ("a", "b", "c"), active_values=("b", "c"))
    space = _ConfigurationSpace.from_parameters((parameter,))

    frame = space.sample(sampling_seed=seed, n_rows=64)

    assert len(frame) == 64
    assert set(frame["kind"]) == {"b", "c"}
    assert "a" not in frame["kind"].values


@pytest.mark.skipif(not CHEM_INSTALLED, reason="Chem dependencies not installed.")
def test_substance_configuration_sampling_keeps_ids_out_of_fingerprint_features():
    """Sample molecule IDs as labels and transform them to fingerprint columns."""
    from baybe.parameters import SubstanceParameter
    from baybe.parameters.enum import SubstanceEncoding

    parameter = SubstanceParameter(
        "molecule_id",
        {"mol-a": "CCO", "mol-b": "CCN"},
        encoding=SubstanceEncoding.ECFP,
        decorrelate=False,
    )
    node = MultiStepNode(name="only", output="utility", inputs=(parameter,))
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    campaign = MultiStepCampaign.from_dag(dag)

    sampled = campaign.sample_configuration(sampling_seed=7)
    features = dag._configuration_space.transform(sampled[["molecule_id"]])

    assert sampled.loc[0, "molecule_id"] in {"mol-a", "mol-b"}
    assert "molecule_id" not in features.columns
    assert tuple(features.columns) == parameter.comp_rep_columns
    assert all(column.startswith("molecule_id_ECFP_") for column in features)


@pytest.mark.parametrize("n_rows", [0, -1], ids=["zero", "negative"])
def test_configuration_layout_rejects_nonpositive_row_count(mixed_parameters, n_rows):
    """Reject requests for fewer than one sample."""
    from baybe.multistep.layout import _ConfigurationSpace

    space = _ConfigurationSpace.from_parameters(mixed_parameters)
    with pytest.raises(ValueError, match="n_rows"):
        space.sample(sampling_seed=7, n_rows=n_rows)


def test_parameterless_configuration_layout_samples_requested_rows():
    """Preserve the empty one-row configuration and support multiple rows."""
    from baybe.multistep.layout import _ConfigurationSpace

    space = _ConfigurationSpace.from_parameters(())
    assert space.sample(sampling_seed=7).shape == (1, 0)
    assert space.sample(sampling_seed=7, n_rows=3).shape == (3, 0)


@pytest.fixture(name="campaign")
def fixture_campaign():
    """Create a one-node numerical campaign with one owned parameter."""
    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    return MultiStepCampaign.from_dag(
        dag,
        campaign_config=MultiStepCampaignConfig(
            n_mc_samples=2, num_restarts=1, raw_samples=1
        ),
    )


def test_missing_complete_reference_fails_before_fit_or_id_allocation(
    campaign, monkeypatch
):
    """Reject EI without a full success reference before fitting any node model."""

    def fail_if_fitted():
        raise AssertionError("models must not be fit without a complete reference")

    monkeypatch.setattr(campaign, "_fit_node_models", fail_if_fitted)
    with pytest.raises(IncompatibilityError, match="complete successful"):
        campaign.recommend_configuration(sampling_seed=17)

    assert not campaign.data._contexts


@pytest.mark.parametrize(
    ("kwargs", "exception", "message"),
    [
        pytest.param(
            {"sampling_seed": True},
            TypeError,
            "sampling_seed must be an integer",
            id="bool-seed",
        ),
        pytest.param(
            {"sampling_seed": -1},
            ValueError,
            "sampling_seed must be at least 0",
            id="negative-seed",
        ),
    ],
)
def test_recommendation_arguments_are_validated_before_state_change(
    campaign, kwargs, exception, message
):
    """Reject invalid per-call seeds before the campaign state changes."""
    with pytest.raises(exception, match=message):
        campaign.recommend_configuration(**kwargs)

    assert campaign.data._experiment_counter == 0
    assert not campaign.data._contexts
    assert campaign.data._experiment_counter == 0


@pytest.mark.parametrize(
    ("settings", "exception", "message"),
    [
        pytest.param({"n_mc_samples": True}, TypeError, "n_mc_samples", id="bool"),
        pytest.param({"n_mc_samples": 0}, ValueError, "n_mc_samples", id="zero"),
        pytest.param(
            {"num_restarts": 3, "raw_samples": 2},
            ValueError,
            "raw_samples",
            id="insufficient-raw-samples",
        ),
    ],
)
def test_campaign_configuration_validates_optimization_budget(
    settings, exception, message
):
    """Validate fixed optimizer settings when building the campaign config."""
    with pytest.raises(exception, match=message):
        MultiStepCampaignConfig(**settings)


def test_campaign_configuration_cannot_be_reassigned(campaign):
    """Keep the campaign's recommendation settings fixed for its lifetime."""
    from attrs.exceptions import FrozenAttributeError

    with pytest.raises(FrozenAttributeError):
        campaign.campaign_config = MultiStepCampaignConfig()


def test_recommendation_accepts_discrete_parameters_before_reference_check():
    """Validate categorical parameters before reporting absent references."""
    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(CategoricalParameter("kind", ("a", "b")),),
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    campaign = MultiStepCampaign.from_dag(dag)

    def fail_if_fitted():
        raise AssertionError("models must not be fit for unsupported parameters")

    campaign._fit_node_models = fail_if_fitted
    with pytest.raises(
        IncompatibilityError,
        match="requires at least one complete successful process reference",
    ):
        campaign.recommend_configuration(sampling_seed=7)

    assert campaign.data._experiment_counter == 0
    assert not campaign.data._contexts


def test_unsupported_acquisition_fails_before_fit_or_identifier_allocation(
    campaign, monkeypatch
):
    """Reject non-EI methods before model fitting or a reserved identifier."""

    def fail_if_fitted():
        raise AssertionError("unsupported acquisitions must fail before fitting")

    campaign = MultiStepCampaign.from_dag(
        campaign.dag,
        campaign_config=MultiStepCampaignConfig(
            configuration_acquisition_function="qUCB",
            n_mc_samples=2,
            num_restarts=1,
            raw_samples=1,
        ),
    )
    monkeypatch.setattr(campaign, "_fit_node_models", fail_if_fitted)
    with pytest.raises(IncompatibleAcquisitionFunctionError, match="only BayBE qEI"):
        campaign.recommend_configuration(sampling_seed=11)

    assert campaign.data._experiment_counter == 0
    assert not campaign.data._contexts


def test_incompatible_sampler_api_fails_before_fit(campaign, monkeypatch):
    """Reject an installed sampler API missing required keywords pre-fit."""
    from botorch.sampling.get_sampler import get_sampler

    def unsupported_sampler():
        return get_sampler

    monkeypatch.setattr("botorch.sampling.get_sampler.get_sampler", unsupported_sampler)

    def fail_if_fitted():
        raise AssertionError("incompatible APIs must fail before fitting")

    monkeypatch.setattr(campaign, "_fit_node_models", fail_if_fitted)
    with pytest.raises(IncompatibleAcquisitionFunctionError, match="lacks required"):
        campaign.recommend_configuration(sampling_seed=12)

    assert campaign.data._experiment_counter == 0
    assert not campaign.data._contexts


def test_mixed_optimizer_options_are_verified_before_fit(monkeypatch):
    """Reject a mixed optimizer that cannot verify the required options pre-fit."""
    from botorch.optim import optimize_acqf_mixed_alternating

    from baybe.multistep.layout import (
        validate_configuration_optimization_api,
    )

    def undocumented_optimizer(
        acq_function,
        bounds,
        discrete_dims=None,
        cat_dims=None,
        options=None,
        q=1,
        raw_samples=1024,
        num_restarts=20,
        post_processing_func=None,
        sequential=True,
        fixed_features=None,
        inequality_constraints=None,
        equality_constraints=None,
        return_acq_values=True,
    ):
        return optimize_acqf_mixed_alternating(
            acq_function=acq_function,
            bounds=bounds,
            discrete_dims=discrete_dims,
            cat_dims=cat_dims,
            options=options,
            q=q,
            raw_samples=raw_samples,
            num_restarts=num_restarts,
            post_processing_func=post_processing_func,
            sequential=sequential,
            fixed_features=fixed_features,
            inequality_constraints=inequality_constraints,
            equality_constraints=equality_constraints,
            return_acq_values=return_acq_values,
        )

    monkeypatch.setattr(
        "botorch.optim.optimize_acqf_mixed_alternating", undocumented_optimizer
    )

    with pytest.raises(IncompatibleAcquisitionFunctionError, match="options"):
        validate_configuration_optimization_api("qEI", has_discrete_parameters=True)


def test_real_failure_outputs_are_not_complete_ei_references(monkeypatch):
    """Do not use real prefix outputs as a terminal-utility EI reference."""
    root = MultiStepNode(
        name="root",
        output="root_output",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
        feasibility_conditions=(FeasibilityCondition("root_output", ">=", 0.0),),
    )
    child = MultiStepNode(
        name="child",
        output="utility",
        inputs=(NumericalContinuousParameter("z", (0.0, 1.0)),),
        parents=(root,),
    )
    dag = MultiStepDAG(
        nodes=(root, child), objective=NumericalTarget("utility").to_objective()
    )
    campaign = MultiStepCampaign.from_dag(dag)
    experiment_id = campaign.register_configuration({"x": 0.25, "z": 0.75}).iloc[0][
        "experiment_id"
    ]
    campaign.get_next_configuration_action(experiment_id)
    campaign.add_measurements(
        pd.DataFrame(
            [
                {
                    "experiment_id": experiment_id,
                    "node": "root",
                    "x": 0.25,
                    "root_output": -1.0,
                }
            ]
        )
    )
    assert campaign.data.complete_measurement_frame(dag).empty

    def fail_if_fitted():
        raise AssertionError("failed process prefixes must not reach fitting")

    monkeypatch.setattr(campaign, "_fit_node_models", fail_if_fitted)
    with pytest.raises(IncompatibilityError, match="complete successful"):
        campaign.recommend_configuration(sampling_seed=13)

    assert campaign.data._experiment_counter == 1
    assert set(campaign.data._contexts) == {experiment_id}


def test_historical_complete_process_reference_is_eligible(campaign, monkeypatch):
    """Accept a complete real process row without a configuration reservation."""
    import numpy as np

    import baybe.multistep.layout.configuration as configuration_acquisition

    campaign.acquisition_function = qExpectedImprovement()
    historical_action = campaign.recommend()
    historical_id = historical_action.iloc[0]["experiment_id"]
    campaign.add_measurements(historical_action.assign(utility=3.0))
    seen_references = []
    seen_seeds = {}
    monkeypatch.setattr(campaign, "_fit_node_models", lambda: None)

    def make_acquisition(
        model,
        references,
        acquisition_function,
        *,
        sampling_seed,
        n_mc_samples,
        cost,
    ):
        seen_references.append(references.copy())
        seen_seeds["mc"] = sampling_seed
        return object()

    def optimize(
        model, acquisition, *, sampling_seed, num_restarts, raw_samples, fixed=None
    ):
        seen_seeds["optimizer"] = sampling_seed
        return pd.DataFrame({"x": [0.75]})

    monkeypatch.setattr(
        configuration_acquisition,
        "make_configuration_acquisition",
        make_acquisition,
    )
    monkeypatch.setattr(
        configuration_acquisition,
        "optimize_configuration",
        optimize,
    )

    recommendation = campaign.recommend_configuration(sampling_seed=61)

    assert len(seen_references) == 1
    assert seen_references[0]["experiment_id"].tolist() == [historical_id]
    assert seen_references[0]["utility"].tolist() == [3.0]
    assert recommendation.loc[0, "experiment_id"] != historical_id
    assert recommendation.loc[0, "x"] == 0.75
    expected_seeds = np.random.SeedSequence(61).spawn(2)
    assert seen_seeds == {
        "mc": int(expected_seeds[0].generate_state(1, dtype="uint32")[0]),
        "optimizer": int(expected_seeds[1].generate_state(1, dtype="uint32")[0]),
    }


def test_recommend_configuration_continues_partial_attempt_with_fixed_history(
    monkeypatch,
):
    """Reuse an attempt ID and hold measured-node parameters fixed during EI."""
    import baybe.multistep.layout.configuration as configuration_acquisition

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
    dag = MultiStepDAG(
        nodes=(root, child), objective=NumericalTarget("utility").to_objective()
    )
    campaign = MultiStepCampaign.from_dag(
        dag,
        campaign_config=MultiStepCampaignConfig(
            n_mc_samples=2, num_restarts=1, raw_samples=1
        ),
    )
    baseline_id = campaign.register_configuration({"x": 0.1, "z": 0.2}).iloc[0][
        "experiment_id"
    ]
    action = campaign.get_next_configuration_action(baseline_id)
    campaign.add_measurements(action.assign(root_output=2.0))
    action = campaign.get_next_configuration_action(baseline_id)
    campaign.add_measurements(action.assign(utility=4.0))

    experiment_id = campaign.register_configuration({"x": 0.4, "z": 0.9}).iloc[0][
        "experiment_id"
    ]
    action = campaign.get_next_configuration_action(experiment_id)
    campaign.add_measurements(action.assign(root_output=1.0))

    monkeypatch.setattr(campaign, "_fit_node_models", lambda: None)
    monkeypatch.setattr(
        configuration_acquisition,
        "make_configuration_acquisition",
        lambda *args, **kwargs: object(),
    )
    fixed_values = {}

    def optimize(
        model, acquisition, *, sampling_seed, num_restarts, raw_samples, fixed
    ):
        fixed_values.update(fixed)
        return pd.DataFrame([{"x": 0.4, "z": 0.3}])

    monkeypatch.setattr(configuration_acquisition, "optimize_configuration", optimize)
    continued = campaign.recommend_configuration(
        sampling_seed=13,
        experiment_id=experiment_id,
    )
    action = campaign.get_next_configuration_action(experiment_id)

    assert fixed_values == {"x": 0.4}
    assert continued.loc[0, "experiment_id"] == experiment_id
    assert continued.loc[0, ["x", "z"]].tolist() == [0.4, 0.3]
    assert action.loc[0, ["node", "z", "root_output"]].tolist() == [
        "child",
        0.3,
        1.0,
    ]


def test_optimize_configuration_forwards_fixed_parameters(monkeypatch):
    """Pass pinned experimental values through the public optimizer wrapper."""
    import baybe.multistep.layout.configuration as configuration_acquisition

    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    observed_fixed = {}

    def optimize_comp_rep(
        model,
        acquisition,
        *,
        sampling_seed,
        num_restarts,
        raw_samples,
        batch_size,
        fixed,
        nonlinear_inequality_constraints=None,
    ):
        assert nonlinear_inequality_constraints is None
        observed_fixed.update(fixed)
        return torch.tensor([[0.25]], dtype=torch.double), torch.tensor(0.0)

    monkeypatch.setattr(
        configuration_acquisition,
        "optimize_configuration_comp_rep",
        optimize_comp_rep,
    )
    result = optimize_configuration(
        SimpleNamespace(dag=dag),
        object(),
        sampling_seed=7,
        num_restarts=1,
        raw_samples=1,
        fixed={"x": 0.25},
    )

    assert observed_fixed == {"x": 0.25}
    assert result.to_dict(orient="records") == [{"x": 0.25}]


def test_invalid_optimized_configuration_does_not_reserve_state(campaign, monkeypatch):
    """Validate the candidate again at the campaign boundary before reserving it."""
    import baybe.multistep.layout.configuration as configuration_acquisition

    registered = campaign.register_configuration({"x": 0.25})
    experiment_id = registered.iloc[0]["experiment_id"]
    campaign.get_next_configuration_action(experiment_id)
    campaign.add_measurements(
        pd.DataFrame(
            [
                {
                    "experiment_id": experiment_id,
                    "node": "only",
                    "x": 0.25,
                    "utility": 3.0,
                }
            ]
        )
    )
    monkeypatch.setattr(campaign, "_fit_node_models", lambda: None)
    monkeypatch.setattr(
        configuration_acquisition,
        "make_configuration_acquisition",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        configuration_acquisition,
        "optimize_configuration",
        lambda *args, **kwargs: pd.DataFrame({"x": [2.0]}),
    )
    prior_contexts = dict(campaign.data._contexts)
    prior_counter = campaign.data._experiment_counter

    with pytest.raises(
        IncompatibilityError, match="outside the allowed values or bounds"
    ):
        campaign.recommend_configuration(sampling_seed=71)

    assert campaign.data._contexts == prior_contexts
    assert campaign.data._experiment_counter == prior_counter


def test_optimizer_discrete_value_must_be_an_exact_member(monkeypatch):
    """Reject an optimizer value within tolerance but not in discrete setpoints."""
    import baybe.multistep.layout.configuration as configuration_acquisition

    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(NumericalDiscreteParameter("choice", (0.0, 1.0), tolerance=0.1),),
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    campaign = MultiStepCampaign.from_dag(dag)
    registered = campaign.register_configuration({"choice": 0.0})
    experiment_id = registered.iloc[0]["experiment_id"]
    campaign.get_next_configuration_action(experiment_id)
    campaign.add_measurements(
        pd.DataFrame(
            [
                {
                    "experiment_id": experiment_id,
                    "node": "only",
                    "choice": 0.0,
                    "utility": 3.0,
                }
            ]
        )
    )
    monkeypatch.setattr(campaign, "_fit_node_models", lambda: None)
    monkeypatch.setattr(
        configuration_acquisition,
        "make_configuration_acquisition",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        configuration_acquisition,
        "optimize_configuration",
        lambda *args, **kwargs: pd.DataFrame({"choice": [0.05]}),
    )
    prior_contexts = dict(campaign.data._contexts)
    prior_counter = campaign.data._experiment_counter

    with pytest.raises(IncompatibilityError, match="outside the allowed values"):
        campaign.recommend_configuration(sampling_seed=73)

    assert campaign.data._contexts == prior_contexts
    assert campaign.data._experiment_counter == prior_counter


def test_configuration_optimizer_rejects_nearby_discrete_setpoint(monkeypatch):
    """Reject a bounded optimizer candidate that is not an exact setpoint."""
    import importlib

    import torch
    from botorch.optim import optimize_acqf_mixed_alternating as installed_optimizer

    import baybe.multistep.layout.configuration as configuration_acquisition

    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(NumericalDiscreteParameter("choice", (0.0, 1.0), tolerance=0.1),),
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    model = SimpleNamespace(
        dag=dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )

    def optimize_nearby(
        acq_function,
        bounds,
        discrete_dims,
        cat_dims,
        options,
        q,
        raw_samples,
        num_restarts,
        sequential,
        fixed_features=None,
    ):
        """Return a finite in-bounds value between the allowed setpoints."""
        return torch.tensor([[0.05]], dtype=bounds.dtype, device=bounds.device), None

    optimize_nearby.__doc__ = installed_optimizer.__doc__
    monkeypatch.setattr(
        importlib.import_module("botorch.optim"),
        "optimize_acqf_mixed_alternating",
        optimize_nearby,
    )
    monkeypatch.setattr(
        configuration_acquisition,
        "_validate_optimizer_api",
        lambda **kwargs: None,
    )

    with pytest.raises(IncompatibilityError, match="outside the allowed values"):
        configuration_acquisition.optimize_configuration(
            model,
            make_comp_rep_acquisition(model, lambda points: points.sum(dim=-1)),
            sampling_seed=79,
            num_restarts=1,
            raw_samples=1,
        )


def test_configuration_ei_ignores_local_feasibility_threshold(campaign, monkeypatch):
    """Keep the local action threshold separate from configuration feasibility."""
    import baybe.multistep.layout.configuration as configuration_acquisition

    current = MultiStepCampaign.from_dag(
        campaign.dag,
        cost_mode="node",
        feasibility_threshold=0.9,
        campaign_config=MultiStepCampaignConfig(
            configuration_acquisition_function="qLogEI",
            configuration_feasibility_scope="node",
            n_mc_samples=2,
            num_restarts=1,
            raw_samples=1,
        ),
    )
    registered = current.register_configuration({"x": 0.25})
    experiment_id = registered.iloc[0]["experiment_id"]
    current.get_next_configuration_action(experiment_id)
    current.add_measurements(
        pd.DataFrame(
            [
                {
                    "experiment_id": experiment_id,
                    "node": "only",
                    "x": 0.25,
                    "utility": 3.0,
                }
            ]
        )
    )
    monkeypatch.setattr(current, "_fit_node_models", lambda: None)
    monkeypatch.setattr(
        current,
        "recommend",
        lambda *args, **kwargs: pytest.fail("local recommendation was invoked"),
    )
    monkeypatch.setattr(
        configuration_acquisition,
        "make_configuration_acquisition",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        configuration_acquisition,
        "optimize_configuration",
        lambda *args, **kwargs: pd.DataFrame({"x": [0.75]}),
    )

    recommendation = current.recommend_configuration(sampling_seed=67)

    assert recommendation["x"].tolist() == [0.75]


@pytest.mark.parametrize(
    ("minimize", "expected_best_f", "expected_ei"),
    [(False, 2.0, 0.75), (True, -2.0, 0.25)],
    ids=["maximize", "minimize"],
)
def test_qei_uses_model_mean_reference_and_objective_direction(
    campaign, monkeypatch, minimize, expected_best_f, expected_ei
):
    """Use controlled samples to verify BayBE's model-mean reference and EI formula."""
    import torch
    from botorch.models.deterministic import GenericDeterministicModel
    from botorch.sampling.base import MCSampler

    from baybe.multistep.layout import (
        make_configuration_acquisition,
    )

    dag = campaign.dag
    objective_target = NumericalTarget("utility", minimize=minimize)
    dag = MultiStepDAG(nodes=dag.nodes, objective=objective_target.to_objective())
    campaign.dag = dag
    reference_posterior_mean = 2.0
    adapter = GenericDeterministicModel(
        lambda X: torch.full(
            X.shape[:-1] + (1,),
            reference_posterior_mean,
            dtype=X.dtype,
            device=X.device,
        ),
        num_outputs=1,
    )
    base_model = SimpleNamespace(
        dag=dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )
    monkeypatch.setattr(
        "baybe.multistep.model._make_acquisition_model_adapter",
        lambda _model: adapter,
        raising=False,
    )

    class _FixedSampler(MCSampler):
        def __init__(self):
            super().__init__(sample_shape=torch.Size([4]), seed=13)

        def forward(self, posterior):
            """Return four analytically known raw target draws."""
            values = posterior.mean.new_tensor([1.0, 2.0, 3.0, 4.0])
            return values.reshape(4, 1, 1, 1).expand((4, *posterior.mean.shape))

    sampler_calls = []

    def get_fixed_sampler(posterior, sample_shape, *, seed=None):
        """Return controlled draws behind the installed BoTorch sampler API."""
        sampler_calls.append((sample_shape, seed))
        return _FixedSampler()

    monkeypatch.setattr("botorch.sampling.get_sampler.get_sampler", get_fixed_sampler)
    references = pd.DataFrame({"x": [0.25], "utility": [99.0]})

    acquisition = make_configuration_acquisition(
        base_model,
        references,
        "qEI",
        sampling_seed=13,
        n_mc_samples=4,
    )
    candidate = torch.tensor([[[0.5]]], dtype=torch.double)

    assert acquisition.best_f.item() == expected_best_f
    assert acquisition(candidate).item() == pytest.approx(expected_ei)
    assert sampler_calls == [(torch.Size([4]), 13)]


def test_scalarized_qei_uses_target_columns_in_objective_order(monkeypatch):
    """Build scalarized EI from real target columns and objective-ordered outputs."""
    import importlib

    import torch
    from botorch.models.deterministic import GenericDeterministicModel
    from botorch.sampling.base import MCSampler

    from baybe.multistep.layout import (
        make_configuration_acquisition,
    )
    from baybe.objectives.desirability import DesirabilityObjective

    node_a = MultiStepNode(
        name="a-node",
        output="target-a",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    node_b = MultiStepNode(
        name="b-node",
        output="target-b",
        inputs=(NumericalContinuousParameter("y", (0.0, 1.0)),),
    )
    objective = DesirabilityObjective(
        [
            NumericalTarget("target-b", minimize=True),
            NumericalTarget("target-a"),
        ],
        scalarizer="MEAN",
        require_normalization=False,
    )
    dag = MultiStepDAG(nodes=(node_a, node_b), objective=objective)
    adapter = GenericDeterministicModel(
        lambda X: X.new_tensor([2.0, 4.0]).expand(X.shape[:-1] + (2,)),
        num_outputs=2,
    )
    model = SimpleNamespace(
        dag=dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )
    monkeypatch.setattr(
        "baybe.multistep.model._make_acquisition_model_adapter",
        lambda _model: adapter,
        raising=False,
    )

    class _FixedSampler(MCSampler):
        def __init__(self):
            super().__init__(sample_shape=torch.Size([2]), seed=17)

        def forward(self, posterior):
            """Return two known, objective-ordered samples for both targets."""
            values = posterior.mean.new_tensor([[1.0, 5.0], [3.0, 7.0]])
            return values.reshape(2, 1, 1, 2).expand((2, *posterior.mean.shape))

    sampler_module = importlib.import_module("botorch.sampling.get_sampler")
    monkeypatch.setattr(
        sampler_module,
        "get_sampler",
        lambda posterior, sample_shape, *, seed=None: _FixedSampler(),
    )
    references = pd.DataFrame(
        {"x": [0.25], "y": [0.75], "target-a": [99.0], "target-b": [-99.0]}
    )

    acquisition = make_configuration_acquisition(
        model,
        references,
        "qEI",
        sampling_seed=17,
        n_mc_samples=2,
    )

    assert acquisition.best_f.item() == pytest.approx(1.5)
    candidate = torch.tensor([[[0.5, 0.5]]], dtype=torch.double)
    assert acquisition(candidate).item() == pytest.approx(1.0)


def test_qlogei_matches_botorch_with_identical_model_and_samples(campaign, monkeypatch):
    """Preserve BoTorch's smoothed log-EI, not log of a plug-in qEI estimate."""
    import torch
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.models.deterministic import GenericDeterministicModel
    from botorch.sampling.base import MCSampler

    from baybe.multistep.layout import (
        make_configuration_acquisition,
    )

    adapter = GenericDeterministicModel(
        lambda X: torch.full(X.shape[:-1] + (1,), 2.0, dtype=X.dtype, device=X.device),
        num_outputs=1,
    )
    model = SimpleNamespace(
        dag=campaign.dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )
    monkeypatch.setattr(
        "baybe.multistep.model._make_acquisition_model_adapter",
        lambda _model: adapter,
        raising=False,
    )

    class _FixedSampler(MCSampler):
        def __init__(self):
            super().__init__(sample_shape=torch.Size([4]), seed=23)

        def forward(self, posterior):
            """Return the same fixed samples to both acquisition constructors."""
            values = posterior.mean.new_tensor([1.0, 2.0, 3.0, 4.0])
            return values.reshape(4, 1, 1, 1).expand((4, *posterior.mean.shape))

    sampler_calls = []

    def get_fixed_sampler(posterior, sample_shape, *, seed=None):
        """Return controlled draws behind the installed BoTorch sampler API."""
        sampler_calls.append((sample_shape, seed))
        return _FixedSampler()

    monkeypatch.setattr("botorch.sampling.get_sampler.get_sampler", get_fixed_sampler)
    references = pd.DataFrame({"x": [0.25], "utility": [99.0]})
    actual = make_configuration_acquisition(
        model,
        references,
        "qLogEI",
        sampling_seed=23,
        n_mc_samples=4,
    )
    expected = qLogExpectedImprovement(
        model=adapter,
        best_f=2.0,
        sampler=_FixedSampler(),
        objective=campaign.dag.objective.to_botorch(),
        fat=True,
        tau_relu=1e-6,
        tau_max=1e-2,
    )
    candidate = torch.tensor([[[0.5]]], dtype=torch.double)

    assert actual(candidate).item() == pytest.approx(expected(candidate).item())
    assert sampler_calls == [(torch.Size([4]), 23)]


def test_mixed_optimizer_uses_exact_dimensions_without_global_product(monkeypatch):
    """Route twenty ten-valued inputs without touching the global product."""
    import torch

    from baybe.multistep.layout import optimize_configuration

    nodes = []
    parent = None
    for index in range(20):
        node = MultiStepNode(
            name=f"node-{index:02d}",
            output="utility" if index == 19 else f"output-{index:02d}",
            inputs=(
                NumericalDiscreteParameter(f"x{19 - index:02d}", tuple(range(10))),
            ),
            parents=() if parent is None else (parent,),
        )
        nodes.append(node)
        parent = node
    dag = MultiStepDAG(
        nodes=tuple(nodes), objective=NumericalTarget("utility").to_objective()
    )
    model = SimpleNamespace(
        dag=dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )

    from baybe.searchspace import SearchSpace

    def fail_if_materialized(*args, **kwargs):
        raise AssertionError("the complete configuration product was materialized")

    monkeypatch.setattr(SearchSpace, "from_product", fail_if_materialized)
    calls = {}

    def optimize_mixed(
        acq_function,
        bounds,
        discrete_dims=None,
        cat_dims=None,
        options=None,
        q=1,
        raw_samples=1024,
        num_restarts=20,
        post_processing_func=None,
        sequential=True,
        fixed_features=None,
        inequality_constraints=None,
        equality_constraints=None,
        return_acq_values=True,
    ):
        """Record the mixed optimizer contract and return a valid point."""
        calls.update(
            bounds=bounds,
            discrete_dims=discrete_dims,
            options=options,
            q=q,
            sequential=sequential,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
        )
        return torch.ones(
            (1, 20), dtype=bounds.dtype, device=bounds.device
        ), bounds.new_tensor(20.0)

    from botorch.optim import optimize_acqf_mixed_alternating as installed_optimizer

    optimize_mixed.__doc__ = installed_optimizer.__doc__
    monkeypatch.setattr("botorch.optim.optimize_acqf_mixed_alternating", optimize_mixed)
    candidate = optimize_configuration(
        model,
        acquisition=make_comp_rep_acquisition(model, lambda points: points.sum(dim=-1)),
        sampling_seed=31,
        num_restarts=3,
        raw_samples=12,
    )

    assert len(candidate.columns) == 20
    assert (candidate.iloc[0] == 1.0).all()
    assert calls["q"] == 1
    assert calls["sequential"] is True
    assert calls["num_restarts"] == 3
    assert calls["raw_samples"] == 12
    assert calls["discrete_dims"] == {index: tuple(range(10)) for index in range(20)}
    assert calls["options"] == {
        "initialization_strategy": "random",
        "maxiter_alternating": 64,
        "maxiter_discrete": 4,
        "maxiter_continuous": 8,
        "tol": 1e-8,
        "batch_limit": 1,
        "init_batch_limit": 64,
        "num_spray_points": 0,
        "max_discrete_values": 10**6,
    }


def test_continuous_optimizer_is_reproducible_and_restores_global_rng(
    campaign, monkeypatch
):
    """Scope optimizer randomness and make a seed reproduce its candidate."""
    import torch

    from baybe.multistep.layout import optimize_configuration

    model = SimpleNamespace(
        dag=campaign.dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )
    calls = {}

    def optimize_continuous(
        acq_function, bounds, q, num_restarts, raw_samples=None, options=None
    ):
        """Make the optimizer's candidate depend on the scoped Torch RNG."""
        calls.update(
            bounds=bounds,
            q=q,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options=options,
        )
        candidate = torch.rand((1, bounds.shape[-1]), dtype=bounds.dtype)
        return candidate, candidate.sum()

    monkeypatch.setattr("botorch.optim.optimize_acqf", optimize_continuous)
    torch.manual_seed(811)
    initial_state = torch.random.get_rng_state()
    expected_next = torch.rand(1)
    torch.random.set_rng_state(initial_state)

    acquisition = make_comp_rep_acquisition(model, lambda points: points.sum(dim=-1))
    first = optimize_configuration(
        model, acquisition, sampling_seed=19, num_restarts=2, raw_samples=5
    )
    actual_next = torch.rand(1)
    second = optimize_configuration(
        model, acquisition, sampling_seed=19, num_restarts=2, raw_samples=5
    )

    assert first.equals(second)
    assert torch.equal(actual_next, expected_next)
    assert calls["bounds"].shape == (2, 1)
    assert calls["q"] == 1
    assert calls["num_restarts"] == 2
    assert calls["raw_samples"] == 5
    assert calls["options"] == {"maxiter": 200, "batch_limit": 1}


def test_optimizer_failure_does_not_publish_a_configuration(campaign, monkeypatch):
    """Keep context state and identifier allocation unchanged on optimizer errors."""
    import baybe.multistep.layout.configuration as configuration_acquisition

    registered = campaign.register_configuration({"x": 0.25})
    experiment_id = registered.iloc[0]["experiment_id"]
    campaign.get_next_configuration_action(experiment_id)
    campaign.add_measurements(
        pd.DataFrame(
            [
                {
                    "experiment_id": experiment_id,
                    "node": "only",
                    "x": 0.25,
                    "utility": 3.0,
                }
            ]
        )
    )
    monkeypatch.setattr(campaign, "_fit_node_models", lambda: None)
    monkeypatch.setattr(
        configuration_acquisition,
        "make_configuration_acquisition",
        lambda *args, **kwargs: object(),
    )

    def fail_optimization(*args, **kwargs):
        raise RuntimeError("optimizer failed")

    monkeypatch.setattr(
        configuration_acquisition, "optimize_configuration", fail_optimization
    )
    prior_contexts = dict(campaign.data._contexts)
    prior_counter = campaign.data._experiment_counter

    with pytest.raises(RuntimeError, match="optimizer failed"):
        campaign.recommend_configuration(sampling_seed=29)

    assert campaign.data._contexts == prior_contexts
    assert campaign.data._experiment_counter == prior_counter


def test_parameterless_optimizer_returns_one_empty_row_without_api(monkeypatch):
    """Represent the sole empty configuration without importing an optimizer."""
    import baybe.multistep.layout.configuration as configuration_acquisition
    from baybe.multistep.layout import _ConfigurationSpace

    model = SimpleNamespace(
        dag=SimpleNamespace(_configuration_space=_ConfigurationSpace(()))
    )

    def fail_if_checked(*, has_discrete_parameters):
        raise AssertionError("no optimizer API is needed for an empty configuration")

    monkeypatch.setattr(
        configuration_acquisition,
        "_validate_optimizer_api",
        fail_if_checked,
    )

    result = configuration_acquisition.optimize_configuration(
        model,
        object(),
        sampling_seed=3,
        num_restarts=1,
        raw_samples=1,
    )

    assert result.shape == (1, 0)


def test_invalid_discrete_optimizer_result_is_rejected(monkeypatch):
    """Reject an optimizer's in-bounds value that is not an allowed choice."""
    import torch

    from baybe.multistep.layout import optimize_configuration

    node = MultiStepNode(
        name="only",
        output="utility",
        inputs=(NumericalDiscreteParameter("choice", (0.0, 1.0)),),
    )
    dag = MultiStepDAG(
        nodes=(node,), objective=NumericalTarget("utility").to_objective()
    )
    model = SimpleNamespace(
        dag=dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )

    def return_nonmember(
        acq_function,
        bounds,
        discrete_dims=None,
        cat_dims=None,
        options=None,
        q=1,
        raw_samples=1024,
        num_restarts=20,
        post_processing_func=None,
        sequential=True,
        fixed_features=None,
        inequality_constraints=None,
        equality_constraints=None,
        return_acq_values=True,
    ):
        return torch.tensor([[0.5]], dtype=torch.double), None

    from botorch.optim import optimize_acqf_mixed_alternating as installed_optimizer

    return_nonmember.__doc__ = installed_optimizer.__doc__
    monkeypatch.setattr(
        "botorch.optim.optimize_acqf_mixed_alternating", return_nonmember
    )
    with pytest.raises(IncompatibilityError, match="outside the allowed values"):
        optimize_configuration(
            model,
            make_comp_rep_acquisition(model, lambda points: points.sum(dim=-1)),
            sampling_seed=5,
            num_restarts=1,
            raw_samples=1,
        )


@pytest.mark.parametrize("acquisition_name", ["qEI", "qLogEI"])
def test_two_node_gp_acquisition_has_finite_value_gradient_and_fixed_samples(
    acquisition_name,
):
    """Exercise ordinary EI and a native sampler on a real two-node network GP."""
    import torch
    from botorch.models import SingleTaskGP

    from baybe.multistep import MultiStepModel
    from baybe.multistep.layout import (
        make_configuration_acquisition,
    )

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
    dag = MultiStepDAG(
        nodes=(root, child), objective=NumericalTarget("utility").to_objective()
    )
    node_models = {
        "root": SingleTaskGP(
            train_X=torch.tensor([[0.0], [1.0]], dtype=torch.double),
            train_Y=torch.tensor([[0.0], [1.0]], dtype=torch.double),
        ),
        "child": SingleTaskGP(
            train_X=torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double),
            train_Y=torch.tensor([[0.0], [1.0]], dtype=torch.double),
        ),
    }
    model = MultiStepModel.from_node_models(dag, node_models)
    references = pd.DataFrame({"x": [0.25], "z": [0.75], "utility": [100.0]})
    acquisition = make_configuration_acquisition(
        model,
        references,
        acquisition_name,
        sampling_seed=43,
        n_mc_samples=16,
    )
    candidate = torch.tensor([[0.4, 0.6]], dtype=torch.double).unsqueeze(-2)
    candidate.requires_grad_(True)

    first = acquisition(candidate)
    first_gradient = torch.autograd.grad(first.sum(), candidate)[0]
    sampler = acquisition.sampler
    first_base_samples = sampler.base_samples.detach().clone()
    second = acquisition(candidate)

    assert first.numel() == 1
    assert torch.isfinite(first).all()
    assert torch.isfinite(first_gradient).all()
    assert torch.isfinite(second).all()
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(sampler.base_samples, first_base_samples)


def test_campaign_recommendation_reserves_every_parameter_from_real_gp(
    monkeypatch,
):
    """Optimize a real two-node GP and reserve its full unprojected configuration."""
    import torch
    from botorch.models import SingleTaskGP

    from baybe.multistep import MultiStepModel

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
    dag = MultiStepDAG(
        nodes=(root, child), objective=NumericalTarget("utility").to_objective()
    )
    campaign = MultiStepCampaign.from_dag(
        dag,
        campaign_config=MultiStepCampaignConfig(
            n_mc_samples=16, num_restarts=2, raw_samples=8
        ),
    )
    first = campaign.register_configuration({"x": 0.25, "z": 0.75})
    experiment_id = first.iloc[0]["experiment_id"]
    campaign.get_next_configuration_action(experiment_id)
    campaign.add_measurements(
        pd.DataFrame(
            [
                {
                    "experiment_id": experiment_id,
                    "node": "root",
                    "x": 0.25,
                    "root_output": 0.5,
                }
            ]
        )
    )
    campaign.get_next_configuration_action(experiment_id)
    campaign.add_measurements(
        pd.DataFrame(
            [
                {
                    "experiment_id": experiment_id,
                    "node": "child",
                    "z": 0.75,
                    "root_output": 0.5,
                    "utility": 0.8,
                }
            ]
        )
    )
    campaign.model = MultiStepModel.from_node_models(
        dag,
        {
            "root": SingleTaskGP(
                train_X=torch.tensor([[0.0], [1.0]], dtype=torch.double),
                train_Y=torch.tensor([[0.0], [1.0]], dtype=torch.double),
            ),
            "child": SingleTaskGP(
                train_X=torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double),
                train_Y=torch.tensor([[0.0], [1.0]], dtype=torch.double),
            ),
        },
        num_network_samples=16,
        sampling_seed=5,
    )
    monkeypatch.setattr(campaign, "_fit_node_models", lambda: None)

    recommendation = campaign.recommend_configuration(
        sampling_seed=47,
    )

    assert list(recommendation.columns) == ["experiment_id", "x", "z"]
    assert recommendation.loc[0, "experiment_id"] == "exp-2"
    assert 0.0 <= recommendation.loc[0, "x"] <= 1.0
    assert 0.0 <= recommendation.loc[0, "z"] <= 1.0
    reserved = campaign.data._contexts["exp-2"].configuration
    assert reserved == {
        "x": recommendation.loc[0, "x"],
        "z": recommendation.loc[0, "z"],
    }


def test_make_comp_rep_acquisition_wraps_a_q1_value_function():
    """Pass q=1 comp-rep rows to the value function and return one value per batch."""

    def value(X):
        return X.sum(dim=-1)

    model = SimpleNamespace()
    acquisition = make_comp_rep_acquisition(model, value)
    candidates = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]], dtype=torch.double)

    result = acquisition(candidates)

    assert result.shape == (2,)
    assert torch.equal(result, torch.tensor([3.0, 7.0], dtype=torch.double))


def test_optimize_configuration_comp_rep_returns_the_wrapper_point(campaign):
    """Return the same comp-rep candidate that the DataFrame wrapper encodes."""
    space = campaign.dag._configuration_space
    model = SimpleNamespace(
        dag=campaign.dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )

    def value(X):
        return -((X - 0.75) ** 2).sum(dim=-1)

    point, _ = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=5,
        num_restarts=1,
        raw_samples=4,
    )
    configuration = optimize_configuration(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=5,
        num_restarts=1,
        raw_samples=4,
    )

    assert point.shape == (1, len(space.comp_rep_columns))
    assert configuration.loc[0, "x"] == pytest.approx(point[0, 0].item())


def test_fixed_code_space_pins_a_discrete_level_and_a_continuous_value(
    mixed_parameters,
):
    """Decode pinned and free parameters in computational order."""
    from baybe.multistep.layout.configuration import (
        _ConfigurationCodeSpace,
        _ConfigurationSpace,
    )

    parameters = (*mixed_parameters, CategoricalParameter("kind", ("a", "b", "c")))
    space = _ConfigurationSpace.from_parameters(parameters)
    discrete = next(p for p in space.parameters if p.is_discrete)
    continuous = next(p for p in space.parameters if p.is_continuous)
    pinned = {discrete.name: discrete.active_values[0], continuous.name: 0.0}
    code_space = _ConfigurationCodeSpace.from_layout(space, fixed=pinned)
    expected_dim = sum(
        p.name not in pinned and len(p.active_values) > 1
        for p in space._discrete_parameters
    ) + sum(p.name not in pinned for p in space._continuous_parameters)
    assert code_space.dimension == expected_dim
    decoded = code_space.decode(
        code_space.bounds_as_tensor(dtype=torch.double, device="cpu")[0].reshape(1, -1)
    )
    mapping = dict(zip(space.comp_rep_columns, decoded[0].tolist(), strict=True))
    assert mapping[continuous.name] == pytest.approx(0.0)
    expected = discrete.comp_df.loc[pinned[discrete.name]]
    for column in discrete.comp_rep_columns:
        assert mapping[column] == pytest.approx(float(expected[column]))


def test_fixed_code_space_rejects_a_non_active_level():
    """Reject declared but inactive categorical values."""
    from baybe.multistep.layout.configuration import (
        _ConfigurationCodeSpace,
        _ConfigurationSpace,
    )

    parameter = CategoricalParameter("kind", ("a", "b", "c"), active_values=("b", "c"))
    space = _ConfigurationSpace.from_parameters((parameter,))
    with pytest.raises(IncompatibilityError, match="active"):
        _ConfigurationCodeSpace.from_layout(space, fixed={"kind": "a"})
    model = SimpleNamespace(
        dag=SimpleNamespace(_configuration_space=space),
        parameters=lambda: iter([torch.tensor(0.0, dtype=torch.double)]),
    )
    with pytest.raises(IncompatibilityError, match="active"):
        optimize_configuration_comp_rep(
            model,
            make_comp_rep_acquisition(model, lambda X: X.sum(dim=-1)),
            sampling_seed=5,
            num_restarts=1,
            raw_samples=4,
            fixed={"kind": "a"},
        )


@pytest.mark.parametrize(
    "fixed",
    [
        {"unknown": 0},
        {"x": float("nan")},
        {"x": float("inf")},
        {"x": True},
        {"x": "0"},
    ],
    ids=["unknown", "nan", "infinity", "bool", "type"],
)
def test_fixed_code_space_rejects_invalid_values(mixed_parameters, fixed):
    """Reject unknown names and invalid continuous values."""
    from baybe.multistep.layout.configuration import (
        _ConfigurationCodeSpace,
        _ConfigurationSpace,
    )

    with pytest.raises(IncompatibilityError):
        _ConfigurationCodeSpace.from_layout(
            _ConfigurationSpace.from_parameters(mixed_parameters), fixed=fixed
        )


def test_fixed_code_space_handles_zero_free_coordinates(mixed_parameters):
    """All pinned parameters have no optimizer coordinates."""
    from baybe.multistep.layout.configuration import (
        _ConfigurationCodeSpace,
        _ConfigurationSpace,
    )

    space = _ConfigurationSpace.from_parameters(mixed_parameters)
    pinned = {
        p.name: p.active_values[0] if p.is_discrete else float(p.bounds.lower)
        for p in space.parameters
    }
    code_space = _ConfigurationCodeSpace.from_layout(space, fixed=pinned)
    assert code_space.dimension == 0
    assert code_space.decode(torch.empty((1, 0), dtype=torch.double)).shape == (
        1,
        len(space.comp_rep_columns),
    )


def test_optimize_configuration_comp_rep_returns_point_and_value(campaign):
    """Return the acquisition value together with the comp-rep point."""
    model = SimpleNamespace(
        dag=campaign.dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )

    def value(X):
        return -((X - 0.5) ** 2).sum(dim=-1)

    point, score = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=5,
        num_restarts=1,
        raw_samples=4,
    )
    assert point.shape == (1, len(campaign.dag._configuration_space.comp_rep_columns))
    assert score.numel() == 1
    assert score.item() == pytest.approx(value(point).item())


@pytest.mark.parametrize(
    "fixed",
    [{"choice": 2.0}, {"choice": 2.0, "x": 0.25}],
    ids=["continuous-free", "all-pinned"],
)
def test_fixed_optimizer_returns_decoded_point_and_value(mixed_parameters, fixed):
    """Optimize or directly score a configuration with pinned inputs."""
    from baybe.multistep.layout import _ConfigurationSpace

    space = _ConfigurationSpace.from_parameters(mixed_parameters)
    model = SimpleNamespace(
        dag=SimpleNamespace(_configuration_space=space),
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )

    def value(X):
        return -((X - X.new_tensor([2.0, 0.75])) ** 2).sum(dim=-1)

    point, score = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=5,
        num_restarts=1,
        raw_samples=4,
        fixed=fixed,
    )
    assert point[0, 0].item() == 2.0
    assert point[0, 1].item() == pytest.approx(fixed.get("x", 0.75), abs=1e-4)
    assert score.item() == pytest.approx(value(point).item())


@pytest.mark.parametrize("pinned", [-1e-7, 1.0 + 1e-7], ids=["below", "above"])
@pytest.mark.parametrize("free", ["none", "continuous", "discrete"])
def test_optimizer_accepts_out_of_bounds_continuous_pin(pinned, free):
    """Keep historical continuous values even slightly outside declared bounds."""
    from baybe.multistep.layout import _ConfigurationSpace
    from baybe.multistep.layout.configuration import configuration_from_comp_rep

    parameters = [NumericalContinuousParameter("x", (0.0, 1.0))]
    if free == "continuous":
        parameters.append(NumericalContinuousParameter("y", (0.0, 1.0)))
    elif free == "discrete":
        parameters.append(NumericalDiscreteParameter("choice", (0.0, 1.0)))
    space = _ConfigurationSpace.from_parameters(parameters)
    model = SimpleNamespace(
        dag=SimpleNamespace(_configuration_space=space),
        parameters=lambda: iter([torch.tensor(0.0, dtype=torch.double)]),
    )
    x_index = space.comp_rep_columns.index("x")

    def value(X):
        if free == "none":
            return X[..., x_index]
        free_index = space.comp_rep_columns.index(
            "y" if free == "continuous" else "choice"
        )
        target = 0.5 if free == "continuous" else 1.0
        return X[..., x_index] - (X[..., free_index] - target) ** 2

    point, score = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=5,
        num_restarts=2,
        raw_samples=8,
        fixed={"x": pinned},
    )

    assert point[0, x_index].item() == pinned
    assert configuration_from_comp_rep(space, point).loc[0, "x"] == pinned
    if free != "none":
        free_index = space.comp_rep_columns.index(
            "y" if free == "continuous" else "choice"
        )
        assert point[0, free_index].item() == pytest.approx(
            0.5 if free == "continuous" else 1.0, abs=1e-4
        )
    assert score.item() == pytest.approx(pinned, abs=1e-8)


def test_fixed_optimizer_still_rejects_out_of_bounds_free_coordinate(monkeypatch):
    """A tolerated history pin must not exempt free optimizer coordinates."""
    from baybe.multistep.layout import _ConfigurationSpace

    space = _ConfigurationSpace.from_parameters(
        (
            NumericalContinuousParameter("x", (0.0, 1.0)),
            NumericalContinuousParameter("y", (0.0, 1.0)),
        )
    )
    model = SimpleNamespace(
        dag=SimpleNamespace(_configuration_space=space),
        parameters=lambda: iter([torch.tensor(0.0, dtype=torch.double)]),
    )

    def invalid_optimizer(acq_function, bounds, q, num_restarts, raw_samples, options):
        return torch.tensor([[1.1]], dtype=torch.double), torch.tensor(0.0)

    monkeypatch.setattr("botorch.optim.optimize_acqf", invalid_optimizer)

    with pytest.raises(IncompatibilityError, match="outside the bounds"):
        optimize_configuration_comp_rep(
            model,
            make_comp_rep_acquisition(model, lambda X: X.sum(dim=-1)),
            sampling_seed=5,
            num_restarts=1,
            raw_samples=4,
            fixed={"x": -1e-7},
        )


def test_fixed_optimizer_parameterless_scores_empty_row():
    """Evaluate the sole empty comp-rep row exactly once."""
    from baybe.multistep.layout import _ConfigurationSpace

    model = SimpleNamespace(
        dag=SimpleNamespace(_configuration_space=_ConfigurationSpace(())),
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )
    seen = []

    def value(X):
        seen.append(X.shape)
        return X.sum(dim=-1) + 3

    point, score = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=5,
        num_restarts=1,
        raw_samples=1,
    )
    assert point.shape == (1, 0)
    assert score.item() == 3
    assert seen == [(1, 0)]


def test_zero_dimensional_optimizer_float32_pin_at_lower_bound():
    """Accept a lower bound after both pin and bound round to float32."""
    from baybe.multistep.layout import _ConfigurationSpace

    space = _ConfigurationSpace.from_parameters(
        (NumericalContinuousParameter("x", (0.7, 1.0)),)
    )
    model = SimpleNamespace(
        dag=SimpleNamespace(_configuration_space=space),
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))]
        ),
    )
    point, score = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, lambda X: X.sum(dim=-1)),
        sampling_seed=5,
        num_restarts=1,
        raw_samples=1,
        fixed={"x": 0.7},
    )
    assert point.dtype == torch.float32
    assert point.item() == pytest.approx(0.7)
    assert score.item() == pytest.approx(0.7)


def test_float32_comp_rep_candidate_still_rejects_out_of_bounds():
    """Reject values genuinely outside the float32-represented bounds."""
    from baybe.multistep.layout.configuration import (
        _ConfigurationSpace,
        _validate_comp_rep_candidate,
    )

    space = _ConfigurationSpace.from_parameters(
        (NumericalContinuousParameter("x", (0.7, 1.0)),)
    )
    with pytest.raises(IncompatibilityError, match="outside the bounds"):
        _validate_comp_rep_candidate(torch.tensor([[0.69]], dtype=torch.float32), space)


def test_fixed_optimizer_mixed_path_respects_pinned_ohe_and_free_levels():
    """Keep a pinned one-hot block while optimizing a remaining discrete level."""
    from baybe.multistep.layout import _ConfigurationSpace

    parameters = (
        CategoricalParameter("kind", ("a", "b", "c"), active_values=("b", "c")),
        NumericalDiscreteParameter("choice", (0.0, 1.0, 2.0)),
        NumericalContinuousParameter("x", (0.0, 1.0)),
    )
    space = _ConfigurationSpace.from_parameters(parameters)
    model = SimpleNamespace(
        dag=SimpleNamespace(_configuration_space=space),
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )
    expected = torch.tensor(
        space.transform(
            pd.DataFrame([{"kind": "c", "choice": 2.0, "x": 0.25}])
        ).to_numpy(),
        dtype=torch.double,
    )

    def value(X):
        return -((X - expected) ** 2).sum(dim=-1)

    point, score = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=5,
        num_restarts=2,
        raw_samples=8,
        fixed={"kind": "c", "x": 0.25},
    )
    torch.testing.assert_close(point, expected)
    assert score.item() == pytest.approx(0.0)


def test_fixed_code_space_pinned_single_level_does_not_remove_free_coordinate():
    """A single-level pin does not consume a code coordinate before pinning."""
    from baybe.multistep.layout.configuration import (
        _ConfigurationCodeSpace,
        _ConfigurationSpace,
    )

    space = _ConfigurationSpace.from_parameters(
        (
            CategoricalParameter("kind", ("a", "b"), active_values=("a",)),
            NumericalContinuousParameter("x", (0.0, 1.0)),
        )
    )
    code_space = _ConfigurationCodeSpace.from_layout(space, fixed={"kind": "a"})
    assert code_space.dimension == 1
    decoded = code_space.decode(torch.tensor([[0.75]], dtype=torch.double))
    expected = space.transform(pd.DataFrame([{"kind": "a", "x": 0.75}]))
    torch.testing.assert_close(
        decoded, torch.tensor(expected.to_numpy(), dtype=torch.double)
    )


def test_optimizer_returns_optimizer_value_and_maximizer_reevaluates(
    campaign, monkeypatch
):
    """Keep optimizer scores distinct from fixed-seed terminal re-evaluation."""
    from baybe.multistep.layout import maximize_configuration_value

    model = SimpleNamespace(
        dag=campaign.dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )

    def optimizer(acq_function, bounds, q, num_restarts, raw_samples, options):
        return bounds.new_tensor([[0.25]]), bounds.new_tensor([99.0])

    monkeypatch.setattr("botorch.optim.optimize_acqf", optimizer)
    value = lambda X: X.sum(dim=-1)  # noqa: E731
    point, score = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=5,
        num_restarts=1,
        raw_samples=1,
    )
    maximum, best = maximize_configuration_value(
        model, value=value, num_restarts=1, raw_samples=1, seed=5, part="test"
    )
    assert score.item() == 99.0
    assert maximum.item() == 0.25
    torch.testing.assert_close(best, point.unsqueeze(-2))
