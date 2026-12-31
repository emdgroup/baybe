"""Tests for partial measurements."""

import re
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl
import pytest
from pytest import param

from baybe.acquisition import qLogNEHVI
from baybe.campaign import Campaign
from baybe.exceptions import IncompleteMeasurementsError, UnusedObjectWarning
from baybe.objectives import DesirabilityObjective, ParetoObjective
from baybe.parameters.numerical import NumericalDiscreteParameter
from baybe.recommenders import (
    BotorchRecommender,
    NaiveHybridSpaceRecommender,
    RandomRecommender,
    TwoPhaseMetaRecommender,
)
from baybe.searchspace import SearchSpace
from baybe.settings import Settings
from baybe.surrogates import MeanPredictionSurrogate, MultiStepNode, MultiStepSurrogate
from baybe.targets import NumericalTarget
from baybe.utils.dataframe import create_fake_input

desirability_targets = [
    NumericalTarget.normalized_ramp("t1", cutoffs=(0, 1)),
    NumericalTarget.normalized_ramp("t2", cutoffs=(0, 1), descending=True),
]


@pytest.mark.parametrize(
    "objective",
    [
        param(NumericalTarget("t1").to_objective(), id="single_target"),
        param(
            DesirabilityObjective(desirability_targets, as_pre_transformation=True),
            id="desirability",
        ),
    ],
)
def test_invalid_partial_measurements(campaign):
    """Objectives that require complete measurements raise an error when encountering
    incomplete measurements.
    """  # noqa: D205
    target_names = [t.name for t in campaign.targets]
    measurements = create_fake_input(campaign.parameters, campaign.targets, 2)
    measurements[target_names] = float("nan")
    with pytest.raises(
        IncompleteMeasurementsError,
        match=f"missing values for the following targets: "
        f"{re.escape(str(target_names))}",
    ):
        campaign.add_measurements(measurements)


@pytest.mark.parametrize(
    "wrapper",
    [
        pytest.param(lambda r: r, id="direct"),
        pytest.param(lambda r: TwoPhaseMetaRecommender(recommender=r), id="two-phase"),
    ],
)
@pytest.mark.parametrize(
    "target_values",
    [
        pytest.param([0.5, np.nan], id="partially-measured"),
        pytest.param([np.nan, np.nan], id="not-yet-measured"),
    ],
)
@pytest.mark.parametrize("backend", [pd, pl], ids=["pandas", "polars"])
def test_multi_step_allows_partial_measurements(wrapper, target_values, backend):
    """Allow partial targets only when the configured recommender uses multi-step."""
    searchspace = NumericalDiscreteParameter("x", [0, 1]).to_searchspace()
    objective = NumericalTarget("target").to_objective()
    surrogate = MultiStepSurrogate(
        [
            MultiStepNode("intermediate", MeanPredictionSurrogate(), parameters=("x",)),
            MultiStepNode(
                "target", MeanPredictionSurrogate(), parent_outputs=("intermediate",)
            ),
        ]
    )
    recommender = wrapper(BotorchRecommender(surrogate_model=surrogate))
    campaign = Campaign(searchspace, objective, recommender)
    measurements = backend.DataFrame(
        {"x": [0, 1], "intermediate": [0.1, 0.2], "target": target_values}
    )

    campaign.add_measurements(measurements)
    campaign.replace_batch(measurements)

    assert len(campaign.measurements) == 2
    if isinstance(recommender, TwoPhaseMetaRecommender):
        assert not recommender._has_switched


def test_random_recommender_accepts_partial_measurements():
    """Non-predictive recommenders do not use measurements for fitting."""
    recommender = RandomRecommender()
    assert recommender.supports_partial_measurements
    surrogate = MultiStepSurrogate(
        [MultiStepNode("target", MeanPredictionSurrogate(), parameters=("x",))]
    )
    assert TwoPhaseMetaRecommender(
        initial_recommender=recommender,
        recommender=BotorchRecommender(surrogate_model=surrogate),
    ).supports_partial_measurements
    campaign = Campaign(
        NumericalDiscreteParameter("x", [0, 1, 2]),
        NumericalTarget("target"),
        recommender,
    )
    measurements = pd.DataFrame({"x": [0, 1], "target": [0.0, np.nan]})
    campaign.add_measurements(measurements)
    assert len(campaign.measurements) == 2
    with pytest.warns(UnusedObjectWarning):
        recommendation = recommender.recommend(
            1, campaign.searchspace, campaign.objective, measurements
        )
    assert isinstance(recommendation, pd.DataFrame)
    assert len(recommendation) == 1
    with pytest.warns(UnusedObjectWarning):
        assert len(campaign.recommend(1)) == 1


@pytest.mark.parametrize(
    ("unsupported_phase", "method"),
    [
        pytest.param("initial", "add", id="initial-add"),
        pytest.param("later", "replace", id="later-replace"),
    ],
)
def test_two_phase_requires_partial_measurement_support_in_both_phases(
    unsupported_phase, method
):
    """Reject incomplete measurements when either phase cannot use them."""
    surrogate = MultiStepSurrogate(
        [MultiStepNode("target", MeanPredictionSurrogate(), parameters=("x",))]
    )
    capable = BotorchRecommender(surrogate_model=surrogate)
    regular = BotorchRecommender()
    initial, later = (
        (regular, capable) if unsupported_phase == "initial" else (capable, regular)
    )
    recommender = TwoPhaseMetaRecommender(
        initial_recommender=initial, recommender=later
    )
    campaign = Campaign(
        NumericalDiscreteParameter("x", [0, 1]), NumericalTarget("target"), recommender
    )
    complete = pd.DataFrame({"x": [0, 1], "target": [0.0, 1.0]})
    incomplete = pd.DataFrame({"x": [0, 1], "target": [0.0, np.nan]})
    assert not recommender.supports_partial_measurements
    if method == "replace":
        campaign.add_measurements(complete)
    with pytest.raises(IncompleteMeasurementsError, match="missing values"):
        if method == "add":
            campaign.add_measurements(incomplete)
        else:
            campaign.replace_batch(incomplete)
    if method == "replace":
        assert campaign.measurements["target"].tolist() == [0.0, 1.0]


@pytest.mark.parametrize(
    ("discrete", "continuous"),
    [
        pytest.param("random", "multi", id="both-supported"),
        pytest.param("regular", "multi", id="discrete-unsupported"),
        pytest.param("random", "regular", id="continuous-unsupported"),
        pytest.param("regular", "regular", id="both-unsupported"),
    ],
)
def test_naive_hybrid_requires_partial_measurement_support_from_both_recommenders(
    discrete, continuous
):
    """Enable partial measurements only when both subspace recommenders support them."""

    def make_multi_step():
        surrogate = MultiStepSurrogate(
            [MultiStepNode("target", MeanPredictionSurrogate(), parameters=("x",))]
        )
        return BotorchRecommender(surrogate_model=surrogate)

    disc_recommender = (
        RandomRecommender() if discrete == "random" else BotorchRecommender()
    )
    cont_recommender = (
        make_multi_step() if continuous == "multi" else BotorchRecommender()
    )
    recommender = NaiveHybridSpaceRecommender(
        disc_recommender=disc_recommender, cont_recommender=cont_recommender
    )
    expected = discrete == "random" and continuous == "multi"
    assert recommender.supports_partial_measurements == expected

    campaign = Campaign(
        NumericalDiscreteParameter("x", [0, 1]), NumericalTarget("target"), recommender
    )
    with (
        nullcontext()
        if expected
        else pytest.raises(IncompleteMeasurementsError, match="missing values")
    ):
        campaign.add_measurements(pd.DataFrame({"x": [0, 1], "target": [0.0, np.nan]}))


def test_regular_recommender_rejects_partial_measurements_directly():
    """Reject incomplete measurements before fitting when called without a campaign."""
    recommender = BotorchRecommender()
    searchspace = NumericalDiscreteParameter("x", [0, 1]).to_searchspace()
    objective = NumericalTarget("target").to_objective()
    measurements = pd.DataFrame({"x": [0, 1], "target": [0.0, np.nan]})

    with (
        patch.object(type(recommender._surrogate_model), "fit") as fit,
        pytest.raises(IncompleteMeasurementsError, match="missing values"),
    ):
        recommender.recommend(1, searchspace, objective, measurements)
    fit.assert_not_called()


def test_multi_step_rejects_a_node_without_training_data():
    """Accept partial measurements for storage but reject an untrainable node."""
    surrogate = MultiStepSurrogate(
        [
            MultiStepNode("intermediate", MeanPredictionSurrogate(), parameters=("x",)),
            MultiStepNode(
                "target", MeanPredictionSurrogate(), parent_outputs=("intermediate",)
            ),
        ]
    )
    campaign = Campaign(
        NumericalDiscreteParameter("x", [0, 1, 2]),
        NumericalTarget("target"),
        BotorchRecommender(surrogate_model=surrogate),
    )
    campaign.add_measurements(
        pd.DataFrame({"x": [0, 1], "intermediate": [0.1, 0.2], "target": [np.nan] * 2})
    )

    with (
        patch.object(MeanPredictionSurrogate, "_fit") as fit,
        pytest.raises(IncompleteMeasurementsError, match="node 'target'"),
    ):
        campaign.recommend(1)
    fit.assert_not_called()


@pytest.mark.parametrize("backend", [pd, pl], ids=["pandas", "polars"])
@pytest.mark.parametrize(
    "updates",
    [
        [("b", 2.0), ("c", 3.0), ("target", 4.0)],
        [("target", 4.0), ("b", 2.0), ("c", 3.0)],
    ],
    ids=["target-last", "target-first"],
)
def test_update_measurement_values_completes_four_step_chain_incrementally(
    backend, updates
):
    """Fit after each update without adding measurement rows."""
    surrogate = MultiStepSurrogate(
        [
            MultiStepNode("a", MeanPredictionSurrogate(), parameters=("x",)),
            MultiStepNode("b", MeanPredictionSurrogate(), parent_outputs=("a",)),
            MultiStepNode("c", MeanPredictionSurrogate(), parent_outputs=("b",)),
            MultiStepNode("target", MeanPredictionSurrogate(), parent_outputs=("c",)),
        ]
    )
    campaign = Campaign(
        NumericalDiscreteParameter("x", [0, 1]),
        NumericalTarget("target"),
        BotorchRecommender(surrogate_model=surrogate),
    )
    batch = backend.DataFrame(
        {
            "x": [0, 1],
            "a": [1.0, 2.0],
            "b": [np.nan, 3.0],
            "c": [np.nan, 4.0],
            "target": [np.nan, 5.0],
        }
    )
    campaign.add_measurements(batch)
    for column, value in updates:
        campaign.update_measurement_values(
            backend.DataFrame({"x": [0], column: [value]})
        )
        assert campaign.n_batches == 1
        assert len(campaign.measurements) == 2
        surrogate.fit(campaign.searchspace, campaign.objective, campaign.measurements)

    actual = campaign.measurements
    if backend is pl:
        actual = actual.to_pandas()
    pd.testing.assert_frame_equal(
        actual,
        pd.DataFrame(
            {
                "x": [0.0, 1.0],
                "a": [1.0, 2.0],
                "b": [2.0, 3.0],
                "c": [3.0, 4.0],
                "target": [4.0, 5.0],
            }
        ),
    )


def test_update_measurement_values_identifies_configurations():
    """Update only the selected configuration and batch, including existing values."""
    campaign = Campaign(
        SearchSpace.from_product(
            [
                NumericalDiscreteParameter("x", [0, 1]),
                NumericalDiscreteParameter("z", [0, 1]),
            ]
        ),
        NumericalTarget("target"),
        RandomRecommender(),
    )
    campaign.add_measurements(pd.DataFrame({"x": [0], "z": [0], "target": [1.0]}))
    campaign.add_measurements(
        pd.DataFrame({"x": [0, 0], "z": [0, 1], "target": [2.0, 3.0]})
    )
    campaign.update_measurement_values(
        pd.DataFrame({"x": [0], "z": [1], "target": [4.0]}), batch_index=1
    )
    assert campaign.drop_batch(0, dry_run=True)["target"][0] == 1.0
    assert campaign.drop_batch(1, dry_run=True)["target"][0] == 2.0
    assert campaign.drop_batch(1, dry_run=True)["target"][1] == 4.0
    campaign.update_measurement_values(
        pd.DataFrame({"x": [0], "z": [1], "target": [np.nan]})
    )
    assert pd.isna(campaign.drop_batch(1, dry_run=True)["target"][1])

    before = campaign.to_json()
    with pytest.raises(ValueError, match="measurement values"):
        campaign.update_measurement_values(pd.DataFrame({"x": [0], "z": [1]}))
    with pytest.raises(ValueError, match="unique"):
        campaign.update_measurement_values(
            pd.DataFrame({"x": [0, 0], "z": [1, 1], "target": [5.0, 6.0]})
        )
    with pytest.raises(ValueError, match="no matching"):
        campaign.update_measurement_values(
            pd.DataFrame({"x": [1], "z": [1], "target": [5.0]})
        )
    assert campaign.to_json() == before


def test_update_measurement_values_finds_batches_and_reports_collisions():
    """Find configurations and report ambiguous batch indices without changes."""
    campaign = Campaign(
        NumericalDiscreteParameter("x", [0, 1, 2]),
        NumericalTarget("target"),
        RandomRecommender(),
    )
    campaign.add_measurements(pd.DataFrame({"x": [0, 1], "target": [1.0, 2.0]}))
    campaign.add_measurements(pd.DataFrame({"x": [0], "target": [3.0]}))
    campaign.update_measurement_values(pd.DataFrame({"x": [1], "target": [4.0]}))
    assert campaign.drop_batch(0, dry_run=True)["target"][1] == 4.0

    before = campaign.to_json()
    with pytest.raises(ValueError, match=r"batches \[0, 1\]"):
        campaign.update_measurement_values(
            pd.DataFrame({"x": [1, 0], "target": [8.0, 5.0]})
        )
    assert campaign.to_json() == before
    campaign.update_measurement_values(
        pd.DataFrame({"x": [0], "target": [5.0]}), batch_index=1
    )
    assert campaign.drop_batch(0, dry_run=True)["target"][0] == 1.0
    assert campaign.drop_batch(1, dry_run=True)["target"][0] == 5.0

    campaign.add_measurements(pd.DataFrame({"x": [2, 2, 1], "target": [1.0, 2.0, 3.0]}))
    before = campaign.to_json()
    for batch_index in (None, 2):
        with pytest.raises(ValueError, match=r"batches \[2\]"):
            campaign.update_measurement_values(
                pd.DataFrame({"x": [2], "target": [6.0]}), batch_index=batch_index
            )
    assert campaign.to_json() == before
    campaign.update_measurement_values(
        pd.DataFrame({"x": [1], "target": [7.0]}), batch_index=-1
    )
    assert campaign.drop_batch(2, dry_run=True)["target"][2] == 7.0


@pytest.mark.parametrize("backend", [pd, pl], ids=["pandas", "polars"])
def test_update_measurement_values_multiple_rows(backend):
    """Update uniquely identified measurements across batches without moving rows."""
    campaign = Campaign(
        SearchSpace.from_product(
            [
                NumericalDiscreteParameter("x", [0, 1]),
                NumericalDiscreteParameter("z", [0, 1]),
            ]
        ),
        NumericalTarget("target"),
        RandomRecommender(),
    )
    campaign.add_measurements(
        backend.DataFrame({"x": [0, 1], "z": [0, 0], "target": [1.0, 2.0]})
    )
    campaign.add_measurements(backend.DataFrame({"x": [0], "z": [1], "target": [3.0]}))
    campaign.update_measurement_values(
        backend.DataFrame({"x": [0, 0], "z": [1, 0], "target": [5.0, 4.0]})
    )
    assert campaign.n_batches == 2
    assert list(campaign.drop_batch(0, dry_run=True)["target"]) == [4.0, 2.0]
    assert list(campaign.drop_batch(1, dry_run=True)["target"]) == [5.0]

    campaign.update_measurement_values(
        backend.DataFrame({"x": [0, 1], "z": [0, 0], "target": [6.0, 7.0]})
    )
    assert list(campaign.drop_batch(0, dry_run=True)["target"]) == [6.0, 7.0]
    assert isinstance(campaign.drop_batch(1, dry_run=True), backend.DataFrame)


def test_add_partial_measurements_keeps_replicates_separate():
    """Adding the same configuration twice creates separate measurement rows."""
    campaign = Campaign(
        NumericalDiscreteParameter("x", [0, 1]),
        NumericalTarget("target"),
        RandomRecommender(),
    )
    campaign.add_measurements(pd.DataFrame({"x": [0], "target": [np.nan]}))
    campaign.add_measurements(pd.DataFrame({"x": [0], "target": [2.0]}))
    assert campaign.n_batches == 2
    assert len(campaign.measurements) == 2


@Settings(default_dataframe_backend="pandas")
@pytest.mark.parametrize(
    "objective",
    [
        param(
            DesirabilityObjective(desirability_targets),
            id="desirability",
        ),
        param(
            ParetoObjective(
                [NumericalTarget("t1"), NumericalTarget("t2", minimize=True)],
            ),
            id="pareto",
        ),
    ],
)
@pytest.mark.parametrize("n_iterations", [2], ids=["i2"])
@pytest.mark.parametrize("batch_size", [2], ids=["b2"])
def test_partial_measurements(ongoing_campaign):
    """Objectives that can handle partial measurements do not complain when
    encountering incomplete measurements.
    """  # noqa: D205
    m = ongoing_campaign.measurements
    ts = ongoing_campaign.targets
    n_measurements = len(m)

    # Mark some measurements as unmeasured / failed
    batch = ongoing_campaign.replace_batch(m, dry_run=True)
    batch.iloc[0, batch.columns.get_loc(ts[0].name)] = np.nan
    batch.iloc[-1, batch.columns.get_loc(ts[-1].name)] = np.nan
    ongoing_campaign.replace_batch(batch)

    assert len(ongoing_campaign.measurements) == n_measurements

    # Trigger refit
    ongoing_campaign.recommend(2)


@pytest.mark.parametrize(
    "acqf",
    [
        param(qLogNEHVI(), id="ref_point_default"),
        param(qLogNEHVI(reference_point=[0.4, 0.2]), id="ref_point_provided"),
    ],
)
@pytest.mark.parametrize(
    "objective",
    [
        param(
            ParetoObjective(
                [NumericalTarget("t1"), NumericalTarget("t2", minimize=True)],
            ),
            id="pareto",
        ),
    ],
)
def test_pareto_ref_point_from_incomplete_measurements(campaign):
    measurements = create_fake_input(
        campaign.parameters, campaign.targets, 2
    ).reset_index(drop=True)
    measurements.loc[0, "t1"] = None
    measurements.loc[1, "t2"] = None
    campaign.add_measurements(measurements)

    context = nullcontext()
    if campaign.recommender.recommender.acquisition_function.reference_point is None:
        context = pytest.raises(IncompleteMeasurementsError, match="at least one")
    with context:
        campaign.recommend(5)
