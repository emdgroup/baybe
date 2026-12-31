"""Tests features of the Campaign object."""

from contextlib import nullcontext
from typing import Any
from unittest.mock import Mock

import narwhals.stable.v2 as nw
import pandas as pd
import polars as pl
import pytest
from attrs import evolve
from narwhals.testing import assert_frame_equal
from pandas.testing import assert_index_equal
from pytest import param

from baybe.acquisition import qLogEI, qLogNEHVI, qTS, qUCB
from baybe.campaign import Campaign
from baybe.constraints.conditions import SubSelectionCondition
from baybe.constraints.discrete import DiscreteSelectionConstraint
from baybe.exceptions import (
    IncompatibilityError,
    IncompleteMeasurementsError,
    NotEnoughPointsLeftError,
)
from baybe.objectives import DesirabilityObjective, ParetoObjective
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.recommenders.base import RecommenderProtocol
from baybe.recommenders.meta.sequential import TwoPhaseMetaRecommender
from baybe.recommenders.pure.nonpredictive.sampling import (
    FPSRecommender,
    RandomRecommender,
)
from baybe.searchspace.candidates import TableCandidates
from baybe.searchspace.core import SearchSpace, SearchSpaceType
from baybe.searchspace.discrete import SubspaceDiscrete
from baybe.settings import Settings
from baybe.surrogates import (
    BetaBernoulliMultiArmedBanditSurrogate,
    GaussianProcessSurrogate,
)
from baybe.targets import BinaryTarget, NumericalTarget
from baybe.utils.dataframe import add_fake_measurements
from tests.conftest import run_iterations


@pytest.fixture
def campaign_for_flag_test(request) -> Campaign:
    """A mocked campaign for testing the allow_* flags."""
    searchspace = NumericalDiscreteParameter("p", [0, 1]).to_searchspace()
    objective = NumericalTarget("t").to_objective()
    flags = {
        "allow_recommending_already_measured": True,
        "allow_recommending_already_recommended": True,
        "allow_recommending_pending_experiments": True,
        **request.param,
    }
    campaign = Campaign(searchspace, objective, **flags)
    return evolve(
        campaign,
        recommender=Mock(wraps=TwoPhaseMetaRecommender(), spec=RecommenderProtocol),
    )


@pytest.mark.parametrize(
    "target_names",
    [
        param(["Target_max"], id="max"),
        param(["Target_min"], id="min"),
        param(["Target_max_bounded"], id="max_b"),
        param(["Target_min_bounded"], id="min_b"),
        param(["Target_match_bell"], id="match_bell"),
        param(["Target_match_triangular"], id="match_tri"),
        param(
            ["Target_max_bounded", "Target_min_bounded", "Target_match_triangular"],
            id="desirability",
        ),
    ],
)
@pytest.mark.parametrize("batch_size", [2], ids=["b2"])
@pytest.mark.parametrize("n_iterations", [2], ids=["i2"])
def test_get_surrogate(campaign, n_iterations, batch_size):
    """Test successful extraction of the surrogate model."""
    run_iterations(campaign, n_iterations, batch_size)

    model = campaign.get_surrogate()
    assert model is not None, "Something went wrong during surrogate model extraction."


@pytest.mark.parametrize("complement", [False, True], ids=["regular", "complement"])
@pytest.mark.parametrize("exclude", [True, False], ids=["exclude", "include"])
@pytest.mark.parametrize(
    "filter_factory",
    [
        param(lambda df: pd.DataFrame({"a": [0]}), id="dataframe"),
        param(
            lambda df: DiscreteSelectionConstraint(
                ["a"], [SubSelectionCondition([1])], exclude=True
            ),
            id="constraint",
        ),
        param(lambda df: nw.col("a") == 0, id="expression"),
    ],
)
@Settings(default_dataframe_backend="pandas")
def test_candidate_toggling(filter_factory, exclude, complement):
    """Toggling discrete candidates updates the exclusion state accordingly."""
    subspace = SubspaceDiscrete.from_product(
        [
            NumericalDiscreteParameter("a", [0, 1]),
            NumericalDiscreteParameter("b", [3, 4, 5]),
        ]
    )
    campaign = Campaign(subspace)
    all_candidates = campaign.searchspace.discrete.get_candidates()

    # Set initial state to the opposite of the targeted value
    if not exclude:
        # Pre-exclude all candidates so that we can test re-inclusion
        campaign.toggle_discrete_candidates(all_candidates, exclude=True)

    # Toggle the candidates
    filter_ = filter_factory(all_candidates)
    campaign.toggle_discrete_candidates(filter_, exclude=exclude, complement=complement)

    # Determine which candidates should be affected by the toggle
    matches = all_candidates["a"] == 0
    toggled_idx = matches.index[~matches if complement else matches]
    toggled_rows = all_candidates.loc[toggled_idx]

    if exclude:
        # The toggled rows should be excluded, the rest should not
        assert len(campaign._excluded_discrete_candidates) == len(toggled_rows)
        merged = pd.merge(
            campaign._excluded_discrete_candidates.to_native(),
            toggled_rows,
            how="inner",
        )
        assert len(merged) == len(toggled_rows)
    else:
        # The toggled rows should be re-included, the rest should remain excluded
        expected_remaining = len(all_candidates) - len(toggled_rows)
        assert len(campaign._excluded_discrete_candidates) == expected_remaining

    # Assert that recommendation with toggled candidates still works
    campaign.recommend(1)


@Settings(default_dataframe_backend="pandas")
def test_candidate_toggling_multiple_filters():
    """Multiple filters passed at once are combined conjunctively."""
    subspace = SubspaceDiscrete.from_product(
        [
            NumericalDiscreteParameter("a", [0, 1]),
            NumericalDiscreteParameter("b", [3, 4, 5]),
        ]
    )
    campaign = Campaign(subspace)
    all_candidates = campaign.searchspace.discrete.get_candidates()

    constraint = DiscreteSelectionConstraint(
        ["a"], [SubSelectionCondition([1])], exclude=True
    )
    expr = nw.col("b") != 3

    campaign.toggle_discrete_candidates(constraint, expr, exclude=True)

    # Only the row matching both filters (a == 0 and b != 3) should be excluded
    expected = all_candidates[(all_candidates["a"] == 0) & (all_candidates["b"] != 3)]
    assert len(campaign._excluded_discrete_candidates) == len(expected)
    merged = pd.merge(
        campaign._excluded_discrete_candidates.to_native(), expected, how="inner"
    )
    assert len(merged) == len(expected)


@Settings(default_dataframe_backend="pandas", cache_campaign_recommendations=True)
def test_candidate_toggling_dry_run_preserves_cache():
    """A preview preserves the cache, while an actual toggle invalidates it."""
    searchspace = NumericalDiscreteParameter("p", [0, 1]).to_searchspace()
    recommender = Mock(wraps=RandomRecommender(), spec=RecommenderProtocol)
    campaign = Campaign(
        searchspace,
        recommender=recommender,
        allow_recommending_already_recommended=True,
    )
    recommendation = campaign.recommend(1)

    preview = campaign.toggle_discrete_candidates(
        recommendation, exclude=True, dry_run=True
    )
    pd.testing.assert_frame_equal(preview, recommendation)
    pd.testing.assert_frame_equal(campaign.recommend(1), recommendation)
    recommender.recommend.assert_called_once()

    campaign.toggle_discrete_candidates(recommendation, exclude=True)
    assert campaign._cached_recommendation is None
    next_recommendation = campaign.recommend(1)
    assert recommender.recommend.call_count == 2
    assert next_recommendation.iloc[0, 0] != recommendation.iloc[0, 0]


@pytest.mark.parametrize("backend", [pd, pl], ids=["pandas", "polars"])
@pytest.mark.parametrize(
    "preprocess", [True, False], ids=["preprocess", "no_preprocess"]
)
@pytest.mark.parametrize("replace", [False, True], ids=["add", "replace"])
def test_input_measurements_do_not_alias_campaign_state(backend, preprocess, replace):
    """Mutating an input frame leaves stored measurements unchanged."""
    with Settings(preprocess_dataframes=preprocess):
        campaign = Campaign(
            NumericalDiscreteParameter("x", [1, 2]), NumericalTarget("y")
        )
        data = backend.DataFrame({"x": [1.0], "y": [1.0]})
        if replace:
            campaign.add_measurements(backend.DataFrame({"x": [2.0], "y": [2.0]}))
            campaign.replace_batch(data)
        else:
            campaign.add_measurements(data)

        if backend is pd:
            data.loc[0, "y"] = 999.0
        else:
            data[0, "y"] = 999.0

        assert campaign.measurements["y"][0] == 1.0


@pytest.mark.parametrize("n_batches", [1, 2], ids=["single_batch", "multi_batch"])
@pytest.mark.parametrize(
    ("export", "get_state"),
    [
        param(
            lambda c: c.measurements,
            lambda c: list(c._measurements),
            id="measurements",
        ),
        param(
            lambda c: c.replace_batch(
                pl.DataFrame({"a": [1.0], "y": [2.0]}), dry_run=True
            ),
            lambda c: list(c._measurements),
            id="replace_batch",
        ),
        param(
            lambda c: c.drop_batch(dry_run=True),
            lambda c: list(c._measurements),
            id="drop_batch",
        ),
        param(
            lambda c: c.toggle_discrete_candidates(nw.col("a") == 0.0, exclude=True),
            lambda c: [c._excluded_discrete_candidates],
            id="toggle_discrete_candidates",
        ),
    ],
)
def test_exported_frames_do_not_alias_campaign_state(export, get_state, n_batches):
    """Mutating an exported frame leaves the campaign state untouched."""
    candidates = TableCandidates(
        [NumericalDiscreteParameter("a", [0.0, 1.0])],
        pl.DataFrame({"a": [0.0, 1.0]}),
    )
    campaign = Campaign(SubspaceDiscrete(candidates), objective=NumericalTarget("y"))
    for _ in range(n_batches):
        campaign.add_measurements(pl.DataFrame({"a": [0.0], "y": [1.0]}))

    exported = export(campaign)
    assert isinstance(exported, pl.DataFrame)
    before = [frame.clone() for frame in get_state(campaign)]

    exported[0, exported.columns[0]] = 99.0

    for expected, actual in zip(before, get_state(campaign), strict=True):
        assert_frame_equal(expected, actual)


@pytest.mark.parametrize(
    ("flag", "discrete_value"),
    [
        ["allow_recommending_already_measured", True],
        ["allow_recommending_already_recommended", False],
        ["allow_recommending_pending_experiments", False],
    ],
    ids=["already_measured", "already_recommended", "pending_experiments"],
)
@pytest.mark.parametrize(
    "searchspace",
    [
        NumericalDiscreteParameter("p", [0, 1]).to_searchspace(),
        NumericalContinuousParameter("p", [0, 1]).to_searchspace(),
        SearchSpace.from_product(
            [
                NumericalDiscreteParameter("p_disc", [0, 1]),
                NumericalContinuousParameter("p_cont", [0, 1]),
            ]
        ),
    ],
    ids=["discrete", "continuous", "hybrid"],
)
@pytest.mark.parametrize("value", [True, False, "auto"])
def test_setting_allow_flags(flag, searchspace, value, discrete_value):
    """Passed allow_* flags are rejected if incompatible with the search space type
    but otherwise properly resolved into Booleans."""  # noqa
    expect_error = (searchspace.type is not SearchSpaceType.DISCRETE) and (
        value is False
    )

    with pytest.raises(IncompatibilityError) if expect_error else nullcontext():
        campaign = Campaign(searchspace, **{flag: value})

    if expect_error:
        return

    fallback = discrete_value if searchspace.type is SearchSpaceType.DISCRETE else True
    resolved = value if isinstance(value, bool) else fallback
    assert getattr(campaign, flag) == resolved


@pytest.mark.parametrize(
    "campaign_for_flag_test",
    [{"allow_recommending_already_measured": v} for v in [True, False]],
    ids=["True", "False"],
    indirect=True,
)
@Settings(default_dataframe_backend="pandas")
def test_allow_measured_flag(campaign_for_flag_test: Campaign):
    """The flag controls the candidate set and properly interacts with the cache."""
    campaign = campaign_for_flag_test
    flag = campaign.allow_recommending_already_measured
    mock_recommend = campaign.recommender.recommend

    assert campaign._cached_recommendation is None

    for i in range(3):
        with (
            nullcontext() if i < 2 or flag else pytest.raises(NotEnoughPointsLeftError)
        ):
            # Because the data context is different in each loop iteration,
            # the recommender must be called instead of using the cache
            rec = campaign.recommend(1)
            assert mock_recommend.call_count == i + 1

            # A follow-up call should use the cache
            campaign.recommend(1)
            assert mock_recommend.call_count == i + 1

        rec = add_fake_measurements(rec, campaign.targets)
        campaign.add_measurements(rec)


@pytest.mark.parametrize(
    "campaign_for_flag_test",
    [{"allow_recommending_already_recommended": v} for v in [True, False]],
    ids=["True", "False"],
    indirect=True,
)
@Settings(default_dataframe_backend="pandas")
def test_allow_recommended_flag(campaign_for_flag_test: Campaign):
    """The flag controls the candidate set and properly interacts with the cache."""
    campaign = campaign_for_flag_test
    flag = campaign.allow_recommending_already_recommended
    mock_recommend = campaign.recommender.recommend

    # Pre-populate the cache
    assert campaign._cached_recommendation is None
    rec = campaign.recommend(1)
    mock_recommend.reset_mock()
    assert campaign._cached_recommendation.to_native().equals(rec)

    for i in range(2):
        with (
            nullcontext() if i < 1 or flag else pytest.raises(NotEnoughPointsLeftError)
        ):
            # Depending on the flag, we always reuse the cache or always recompute
            campaign.recommend(1)
            assert mock_recommend.call_count == 0 if flag else i + 1


@pytest.mark.parametrize(
    "campaign_for_flag_test",
    [{"allow_recommending_pending_experiments": v} for v in [True, False]],
    ids=["True", "False"],
    indirect=True,
)
@Settings(default_dataframe_backend="pandas")
def test_allow_pending_flag(campaign_for_flag_test: Campaign):
    campaign = campaign_for_flag_test
    flag = campaign.allow_recommending_pending_experiments
    mock_recommend = campaign.recommender.recommend
    pending = pd.DataFrame({"p": [0]})

    # We add some data so that we are in the model-based regime
    campaign.add_measurements(pd.DataFrame({"p": [0], "t": [0]}))

    # Pre-populate the cache
    assert campaign._cached_recommendation is None
    rec = campaign.recommend(1)
    mock_recommend.reset_mock()
    assert campaign._cached_recommendation.to_native().equals(rec)

    # Recommending without pending experiments uses the cache
    campaign.recommend(1)
    mock_recommend.assert_not_called()

    # With pending experiments, the recommender is called again
    campaign.recommend(1, pending_experiments=pending)
    mock_recommend.assert_called_once()

    # Changing the pending context once again, retriggers computation once more
    campaign.recommend(1)
    assert mock_recommend.call_count == 2

    # Depending on the flag, we can run out of candidates
    with nullcontext() if flag else pytest.raises(NotEnoughPointsLeftError):
        campaign.recommend(1, pending_experiments=pd.DataFrame({"p": [0, 1]}))
        assert mock_recommend.call_count == 3


@pytest.mark.parametrize(
    ("exp_rep", "pending_df", "batch_size", "allow_pending", "expected_index"),
    [
        param(
            pd.DataFrame(
                {"T": [300, 400, 500]}, index=["sampleA", "sampleB", "sampleC"]
            ),
            pd.DataFrame({"T": [300, 300]}),
            2,
            False,
            ["sampleB", "sampleC"],
            id="string_index_duplicate_pending",
        ),
        param(
            pd.DataFrame(
                {"T": [300, 400, 500]}, index=["sampleA", "sampleB", "sampleC"]
            ),
            pd.DataFrame({"T": [300, 300]}),
            3,
            True,
            ["sampleA", "sampleB", "sampleC"],
            id="allow_pending_returns_all",
        ),
        param(
            pd.DataFrame(
                {"T": [300, 400, 500]}, index=["sampleA", "sampleB", "sampleC"]
            ),
            pd.DataFrame({"T": [999]}),
            3,
            False,
            ["sampleA", "sampleB", "sampleC"],
            id="nonmatching_pending_unchanged",
        ),
        # Pending contains ('A', 10) and ('B', 20). A per-column membership check
        # would also drop the valid candidates ('A', 20) and ('B', 10).
        param(
            pd.DataFrame(
                {"cat": ["A", "A", "B", "B"], "num": [10, 20, 10, 20]},
                index=["row0", "row1", "row2", "row3"],
            ),
            pd.DataFrame({"cat": ["A", "B"], "num": [10, 20]}),
            2,
            False,
            ["row1", "row2"],
            id="mixed_parameters_joint_matching",
        ),
    ],
)
def test_pending_experiments_filtering(
    exp_rep, pending_df, batch_size, allow_pending, expected_index
):
    """Pending experiments are filtered by exact joint parameter configurations."""
    campaign = Campaign(
        searchspace=SubspaceDiscrete.from_dataframe(exp_rep),
        recommender=RandomRecommender(),
        allow_recommending_pending_experiments=allow_pending,
    )
    rec = campaign.recommend(batch_size, pending_experiments=pending_df)
    candidates = campaign.searchspace.discrete.get_candidates().reset_index(drop=True)
    expected = candidates.iloc[exp_rep.index.get_indexer(expected_index)]
    assert_frame_equal(
        nw.from_native(rec, eager_only=True),
        nw.from_native(expected, eager_only=True),
        check_row_order=False,
    )


@pytest.mark.parametrize(
    "parameter_names", [["Categorical_1", "Categorical_2", "Num_disc_1"]]
)
@pytest.mark.parametrize("n_iterations", [3], ids=["i3"])
@pytest.mark.parametrize("batch_index", [0, 1, -1])
def test_replace_batch(ongoing_campaign, batch_index, parameter_names):
    """Replacing a batch makes the expected changes."""
    p_name = parameter_names[-1]
    t_name = ongoing_campaign.targets[0].name

    # Dry-run returns the current batch without modifying
    old_batch = ongoing_campaign._measurements[batch_index]
    dry_result = ongoing_campaign.replace_batch(
        old_batch.to_native(), batch_index=batch_index, dry_run=True
    )
    assert_frame_equal(nw.from_native(dry_result, eager_only=True), old_batch)

    # Modify values and perform the actual replacement
    new_batch = old_batch.with_columns(
        nw.lit(1337).alias(p_name),
        nw.lit(1337).alias(t_name),
    )

    replaced = ongoing_campaign.replace_batch(
        new_batch.to_native(),
        batch_index=batch_index,
        numerical_measurements_must_be_within_tolerance=False,
    )

    # Returned batch equals the pre-update batch
    assert_frame_equal(nw.from_native(replaced, eager_only=True), old_batch)

    # Verify values are updated and cache has been cleared
    updated_batch = ongoing_campaign._measurements[batch_index]
    assert updated_batch[p_name][0] == 1337
    assert updated_batch[t_name][0] == 1337
    assert ongoing_campaign._cached_recommendation is None


@Settings(default_dataframe_backend="pandas", cache_campaign_recommendations=True)
@pytest.mark.parametrize("parameter_names", [["Num_disc_2"]], ids=["numerical"])
def test_gp_campaign_recommends_after_updating_measurements(campaign):
    """Recompute recommendations and GP predictions after an update."""
    campaign.add_measurements(
        pd.DataFrame({"Num_disc_2": [-1.1, 0, 1], "Target_max": [1.0, 2.0, 3.0]})
    )
    assert not campaign.recommender.supports_partial_measurements
    recommendation = campaign.recommend(1)
    assert len(recommendation) == 1
    assert campaign._cached_recommendation is not None
    candidates = pd.DataFrame({"Num_disc_2": [-1.1]})
    before = campaign.posterior_stats(candidates, stats=("mean",))[
        "Target_max_mean"
    ].iloc[0]

    with pytest.raises(IncompleteMeasurementsError, match="missing values"):
        campaign.update_measurement_values(
            pd.DataFrame({"Num_disc_2": [0], "Target_max": [float("nan")]})
        )
    assert campaign.measurements["Target_max"].tolist() == [1.0, 2.0, 3.0]
    assert campaign._cached_recommendation is not None
    pd.testing.assert_frame_equal(
        campaign._cached_recommendation.to_native(), recommendation
    )

    campaign.update_measurement_values(
        pd.DataFrame({"Num_disc_2": [-1.1], "Target_max": [10.0]})
    )

    assert campaign.n_batches == 1
    assert campaign.measurements["Target_max"].tolist() == [10.0, 2.0, 3.0]
    assert campaign._cached_recommendation is None
    after = campaign.posterior_stats(candidates, stats=("mean",))[
        "Target_max_mean"
    ].iloc[0]
    assert after > before + 1.0
    assert len(campaign.recommend(1)) == 1


@pytest.mark.parametrize("parameter_names", [["Num_disc_2"]], ids=["numerical"])
@pytest.mark.parametrize(
    ("data", "batch_index", "exception", "message"),
    [
        param(
            pd.DataFrame({"Target_max": [4.0]}),
            None,
            KeyError,
            "Num_disc_2",
            id="missing-parameter",
        ),
        param(
            pd.DataFrame({"Num_disc_2": [], "Target_max": []}),
            None,
            ValueError,
            "measurement values",
            id="empty",
        ),
        param(
            pd.DataFrame({"Num_disc_2": [-1.1, 1.1], "Target_max": [4.0, 5.0]}),
            None,
            ValueError,
            "no matching measurement",
            id="unmatched-configuration",
        ),
        param(
            pd.DataFrame({"Num_disc_2": [-1.1, -1.1], "Target_max": [4.0, 5.0]}),
            None,
            ValueError,
            "configurations must be unique",
            id="duplicate-configuration",
        ),
        param(
            pd.DataFrame({"Num_disc_2": [-1.1], "Target_max": [4.0]}),
            10,
            IndexError,
            "index out of range",
            id="invalid-batch",
        ),
        param(
            pd.DataFrame({"Num_disc_2": [-1.1, 0], "Target_max": [4.0, float("nan")]}),
            None,
            IncompleteMeasurementsError,
            "missing values",
            id="incomplete-target",
        ),
        param(
            pd.DataFrame({"Num_disc_2": [-1.1], "Target_max": ["invalid"]}),
            None,
            TypeError,
            "non-numeric|Invalid value",
            id="non-numeric-target",
            marks=pytest.mark.filterwarnings(
                "ignore:Setting an item of incompatible dtype:FutureWarning"
            ),
        ),
    ],
)
def test_gp_campaign_rejects_invalid_measurement_updates(
    campaign, data, batch_index, exception, message
):
    """Reject invalid updates without changing the campaign."""
    campaign.add_measurements(
        pd.DataFrame({"Num_disc_2": [-1.1, 0, 1], "Target_max": [1.0, 2.0, 3.0]})
    )
    before = campaign.to_json()
    with pytest.raises(exception, match=message):
        campaign.update_measurement_values(data, batch_index=batch_index)
    assert campaign.to_json() == before


@Settings(default_dataframe_backend="pandas", cache_campaign_recommendations=True)
@pytest.mark.parametrize("parameter_names", [["Num_disc_2"]], ids=["numerical"])
def test_gp_campaign_cross_batch_update_is_atomic_and_clears_cache(campaign):
    """A failed update preserves the cache, while a successful update clears it."""
    campaign.add_measurements(
        pd.DataFrame({"Num_disc_2": [-1.1, 0], "Target_max": [1.0, 2.0]})
    )
    campaign.add_measurements(pd.DataFrame({"Num_disc_2": [1], "Target_max": [3.0]}))
    recommendation = campaign.recommend(1)
    before = campaign.to_json()

    with pytest.raises(IncompleteMeasurementsError, match="missing values"):
        campaign.update_measurement_values(
            pd.DataFrame({"Num_disc_2": [-1.1, 1], "Target_max": [9.0, float("nan")]})
        )

    assert campaign.to_json() == before
    assert campaign._cached_recommendation is not None
    pd.testing.assert_frame_equal(
        campaign._cached_recommendation.to_native(), recommendation
    )
    campaign.update_measurement_values(
        pd.DataFrame({"Num_disc_2": [-1.1, 1], "Target_max": [9.0, 8.0]})
    )
    assert campaign.n_batches == 2
    assert campaign.measurements["Target_max"].tolist() == [9.0, 2.0, 8.0]
    assert campaign._cached_recommendation is None


@pytest.mark.parametrize("backend", [pd, pl], ids=["pandas", "polars"])
def test_update_measurement_values_adds_new_column(backend):
    """Add a measurement column without changing other rows or retaining the input."""
    campaign = Campaign(NumericalDiscreteParameter("x", [0, 1]), NumericalTarget("y"))
    campaign.add_measurements(backend.DataFrame({"x": [0, 1], "y": [1.0, 2.0]}))
    update = backend.DataFrame({"x": [0], "intermediate": [5.0]})
    campaign.update_measurement_values(update)
    if backend is pd:
        update.loc[0, "intermediate"] = 99.0
        actual = campaign.measurements
    else:
        update[0, "intermediate"] = 99.0
        actual = campaign.measurements.to_pandas()

    pd.testing.assert_frame_equal(
        actual,
        pd.DataFrame(
            {"x": [0.0, 1.0], "y": [1.0, 2.0], "intermediate": [5.0, float("nan")]}
        ),
    )


@pytest.mark.parametrize("batch_index", [0, 1, -1])
def test_drop_batch(ongoing_campaign, batch_index):
    """Dropping a batch removes it from the campaign."""
    n_batches = len(ongoing_campaign._measurements)
    old_batch = ongoing_campaign._measurements[batch_index]

    # Dry-run returns the batch without dropping
    dry_result = ongoing_campaign.drop_batch(batch_index, dry_run=True)
    assert_frame_equal(nw.from_native(dry_result, eager_only=True), old_batch)
    assert len(ongoing_campaign._measurements) == n_batches

    # Drop the batch
    dropped = ongoing_campaign.drop_batch(batch_index)
    assert_frame_equal(nw.from_native(dropped, eager_only=True), old_batch)
    assert len(ongoing_campaign._measurements) == n_batches - 1
    assert ongoing_campaign._cached_recommendation is None


@pytest.mark.parametrize(
    ("parameter_names", "objective", "surrogate_model", "acqf", "batch_size"),
    [
        param(
            ["Categorical_1", "Num_disc_1", "Conti_finite1"],
            NumericalTarget("t1").to_objective(),
            GaussianProcessSurrogate(),
            qLogEI(),
            2,
            id="single_target",
        ),
        param(
            ["Categorical_1", "Num_disc_1", "Conti_finite1"],
            DesirabilityObjective(
                (
                    NumericalTarget.normalized_ramp("t1", cutoffs=(0, 1)),
                    NumericalTarget.normalized_ramp(
                        "t2", cutoffs=(0, 1), descending=True
                    ),
                )
            ),
            GaussianProcessSurrogate(),
            qLogEI(),
            2,
            id="desirability",
        ),
        param(
            ["Categorical_1", "Num_disc_1", "Conti_finite1"],
            ParetoObjective(
                (NumericalTarget("t1"), NumericalTarget("t2", minimize=True))
            ),
            GaussianProcessSurrogate(),
            qLogNEHVI(),
            2,
            id="pareto",
        ),
        param(
            ["Categorical_1"],
            BinaryTarget(name="Target_binary").to_objective(),
            BetaBernoulliMultiArmedBanditSurrogate(),
            qTS(),
            1,
            id="bernoulli",
        ),
    ],
)
@pytest.mark.parametrize("n_iterations", [1], ids=["i1"])
@Settings(default_dataframe_backend="pandas")
def test_posterior_stats(ongoing_campaign, n_iterations, batch_size):
    """Posterior statistics have expected shape, index and columns."""
    objective = ongoing_campaign.objective
    tested_stats = ["mean", "std", "var"]
    test_quantiles = not isinstance(objective.targets[0], BinaryTarget)
    if test_quantiles:
        tested_stats += [0.05, 0.95]

    stats = ongoing_campaign.posterior_stats(
        ongoing_campaign.measurements, tested_stats
    )

    # Assert number of entries and index
    (
        assert_index_equal(ongoing_campaign.measurements.index, stats.index),
        (ongoing_campaign.measurements.index, stats.index),
    )

    # Assert expected columns are present.
    targets = [t.name for t in objective.targets]
    for t in targets:
        for stat in tested_stats:
            stat_name = f"Q_{stat}" if isinstance(stat, float) else stat
            assert sum(f"{t}_{stat_name}" in x for x in stats.columns) == 1, (
                f"{t}_{stat_name} not in the returned posterior statistics"
            )

    # Assert no NaN's present
    assert not stats.isna().any().any()

    if not test_quantiles:
        # Assert correct error for unsupported quantile calculation
        with pytest.raises(
            TypeError, match="does not support the statistic associated"
        ):
            ongoing_campaign.posterior_stats(ongoing_campaign.measurements, [0.1])


@pytest.mark.parametrize(
    ("stats", "error", "match"),
    [
        param(
            ["invalid"],
            TypeError,
            "does not support the statistic associated",
            id="invalid_stat",
        ),
        param(
            [-0.1],
            ValueError,
            "quantile statistics can only be",
            id="quantile_too_small",
        ),
        param(
            [1.1],
            ValueError,
            "quantile statistics can only be",
            id="quantile_too_large",
        ),
    ],
)
@pytest.mark.parametrize("n_iterations", [1], ids=["i1"])
@pytest.mark.parametrize("batch_size", [1], ids=["b1"])
def test_posterior_stats_invalid_input(ongoing_campaign, stats, error, match):
    """Invalid inputs for posterior statistics raise expected exceptions."""
    with pytest.raises(error, match=match):
        ongoing_campaign.posterior_stats(ongoing_campaign.measurements, stats)


@Settings(default_dataframe_backend="pandas")
@pytest.mark.parametrize("n_iterations", [1], ids=["i1"])
@pytest.mark.parametrize("batch_size", [2], ids=["b2"])
def test_acquisition_value_computation(ongoing_campaign: Campaign):
    """Acquisition values have the expected shape."""
    df = ongoing_campaign.searchspace.discrete.get_candidates()
    assert not df.empty

    # Using campaign acquisition function
    acqfs = ongoing_campaign.acquisition_values(df)
    assert_index_equal(acqfs.index, df.index)
    joint_acqf = ongoing_campaign.joint_acquisition_value(df)
    assert isinstance(joint_acqf, float)

    # Using separate acquisition function
    acqfs = ongoing_campaign.acquisition_values(df, qUCB())
    assert_index_equal(acqfs.index, df.index)
    joint_acqf = ongoing_campaign.joint_acquisition_value(df, qUCB())
    assert isinstance(joint_acqf, float)


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        param("recommender", RandomRecommender(), id="recommender"),
        param("allow_recommending_already_measured", True, id="measured"),
        param("allow_recommending_already_recommended", False, id="recommended"),
        param("allow_recommending_pending_experiments", False, id="pending"),
    ],
)
@pytest.mark.parametrize("change", [True, False], ids=["change", "no_change"])
def test_cache_invalidation(
    campaign: Campaign, attribute: str, value: Any, change: bool
):
    """Altering mutable public attributes invalidates the cache."""
    if isinstance(value, bool):
        new_value = value ^ change
    else:
        # Important: Even if we do not change, we use a new instance of the same class
        #   to test that equality is a sufficient condition for not clearing the cache
        new_value = FPSRecommender() if change else RandomRecommender()

    setattr(campaign, attribute, value)
    campaign._cache_recommendation(nw.from_native(pd.DataFrame(), eager_only=True))
    assert campaign._cached_recommendation is not None
    setattr(campaign, attribute, new_value)
    assert getattr(campaign, attribute) is new_value
    if change:
        assert campaign._cached_recommendation is None
    else:
        assert campaign._cached_recommendation is not None
