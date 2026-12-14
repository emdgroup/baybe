"""Paper-conformity tests for the direct pKGFN search set."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from baybe.multistep import MultiStepDAG, MultiStepNode
from baybe.multistep.acquisition.kgfn import references
from baybe.multistep.acquisition.kgfn.direct import TerminalSearchProfile
from baybe.multistep.layout import configuration_from_comp_rep
from baybe.parameters.categorical import CategoricalEncoding, CategoricalParameter
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.targets.numerical import NumericalTarget


def _model(*parameters):
    """Create a one-node product-free model shell for set-construction tests."""
    node = MultiStepNode(name="only", output="utility", inputs=tuple(parameters))
    dag = MultiStepDAG(
        nodes=(node,),
        objective=NumericalTarget("utility").to_objective(),
    )
    return SimpleNamespace(
        dag=dag,
        parameters=lambda: iter(
            [torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))]
        ),
    )


def _profile(**overrides):
    """Create a small deterministic profile for the tests."""
    values = {
        "num_network_samples": 3,
        "num_ts": 2,
        "num_local": 2,
        "radius": 0.1,
        "sampling_seed": 11,
        "raw_samples": 4,
        "num_restarts": 2,
        "tolerance": 1e-6,
        "reference_num_samples": 3,
        "reference_num_restarts": 2,
        "reference_raw_samples": 4,
        "ts_num_restarts_per_dim": 1,
        "ts_raw_samples_per_dim": 2,
        "n_workers": 1,
    }
    values.update(overrides)
    return TerminalSearchProfile(**values)


@pytest.mark.parametrize("batch_size", [1, 16, 64], ids=["serial", "default", "large"])
def test_profile_roundtrips_network_sample_batch_size(batch_size: int) -> None:
    """Serialize the path batch setting as part of the immutable profile."""
    profile = _profile(network_sample_batch_size=batch_size)

    assert TerminalSearchProfile.from_dict(profile.to_dict()) == profile


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5], ids=str)
def test_profile_rejects_invalid_network_sample_batch_size(
    batch_size: int | float,
) -> None:
    """Reject non-positive or non-integer path batch settings eagerly."""
    with pytest.raises((TypeError, ValueError), match="network_sample_batch_size"):
        _profile(network_sample_batch_size=batch_size)


def test_search_set_has_paper_composition(monkeypatch):
    """A is x*_n plus one TS maximizer and one local point per configured slot."""
    model = _model(NumericalContinuousParameter("x", (0.0, 1.0)))
    profile = _profile()
    baseline = torch.tensor(3.0, dtype=torch.double)
    best = torch.tensor([[[0.5]]], dtype=torch.double)
    ts = torch.tensor([[[0.2]], [[0.8]]], dtype=torch.double)
    local = torch.tensor([[[0.4]], [[0.6]]], dtype=torch.double)
    monkeypatch.setattr(
        references, "_terminal_mean_max", lambda *args, **kwargs: (baseline, best)
    )
    monkeypatch.setattr(references, "_ts_maximizers", lambda *args, **kwargs: ts)
    monkeypatch.setattr(references, "_local_points", lambda *args, **kwargs: local)

    points, value = references._make_paper_search_set(model, profile)

    assert points.shape == (5, 1, 1)
    torch.testing.assert_close(points[:1], best)
    torch.testing.assert_close(points[1:3], ts)
    torch.testing.assert_close(points[3:], local)
    assert value.item() == pytest.approx(3.0)


def test_search_set_is_reproducible_for_the_same_seed(monkeypatch):
    """Two calls with the same profile return identical A and baseline."""
    model = _model(NumericalContinuousParameter("x", (0.0, 1.0)))
    profile = _profile()
    best = torch.tensor([[[0.5]]], dtype=torch.double)
    monkeypatch.setattr(
        references,
        "_terminal_mean_max",
        lambda *args, **kwargs: (torch.tensor(1.0, dtype=torch.double), best),
    )
    monkeypatch.setattr(
        references,
        "_ts_maximizers",
        lambda *args, **kwargs: torch.tensor([[[0.5]], [[0.5]]], dtype=torch.double),
    )

    first, first_value = references._make_paper_search_set(model, profile)
    second, second_value = references._make_paper_search_set(model, profile)

    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first_value, second_value)


def test_baseline_is_the_global_maximum_not_the_search_set_maximum(monkeypatch):
    """ν*_n comes from the global optimizer and can exceed max over A."""
    model = _model(NumericalContinuousParameter("x", (0.0, 1.0)))
    profile = _profile()
    baseline = torch.tensor(10.0, dtype=torch.double)
    best = torch.tensor([[[0.5]]], dtype=torch.double)
    zeros = torch.zeros((4, 1, 1), dtype=torch.double)
    monkeypatch.setattr(
        references, "_terminal_mean_max", lambda *args, **kwargs: (baseline, best)
    )
    monkeypatch.setattr(references, "_ts_maximizers", lambda *args, **kwargs: zeros[:2])
    monkeypatch.setattr(references, "_local_points", lambda *args, **kwargs: zeros[2:])

    points, value = references._make_paper_search_set(model, profile)

    assert points.max().item() == pytest.approx(0.5)
    assert value.item() == pytest.approx(10.0)


def test_local_points_have_valid_discrete_levels():
    """Local points decode to declared levels, never to fractional codes."""
    model = _model(
        NumericalContinuousParameter("x", (0.0, 1.0)),
        NumericalDiscreteParameter("choice", (0.0, 1.0)),
        CategoricalParameter("kind", ("a", "b", "c")),
    )
    profile = _profile()
    space = model.dag._configuration_space
    best_frame = pd.DataFrame(
        [{"x": 0.5, "choice": 0.0, "kind": "a"}],
        columns=space.parameter_names,
    )
    best = torch.as_tensor(
        space.transform(best_frame).to_numpy(dtype=float), dtype=torch.double
    ).reshape(1, 1, -1)

    points = references._local_points(model, profile, best)

    assert points.shape == (profile.num_local, 1, len(space.comp_rep_columns))
    decoded = pd.concat(
        [configuration_from_comp_rep(space, row) for row in points[:, 0, :]],
        ignore_index=True,
    )
    assert set(decoded["choice"]) <= {0.0, 1.0}
    assert set(decoded["kind"]) <= {"a", "b", "c"}
    torch.testing.assert_close(
        torch.as_tensor(
            space.transform(decoded).to_numpy(dtype=float), dtype=torch.double
        ),
        points[:, 0, :],
    )


def test_search_set_stays_on_exact_active_levels_with_the_real_optimizer(monkeypatch):
    """Every search point is an exact active level even when the value peaks inside.

    The value has its relaxed maximum at fractional one-hot components and a
    fractional numerical-discrete coordinate. Only the optimization in the code
    space, which never evaluates such a relaxed row, can return the exact corner
    that actually maximizes the value on the experiment manifold.
    """
    model = _model(
        CategoricalParameter("kind", ("a", "b", "c"), active_values=("b", "c")),
        NumericalDiscreteParameter("near", (0.0, 1.0)),
    )
    profile = _profile(num_ts=1, num_local=1)
    space = model.dag._configuration_space
    kind_b = space.comp_rep_columns.index("kind_b")
    kind_c = space.comp_rep_columns.index("kind_c")
    near = space.comp_rep_columns.index("near")

    def value(points):
        kind_b_values = points[..., kind_b]
        kind_c_values = points[..., kind_c]
        near_values = points[..., near]
        bump = 100.0 * torch.exp(
            -(
                (kind_b_values - 0.6) ** 2
                + (kind_c_values - 0.9) ** 2
                + (near_values - 0.5) ** 2
            )
            / 0.05
        )
        return kind_b_values - kind_c_values + 5.0 * near_values + bump

    monkeypatch.setattr(
        references,
        "_make_terminal_path_value",
        lambda *args, **kwargs: value,
    )
    monkeypatch.setattr(
        references,
        "_terminal_means_from_model",
        lambda model, points, **kwargs: value(points).reshape(points.shape[0]),
    )

    points, baseline = references._make_paper_search_set(model, profile)

    assert points.shape == (3, 1, len(space.comp_rep_columns))
    decoded = pd.concat(
        [configuration_from_comp_rep(space, row) for row in points[:, 0]],
        ignore_index=True,
    )
    expected = torch.as_tensor(
        space.transform(decoded).to_numpy(dtype=float), dtype=torch.double
    )
    torch.testing.assert_close(points[:, 0], expected)
    assert set(decoded["kind"]) <= {"b", "c"}
    assert set(decoded["near"]) <= {0.0, 1.0}
    assert decoded.loc[0, "kind"] == "b"
    assert decoded.loc[0, "near"] == 1.0
    torch.testing.assert_close(baseline, value(expected[:1]).reshape(()))


def test_code_space_optimizer_returns_the_best_valid_one_hot_row():
    """The optimizer must not return the projection of a relaxed one-hot optimum."""
    from baybe.multistep.layout.configuration import (
        make_comp_rep_acquisition,
        optimize_configuration_comp_rep,
    )

    model = _model(CategoricalParameter("kind", ("a", "b")))
    space = model.dag._configuration_space
    kind_a = space.comp_rep_columns.index("kind_a")
    kind_b = space.comp_rep_columns.index("kind_b")

    def value(points):
        a = points[:, kind_a]
        b = points[:, kind_b]
        bump = 100.0 * torch.exp(-((a - 0.9) ** 2 + (b - 0.6) ** 2) / 0.05)
        return b - a + bump

    point, _ = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=0,
        num_restarts=4,
        raw_samples=64,
    )

    torch.testing.assert_close(point, torch.tensor([[0.0, 1.0]], dtype=torch.double))


def test_single_active_categorical_is_fixed_in_the_continuous_branch():
    """A parameter with one active level never searches its inactive indicators."""
    from baybe.multistep.layout.configuration import (
        make_comp_rep_acquisition,
        optimize_configuration_comp_rep,
    )

    model = _model(
        CategoricalParameter("kind", ("a", "b", "c"), active_values=("b",)),
        NumericalContinuousParameter("x", (0.0, 1.0)),
    )
    space = model.dag._configuration_space
    kind_a = space.comp_rep_columns.index("kind_a")
    kind_b = space.comp_rep_columns.index("kind_b")
    kind_c = space.comp_rep_columns.index("kind_c")

    def value(points):
        inactive_pull = -((points[..., kind_a] - 1.0) ** 2)
        return inactive_pull - (points[..., -1] - 0.4) ** 2

    point, _ = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=3,
        num_restarts=2,
        raw_samples=16,
    )

    assert point.shape == (1, len(space.comp_rep_columns))
    assert point[0, kind_a].item() == 0.0
    assert point[0, kind_b].item() == 1.0
    assert point[0, kind_c].item() == 0.0
    torch.testing.assert_close(
        point[0, -1], torch.tensor(0.4, dtype=torch.double), atol=1e-2, rtol=0
    )


@pytest.mark.parametrize(
    "encoding",
    [
        pytest.param(CategoricalEncoding.OHE, id="ohe"),
        pytest.param(CategoricalEncoding.INT, id="int"),
    ],
)
def test_decode_respects_a_categorical_active_subset(encoding):
    """Categorical decoding indexes ``values`` and projects onto active levels."""
    parameter = CategoricalParameter(
        "kind", ("a", "b", "c"), active_values=("b", "c"), encoding=encoding
    )
    space = _model(parameter).dag._configuration_space

    for value in parameter.active_values:
        frame = pd.DataFrame([{"kind": value}], columns=space.parameter_names)
        known = space.transform(frame)
        decoded = configuration_from_comp_rep(
            space,
            torch.as_tensor(
                known.iloc[0].to_numpy(dtype=float, copy=True), dtype=torch.double
            ),
        )
        assert decoded.loc[0, "kind"] == value
        pd.testing.assert_frame_equal(space.transform(decoded), known)

    inactive = pd.DataFrame([{"kind": "a"}], columns=space.parameter_names)
    decoded = configuration_from_comp_rep(
        space,
        torch.as_tensor(
            space.transform(inactive).iloc[0].to_numpy(dtype=float, copy=True),
            dtype=torch.double,
        ),
    )
    assert decoded.loc[0, "kind"] in parameter.active_values


def test_decode_projects_a_relaxed_numerical_discrete_value():
    """A relaxed numerical value decodes to its nearest declared level."""
    parameter = NumericalDiscreteParameter("level", (0.0, 1.0, 2.0))
    space = _model(parameter).dag._configuration_space

    decoded = configuration_from_comp_rep(
        space, torch.tensor([0.6], dtype=torch.double)
    )

    assert decoded.loc[0, "level"] == 1.0
    assert decoded.loc[0, "level"] in parameter.values


def test_local_points_support_a_categorical_active_subset():
    """A fixed single-level categorical decodes without leaving the active set."""
    model = _model(
        NumericalContinuousParameter("x", (0.0, 1.0)),
        CategoricalParameter("kind", ("a", "b", "c"), active_values=("c",)),
    )
    profile = _profile()
    space = model.dag._configuration_space
    best = torch.as_tensor(
        space.transform(
            pd.DataFrame([{"x": 0.5, "kind": "c"}], columns=space.parameter_names)
        ).to_numpy(dtype=float),
        dtype=torch.double,
    ).reshape(1, 1, -1)

    points = references._local_points(model, profile, best)

    decoded = pd.concat(
        [configuration_from_comp_rep(space, row) for row in points[:, 0, :]],
        ignore_index=True,
    )
    assert set(decoded["kind"]) == {"c"}


def test_local_points_follow_the_configured_radius():
    """Continuous coordinates of local points stay within radius * max_range."""
    model = _model(NumericalContinuousParameter("x", (-2.0, 2.0)))
    profile = _profile(radius=0.1, num_local=5)
    space = model.dag._configuration_space
    best = torch.tensor([[[0.0]]], dtype=torch.double)

    points = references._local_points(model, profile, best)

    max_range = float((space.bounds.loc["max"] - space.bounds.loc["min"]).max())
    assert max_range == pytest.approx(4.0)
    assert points.abs().max().item() <= profile.radius * max_range + 1e-12


def test_local_points_match_the_transcribed_RaLo_formula():
    """The local construction equals a transcription of the reference formula."""
    model = _model(NumericalContinuousParameter("x", (-2.0, 2.0)))
    profile = _profile(radius=0.1, num_local=4, sampling_seed=7)
    best_value = 0.25
    best = torch.tensor([[[best_value]]], dtype=torch.double)

    points = references._local_points(model, profile, best)

    rng = np.random.Generator(
        np.random.PCG64(references._derive_seed(profile.sampling_seed, "local"))
    )
    max_range = 4.0
    directions = rng.normal(size=(profile.num_local, 1))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    radii = rng.uniform(size=profile.num_local)[:, None] ** (1.0 / 1)
    transcribed = best_value + profile.radius * max_range * directions * radii
    transcribed = np.clip(transcribed, -2.0, 2.0)

    torch.testing.assert_close(
        points[:, 0, :],
        torch.as_tensor(transcribed, dtype=torch.double),
    )


def test_ts_maximizers_use_one_path_each(monkeypatch):
    """Each TS maximizer optimizes one drawn path; the baseline uses MC means."""
    model = _model(NumericalContinuousParameter("x", (0.0, 1.0)))
    profile = _profile(num_network_samples=7, num_ts=3)
    path_seeds = []
    mean_samples = []
    budgets = []
    batch_sizes = []

    def fake_terminal_path(model, *, seed):
        path_seeds.append(seed)
        return lambda points: torch.zeros(points.shape[:-1], dtype=points.dtype)

    def fake_terminal_means(
        model,
        points,
        *,
        num_network_samples,
        sampling_seed,
        network_sample_batch_size,
        _sampling_cache,
    ):
        mean_samples.append(num_network_samples)
        batch_sizes.append(network_sample_batch_size)
        return torch.zeros(points.shape[:-1], dtype=points.dtype)

    def fake_optimizer(model, acquisition, *, sampling_seed, num_restarts, raw_samples):
        budgets.append((num_restarts, raw_samples))
        return torch.tensor([[0.5]], dtype=torch.double), torch.tensor(123.0)

    monkeypatch.setattr(references, "_make_terminal_path_value", fake_terminal_path)
    monkeypatch.setattr(references, "_terminal_means_from_model", fake_terminal_means)
    monkeypatch.setattr(
        "baybe.multistep.layout.configuration.optimize_configuration_comp_rep",
        fake_optimizer,
    )

    points = references._ts_maximizers(model, profile)

    dimension = len(model.dag._configuration_space.comp_rep_columns)
    assert points.shape == (profile.num_ts, 1, 1)
    assert len(path_seeds) == profile.num_ts
    assert len(set(path_seeds)) == profile.num_ts
    assert mean_samples == []
    assert batch_sizes == []
    assert (
        budgets
        == [
            (
                profile.ts_num_restarts_per_dim * dimension,
                profile.ts_raw_samples_per_dim * dimension,
            )
        ]
        * profile.num_ts
    )

    budgets.clear()
    references._terminal_mean_max(model, profile, part="baseline")
    assert mean_samples == [profile.reference_num_samples]
    assert budgets == [(profile.reference_num_restarts, profile.reference_raw_samples)]


def _ackley(value):
    """Return the paper's negated Ackley output and its sine-chain transformation."""
    value = np.asarray(value, dtype=float)
    y1 = (
        20.0 * np.exp(-0.2 * np.sqrt(np.mean(value**2)))
        + np.exp(np.mean(np.cos(2.0 * np.pi * value)))
        - 20.0
        - np.e
    )
    y2 = -y1 * np.sin(5.0 * y1 / 6.0 * np.pi)
    return float(y1), float(y2)


def _ackley_dag():
    """Create the paper's two-stage Ackley chain over one global 6D space."""
    inputs = tuple(
        NumericalContinuousParameter(f"x{index}", (-2.0, 2.0)) for index in range(1, 7)
    )
    ackley = MultiStepNode(name="ackley", output="y1", inputs=inputs, cost=1.0)
    chain = MultiStepNode(name="sin", output="y2", parents=(ackley,), cost=49.0)
    return MultiStepDAG(
        nodes=(ackley, chain),
        objective=NumericalTarget("y2").to_objective(),
    )


def _fill_ackley_initial_design(dag):
    """Evaluate ``2d + 1`` scrambled Sobol rows through the full network."""
    from scipy.stats import qmc

    from baybe.multistep import MultiStepCampaign
    from baybe.multistep.acquisition.kgfn.direct import DirectPartialKnowledgeGradientFN

    campaign = MultiStepCampaign.from_dag(
        dag,
        execution_mode="process",
        acquisition_function=DirectPartialKnowledgeGradientFN(
            search_profile=_profile(num_network_samples=2)
        ),
    )
    sampler = qmc.Sobol(d=6, scramble=True, seed=7)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The balance properties of Sobol",
            category=UserWarning,
        )
        design = sampler.random(13)
    for unit in design:
        configuration = {
            f"x{index}": float(value)
            for index, value in enumerate(-2.0 + 4.0 * unit, start=1)
        }
        experiment_id = campaign.register_configuration(configuration).iloc[0][
            "experiment_id"
        ]
        root = campaign.get_next_configuration_action(experiment_id).iloc[0]
        own = {f"x{index}": root[f"x{index}"] for index in range(1, 7)}
        y1, y2 = _ackley(list(own.values()))
        campaign.add_measurements(
            pd.DataFrame(
                [
                    {
                        "experiment_id": experiment_id,
                        "node": root["node"],
                        **own,
                        "y1": y1,
                    }
                ]
            )
        )
        child = campaign.get_next_configuration_action(experiment_id).iloc[0]
        campaign.add_measurements(
            pd.DataFrame(
                [{"experiment_id": experiment_id, "node": child["node"], "y2": y2}]
            )
        )
    return campaign


def test_ackley_network_is_product_free_and_has_no_node_two_inputs():
    """The paper's two-stage chain maps to one global six-dimensional space."""
    dag = _ackley_dag()
    ackley = dag.node_by_name["ackley"]
    chain = dag.node_by_name["sin"]
    space = dag._configuration_space

    assert len(space.comp_rep_columns) == 6
    assert {parameter.name for parameter in space.parameters} == {
        f"x{index}" for index in range(1, 7)
    }
    assert chain.parents == (ackley,)
    assert chain.inputs == ()
    assert dag.context.input_names(chain) == ("y1",)


def test_ackley_chain_recommend_smoke(monkeypatch):
    """A real fit and one recommendation return a valid first node action."""
    import math

    from baybe.multistep import campaign as campaign_module

    dag = _ackley_dag()
    campaign = _fill_ackley_initial_design(dag)
    diagnostics: dict[str, object] = {}
    real_recommend_direct = campaign_module.recommend_direct

    def recording_recommend_direct(*args, **kwargs):
        action, reported = real_recommend_direct(*args, **kwargs)
        diagnostics.update(reported)
        return action, reported

    monkeypatch.setattr(campaign_module, "recommend_direct", recording_recommend_direct)

    recommendation = campaign.recommend()

    assert len(recommendation) == 1
    action = recommendation.iloc[0]
    assert action["node"] in {"ackley", "sin"}
    for index in range(1, 7):
        column = f"x{index}"
        if column in recommendation.columns:
            value = action[column]
            if pd.notna(value):
                assert -2.0 <= value <= 2.0
    assert diagnostics["references"] == 5
    assert diagnostics["branches"] == 1
    assert math.isfinite(diagnostics["selected_score"])
