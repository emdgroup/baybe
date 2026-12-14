"""Regression tests for process-parallel KGFN searches."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from baybe.exceptions import IncompatibilityError
from baybe.multistep import (
    DirectPartialKnowledgeGradientFN,
    MultiStepDAG,
    MultiStepModel,
    MultiStepNode,
    TerminalSearchProfile,
)
from baybe.multistep.acquisition.kgfn.direct import recommend_direct
from baybe.multistep.acquisition.kgfn.parallel import (
    _map_independent_searches,
    _resolve_worker_count,
)
from baybe.multistep.acquisition.kgfn.references import _ts_maximizers
from baybe.multistep.data import _ExecutablePlan, _PendingAction
from baybe.objectives.desirability import DesirabilityObjective
from baybe.parameters.categorical import CategoricalParameter
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.surrogates.gaussian_process.core import GaussianProcessSurrogate
from baybe.targets.numerical import NumericalTarget


@pytest.fixture(name="model")
def fixture_model() -> MultiStepModel:
    """Create a small real GP network with one fixed and one free action."""
    return _make_gp_network(continuous_free=False)


@pytest.fixture(name="continuous_model")
def fixture_continuous_model() -> MultiStepModel:
    """Create a real GP network with a continuous local action."""
    return _make_gp_network(continuous_free=True)


def _make_gp_network(*, continuous_free: bool) -> MultiStepModel:
    """Fit two real node GPs, optionally making the free action continuous."""
    from botorch.models import SingleTaskGP

    fixed = MultiStepNode(
        name="fixed",
        output="fixed_out",
        inputs=(CategoricalParameter("fixed", ("u", "v"), active_values=("v",)),),
    )
    free_parameter = (
        NumericalContinuousParameter("choice", (0.0, 1.0))
        if continuous_free
        else NumericalDiscreteParameter("choice", (0.0, 1.0))
    )
    free = MultiStepNode(
        name="free",
        output="utility",
        inputs=(free_parameter,),
    )
    dag = MultiStepDAG(
        nodes=(fixed, free),
        objective=DesirabilityObjective(
            [NumericalTarget("fixed_out"), NumericalTarget("utility")],
            scalarizer="MEAN",
            require_normalization=False,
        ),
    )
    node_models = {}
    for node, frame, outputs in (
        (fixed, pd.DataFrame({"fixed": ["u", "v"]}), [0.0, 1.0]),
        (free, pd.DataFrame({"choice": [0.0, 1.0]}), [0.0, 1.0]),
    ):
        train_x = torch.as_tensor(
            node._own_parameter_layout.transform(frame).to_numpy(copy=True),
            dtype=torch.double,
        )
        train_y = torch.tensor(outputs, dtype=torch.double).unsqueeze(-1)
        node_models[node.name] = SingleTaskGP(train_x, train_y)

    model = MultiStepModel.from_node_models(dag, node_models)
    model._node_surrogates = {
        node.name: {node.output_names[0]: GaussianProcessSurrogate()}
        for node in (fixed, free)
    }
    for node in (fixed, free):
        model._node_surrogates[node.name][
            node.output_names[0]
        ]._searchspace = node._own_parameter_layout
    model.requires_grad_(False)
    return model


def _profile(*, n_workers: int) -> TerminalSearchProfile:
    """Return a small, deterministic profile for process comparisons."""
    return TerminalSearchProfile(
        num_network_samples=2,
        network_sample_batch_size=2,
        reference_num_samples=2,
        reference_num_restarts=1,
        reference_raw_samples=2,
        num_ts=2,
        ts_num_restarts_per_dim=1,
        ts_raw_samples_per_dim=2,
        num_local=1,
        raw_samples=2,
        num_restarts=1,
        sampling_seed=13,
        n_workers=n_workers,
    )


def _process_identity(value: int) -> tuple[int, int]:
    """Return the executing process ID and preserve the search value."""
    time.sleep(0.05)
    return os.getpid(), value


def _raise_in_process(value: int) -> int:
    """Raise from a worker so process errors can be checked at the caller."""
    raise RuntimeError(f"worker failure for {value}")


def test_parallel_map_uses_processes_and_preserves_input_order() -> None:
    """Run independent searches in child processes and retain input order."""
    parent_pid = os.getpid()
    results = _map_independent_searches(
        _process_identity,
        ((8,), (3,), (5,), (1,)),
        n_workers=2,
    )

    assert [value for _, value in results] == [8, 3, 5, 1]
    assert all(pid != parent_pid for pid, _ in results)
    assert len({pid for pid, _ in results}) == 2


def test_parallel_map_propagates_worker_errors() -> None:
    """Do not retry failed process searches through the serial path."""
    with pytest.raises(RuntimeError, match=r"worker failure for (7|11)"):
        _map_independent_searches(
            _raise_in_process,
            ((7,), (11,)),
            n_workers=2,
        )


@pytest.mark.parametrize("device_type", ["cuda", "mps"])
def test_process_execution_rejects_non_cpu_models(device_type: str) -> None:
    """Fail early instead of serializing non-CPU model state."""
    model = SimpleNamespace(
        parameters=lambda: iter(
            (SimpleNamespace(device=SimpleNamespace(type=device_type)),)
        )
    )

    with pytest.raises(IncompatibilityError, match="non-CPU devices"):
        _resolve_worker_count(model, configured_workers=2, n_searches=2)


def test_auto_worker_count_uses_available_cpus_and_caps_searches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use joblib's affinity-aware CPU count, capped at independent searches."""
    import joblib

    model = SimpleNamespace(parameters=lambda: iter(()))
    monkeypatch.setattr(joblib, "cpu_count", lambda: 8)

    assert _resolve_worker_count(model, configured_workers="auto", n_searches=10) == 8
    assert _resolve_worker_count(model, configured_workers="auto", n_searches=3) == 3
    assert _resolve_worker_count(model, configured_workers="auto", n_searches=1) == 1


def test_auto_and_explicit_worker_resolution_for_non_cpu_models() -> None:
    """Use serial execution automatically, but reject explicit process mode."""
    model = SimpleNamespace(
        parameters=lambda: iter((SimpleNamespace(device=SimpleNamespace(type="mps")),))
    )

    assert _resolve_worker_count(model, configured_workers="auto", n_searches=4) == 1
    assert _resolve_worker_count(model, configured_workers=1, n_searches=4) == 1
    assert _resolve_worker_count(model, configured_workers=2, n_searches=1) == 1
    with pytest.raises(IncompatibilityError, match="non-CPU devices"):
        _resolve_worker_count(model, configured_workers=2, n_searches=4)


def test_explicit_worker_count_is_capped_at_search_count() -> None:
    """Do not start workers that have no independent search to execute."""
    model = SimpleNamespace(parameters=lambda: iter(()))

    assert _resolve_worker_count(model, configured_workers=5, n_searches=2) == 2
    assert _resolve_worker_count(model, configured_workers=5, n_searches=0) == 1


def test_thompson_maximizers_match_serial_values_and_rng(
    model: MultiStepModel,
) -> None:
    """Preserve each path seed and candidate result in process workers."""
    results = []
    for n_workers in (1, 2):
        state_before = torch.random.get_rng_state().clone()
        results.append(_ts_maximizers(model, _profile(n_workers=n_workers)))
        assert torch.equal(torch.random.get_rng_state(), state_before)

    torch.testing.assert_close(results[1], results[0], rtol=1e-8, atol=1e-10)


def test_direct_process_search_preserves_order_ties_and_singleton_exclusion(
    model: MultiStepModel,
) -> None:
    """Parallel action searches retain serial seeds, ordering, and tie behavior."""
    plans = (
        _ExecutablePlan(experiment_id="excluded", node="fixed", is_new=True),
        _ExecutablePlan(experiment_id="first", node="free", is_new=True),
        _ExecutablePlan(experiment_id="second", node="free", is_new=True),
    )
    pending = (
        _PendingAction(
            node="fixed",
            inputs={"fixed": "v"},
            experiment_id="pending-fixed",
        ),
    )
    results = []
    for n_workers in (1, 2):
        policy = DirectPartialKnowledgeGradientFN(
            num_fantasies=2,
            search_profile=_profile(n_workers=n_workers),
        )
        state_before = torch.random.get_rng_state().clone()
        results.append(recommend_direct(model, plans, pending, policy=policy))
        assert torch.equal(torch.random.get_rng_state(), state_before)

    (serial_action, serial_diagnostics), (parallel_action, parallel_diagnostics) = (
        results
    )
    assert parallel_action == serial_action
    assert parallel_action.node == "free"
    assert parallel_action.experiment_id == "first"
    assert parallel_diagnostics["selected_context_index"] == 1
    assert parallel_diagnostics["tie_count"] == 2
    assert tuple(
        context["experiment_id"] for context in parallel_diagnostics["contexts"]
    ) == ("first", "second")
    for parallel_context, serial_context in zip(
        parallel_diagnostics["contexts"], serial_diagnostics["contexts"], strict=True
    ):
        assert parallel_context.keys() == serial_context.keys()
        for key, value in serial_context.items():
            if key in ("score", "best_value"):
                assert parallel_context[key] == pytest.approx(value, rel=1e-6, abs=1e-8)
            else:
                assert parallel_context[key] == value


def test_continuous_gp_search_matches_serial_references_and_recommendation(
    continuous_model: MultiStepModel,
) -> None:
    """Keep continuous-GP reference points, optimized action, and score stable."""
    from baybe.multistep.acquisition.kgfn.references import _make_paper_search_set

    plans = (
        _ExecutablePlan(experiment_id="excluded", node="fixed", is_new=True),
        _ExecutablePlan(experiment_id="continuous", node="free", is_new=True),
    )
    pending = (
        _PendingAction(
            node="fixed",
            inputs={"fixed": "v"},
            experiment_id="pending-fixed",
        ),
    )
    references = []
    recommendations = []
    for n_workers in (1, 2):
        profile = _profile(n_workers=n_workers)
        references.append(_make_paper_search_set(continuous_model, profile))
        policy = DirectPartialKnowledgeGradientFN(
            num_fantasies=2,
            search_profile=profile,
        )
        recommendations.append(
            recommend_direct(continuous_model, plans, pending, policy=policy)
        )

    serial_points, serial_baseline = references[0]
    parallel_points, parallel_baseline = references[1]
    torch.testing.assert_close(parallel_points, serial_points, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(parallel_baseline, serial_baseline, rtol=1e-7, atol=1e-9)

    (serial_action, serial_diagnostics), (parallel_action, parallel_diagnostics) = (
        recommendations
    )
    assert parallel_action.node == serial_action.node == "free"
    assert parallel_action.experiment_id == serial_action.experiment_id == "continuous"
    assert parallel_action.inputs["choice"] == pytest.approx(
        serial_action.inputs["choice"], rel=1e-6, abs=1e-7
    )
    assert (
        parallel_diagnostics["selected_context_index"]
        == (serial_diagnostics["selected_context_index"])
    )
    assert parallel_diagnostics["tie_count"] == serial_diagnostics["tie_count"] == 1
    for key in ("baseline", "selected_score"):
        assert parallel_diagnostics[key] == pytest.approx(
            serial_diagnostics[key], rel=1e-7, abs=1e-9
        )
    for key in ("score", "best_value"):
        assert parallel_diagnostics["contexts"][0][key] == pytest.approx(
            serial_diagnostics["contexts"][0][key], rel=1e-7, abs=1e-9
        )
