"""Tests for terminal utility paths and the Thompson-sampling maximizers."""

from __future__ import annotations

import pytest
import torch

from baybe.multistep import MultiStepDAG, MultiStepModel, MultiStepNode
from baybe.multistep.kgfn import references
from baybe.multistep.kgfn.direct import TerminalSearchProfile
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget


def _make_model() -> MultiStepModel:
    """Fit a one-node Gaussian model on a continuous input."""
    from botorch.models import SingleTaskGP

    parameter = NumericalContinuousParameter("x", (0.0, 1.0))
    node = MultiStepNode(name="root", output="utility", inputs=(parameter,))
    dag = MultiStepDAG(
        nodes=(node,),
        objective=NumericalTarget("utility").to_objective(),
    )
    node_model = SingleTaskGP(
        train_X=torch.tensor([[0.0], [1.0]], dtype=torch.double),
        train_Y=torch.tensor([[0.0], [1.0]], dtype=torch.double),
    )
    return MultiStepModel.from_node_models(dag, {"root": node_model})


def test_terminal_path_is_independent_of_batch_position() -> None:
    """One drawn path evaluates the same point to the same value everywhere."""
    model = _make_model()
    point = torch.tensor([[[0.4]]], dtype=torch.double)
    repeated = point.expand(2, 1, 1).contiguous()

    values = model.draw_terminal_path(repeated, sampling_seed=3)

    assert values.shape == (2, 1)
    torch.testing.assert_close(values[0], values[1], rtol=0.0, atol=0.0)


def test_terminal_path_is_reproducible_per_seed() -> None:
    """The same seed redraws the path; a different seed changes it."""
    model = _make_model()
    points = torch.tensor([[[0.2]], [[0.8]]], dtype=torch.double)

    first = model.draw_terminal_path(points, sampling_seed=11)
    repeated = model.draw_terminal_path(points, sampling_seed=11)
    other = model.draw_terminal_path(points, sampling_seed=12)

    torch.testing.assert_close(first, repeated, rtol=0.0, atol=0.0)
    assert not torch.allclose(first, other)


def test_ts_maximizers_maximize_the_drawn_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TS maximizers optimize one deterministic path, never per-candidate draws."""
    model = _make_model()
    seeds: list[int | None] = []

    def draw(points: torch.Tensor, *, sampling_seed: int | None = None):
        seeds.append(sampling_seed)
        return -((points[..., 0] - 0.25) ** 2)

    def forbid_mc_draws(*args, **kwargs):
        raise AssertionError("TS maximizers must not draw per-candidate samples")

    monkeypatch.setattr(model, "draw_terminal_path", draw, raising=False)
    monkeypatch.setattr(model, "draw_network_samples", forbid_mc_draws)

    profile = TerminalSearchProfile(
        num_ts=2,
        num_local=1,
        num_network_samples=2,
        raw_samples=16,
        num_restarts=4,
        sampling_seed=5,
    )

    points = references._ts_maximizers(model, profile)

    assert points.shape == (2, 1, 1)
    torch.testing.assert_close(
        points[:, 0, 0],
        torch.full((2,), 0.25, dtype=torch.double),
        atol=0.05,
        rtol=0.0,
    )
    assert len(set(seeds)) == 2
    assert all(seed is not None for seed in seeds)
