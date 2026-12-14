"""Tests for the shared finite-reference pKGFN gain context."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from baybe.exceptions import IncompatibilityError
from baybe.multistep.acquisition.kgfn import gain as kgfn_gain
from baybe.multistep.acquisition.kgfn.gain import (
    _make_gain_context,
    compute_pkgfn_gain,
)


class _FakeNodeModel:
    def __init__(self, batch_shape: torch.Size = torch.Size()) -> None:
        self.batch_shape = batch_shape

    def condition_on_observations(self, *args, **kwargs):
        return self


class _FakeGainModel:
    """Minimal model surface used by the gain context."""

    def __init__(
        self, *, offset: float, batch_shape: torch.Size = torch.Size()
    ) -> None:
        self._offset = offset
        self._node_model = _FakeNodeModel(batch_shape)
        self.dag = SimpleNamespace(
            topological_order=("leaf",),
            comp_rep_columns=("x",),
        )

    def parameters(self):
        return iter((torch.zeros(1, dtype=torch.double),))

    def get_node_model(self, name: str):
        assert name == "leaf"
        return self._node_model

    def condition_on_pending(self, pending, *, num_fantasies, sampling_seed):
        assert not pending
        return (self,)

    def make_node_fantasies(
        self, node, inputs, num_fantasies, sampling_seed, *, _sampling_cache=None
    ):
        assert node.name == "leaf"
        batch_shape = torch.Size((num_fantasies, *inputs.shape[:-2]))
        return _FakeGainModel(offset=5.0, batch_shape=batch_shape)


def test_gain_context_uses_explicit_references_once(monkeypatch):
    """The context evaluates baseline and fantasy on the same explicit references."""
    references = torch.arange(3, dtype=torch.double).reshape(-1, 1, 1)
    seen: list[int] = []

    def fake_means(model, points, *, num_network_samples, sampling_seed, **kwargs):
        seen.append(points.shape[0])
        return points[..., 0, 0] + model._offset

    monkeypatch.setattr(kgfn_gain, "_terminal_means_from_model", fake_means)
    context = _make_gain_context(
        _FakeGainModel(offset=0.0),
        (),
        references,
        num_fantasies=2,
        num_network_samples=1,
        sampling_seed=0,
    )
    gain = context.evaluate(
        SimpleNamespace(name="leaf"),
        torch.zeros((1, 1, 1), dtype=torch.double),
    )

    assert gain.item() == pytest.approx(5.0)
    assert context.num_branches == 1
    assert context.num_references == 3
    assert seen == [3, 3]


def test_gain_context_rejects_nonfinite_or_misshaped_references():
    """Bad references are local errors, never silent sentinels."""
    model = _FakeGainModel(offset=0.0)
    with pytest.raises(IncompatibilityError, match="finite"):
        _make_gain_context(
            model,
            (),
            torch.tensor([[[float("nan")]]], dtype=torch.double),
            num_fantasies=1,
            num_network_samples=1,
            sampling_seed=0,
        )
    with pytest.raises(IncompatibilityError, match="width|shape"):
        _make_gain_context(
            model,
            (),
            torch.zeros((2, 1, 3), dtype=torch.double),
            num_fantasies=1,
            num_network_samples=1,
            sampling_seed=0,
        )


def test_compute_pkgfn_gain_is_signed():
    """The paper gain is signed and is never clamped at zero."""
    from baybe.multistep.acquisition.kgfn.gain import compute_pkgfn_gain

    means = torch.tensor([[0.0, 0.5], [0.2, 0.1]], dtype=torch.double)
    baseline = torch.tensor(1.0, dtype=torch.double)

    gain = compute_pkgfn_gain(means, baseline)

    assert gain.item() == pytest.approx(-0.65)


def test_gain_context_uses_an_explicit_baseline_without_resampling(monkeypatch):
    """An explicit baseline replaces the reference maximum and keeps its sign."""
    references = torch.arange(3, dtype=torch.double).reshape(-1, 1, 1)
    seen: list[int] = []

    def fake_means(model, points, *, num_network_samples, sampling_seed, **kwargs):
        seen.append(points.shape[0])
        return points[..., 0, 0] + model._offset

    monkeypatch.setattr(kgfn_gain, "_terminal_means_from_model", fake_means)
    context = _make_gain_context(
        _FakeGainModel(offset=0.0),
        (),
        references,
        baseline=torch.tensor(100.0, dtype=torch.double),
        num_fantasies=2,
        num_network_samples=1,
        sampling_seed=0,
    )

    gain = context.evaluate(
        SimpleNamespace(name="leaf"),
        torch.zeros((1, 1, 1), dtype=torch.double),
    )

    assert gain.item() == pytest.approx(7.0 - 100.0)
    assert seen == [3]


def test_gain_context_rejects_a_non_scalar_explicit_baseline():
    """An explicit baseline must be one finite scalar."""
    with pytest.raises(IncompatibilityError, match="baseline"):
        _make_gain_context(
            _FakeGainModel(offset=0.0),
            (),
            torch.zeros((1, 1, 1), dtype=torch.double),
            baseline=torch.tensor([1.0, 2.0], dtype=torch.double),
            num_fantasies=1,
            num_network_samples=1,
            sampling_seed=0,
        )


def test_gain_rejects_nonfinite_fantasy_means():
    """A non-finite fantasy mean cannot yield a finite gain."""
    with pytest.raises(IncompatibilityError, match="finite"):
        compute_pkgfn_gain(
            torch.tensor([[0.0, float("nan")]], dtype=torch.double),
            torch.tensor(0.0, dtype=torch.double),
        )


def test_gain_rejects_a_baseline_that_cannot_broadcast():
    """The fantasy baseline must match the fantasy axis of the means."""
    with pytest.raises(IncompatibilityError, match="does not broadcast"):
        compute_pkgfn_gain(
            torch.zeros(2, 3, dtype=torch.double),
            torch.zeros(4, dtype=torch.double),
        )
