"""Tests for terminal utility paths and the Thompson-sampling maximizers."""

from __future__ import annotations

import pytest
import torch

from baybe.exceptions import IncompatibilityError
from baybe.multistep import MultiStepDAG, MultiStepModel, MultiStepNode
from baybe.multistep.acquisition.kgfn import references
from baybe.multistep.acquisition.kgfn.direct import TerminalSearchProfile
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.targets.numerical import NumericalTarget


def _make_single_case() -> tuple[MultiStepModel, MultiStepDAG]:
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
    return MultiStepModel.from_node_models(dag, {"root": node_model}), dag


def _make_model() -> MultiStepModel:
    """Fit a one-node Gaussian model on a continuous input."""
    return _make_single_case()[0]


def _make_chain_model() -> tuple[MultiStepModel, MultiStepDAG]:
    """Fit a two-node chain whose child consumes the real parent output."""
    from botorch.models import SingleTaskGP

    root = MultiStepNode(
        name="root",
        output="y1",
        inputs=(NumericalContinuousParameter("x", (0.0, 1.0)),),
    )
    child = MultiStepNode(
        name="child",
        output="y2",
        inputs=(NumericalContinuousParameter("z", (0.0, 1.0)),),
        parents=(root,),
    )
    dag = MultiStepDAG(
        nodes=(root, child),
        objective=NumericalTarget("y2").to_objective(),
    )
    train_x = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.double)
    root_model = SingleTaskGP(train_x, 0.5 * train_x)
    child_model = SingleTaskGP(torch.cat([train_x, 0.5 * train_x], dim=-1), train_x)
    return (
        MultiStepModel.from_node_models(
            dag, {"root": root_model, "child": child_model}
        ),
        dag,
    )


def _comp_rep_rows(dag: MultiStepDAG, rows: list[dict[str, float]]) -> torch.Tensor:
    """Turn named configurations into ``(batch, 1, d)`` comp-rep candidates."""
    columns = list(dag._configuration_space.comp_rep_columns)
    return torch.tensor(
        [[row[column] for column in columns] for row in rows], dtype=torch.double
    ).unsqueeze(-2)


def _assert_batch_invariance(
    model: MultiStepModel, dag: MultiStepDAG, rows: list[dict[str, float]], seed: int
) -> None:
    """Evaluate the path in one batch, row by row, and in permuted order."""
    points = _comp_rep_rows(dag, rows)
    order = [2, 0, 1]

    together = model.draw_terminal_path(points, sampling_seed=seed)
    separate = torch.cat(
        [
            model.draw_terminal_path(points[index : index + 1], sampling_seed=seed)
            for index in range(len(rows))
        ]
    )
    permuted = model.draw_terminal_path(points[order], sampling_seed=seed)

    # Batched kernel evaluation may differ in the last bit, permutation may not.
    torch.testing.assert_close(together, separate, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(permuted, together[order], rtol=0.0, atol=0.0)


def test_terminal_path_is_independent_of_batch_position() -> None:
    """One drawn path evaluates the same point to the same value everywhere."""
    model = _make_model()
    point = torch.tensor([[[0.4]]], dtype=torch.double)
    repeated = point.expand(2, 1, 1).contiguous()

    values = model.draw_terminal_path(repeated, sampling_seed=3)

    assert values.shape == (2, 1)
    torch.testing.assert_close(values[0], values[1], rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("make_case", "rows", "seed"),
    [
        pytest.param(
            _make_single_case,
            [{"x": 0.2}, {"x": 0.55}, {"x": 0.9}],
            5,
            id="single-node",
        ),
        pytest.param(
            _make_chain_model,
            [{"x": 0.2, "z": 0.3}, {"x": 0.6, "z": 0.7}, {"x": 0.9, "z": 0.1}],
            7,
            id="two-node-chain",
        ),
    ],
)
def test_terminal_path_is_one_function_of_the_configuration(make_case, rows, seed):
    """A configuration keeps its value across batch sizes and batch order."""
    model, dag = make_case()

    _assert_batch_invariance(model, dag, rows, seed)


def test_terminal_path_rejects_a_model_without_kernel_path_support() -> None:
    """Unsupported node models fail with the documented error, not StopIteration."""
    from botorch.models.deterministic import GenericDeterministicModel

    parameter = NumericalContinuousParameter("x", (0.0, 1.0))
    node = MultiStepNode(name="root", output="utility", inputs=(parameter,))
    dag = MultiStepDAG(
        nodes=(node,),
        objective=NumericalTarget("utility").to_objective(),
    )
    deterministic = GenericDeterministicModel(
        lambda inputs: inputs.sum(dim=-1, keepdim=True), num_outputs=1
    )
    model = MultiStepModel.from_node_models(dag, {"root": deterministic})

    with pytest.raises(IncompatibilityError, match="ExactGP.*'root'.*'utility'"):
        model.draw_terminal_path(
            torch.tensor([[[0.5]]], dtype=torch.double), sampling_seed=0
        )


def test_terminal_path_is_reproducible_per_seed() -> None:
    """The same seed redraws the path; a different seed changes it."""
    model = _make_model()
    points = torch.tensor([[[0.2]], [[0.8]]], dtype=torch.double)

    first = model.draw_terminal_path(points, sampling_seed=11)
    repeated = model.draw_terminal_path(points, sampling_seed=11)
    other = model.draw_terminal_path(points, sampling_seed=12)

    torch.testing.assert_close(first, repeated, rtol=0.0, atol=0.0)
    assert not torch.allclose(first, other)


def test_ts_maximizers_build_one_path_per_maximizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TS maximizers fix one path each and never rebuild it per evaluation."""
    model = _make_model()
    seeds: list[int] = []

    def make_value(model, *, seed):
        seeds.append(seed)
        return lambda points: -((points[..., 0] - 0.25) ** 2)

    def forbid_rebuild(*args, **kwargs):
        raise AssertionError("TS maximizers must not rebuild the path per call")

    monkeypatch.setattr(
        references, "_make_terminal_path_value", make_value, raising=False
    )
    monkeypatch.setattr(model, "draw_terminal_path", forbid_rebuild, raising=False)
    monkeypatch.setattr(model, "draw_network_samples", forbid_rebuild, raising=False)

    profile = TerminalSearchProfile(
        num_ts=2,
        num_local=1,
        num_network_samples=2,
        raw_samples=16,
        num_restarts=4,
        sampling_seed=5,
        n_workers=1,
    )

    points = references._ts_maximizers(model, profile)

    assert points.shape == (2, 1, 1)
    torch.testing.assert_close(
        points[:, 0, 0],
        torch.full((2,), 0.25, dtype=torch.double),
        atol=0.05,
        rtol=0.0,
    )
    assert len(seeds) == profile.num_ts
    assert len(set(seeds)) == profile.num_ts
