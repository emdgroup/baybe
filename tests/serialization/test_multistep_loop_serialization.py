"""Serialization tests for multi-step loop configurations."""

from hypothesis import given

from baybe.multistep.dag import MultiStepLoopBlock, MultiStepLoopComponent
from baybe.parameters.numerical import NumericalContinuousParameter
from tests.hypothesis_strategies.multistep import (
    multi_step_loop_blocks,
    multi_step_loop_components,
)
from tests.serialization.utils import assert_roundtrip_consistency


@given(multi_step_loop_components())
def test_loop_component_roundtrip(component: MultiStepLoopComponent) -> None:
    """Preserve each loop component across a serialization roundtrip."""
    assert_roundtrip_consistency(component)


@given(multi_step_loop_blocks())
def test_loop_block_roundtrip(block: MultiStepLoopBlock) -> None:
    """Preserve loop topology and convergence settings across serialization."""
    assert_roundtrip_consistency(block)


def test_loop_block_roundtrip_has_no_solver_selector() -> None:
    """Serialize Broyden loop configuration without a solver choice."""
    x = NumericalContinuousParameter("x", (0.0, 1.0))
    component = MultiStepLoopComponent(
        name="feedback", output="cycle", inputs=(x,), parent_outputs=("cycle",)
    )
    block = MultiStepLoopBlock(components=(component,), initial_state={"cycle": 0.0})

    assert "solver" not in block.to_dict()
    assert not hasattr(block, "solver")
    assert_roundtrip_consistency(block)
