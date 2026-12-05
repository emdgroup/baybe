"""Hypothesis strategies for multi-step loop components."""

from __future__ import annotations

import string

import hypothesis.strategies as st

from baybe.multistep.dag import MultiStepLoopBlock, MultiStepLoopComponent
from baybe.parameters.numerical import NumericalContinuousParameter


@st.composite
def multi_step_loop_components(
    draw: st.DrawFn,
) -> MultiStepLoopComponent:
    """Generate a single self-feedback loop component.

    Args:
        draw: Hypothesis draw object.

    Returns:
        A loop component with one numerical input and one self-referenced output.
    """
    parameter_name = draw(
        st.text(alphabet=string.ascii_lowercase, min_size=1, max_size=8)
    )
    component_name = draw(
        st.text(alphabet=string.ascii_lowercase, min_size=1, max_size=8)
    )
    parameter = NumericalContinuousParameter(parameter_name, bounds=(0.0, 1.0))
    output_name = f"loop_output_{parameter_name}"
    use_feature_projection = draw(st.booleans())
    return MultiStepLoopComponent(
        name=component_name,
        output=output_name,
        inputs=(parameter,),
        parent_outputs=(output_name,),
        model_feature_columns=(parameter_name,) if use_feature_projection else None,
    )


@st.composite
def multi_step_loop_blocks(draw: st.DrawFn) -> MultiStepLoopBlock:
    """Generate a valid single-component fixed-point block.

    Args:
        draw: Hypothesis draw object.

    Returns:
        A loop block with a finite initial state and convergence settings.
    """
    component = draw(multi_step_loop_components())
    initial_value = draw(st.floats(allow_nan=False, allow_infinity=False, width=64))
    tolerance = draw(st.floats(min_value=1e-12, max_value=1.0, width=64))
    max_iterations = draw(st.integers(min_value=1, max_value=1000))
    return MultiStepLoopBlock(
        components=(component,),
        initial_state={component.output_names[0]: initial_value},
        tolerance=tolerance,
        max_iterations=max_iterations,
    )
