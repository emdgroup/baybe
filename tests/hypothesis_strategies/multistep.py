"""Hypothesis strategies for multi-step loop components."""

from __future__ import annotations

import string

import hypothesis.strategies as st

from baybe.multistep import FIA, MultiStepCampaignConfig
from baybe.multistep.dag import MultiStepLoopBlock, MultiStepLoopComponent
from baybe.parameters.numerical import NumericalContinuousParameter


@st.composite
def multi_step_campaign_configs(draw: st.DrawFn) -> MultiStepCampaignConfig:
    """Generate valid complete-configuration recommendation settings.

    Args:
        draw: Hypothesis draw object.

    Returns:
        A valid immutable campaign configuration.
    """
    num_restarts = draw(st.integers(min_value=1, max_value=4))
    return MultiStepCampaignConfig(
        configuration_acquisition_function=draw(st.sampled_from(("qEI", "qLogEI"))),
        configuration_feasibility_scope=draw(st.sampled_from(("node", "dag"))),
        n_mc_samples=draw(st.integers(min_value=1, max_value=16)),
        num_restarts=num_restarts,
        raw_samples=draw(st.integers(min_value=num_restarts, max_value=16)),
    )


@st.composite
def fia_policies(draw: st.DrawFn) -> FIA:
    """Generate valid FIA policies using the approved min-max range contract.

    Args:
        draw: Hypothesis draw object.

    Returns:
        A FIA policy with a valid minimum range scale and positive exponent.
    """
    return FIA(
        c="L/K",
        minimum_scale=draw(st.sampled_from((0.0, 1e-6, 1e-3))),
        t=draw(st.integers(min_value=1, max_value=3)),
    )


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
