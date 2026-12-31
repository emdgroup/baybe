"""Surrogate serialization tests."""

import pytest
from hypothesis import example, given

from baybe._optional.info import NGBOOST_INSTALLED, ONNX_INSTALLED
from baybe.surrogates.base import Surrogate
from baybe.surrogates.composite import CompositeSurrogate
from baybe.surrogates.custom import CustomONNXSurrogate
from baybe.surrogates.gaussian_process.core import GaussianProcessSurrogate
from baybe.surrogates.multi_step import MultiStepNode, MultiStepSurrogate
from baybe.surrogates.ngboost import NGBoostSurrogate
from baybe.surrogates.random_forest import RandomForestSurrogate
from baybe.utils.basic import get_subclasses
from tests.hypothesis_strategies.surrogates import (
    gaussian_process_surrogates,
    multi_step_nodes,
    multi_step_surrogates,
)
from tests.serialization.utils import assert_roundtrip_consistency


@pytest.mark.parametrize(
    "surrogate_cls",
    [
        c
        for c in get_subclasses(Surrogate)
        if not issubclass(c, GaussianProcessSurrogate)
    ],
)
def test_surrogate_roundtrip(request, surrogate_cls: type[Surrogate]):
    """A serialization roundtrip yields an equivalent object."""
    if issubclass(surrogate_cls, CustomONNXSurrogate):
        if not ONNX_INSTALLED:
            pytest.skip("Optional onnx dependency not installed.")
        surrogate = request.getfixturevalue("onnx_surrogate")
    elif issubclass(surrogate_cls, NGBoostSurrogate) and not NGBOOST_INSTALLED:
        pytest.skip("Optional ngboost dependency not installed.")
    else:
        surrogate = surrogate_cls()

    assert_roundtrip_consistency(surrogate)


@given(gaussian_process_surrogates())
def test_gaussian_process_surrogate_roundtrip(surrogate: GaussianProcessSurrogate):
    """A serialization roundtrip yields an equivalent GP surrogate for all configs."""
    assert_roundtrip_consistency(surrogate)


@given(multi_step_nodes())
@example(
    MultiStepNode(
        "target",
        RandomForestSurrogate(model_params={"n_estimators": 5, "max_depth": 2}),
        parameters=("x",),
        parent_outputs=("a",),
    )
)
@example(
    MultiStepNode(
        "target",
        NGBoostSurrogate(model_params={"n_estimators": 7, "learning_rate": 0.1}),
        parameters=("x",),
        parent_outputs=("a",),
    )
)
def test_multi_step_node_roundtrip(node: MultiStepNode):
    """A multi-step node serializes and deserializes consistently."""
    assert_roundtrip_consistency(node)


@given(multi_step_surrogates())
@example(
    MultiStepSurrogate(
        [
            MultiStepNode(
                "target",
                RandomForestSurrogate(model_params={"n_estimators": 5, "max_depth": 2}),
                parent_outputs=("b", "c"),
            ),
            MultiStepNode("b", GaussianProcessSurrogate(), parent_outputs=("a",)),
            MultiStepNode(
                "c",
                GaussianProcessSurrogate(),
                parameters=("x",),
                parent_outputs=("a",),
            ),
            MultiStepNode(
                "a",
                NGBoostSurrogate(
                    model_params={"n_estimators": 7, "learning_rate": 0.1}
                ),
                parameters=("x",),
            ),
        ]
    )
)
def test_multi_step_surrogate_roundtrip(surrogate: MultiStepSurrogate):
    """A multi-step surrogate serializes and deserializes consistently."""
    assert_roundtrip_consistency(surrogate)


@pytest.mark.parametrize(
    "surrogate",
    [
        CompositeSurrogate(
            {"A": RandomForestSurrogate(), "B": GaussianProcessSurrogate()}
        ),
        CompositeSurrogate.from_replication(GaussianProcessSurrogate()),
    ],
    ids=["via_init", "via_template"],
)
def test_composite_surrogate_roundtrip(surrogate: CompositeSurrogate):
    """A serialization roundtrip yields an equivalent object."""
    assert_roundtrip_consistency(surrogate)
