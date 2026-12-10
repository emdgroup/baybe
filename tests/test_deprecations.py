"""Deprecation tests."""

import os
import warnings
from contextlib import nullcontext
from copy import deepcopy
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch
from pandas.testing import assert_series_equal
from pytest import param

from baybe._optional.info import CHEM_INSTALLED, POLARS_INSTALLED
from baybe.constraints import SubSelectionCondition, ThresholdCondition
from baybe.constraints import base as base_module
from baybe.constraints import discrete as discrete_module
from baybe.constraints.discrete import (
    DiscreteExcludeConstraint,
    DiscreteLinearConstraint,
    DiscreteProductConstraint,
    DiscreteRepetitionLimitConstraint,
    DiscreteSelectionConstraint,
    DiscreteSumConstraint,
)
from baybe.exceptions import DeprecationError
from baybe.kernels.basic import MaternKernel
from baybe.objectives.desirability import DesirabilityObjective
from baybe.objectives.single import SingleTargetObjective
from baybe.parameters.categorical import TaskParameter
from baybe.parameters.enum import SubstanceEncoding, TransferLearningMode
from baybe.parameters.numerical import (
    NumericalDiscreteParameter,
)
from baybe.recommenders.meta.sequential import TwoPhaseMetaRecommender
from baybe.recommenders.pure.bayesian import (
    BotorchRecommender,
)
from baybe.recommenders.pure.nonpredictive.sampling import RandomRecommender
from baybe.searchspace.core import SearchSpace
from baybe.searchspace.discrete import SubspaceDiscrete
from baybe.searchspace.validation import get_transform_parameters
from baybe.serialization import converter
from baybe.settings import Settings
from baybe.surrogates.gaussian_process.core import GaussianProcessSurrogate
from baybe.targets import NumericalTarget
from baybe.targets import NumericalTarget as ModernTarget
from baybe.targets._deprecated import (
    LegacyTarget,
    bell_transform,
    linear_transform,
    triangular_transform,
)
from baybe.targets.base import Target
from baybe.targets.binary import BinaryTarget
from baybe.transformations import Transformation
from baybe.transformations.basic import AffineTransformation, SigmoidTransformation
from baybe.utils.dataframe import create_fake_input
from baybe.utils.random import set_random_seed, temporary_seed


def test_objective_transform_interface():
    """Using the deprecated transform interface raises a warning."""
    single = SingleTargetObjective(NumericalTarget("A"))
    desirability = DesirabilityObjective(
        [
            NumericalTarget.normalized_ramp("A", cutoffs=(0, 1)),
            NumericalTarget.normalized_ramp("B", cutoffs=(-1, 1), descending=True),
        ]
    )

    # Not providing `allow_extra` when there are additional columns
    with pytest.warns(DeprecationWarning):
        single.transform(
            pd.DataFrame(columns=["A", "additional"]),
        )
    with pytest.warns(DeprecationWarning):
        desirability.transform(
            pd.DataFrame(columns=["A", "B", "additional"]),
        )

    # Passing dataframe via `data`
    with pytest.warns(DeprecationWarning):
        single.transform(data=pd.DataFrame(columns=["A"]), allow_extra=True)
    with pytest.warns(DeprecationWarning):
        desirability.transform(data=pd.DataFrame(columns=["A", "B"]), allow_extra=True)


def test_deprecated_get_transform_parameters():
    """Using the deprecated utility raises a warning."""
    with pytest.warns(
        DeprecationWarning, match="'get_transform_parameters' has been deprecated"
    ):
        get_transform_parameters(pd.DataFrame(), [])


def test_target_transform_interface():
    """Using the deprecated transform interface raises a warning."""
    numerical = NumericalTarget("num")
    binary = BinaryTarget("bin")

    # Passing dataframe via `data`
    with pytest.warns(DeprecationWarning):
        numerical.transform(data=pd.DataFrame(columns=["num"]))
    with pytest.warns(DeprecationWarning):
        binary.transform(data=pd.DataFrame(columns=["bin"]))


@pytest.mark.parametrize(
    ("deprecated", "replacement"),
    [
        param(SubstanceEncoding.MORGAN_FP, "ECFPFingerprint", id="morgan"),
        param(SubstanceEncoding.RDKIT, "RDKit2DDescriptorsFingerprint", id="rdkit"),
    ],
)
@pytest.mark.skipif(
    not CHEM_INSTALLED, reason="Optional chem dependency not installed."
)
def test_deprecated_encodings(deprecated, replacement):
    """Deprecated encoding raises a warning and uses correct replacement."""
    import skfp.fingerprints

    from baybe.utils.chemistry import smiles_to_fingerprint_features

    path = f"skfp.fingerprints.{replacement}"

    with patch(path, wraps=getattr(skfp.fingerprints, replacement)) as patched:
        # Assert warning
        with pytest.warns(DeprecationWarning):
            smiles_to_fingerprint_features(["C"], deprecated)

        # Check that equivalent is used instead of deprecated encoding
        if deprecated is SubstanceEncoding.MORGAN_FP:
            patched.assert_called_once_with(**{"fp_size": 1024, "radius": 4})
        else:
            patched.assert_called_once()


def test_migrated_metadata_attribute():
    """Accessing the migrated metadata search space attribute raises an error."""
    with pytest.raises(DeprecationError, match="no longer carry any metadata"):
        subspace = SubspaceDiscrete.from_parameter(
            NumericalDiscreteParameter("p", [0, 1])
        )
        subspace.metadata


def test_deprecated_meta_recommender_methods():
    """Calling the deprecated methods of meta recommender raises an error."""
    recommender = TwoPhaseMetaRecommender()
    with pytest.raises(DeprecationError, match="has been deprecated."):
        recommender.get_current_recommender()
    with pytest.raises(DeprecationError, match="has been deprecated"):
        recommender.get_next_recommender()


@pytest.mark.parametrize(
    "flag",
    [
        "allow_repeated_recommendations",
        "allow_recommending_already_measured",
        "allow_recommending_pending_experiments",
    ],
)
@pytest.mark.parametrize("recommender_cls", [RandomRecommender, BotorchRecommender])
def test_migrated_allow_flags(flag, recommender_cls):
    """Passing and accessing the migrated 'allow_*' flags raises an error."""
    with pytest.raises(DeprecationError, match=r"Passing 'allow_\*' flags"):
        recommender_cls(**{flag: True})

    with pytest.raises(DeprecationError, match=f"The attribute '{flag}' is no longer"):
        getattr(recommender_cls(), flag)


def test_legacy_target_construction():
    """Constructing a target using legacy arguments raises a warning."""
    with pytest.warns(
        DeprecationWarning,
        match="Creating numerical targets by specifying MAX/MIN/MATCH modes",
    ):
        NumericalTarget("t", "MAX")


def test_target_deprecation_helpers():
    """Calling the target deprecation helper constructors raises a warning."""
    with pytest.warns(
        DeprecationWarning, match="The helper constructor 'from_legacy_interface'"
    ):
        NumericalTarget.from_legacy_interface("t", "MIN")
    with pytest.warns(
        DeprecationWarning, match="The helper constructor 'from_modern_interface'"
    ):
        NumericalTarget.from_modern_interface("t", minimize=True)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_target_legacy_deserialization():
    """Deserialization also works from legacy arguments."""
    actual = NumericalTarget.from_dict({"name": "t", "mode": "MATCH", "bounds": (1, 2)})
    expected = NumericalTarget("t", "MATCH", (1, 2))
    assert actual == expected


def sample_input() -> pd.Series:
    return pd.Series(np.linspace(-10, 10, 20))


@pytest.fixture
def series() -> pd.Series:
    return sample_input()


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("mode", ["MAX", "MIN"])
def test_constructor_equivalence_min_max(mode):
    """
    Calling the new target class with legacy arguments yields an object equivalent
    to the legacy object.
    """  # noqa
    groups = [
        (
            # ------------
            # Legacy style
            ModernTarget("t", mode),
            ModernTarget("t", mode=mode),
            ModernTarget(name="t", mode=mode),
            # ------------
            # Modern style
            ModernTarget("t", minimize=mode == "MIN"),
        ),
        (
            # ------------
            # Legacy style
            ModernTarget("t", mode, (1, 2)),
            ModernTarget("t", mode, bounds=(1, 2)),
            ModernTarget("t", mode=mode, bounds=(1, 2)),
            ModernTarget(name="t", mode=mode, bounds=(1, 2)),
            ModernTarget("t", mode, (1, 2), "LINEAR"),
            ModernTarget("t", mode, (1, 2), transformation="LINEAR"),
            ModernTarget("t", mode, bounds=(1, 2), transformation="LINEAR"),
            ModernTarget("t", mode=mode, bounds=(1, 2), transformation="LINEAR"),
            ModernTarget(name="t", mode=mode, bounds=(1, 2), transformation="LINEAR"),
            # ------------
            # Modern style
            ModernTarget.normalized_ramp(
                name="t", cutoffs=(1, 2), descending=mode == "MIN"
            ),
        ),
    ]
    for targets in groups:
        for t1, t2 in pairwise(targets):
            assert t1 == t2


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("transformation", ["TRIANGULAR", "BELL"])
def test_constructor_equivalence_match(transformation):
    """
    Calling the new target class with legacy arguments yields an object equivalent
    to the legacy object.
    """  # noqa
    # ------------
    # Legacy style
    targets = (
        ModernTarget("t", "MATCH", (1, 2), transformation),
        ModernTarget("t", "MATCH", (1, 2), transformation=transformation),
        ModernTarget("t", "MATCH", bounds=(1, 2), transformation=transformation),
        ModernTarget("t", mode="MATCH", bounds=(1, 2), transformation=transformation),
        ModernTarget(
            name="t", mode="MATCH", bounds=(1, 2), transformation=transformation
        ),
    )
    if transformation == "TRIANGULAR":
        targets += (
            ModernTarget("t", "MATCH", (1, 2)),
            ModernTarget("t", "MATCH", bounds=(1, 2)),
            ModernTarget("t", mode="MATCH", bounds=(1, 2)),
            ModernTarget(name="t", mode="MATCH", bounds=(1, 2)),
        )

    # ------------
    # Modern style
    if transformation == "BELL":
        targets += (ModernTarget.match_bell("t", match_value=1.5, sigma=0.5),)
    else:
        targets += (
            ModernTarget.match_triangular("t", cutoffs=(1, 2)),
            ModernTarget.match_triangular("t", match_value=1.5, width=1),
            ModernTarget.match_triangular("t", match_value=1.5, margins=(0.5, 0.5)),
        )

    for t1, t2 in pairwise(targets):
        assert t1 == t2


# NOTE: The parametrize values below use the deprecated legacy interface of
# ModernTarget (e.g. ModernTarget("t", "MAX")), which emits DeprecationWarning.
# Since these are evaluated at module/collection time, we suppress the warning here
# to avoid failures when running with `-W error`.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    _target_transformation_params = [
        param(
            LegacyTarget("t", "MAX"),
            ModernTarget("t", "MAX"),
            ModernTarget("t"),
            sample_input(),
            id="max",
        ),
        param(
            LegacyTarget("t", "MAX", (0, 1), "LINEAR"),
            ModernTarget("t", "MAX", (0, 1), "LINEAR"),
            ModernTarget("t").clamp(0, 1),
            linear_transform(sample_input(), 0, 1, descending=False),
            id="max_clamped",
        ),
        param(
            LegacyTarget("t", "MAX", (2, 5), "LINEAR"),
            ModernTarget("t", "MAX", (2, 5), "LINEAR"),
            ModernTarget.normalized_ramp("t", (2, 5)),
            linear_transform(sample_input(), 2, 5, descending=False),
            id="max_shifted_clamped",
        ),
        param(
            # NOTE: Minimization transformation without bounds is not possible with
            #   legacy interface."
            None,
            None,
            ModernTarget("t", AffineTransformation(factor=-1)),
            -sample_input(),
            id="min_no_bounds",
        ),
        param(
            # NOTE: Minimization transformation without bounds is not possible with
            #   legacy interface."
            None,
            None,
            ModernTarget("t", minimize=True),
            sample_input(),
            id="min_no_bounds_with_flag",
        ),
        param(
            # NOTE: Minimization without bounds had no effect on the transformation
            #   of the legacy target since minimization was handled in the construction
            #   of the acquisition function:
            #   * https://github.com/emdgroup/baybe/pull/462
            #   * https://github.com/emdgroup/baybe/issues/460
            None,  # should be `LegacyTarget("t", "MIN")` but see explanation above
            ModernTarget("t", "MIN"),
            ModernTarget("t", minimize=True),
            sample_input(),
            id="min",
        ),
        param(
            LegacyTarget("t", "MIN", (0, 1), "LINEAR"),
            ModernTarget("t", "MIN", (0, 1), "LINEAR"),
            ModernTarget.normalized_ramp("t", (0, 1), descending=True),
            linear_transform(sample_input(), 0, 1, descending=True),
            id="min_clamped",
        ),
        param(
            LegacyTarget("t", "MIN", (2, 5), "LINEAR"),
            ModernTarget("t", "MIN", (2, 5), "LINEAR"),
            ModernTarget.normalized_ramp("t", (2, 5), descending=True),
            linear_transform(sample_input(), 2, 5, descending=True),
            id="min_shifted_clamped",
        ),
        param(
            LegacyTarget("t", "MATCH", (-1, 1), "BELL"),
            ModernTarget("t", "MATCH", (-1, 1), "BELL"),
            ModernTarget.match_bell("t", match_value=0, sigma=1),
            bell_transform(sample_input(), -1, 1),
            id="match_bell_unit_centered",
        ),
        param(
            LegacyTarget("t", "MATCH", (1, 3), "BELL"),
            ModernTarget("t", "MATCH", (1, 3), "BELL"),
            ModernTarget.match_bell("t", match_value=2, sigma=1),
            bell_transform(sample_input(), 1, 3),
            id="match_bell_unit_shifted",
        ),
        param(
            LegacyTarget("t", "MATCH", (-5, 5), "BELL"),
            ModernTarget("t", "MATCH", (-5, 5), "BELL"),
            ModernTarget.match_bell("t", match_value=0, sigma=5),
            bell_transform(sample_input(), -5, 5),
            id="match_bell_scaled_centered",
        ),
        param(
            LegacyTarget("t", "MATCH", (2, 6), "BELL"),
            ModernTarget("t", "MATCH", (2, 6), "BELL"),
            ModernTarget.match_bell("t", match_value=4, sigma=2),
            bell_transform(sample_input(), 2, 6),
            id="match_bell_scaled_shifted",
        ),
        param(
            LegacyTarget("t", "MATCH", (-1, 1), "TRIANGULAR"),
            ModernTarget("t", "MATCH", (-1, 1), "TRIANGULAR"),
            ModernTarget.match_triangular("t", cutoffs=(-1, 1)),
            triangular_transform(sample_input(), -1, 1),
            id="match_triangular_unit_centered",
        ),
        param(
            LegacyTarget("t", "MATCH", (1, 3), "TRIANGULAR"),
            ModernTarget("t", "MATCH", (1, 3), "TRIANGULAR"),
            ModernTarget.match_triangular("t", cutoffs=(1, 3)),
            triangular_transform(sample_input(), 1, 3),
            id="match_triangular_unit_shifted",
        ),
        param(
            LegacyTarget("t", "MATCH", (-5, 5), "TRIANGULAR"),
            ModernTarget("t", "MATCH", (-5, 5), "TRIANGULAR"),
            ModernTarget.match_triangular("t", cutoffs=(-5, 5)),
            triangular_transform(sample_input(), -5, 5),
            id="match_triangular_scaled_centered",
        ),
        param(
            LegacyTarget("t", "MATCH", (2, 6), "TRIANGULAR"),
            ModernTarget("t", "MATCH", (2, 6), "TRIANGULAR"),
            ModernTarget.match_triangular("t", cutoffs=(2, 6)),
            triangular_transform(sample_input(), 2, 6),
            id="match_triangular_scaled_shifted",
        ),
    ]


@pytest.mark.parametrize(
    ("legacy", "deprecation", "modern", "expected"),
    _target_transformation_params,
)
def test_target_transformation(
    series,
    legacy: LegacyTarget,
    deprecation: ModernTarget,
    modern: ModernTarget,
    expected,
):
    """The legacy and modern target variants transform equally."""
    expected = pd.Series(expected)
    if legacy is not None:
        assert_series_equal(legacy.transform(series), expected)
    if deprecation is not None:
        assert_series_equal(deprecation.transform(series), expected)
    assert_series_equal(modern.transform(series), expected)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_deserialization_using_constructor():
    """Deserialization using the 'constructor' field works despite having other
    deprecation mechanisms in place."""  # noqa
    config = """
    {
        "type": "NumericalTarget",
        "name": "t_max_bounds",
        "constructor": "normalized_ramp",
        "cutoffs": [0, 100]
    }
    """
    t_old = NumericalTarget("t_max_bounds", mode="MAX", bounds=(0, 100))
    t_new = NumericalTarget.normalized_ramp("t_max_bounds", cutoffs=(0, 100))
    t_new_config = Target.from_json(config)
    assert t_old == t_new == t_new_config


def test_deprecated_random_seed_control():
    """Using the deprecated random seed helpers raises warnings."""
    with pytest.warns(DeprecationWarning, match="'set_random_seed' is deprecated"):
        set_random_seed(42)
    with pytest.warns(DeprecationWarning, match="'temporary_seed' is deprecated"):
        temporary_seed(42)


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("library", ["Numpy", "Torch"])
def test_deprecated_floating_point_environment_variables(
    monkeypatch, library: str, value: bool
):
    """Using the deprecated precision environment variables raises warnings."""
    monkeypatch.setenv(f"BAYBE_{library.upper()}_USE_SINGLE_PRECISION", str(value))
    with pytest.warns(
        DeprecationWarning,
        match=f"'BAYBE_{library.upper()}_USE_SINGLE_PRECISION' has been deprecated",
    ):
        attr = getattr(Settings(restore_environment=True), f"DTypeFloat{library}")
    namespace = np if library == "Numpy" else torch
    assert attr is namespace.float32 if value else namespace.float64


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(
            False,
            marks=pytest.mark.skipif(
                not POLARS_INSTALLED, reason="Optional polars dependency not installed."
            ),
        ),
        True,
    ],
)
def test_deprecated_polars_environment_variables(monkeypatch, value: bool):
    """Using the deprecated polars environment variables raises warnings."""
    monkeypatch.setenv("BAYBE_DEACTIVATE_POLARS", str(value))
    with pytest.warns(
        DeprecationWarning, match="'BAYBE_DEACTIVATE_POLARS' has been deprecated"
    ):
        assert (
            Settings(restore_environment=True).use_polars_for_constraints is not value
        )


@pytest.mark.parametrize("value", [True, False])
def test_deprecated_parallelization_environment_variables(monkeypatch, value: bool):
    """Using the deprecated parallelization environment variables raises warnings."""
    monkeypatch.setenv("BAYBE_PARALLEL_SIMULATION_RUNS", str(value))
    with pytest.warns(
        DeprecationWarning, match="'BAYBE_PARALLEL_SIMULATION_RUNS' has been deprecated"
    ):
        assert Settings(restore_environment=True).parallelize_simulation_runs is value


@pytest.fixture
def set_cache_directory_env_var(monkeypatch, value: str):
    """Remove the translated environment variable after the test."""
    monkeypatch.setenv("BAYBE_CACHE_DIR", value)
    yield
    os.environ.pop("BAYBE_CACHE_DIRECTORY", None)


@pytest.mark.parametrize(
    ("value", "expected"), [("test", Path("test")), ("", None)], ids=["set", "None"]
)
@pytest.mark.usefixtures("set_cache_directory_env_var")
def test_deprecated_cache_environment_variables(monkeypatch, value: str, expected: str):
    """Using the deprecated cache environment variables raises warnings."""
    monkeypatch.setenv("BAYBE_CACHE_DIR", value)
    with pytest.warns(
        DeprecationWarning, match="'BAYBE_CACHE_DIR' has been deprecated"
    ):
        assert Settings(restore_environment=True).cache_directory == expected


@pytest.mark.parametrize(
    "mode", [None, TransferLearningMode.INDEX_KERNEL], ids=["no_mode", "mode"]
)
@pytest.mark.parametrize("custom", [False, True], ids=["default", "custom"])
@pytest.mark.parametrize("env", [False, True], ids=["no_env", "env"])
@pytest.mark.parametrize("task", [False, True], ids=["no_task", "task"])
def test_multitask_kernel_deprecation(
    monkeypatch, custom: bool, env: bool, task: bool, mode: TransferLearningMode | None
):
    """Providing a custom kernel in a transfer learning context raises a deprecation
    error unless explicitly disabled via environment variable or a transfer learning
    mode defines the task kernel."""  # noqa
    parameters = [NumericalDiscreteParameter("p", [0, 1])]
    if task:
        parameters.append(
            TaskParameter("task", ["a", "b"], override_transfer_learning_mode=mode)
        )
    searchspace = SearchSpace.from_product(parameters)
    objective = NumericalTarget("t").to_objective()
    measurements = create_fake_input(
        searchspace.parameters, objective.targets, n_rows=2
    )
    args = (MaternKernel(),) if custom else ()

    if env:
        monkeypatch.setenv("BAYBE_DISABLE_CUSTOM_KERNEL_WARNING", "True")

    context = (
        pytest.raises(DeprecationError)
        if task and custom and not env and mode is None
        else nullcontext()
    )
    with context:
        GaussianProcessSurrogate(*args).fit(searchspace, objective, measurements)


@pytest.mark.parametrize(
    ("factory", "args", "kwargs", "warning_match", "expected"),
    [
        pytest.param(
            DiscreteExcludeConstraint,
            (),
            {
                "parameters": ["A"],
                "conditions": [SubSelectionCondition(selection=["a"])],
            },
            "DiscreteExcludeConstraint",
            DiscreteSelectionConstraint(
                parameters=["A"],
                conditions=[SubSelectionCondition(selection=["a"])],
                exclude=True,
            ),
            id="exclude",
        ),
        pytest.param(
            discrete_module.DiscreteNoLabelDuplicatesConstraint,
            (),
            {"parameters": ["A", "B", "C"]},
            "DiscreteNoLabelDuplicatesConstraint",
            DiscreteRepetitionLimitConstraint(
                parameters=["A", "B", "C"], n_max_repetitions=1
            ),
            id="no-label-duplicates",
        ),
        pytest.param(
            discrete_module.DiscreteLinkedParametersConstraint,
            (),
            {"parameters": ["A", "B", "C"]},
            "DiscreteLinkedParametersConstraint",
            DiscreteRepetitionLimitConstraint(
                parameters=["A", "B", "C"],
                n_max_repetitions=2,
                exclude=True,
            ),
            id="linked-parameters",
        ),
        pytest.param(
            DiscreteSumConstraint,
            (),
            {
                "parameters": ["A", "B"],
                "condition": ThresholdCondition(threshold=100.0, operator="<="),
                "coefficients": (2.0, 3.0),
            },
            "DiscreteSumConstraint",
            DiscreteLinearConstraint(
                parameters=["A", "B"],
                operator="<=",
                rhs=100.0,
                coefficients=(2.0, 3.0),
            ),
            id="sum",
        ),
        pytest.param(
            DiscreteSumConstraint,
            (["A", "B"], ThresholdCondition(threshold=100.0, operator="<=")),
            {},
            "DiscreteSumConstraint",
            DiscreteLinearConstraint(["A", "B"], operator="<=", rhs=100.0),
            id="sum-positional-default-coefficients",
        ),
        pytest.param(
            DiscreteProductConstraint,
            (),
            {
                "parameters": ["A", "B"],
                "condition": ThresholdCondition(threshold=30.0, operator=">="),
            },
            "condition",
            DiscreteProductConstraint(parameters=["A", "B"], operator=">=", rhs=30.0),
            id="product-condition-keyword",
        ),
        pytest.param(
            DiscreteProductConstraint,
            (["A", "B"], ThresholdCondition(threshold=30.0, operator=">=")),
            {},
            "condition",
            DiscreteProductConstraint(parameters=["A", "B"], operator=">=", rhs=30.0),
            id="product-condition-positional",
        ),
    ],
)
def test_discrete_constraint_deprecation(
    factory, args, kwargs, warning_match, expected
):
    """Constructing deprecated constraints emits a deprecation warning."""
    with pytest.warns(DeprecationWarning, match=warning_match) as recorded:
        result = factory(*args, **kwargs)
    assert result == expected
    assert len(recorded) == 1
    assert recorded[0].filename == __file__


@pytest.mark.parametrize(
    "annotation",
    ["Constraint", "DiscreteConstraint", "DiscreteFilteringConstraint"],
)
@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        pytest.param(
            {
                "type": "DiscreteExcludeConstraint",
                "parameters": ["A"],
                "conditions": [{"type": "SubSelectionCondition", "selection": ["a"]}],
                "combiner": "AND",
            },
            DiscreteSelectionConstraint(
                parameters=["A"],
                conditions=[SubSelectionCondition(selection=["a"])],
                combiner="AND",
                exclude=True,
            ),
            id="exclude",
        ),
        pytest.param(
            {
                "type": "DiscreteNoLabelDuplicatesConstraint",
                "parameters": ["A", "B", "C"],
            },
            DiscreteRepetitionLimitConstraint(
                parameters=["A", "B", "C"], n_max_repetitions=1
            ),
            id="no-label-duplicates",
        ),
        pytest.param(
            {
                "type": "DiscreteLinkedParametersConstraint",
                "parameters": ["A", "B", "C"],
            },
            DiscreteRepetitionLimitConstraint(
                parameters=["A", "B", "C"],
                n_max_repetitions=2,
                exclude=True,
            ),
            id="linked-parameters",
        ),
        pytest.param(
            {
                "type": "DiscreteSumConstraint",
                "parameters": ["A", "B"],
                "condition": {
                    "type": "ThresholdCondition",
                    "threshold": 100.0,
                    "operator": "=",
                    "tolerance": 0.01,
                },
                "coefficients": [1.0, 1.0],
            },
            DiscreteLinearConstraint(
                parameters=["A", "B"],
                operator="=",
                rhs=100.0,
                tolerance=0.01,
                coefficients=(1.0, 1.0),
            ),
            id="sum",
        ),
        pytest.param(
            {
                "type": "DiscreteProductConstraint",
                "parameters": ["A", "B"],
                "condition": {
                    "type": "ThresholdCondition",
                    "threshold": 30.0,
                    "operator": ">=",
                },
            },
            DiscreteProductConstraint(parameters=["A", "B"], operator=">=", rhs=30.0),
            id="product-condition",
        ),
    ],
)
def test_discrete_constraint_deserialization(annotation, payload, expected):
    """Legacy constraints deserialize regardless of the abstract annotation."""
    target = getattr(base_module, annotation)
    with pytest.warns(DeprecationWarning) as recorded:
        result = converter.structure(deepcopy(payload), target)
    assert result == expected
    assert len(recorded) == 1
    assert payload["type"] in str(recorded[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert converter.structure(result.to_dict(), target) == result


@pytest.mark.parametrize(
    "operator", ["=", ">="], ids=["default-tolerance", "no-tolerance"]
)
def test_product_legacy_concrete_deserialization(operator):
    """Concrete Product deserialization uses the same deprecated input adapter."""
    condition = ThresholdCondition(threshold=1.0, operator=operator)
    payload = {
        "type": "DiscreteProductConstraint",
        "parameters": ["A", "B"],
        "condition": {
            "type": "ThresholdCondition",
            "threshold": 1.0,
            "operator": operator,
        },
    }
    original = deepcopy(payload)
    with pytest.warns(DeprecationWarning, match="condition") as recorded:
        result = converter.structure(payload, DiscreteProductConstraint)
    assert len(recorded) == 1
    assert payload == original
    assert result == DiscreteProductConstraint(
        ["A", "B"], operator=operator, rhs=1.0, tolerance=condition.tolerance
    )
    assert "condition" not in result.to_dict()


def test_discrete_product_constraint_mixing_raises():
    """Passing both condition= and operator= to DiscreteProductConstraint raises."""
    with pytest.raises(ValueError, match="Cannot specify both"):
        DiscreteProductConstraint(
            parameters=["A", "B"],
            operator=">=",
            condition=ThresholdCondition(threshold=30.0, operator=">="),
        )


@pytest.mark.parametrize("steepness", [2.0, "2.0"], ids=["float", "str"])
def test_sigmoid_transformation_steepness_deprecation(steepness):
    """Passing the deprecated steepness argument warns and converts it to a slope."""
    with pytest.warns(DeprecationWarning, match="steepness"):
        t = SigmoidTransformation(center=1.0, steepness=steepness)
    assert t.slope == -0.5


def test_sigmoid_transformation_mixing_slope_and_steepness_raises():
    """Passing both slope and steepness raises."""
    with pytest.raises(ValueError, match="Cannot specify both"):
        SigmoidTransformation(slope=1.0, steepness=1.0)


def test_sigmoid_transformation_steepness_attribute_deprecation():
    """The deprecated steepness attribute warns and returns the legacy value."""
    t = SigmoidTransformation(slope=0.5)
    with pytest.warns(DeprecationWarning, match="steepness"):
        assert t.steepness == -2.0


@pytest.mark.parametrize(
    "annotation",
    [SigmoidTransformation, Transformation],
    ids=["concrete", "abstract"],
)
def test_sigmoid_transformation_legacy_deserialization(annotation):
    """Legacy serialized sigmoid transformations emit a warning."""
    payload = {"type": "SigmoidTransformation", "center": 1.0, "steepness": 2.0}

    with pytest.warns(DeprecationWarning, match="steepness"):
        converter.structure(deepcopy(payload), annotation)


def test_sigmoid_transformation_positional_steepness_deprecation():
    """A second positional argument is interpreted as deprecated steepness."""
    with pytest.warns(DeprecationWarning, match="steepness"):
        t = SigmoidTransformation(1.0, 2.0)
    assert t == SigmoidTransformation(center=1.0, slope=-0.5)


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "match"),
    [
        param((0.0, 1.0, 2.0), {}, TypeError, "at most two", id="too_many"),
        param((0.0, 1.0), {"steepness": 1.0}, TypeError, "multiple", id="duplicate"),
        param((0.0, 1.0), {"slope": 1.0}, ValueError, "Cannot specify", id="mixed"),
    ],
)
def test_sigmoid_transformation_invalid_positional_usage(args, kwargs, error, match):
    """Invalid combinations of positional and keyword arguments raise."""
    with pytest.raises(error, match=match):
        SigmoidTransformation(*args, **kwargs)
