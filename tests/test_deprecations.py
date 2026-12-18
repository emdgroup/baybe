"""Deprecation tests."""

import base64
import json
import os
import pickle
import subprocess
import sys
import warnings
from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from inspect import signature
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock, patch

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import pytest
import torch
from pandas.testing import assert_frame_equal, assert_series_equal
from pytest import param

from baybe._optional.info import CHEM_INSTALLED
from baybe.campaign import _EXCLUDED, _MEASURED, _RECOMMENDED, Campaign
from baybe.constraints import (
    ContinuousLinearConstraint,
    SubSelectionCondition,
    ThresholdCondition,
)
from baybe.constraints import base as base_module
from baybe.constraints import discrete as discrete_module
from baybe.constraints.continuous import ContinuousCardinalityConstraint
from baybe.constraints.discrete import (
    DiscreteBatchConstraint,
    DiscreteExcludeConstraint,
    DiscreteLinearConstraint,
    DiscretePermutationInvarianceConstraint,
    DiscreteProductConstraint,
    DiscreteRepetitionLimitConstraint,
    DiscreteSelectionConstraint,
    DiscreteSumConstraint,
)
from baybe.exceptions import DeprecationError, UnusedObjectWarning
from baybe.kernels.basic import MaternKernel
from baybe.objectives.desirability import DesirabilityObjective
from baybe.objectives.single import SingleTargetObjective
from baybe.parameters.base import DiscreteParameter, Parameter
from baybe.parameters.categorical import CategoricalParameter, TaskParameter
from baybe.parameters.custom import CustomDiscreteParameter
from baybe.parameters.enum import SubstanceEncoding, TransferLearningMode
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.recommenders.meta.sequential import TwoPhaseMetaRecommender
from baybe.recommenders.pure.bayesian import (
    BotorchRecommender,
)
from baybe.recommenders.pure.nonpredictive.sampling import RandomRecommender
from baybe.searchspace import validate_searchspace_from_config
from baybe.searchspace.candidates import NullCandidates, TableCandidates
from baybe.searchspace.continuous import SubspaceContinuous
from baybe.searchspace.core import SearchSpace, SearchSpaceType
from baybe.searchspace.discrete import (
    SubspaceDiscrete,
    validate_simplex_subspace_from_config,
)
from baybe.searchspace.validation import get_transform_parameters
from baybe.serialization import converter, deserialize_dataframe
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
from baybe.utils.basic import UNSPECIFIED
from baybe.utils.boolean import AutoBool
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
        get_transform_parameters([], pd.DataFrame())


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
    ("name", "value", "warning"),
    [
        ("BAYBE_DEACTIVATE_POLARS", "true", "BAYBE_DEACTIVATE_POLARS"),
        ("BAYBE_USE_POLARS_FOR_CONSTRAINTS", "false", "use_polars_for_constraints"),
        ("BAYBE_USE_POLARS_FOR_CONSTRAINTS", "auto", "use_polars_for_constraints"),
    ],
    ids=["legacy", "setting", "auto"],
)
def test_deprecated_polars_environment_variables(monkeypatch, name, value, warning):
    """Deprecated environment variables warn without breaking imports or the backend."""
    monkeypatch.delenv("BAYBE_DEACTIVATE_POLARS", raising=False)
    monkeypatch.delenv("BAYBE_USE_POLARS_FOR_CONSTRAINTS", raising=False)
    monkeypatch.setenv(name, value)
    monkeypatch.setenv("BAYBE_DEFAULT_DATAFRAME_BACKEND", "pandas")
    result = subprocess.run(
        [
            sys.executable,
            "-Wd",
            "-c",
            "from baybe import active_settings; "
            "assert active_settings.default_dataframe_backend.value == 'pandas'",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert warning in result.stderr


@pytest.mark.parametrize(
    "value",
    [True, False, "auto", AutoBool.AUTO, None],
    ids=["true", "false", "auto-string", "auto-enum", "none"],
)
def test_deprecated_use_polars_for_constraints_setting(value):
    """Using the deprecated polars constraint setting warns and has no effect."""
    match = "use_polars_for_constraints.*no effect.*default_dataframe_backend"
    with pytest.warns(DeprecationWarning, match=match):
        settings = Settings(use_polars_for_constraints=value)
    assert settings._use_polars_for_constraints is UNSPECIFIED
    with pytest.raises(DeprecationError, match=match):
        settings.use_polars_for_constraints

    with pytest.warns(DeprecationWarning, match=match):
        settings.use_polars_for_constraints = value
    assert settings._use_polars_for_constraints is UNSPECIFIED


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
    ("args", "kwargs"),
    [
        param((["A", "B"], "=", 8.0, 0.01), {}, id="positional"),
        param((["A", "B"], "="), {"rhs": 8.0, "tolerance": 0.01}, id="mixed"),
        param(
            (),
            {"parameters": ["A", "B"], "operator": "=", "rhs": 8.0, "tolerance": 0.01},
            id="keyword",
        ),
    ],
)
def test_product_constructor(args, kwargs):
    """Modern Product call styles produce the same constraint."""
    result = DiscreteProductConstraint(*args, **kwargs)
    assert result == DiscreteProductConstraint(
        ["A", "B"], operator="=", rhs=8.0, tolerance=0.01
    )
    assert tuple(signature(DiscreteProductConstraint).parameters) == (
        "parameters",
        "operator",
        "rhs",
        "tolerance",
        "exclude",
    )


def test_deprecated_product_condition_conflict():
    """Mixing the legacy condition with modern comparison arguments is rejected."""
    with pytest.raises(ValueError, match="Cannot specify both 'condition'"):
        DiscreteProductConstraint(
            parameters=["A", "B"],
            condition=ThresholdCondition(threshold=1.0, operator="=", tolerance=0.1),
            operator="=",
            rhs=1.0,
        )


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


@pytest.mark.parametrize(
    "attr", ["n_fits_done", "n_batches_done"], ids=["fits", "batches"]
)
def test_deprecated_campaign_counters(campaign, attr):
    """Accessing the deprecated campaign counter properties raises an error."""
    with pytest.raises(DeprecationError, match=attr):
        getattr(campaign, attr)


def test_deprecated_update_measurements(campaign):
    """Calling the deprecated ``update_measurements`` method raises an error."""
    with pytest.raises(DeprecationError, match="replace_batch"):
        campaign.update_measurements(Mock())


def _legacy_serialize(obj: object) -> str:
    """Serialize an object to a legacy pickle/base64 string."""
    return base64.b64encode(pickle.dumps(obj)).decode()


def _use_legacy_exp_rep(data: dict, campaign: Campaign, exp_rep: pd.DataFrame) -> None:
    """Replace a serialized discrete candidate set with its legacy exp_rep format."""
    discrete = data["searchspace"]["discrete"]
    discrete.pop("candidates")
    discrete["parameters"] = [
        converter.unstructure(parameter, unstructure_as=DiscreteParameter)
        for parameter in campaign.searchspace.discrete.parameters
    ]
    discrete["exp_rep"] = _legacy_serialize(exp_rep)


@pytest.mark.parametrize("batch_size", [3], ids=["b3"])
@pytest.mark.parametrize("n_iterations", [1], ids=["i1"])
def test_legacy_campaign_counter_deserialization(ongoing_campaign):
    """Deserializing a campaign with legacy counter fields and columns still works."""
    # Serialize, then inject legacy fields
    data = ongoing_campaign.to_dict()
    assert "n_fits_done" not in data
    assert "n_batches_done" not in data
    data["n_fits_done"] = 3
    data["n_batches_done"] = 2

    # Reconstruct a pandas DataFrame from the current parquet batch, inject legacy
    # tracking columns, then encode as a single pickle/base64 string under the legacy
    # key "measurements_exp" to exercise the full migration path
    meas = ongoing_campaign._measurements[0].to_pandas()
    meas["FitNr"] = 1.0
    meas["BatchNr"] = 1
    data.pop("measurements")
    data["measurements_exp"] = _legacy_serialize(meas)

    # Deserialization must not raise and legacy columns must be stripped
    restored = Campaign.from_dict(data)
    for batch in restored._measurements:
        assert "FitNr" not in batch.columns
        assert "BatchNr" not in batch.columns


@pytest.mark.parametrize("batch_size", [3], ids=["b3"])
@pytest.mark.parametrize("n_iterations", [1], ids=["i1"])
@Settings(default_dataframe_backend="pandas")
def test_legacy_recommended_metadata_deserialization(ongoing_campaign):
    """Legacy searchspace_metadata 'recommended' column migrates to new field."""
    # Recommend to mark some entries as recommended
    rec = ongoing_campaign.recommend(batch_size=2)

    # Serialize and simulate legacy format (no recommendation/exclusion fields)
    data = ongoing_campaign.to_dict()
    del data["recommended_experiments"]
    del data["excluded_discrete_candidates"]

    # Construct legacy searchspace_metadata with a "recommended" column and encode
    # it as a pickle/base64 string as the old serialization format produced
    exp_rep = ongoing_campaign.searchspace.discrete.get_candidates()
    # Structuring this legacy exp_rep as TableCandidates resets its index. Permuted
    # labels ensure metadata must be resolved against this original frame, or it will
    # select different candidates.
    exp_rep.index = pd.Index(np.roll(np.arange(len(exp_rep)), 1))
    rec_pd = nw.from_native(rec, eager_only=True).to_pandas()

    # Find exp_rep rows that match the recommended candidates by value
    index_col = "_legacy_index"
    idxs = exp_rep.assign(**{index_col: exp_rep.index}).merge(
        rec_pd, on=rec_pd.columns.tolist(), how="inner"
    )[index_col]
    metadata = pd.DataFrame(False, index=exp_rep.index, columns=[_RECOMMENDED])
    metadata.loc[idxs, _RECOMMENDED] = True
    data["searchspace_metadata"] = _legacy_serialize(metadata)
    _use_legacy_exp_rep(data, ongoing_campaign, exp_rep)

    # Deserialization must reconstruct _recommended_experiments with correct content
    with pytest.warns(DeprecationWarning, match="exp_rep"):
        restored = Campaign.from_dict(data)
    expected = exp_rep.loc[idxs]
    # Compare as sets of rows (order may differ)
    cols = expected.columns.tolist()
    restored_sorted = (
        restored._recommended_experiments.to_pandas()
        .sort_values(cols)
        .reset_index(drop=True)
    )
    expected_sorted = expected.sort_values(cols).reset_index(drop=True)
    pd.testing.assert_frame_equal(restored_sorted, expected_sorted)


def test_legacy_empty_dataframe_schema_deserialization():
    """A legacy empty ``measurements`` DataFrame deserializes to an empty list."""
    p = NumericalDiscreteParameter("x", [1, 2, 3])
    t = NumericalTarget("y")
    campaign = Campaign(p.to_searchspace(), t.to_objective())

    # Simulate legacy serialization: measurements was a column-less empty pd.DataFrame
    # encoded as a pickle/base64 string
    data = campaign.to_dict()
    data["measurements"] = _legacy_serialize(pd.DataFrame())

    restored = Campaign.from_dict(data)
    assert restored._measurements == []


@Settings(default_dataframe_backend="pandas")
def test_legacy_measured_metadata_deserialization():
    """Legacy searchspace_metadata 'measured' column is discarded during loading."""
    p = NumericalDiscreteParameter("x", [1, 2, 3])
    t = NumericalTarget("y")
    campaign = Campaign(p.to_searchspace(), t.to_objective())

    # Simulate legacy format: searchspace_metadata with a "measured" column but
    # without explicitly stored "measurements"
    data = campaign.to_dict()
    assert "searchspace_metadata" not in data
    data.pop("measurements")
    metadata = pd.DataFrame(
        {_MEASURED: [True, False, False]},
        index=campaign.searchspace.discrete.get_candidates().index,
    )
    data["searchspace_metadata"] = _legacy_serialize(metadata)

    # Deserialization must handle the legacy column without errors
    restored = Campaign.from_dict(data)
    assert restored == campaign


@Settings(default_dataframe_backend="pandas")
def test_legacy_excluded_metadata_deserialization():
    """Legacy searchspace_metadata 'excluded' column migrates to new field."""
    p = NumericalDiscreteParameter("x", [1, 2, 3])
    t = NumericalTarget("y")
    campaign = Campaign(p.to_searchspace(), t.to_objective())

    # Simulate legacy format: searchspace_metadata with an "excluded" column,
    # and no excluded_discrete_candidates field
    data = campaign.to_dict()
    del data["excluded_discrete_candidates"]
    exp_rep = campaign.searchspace.discrete.get_candidates()
    # Structuring this legacy exp_rep as TableCandidates resets its index. Permuted
    # labels ensure metadata must be resolved against this original frame, or it will
    # select different candidates.
    exp_rep.index = pd.Index(np.roll(np.arange(len(exp_rep)), 1))
    metadata = pd.DataFrame(
        {_EXCLUDED: [True, False, True]},
        index=exp_rep.index,
    )
    data["searchspace_metadata"] = _legacy_serialize(metadata)
    _use_legacy_exp_rep(data, campaign, exp_rep)

    # Deserialization must reconstruct _excluded_discrete_candidates
    with pytest.warns(DeprecationWarning, match="exp_rep"):
        restored = Campaign.from_dict(data)
    excluded_idxs = metadata.index[metadata[_EXCLUDED]]
    expected = exp_rep.loc[excluded_idxs].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        restored._excluded_discrete_candidates.to_pandas()
        .sort_values(restored._excluded_discrete_candidates.columns)
        .reset_index(drop=True),
        expected.sort_values(expected.columns.tolist()).reset_index(drop=True),
    )


@pytest.mark.parametrize(
    "df",
    [
        pytest.param(pd.DataFrame(), id="empty"),
        pytest.param(pd.DataFrame({"x": [1, 2], "y": ["a", "b"]}), id="non-empty"),
    ],
)
def test_legacy_pickle_dataframe_deserialization(df):
    """A legacy pickle/base64-encoded pandas DataFrame is correctly deserialized."""
    pd.testing.assert_frame_equal(
        converter.structure(_legacy_serialize(df), pd.DataFrame), df
    )


@pytest.mark.parametrize(
    "df",
    [
        pytest.param(pd.DataFrame(), id="empty"),
        pytest.param(
            pd.DataFrame({"x": [1, 2], "y": ["a", "b"]}, index=["foo", "bar"]),
            id="non-empty-with-index",
        ),
    ],
)
def test_legacy_pickle_dataframe_serialization(df):
    """A pandas DataFrame roundtrips through pickle/base64 (unstructure + structure)."""
    unstructured = converter.unstructure(df)
    assert isinstance(unstructured, str)
    pd.testing.assert_frame_equal(converter.structure(unstructured, pd.DataFrame), df)


@pytest.mark.parametrize(
    "impl",
    [nw.Implementation.PANDAS, nw.Implementation.POLARS],
    ids=["pandas", "polars"],
)
def test_deserialize_dataframe_pandas_only_constructor_is_deprecated(impl):
    """Dict-based deserialization still supports pandas-only constructors.

    Doing so emits a deprecation warning and always returns a pandas ``DataFrame``,
    irrespective of the active backend.
    """
    spec = {"constructor": "from_records", "data": [{"x": 1, "y": 2}]}
    with (
        Settings(default_dataframe_backend=impl),
        pytest.warns(DeprecationWarning, match="from_records"),
    ):
        result = deserialize_dataframe(spec)
    assert isinstance(result, pd.DataFrame)


@Settings(default_dataframe_backend="pandas", cache_campaign_recommendations=False)
def test_legacy_campaign_v0150_deserialization():
    """A campaign serialized with v0.15.0 can be deserialized with the current code.

    It exercises all structural differences vs. the current format:
    ``searchspace_metadata`` → ``recommended_experiments`` and
    ``excluded_discrete_candidates``,
    ``measurements_exp`` → ``measurements`` (list), ``FitNr`` / ``BatchNr`` columns
    stripped, ``n_fits_done`` / ``n_batches_done`` discarded.

    Also uses the legacy ``parameters`` + ``exp_rep`` searchspace format,
    which is expected to raise a :class:`DeprecationWarning`.
    """
    fixture = Path(__file__).parent / "serialization" / "campaign_v0.15.0.json"
    with pytest.warns(DeprecationWarning):
        campaign = Campaign.from_json(fixture.read_text())

    # Measurements migrated: one batch, legacy tracking columns stripped
    assert len(campaign._measurements) == 1
    for batch in campaign._measurements:
        assert "FitNr" not in batch.columns
        assert "BatchNr" not in batch.columns

    # Recommended and excluded experiments reconstructed from searchspace_metadata
    # with the correct number of rows
    assert len(campaign._recommended_experiments) == 4
    assert len(campaign._excluded_discrete_candidates) == 5

    # Legacy metadata tracked only the discrete part, whereas new recommendations
    # contain all parameters, so verify that their schemas are properly reconciled
    assert campaign.searchspace.type is SearchSpaceType.HYBRID
    campaign.recommender = RandomRecommender()
    with pytest.warns(UnusedObjectWarning, match="does not"):
        recommendation = campaign.recommend(1)
    tracked = campaign._recommended_experiments.to_pandas()
    assert (
        set(tracked.columns)
        == set(recommendation.columns)
        == set(campaign.searchspace.parameter_names)
    )

    # The missing legacy continuous values must be null, while new values are retained
    continuous = list(campaign.searchspace.continuous.parameter_names)
    assert tracked[continuous].isna().all(axis=1).sum() == 4
    assert tracked.eq(recommendation.iloc[0]).all(axis=1).any()


@pytest.mark.parametrize("positional", [True, False])
def test_deprecated_constraints_arguments(positional):
    """Using the deprecated subspace constraint arguments raises a warning."""
    p = NumericalContinuousParameter("p", (0, 1))
    c = ContinuousLinearConstraint(["p"], "=", [1], 0)
    c_lin_eq = ContinuousLinearConstraint(["p"], "=", [1], 0)
    c_lin_ineq = ContinuousLinearConstraint(["p"], ">=", [1], 0)
    c_nonlin = ContinuousCardinalityConstraint(["p"], 1)

    with pytest.warns(DeprecationWarning):
        if positional:
            subspace = SubspaceContinuous(
                parameters=(p,),
                constraints=(c,),
                constraints_lin_eq=(c_lin_eq,),
                constraints_lin_ineq=(c_lin_ineq,),
                constraints_nonlin=(c_nonlin,),
            )
        else:
            subspace = SubspaceContinuous(
                (p,),
                (c, c_lin_eq),
                (c_lin_ineq,),
                (c_nonlin,),
            )

    assert c in subspace.constraints
    assert c_lin_eq in subspace.constraints
    assert c_lin_ineq in subspace.constraints
    assert c_nonlin in subspace.constraints


def test_deprecated_constraints_arguments_deserialization():
    """Deserialization from legacy JSON with deprecated constraint attributes works."""
    p1 = NumericalContinuousParameter("p", (0, 1))
    c_lin_eq = ContinuousLinearConstraint(["p"], "=", [1], 1)
    c_lin_ineq = ContinuousLinearConstraint(["p"], ">=", [1], 0)
    c_nonlin = ContinuousCardinalityConstraint(["p"], 1)

    # Construct the expected object using the modern interface
    expected = SubspaceContinuous(
        parameters=(p1,),
        constraints=(c_lin_eq, c_lin_ineq, c_nonlin),
    )

    # Build a legacy dict with the deprecated constraint field names
    legacy_dict = {
        "type": "SubspaceContinuous",
        "parameters": [p1.to_dict()],
        "constraints_lin_eq": [c_lin_eq.to_dict()],
        "constraints_lin_ineq": [c_lin_ineq.to_dict()],
        "constraints_nonlin": [c_nonlin.to_dict()],
    }

    with pytest.warns(DeprecationWarning):
        actual = SubspaceContinuous.from_dict(legacy_dict)

    assert actual == expected


def test_deprecated_subspace_discrete_argument():
    """Providing the deprecated ``comp_rep`` argument raises an error."""
    with pytest.raises(DeprecationError, match="Providing 'comp_rep'"):
        SubspaceDiscrete(candidates=NullCandidates(), comp_rep=0)


def test_deprecated_parameters_exp_rep_conversion():
    """Passing ``parameters`` and ``exp_rep`` warns and yields the correct object."""
    p = NumericalDiscreteParameter("p", [0, 1])
    df = pd.DataFrame({"p": [0, 1]})
    expected = SubspaceDiscrete.from_dataframe(parameters=[p], df=df)
    with pytest.warns(DeprecationWarning, match="parameters.*exp_rep"):
        actual = SubspaceDiscrete(parameters=[p], exp_rep=df)
    assert actual == expected


def test_deprecated_parameters_exp_rep_empty_conversion():
    """Passing empty legacy inputs yields an empty discrete subspace."""
    with pytest.warns(DeprecationWarning, match="parameters.*exp_rep"):
        actual = SubspaceDiscrete(parameters=[], exp_rep=pd.DataFrame())

    assert isinstance(actual.candidates, NullCandidates)
    assert actual == SubspaceDiscrete.empty()


@pytest.mark.parametrize(
    ("parameters", "exp_rep"),
    [
        pytest.param([NumericalDiscreteParameter("p", [0, 1])], UNSPECIFIED),
        pytest.param(UNSPECIFIED, pd.DataFrame({"p": [0, 1]})),
    ],
)
def test_partial_subspace_legacy_input(parameters, exp_rep):
    """Providing only one of ``parameters`` and ``exp_rep`` raises a clear error."""
    with pytest.raises(ValueError, match="provide both 'parameters' and 'exp_rep'"):
        SubspaceDiscrete(parameters=parameters, exp_rep=exp_rep)


@pytest.mark.parametrize(
    "use_kw_exp_rep",
    [
        pytest.param(True, id="parameters_positional"),
        pytest.param(False, id="both_positional"),
    ],
)
def test_deprecated_parameters_exp_rep_positional(use_kw_exp_rep):
    """Passing ``parameters`` and ``exp_rep`` positionally (or mixed) warns."""
    p = NumericalDiscreteParameter("p", [0, 1])
    df = pd.DataFrame({"p": [0, 1]})
    expected = SubspaceDiscrete.from_dataframe(parameters=[p], df=df)
    with pytest.warns(DeprecationWarning, match="parameters.*exp_rep"):
        if use_kw_exp_rep:
            actual = SubspaceDiscrete([p], exp_rep=df)  # type: ignore[call-arg]
        else:
            actual = SubspaceDiscrete([p], df)  # type: ignore[call-arg]
    assert actual == expected


def test_discrete_subspace_deserialization_with_legacy_keys():
    """Deserialization drops ``empty_encoding`` from legacy representations."""
    p = NumericalDiscreteParameter("p", [0, 1])
    expected = SubspaceDiscrete.from_product(parameters=[p])
    base_dict = expected.to_dict()

    actual = SubspaceDiscrete.from_dict(base_dict | {"empty_encoding": False})
    assert actual == expected

    constructor_dict = {
        "constructor": "from_product",
        "parameters": [p.to_dict()],
        "constraints": [],
        "empty_encoding": False,
    }
    actual = SubspaceDiscrete.from_dict(constructor_dict)
    assert actual == expected

    with pytest.raises(DeprecationError, match="comp_rep"):
        SubspaceDiscrete.from_dict(base_dict | {"comp_rep": {}})


@Settings(default_dataframe_backend="pandas")
def test_deprecated_exp_rep_deserialization():
    """Deserialization from the legacy ``parameters`` + ``exp_rep`` format warns."""
    p = NumericalDiscreteParameter("p", [0, 1])
    df = pd.DataFrame({"p": [0, 1]})
    expected = SubspaceDiscrete.from_dataframe(parameters=[p], df=df)
    # Build a legacy dict as produced by the old SubspaceDiscrete serialization,
    # with exp_rep encoded as a pickle/base64 string (old format)
    legacy_dict = {
        "type": "SubspaceDiscrete",
        "parameters": [converter.unstructure(p, unstructure_as=DiscreteParameter)],
        "exp_rep": _legacy_serialize(expected.get_candidates()),
        "batch_constraints": [],
    }
    with pytest.warns(DeprecationWarning, match="exp_rep"):
        actual = SubspaceDiscrete.from_dict(legacy_dict)
    assert actual == expected


@pytest.mark.parametrize(
    ("cls", "keys"),
    [
        pytest.param(SubspaceDiscrete, ("searchspace", "discrete"), id="subspace"),
        pytest.param(SearchSpace, ("searchspace",), id="searchspace"),
        pytest.param(Campaign, (), id="campaign"),
    ],
)
@Settings(default_dataframe_backend="pandas")
def test_legacy_comp_rep_deserialization(cls, keys):
    """Legacy subspaces deserialize consistently at every nesting level."""
    fixture = Path(__file__).parent / "serialization" / "campaign_v0.15.0.json"
    campaign_data = json.loads(fixture.read_text())
    legacy_discrete = campaign_data["searchspace"]["discrete"]
    expected = converter.structure(legacy_discrete["exp_rep"], pd.DataFrame)
    data = campaign_data
    for key in keys:
        data = data[key]
    original_discrete = deepcopy(legacy_discrete)

    with pytest.warns(DeprecationWarning) as recorded:
        result = cls.from_dict(data)
    assert any("exp_rep" in str(warning.message) for warning in recorded)

    if isinstance(result, Campaign):
        result = result.searchspace
    if isinstance(result, SearchSpace):
        result = result.discrete
    assert_frame_equal(
        result.get_candidates(),
        expected.reset_index(drop=True),
        check_dtype=False,
        check_column_type=False,
    )
    assert legacy_discrete == original_discrete


def test_batch_constraints_deserialization():
    """Deserializing a legacy config correctly migrates batch constraints."""
    p = NumericalDiscreteParameter("p", [0, 1, 2])
    batch_c = DiscreteBatchConstraint(["p"])
    expected = SubspaceDiscrete.from_product(parameters=[p], constraints=[batch_c])

    # Simulate a legacy dict with `constraints` instead of `batch_constraints`
    legacy_dict = expected.to_dict()
    legacy_dict["constraints"] = [batch_c.to_dict()]
    del legacy_dict["batch_constraints"]

    with pytest.warns(DeprecationWarning, match="Providing 'constraints'"):
        actual = SubspaceDiscrete.from_dict(legacy_dict)

    assert actual == expected


@pytest.mark.parametrize(
    "constructor",
    ["from_product", "from_simplex"],
    ids=["from_product", "from_simplex"],
)
@Settings(default_dataframe_backend="pandas")
def test_filtering_constraints_deserialization(constructor):
    """Deserializing ``from_*`` configs must not drop filtering constraints."""
    p1 = NumericalDiscreteParameter("p1", [0, 1, 2])
    p2 = NumericalDiscreteParameter("p2", [0, 1, 2])
    filter_c = DiscreteSelectionConstraint(
        ["p1"], [SubSelectionCondition([1])], exclude=True
    )

    if constructor == "from_product":
        expected = SubspaceDiscrete.from_product(
            parameters=[p1, p2], constraints=[filter_c]
        )
        specs = {
            "constructor": "from_product",
            "parameters": converter.unstructure(
                [p1, p2], unstructure_as=list[Parameter]
            ),
        }
    else:
        expected = SubspaceDiscrete.from_simplex(
            max_sum=3, simplex_parameters=[p1, p2], constraints=[filter_c]
        )
        specs = {
            "constructor": "from_simplex",
            "max_sum": 3,
            "simplex_parameters": converter.unstructure([p1, p2]),
        }
    specs["constraints"] = converter.unstructure(
        [filter_c], unstructure_as=list[base_module.DiscreteConstraint]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        actual = converter.structure(specs, SubspaceDiscrete)

    assert_frame_equal(actual.get_candidates(), expected.get_candidates())


def test_deprecated_constraints_argument():
    """Passing `constraints` to `SubspaceDiscrete` raises a deprecation warning."""
    p = NumericalDiscreteParameter("p", [0, 1, 2])
    batch_c = DiscreteBatchConstraint(["p"])
    with pytest.warns(DeprecationWarning, match="Providing 'constraints'"):
        subspace = SubspaceDiscrete(
            candidates=TableCandidates([p], pd.DataFrame({"p": [0, 1, 2]})),
            constraints=[batch_c],
        )
    # The batch constraint must be migrated to `batch_constraints`
    assert subspace.batch_constraints == (batch_c,)


@Settings(default_dataframe_backend="pandas")
def test_deprecated_constraints_argument_from_product():
    """Passing mixed constraints to ``from_product`` routes batch constraints correctly."""  # noqa: E501
    p = CategoricalParameter("p", ["a", "b"])
    q = CategoricalParameter("q", ["x", "y"])
    batch_c = DiscreteBatchConstraint(["p"])
    no_dup_c = DiscreteSelectionConstraint(
        ["p"], [SubSelectionCondition(["a"])], exclude=True
    )

    ss_both = SubspaceDiscrete.from_product(
        parameters=[p, q], constraints=[batch_c, no_dup_c]
    )
    ss_none = SubspaceDiscrete.from_product(parameters=[p, q], constraints=[])
    ss_with_batch = SubspaceDiscrete.from_product(
        parameters=[p, q], constraints=[batch_c]
    )
    ss_without_batch = SubspaceDiscrete.from_product(
        parameters=[p, q], constraints=[no_dup_c]
    )

    ss_both_candidates = ss_both.get_candidates()
    ss_none_candidates = ss_none.get_candidates()
    ss_with_batch_candidates = ss_with_batch.get_candidates()
    ss_without_batch_candidates = ss_without_batch.get_candidates()
    assert ss_both.batch_constraints == ss_with_batch.batch_constraints == (batch_c,)
    assert ss_without_batch.batch_constraints == ss_none.batch_constraints == ()
    assert_frame_equal(ss_both_candidates, ss_without_batch_candidates)
    assert_frame_equal(ss_with_batch_candidates, ss_none_candidates)
    assert len(ss_both_candidates) == 2
    assert len(ss_none_candidates) == 4


def test_deprecated_constraints_batch_property():
    """Accessing ``constraints_batch`` emits a deprecation warning and delegates correctly."""  # noqa: E501
    p = NumericalDiscreteParameter("p", [0, 1, 2])
    batch_c = DiscreteBatchConstraint(["p"])
    subspace = SubspaceDiscrete(
        candidates=TableCandidates([p], pd.DataFrame({"p": [0, 1, 2]})),
        batch_constraints=(batch_c,),
    )

    with pytest.warns(DeprecationWarning, match="constraints_batch"):
        result = subspace.constraints_batch

    assert result == subspace.batch_constraints == (batch_c,)


@Settings(default_dataframe_backend="pandas")
def test_deprecated_exp_rep_property():
    """Accessing ``exp_rep`` on ``SubspaceDiscrete`` emits a deprecation warning."""
    subspace = CategoricalParameter("p", ["a", "b"]).to_subspace()
    with pytest.warns(DeprecationWarning, match="Accessing 'exp_rep'"):
        result = subspace.exp_rep
    assert_frame_equal(result, subspace.get_candidates())


@Settings(default_dataframe_backend="pandas")
def test_deprecated_comp_rep_property():
    """Accessing ``comp_rep`` on ``SubspaceDiscrete`` emits a deprecation warning."""
    subspace = CategoricalParameter("p", ["a", "b"]).to_subspace()
    with pytest.warns(DeprecationWarning, match="Accessing 'comp_rep'"):
        result = subspace.comp_rep
    assert_frame_equal(result, subspace.transform(subspace.get_candidates()))


def test_custom_parameter_index_deprecation():
    """Legacy indexed data is converted to a label column."""
    data = pd.DataFrame({"d": [1, 2]}, index=["x", "y"])
    with pytest.warns(DeprecationWarning, match="pandas index"):
        parameter = CustomDiscreteParameter("mol", data)
    assert_frame_equal(parameter.data, data.reset_index(names="mol"))
    assert parameter.values == ("x", "y")
    assert_frame_equal(
        nw.from_native(parameter.transform(), eager_only=True).to_pandas(),
        pd.DataFrame({"mol_d": [1.0, 2.0]}),
    )


def test_custom_parameter_legacy_serialization():
    """Old serialized indexed data remains readable."""
    from baybe.serialization.core import _unstructure_pandas_dataframe

    data = pd.DataFrame({"d": [1, 2]}, index=["x", "y"])
    with pytest.warns(DeprecationWarning, match="pandas index"):
        parameter = CustomDiscreteParameter.from_dict(
            {"name": "mol", "data": _unstructure_pandas_dataframe(data)}
        )
    assert parameter.values == ("x", "y")
    assert_frame_equal(
        nw.from_native(parameter.transform(), eager_only=True).to_pandas(),
        pd.DataFrame({"mol_d": [1.0, 2.0]}),
    )


def test_deprecated_custom_encoding():
    """Accessing ``CustomEncoding.CUSTOM`` emits a deprecation warning."""
    from baybe.parameters.enum import CustomEncoding

    with pytest.warns(DeprecationWarning, match="CustomEncoding"):
        _ = CustomEncoding.CUSTOM

    with pytest.warns(DeprecationWarning, match="CustomEncoding"):
        CustomEncoding("CUSTOM")


if CHEM_INSTALLED:
    from baybe.parameters.substance import SubstanceParameter as _SubstanceParameter

    _substance_param = _SubstanceParameter("p", {"water": "O", "ethanol": "CCO"})
else:
    _substance_param = None


@pytest.mark.parametrize(
    "param",
    [
        pytest.param(
            NumericalDiscreteParameter("p", [10.0, 20.0, 30.0]), id="numerical"
        ),
        pytest.param(CategoricalParameter("p", ["a", "b"]), id="categorical"),
        pytest.param(CategoricalParameter("p", [True, False]), id="categorical-bool"),
        pytest.param(TaskParameter("p", ["a", "b"]), id="task"),
        pytest.param(
            CustomDiscreteParameter(
                "p",
                data=pd.DataFrame(
                    {"p": ["b", "a"], "d1": [1.0, 2.0], "d2": [3.0, 4.0]}
                ),
                decorrelate=False,
            ),
            id="custom",
        ),
        pytest.param(
            _substance_param,
            id="substance",
            marks=pytest.mark.skipif(
                not CHEM_INSTALLED, reason="Optional chem dependency not installed."
            ),
        ),
    ],
)
@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_deprecated_comp_df(param, backend):
    """Accessing ``comp_df`` on any discrete parameter emits a deprecation warning and
    parameter values are preserved as the dataframe index."""  # noqa
    expected = nw.from_native(param.transform(), eager_only=True).to_pandas()
    expected = expected.set_index(pd.Index(param.values))
    with (
        Settings(default_dataframe_backend=backend),
        pytest.warns(DeprecationWarning, match="comp_df"),
    ):
        result = param.comp_df
    assert_frame_equal(result, expected)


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


def _make_toggle_candidate_campaign() -> Campaign:
    """Create a small campaign for exercising ``toggle_discrete_candidates``."""
    subspace = SubspaceDiscrete.from_product(
        [
            NumericalDiscreteParameter("a", [0, 1]),
            NumericalDiscreteParameter("b", [3, 4, 5]),
        ]
    )
    return Campaign(subspace)


@pytest.mark.parametrize(
    "constraints",
    [
        pd.DataFrame({"a": [0]}),
        [DiscreteSelectionConstraint(["a"], [SubSelectionCondition([0])])],
    ],
    ids=["dataframe", "constraints"],
)
@pytest.mark.parametrize(
    "call",
    [
        param(
            lambda c: dict(args=(c, True), kwargs={}),
            id="positional_exclude",
        ),
        param(
            lambda c: dict(args=(c, True, True), kwargs={}),
            id="positional_exclude_complement",
        ),
        param(
            lambda c: dict(args=(c, True), kwargs=dict(complement=True)),
            id="positional_exclude_keyword_complement",
        ),
        param(
            lambda c: dict(args=(c, True, True, False), kwargs={}),
            id="positional_exclude_complement_dry_run",
        ),
        param(
            lambda c: dict(args=(), kwargs=dict(constraints=c, exclude=True)),
            id="keyword_constraints_keyword_exclude",
        ),
        param(
            lambda c: dict(
                args=(), kwargs=dict(constraints=c, exclude=True, complement=True)
            ),
            id="keyword_constraints_keyword_exclude_complement",
        ),
    ],
)
@Settings(default_dataframe_backend="pandas")
def test_deprecated_toggle_discrete_candidates_signature(constraints, call):
    """Calling toggle_discrete_candidates in any legacy style still works."""
    campaign = _make_toggle_candidate_campaign()
    spec = call(constraints)

    with pytest.warns(DeprecationWarning, match="toggle_discrete_candidates"):
        campaign.toggle_discrete_candidates(*spec["args"], **spec["kwargs"])


def test_deprecated_toggle_discrete_candidates_conflicting_arguments():
    """Providing both '*filters' and the legacy 'constraints' keyword errors out."""
    campaign = _make_toggle_candidate_campaign()

    with pytest.raises(TypeError, match="constraints"):
        campaign.toggle_discrete_candidates(
            pd.DataFrame({"a": [0]}), constraints=pd.DataFrame({"a": [0]}), exclude=True
        )


def test_deprecated_toggle_discrete_candidates_too_many_booleans():
    """Providing more than three trailing positional Booleans errors out."""
    campaign = _make_toggle_candidate_campaign()

    with pytest.raises(TypeError, match="too many"):
        campaign.toggle_discrete_candidates(
            pd.DataFrame({"a": [0]}), True, True, False, True
        )


def test_deprecated_subspace_constraints_property():
    """Accessing ``constraints`` warns and returns retained constraints."""
    parameter = CategoricalParameter("p", ["a", "b"])
    filtering_constraint = DiscreteSelectionConstraint(
        ["p"], [SubSelectionCondition(["a"])]
    )
    batch_constraint = DiscreteBatchConstraint(["p"])
    subspace = SubspaceDiscrete.from_product(
        [parameter], constraints=[filtering_constraint, batch_constraint]
    )

    with pytest.warns(DeprecationWarning, match="will no longer be supported"):
        constraints = subspace.constraints

    assert constraints == (filtering_constraint, batch_constraint)


def test_deprecated_simplex_constraints_property():
    """Simplex constraints remain accessible after filtering and serialization."""
    x = NumericalDiscreteParameter("x", [0, 1, 2])
    z = NumericalDiscreteParameter("z", [0, 1, 2])
    filtering_constraint = DiscretePermutationInvarianceConstraint(["x", "z"])
    batch_constraint = DiscreteBatchConstraint(["x"])
    subspace = SubspaceDiscrete.from_simplex(
        5.0, [x, z], constraints=[filtering_constraint, batch_constraint]
    )

    for result in (
        subspace,
        SubspaceDiscrete.from_json(subspace.to_json()),
        subspace.filter(nw.col("x") <= 1),
    ):
        with pytest.warns(DeprecationWarning, match="will no longer be supported"):
            assert result.constraints == (filtering_constraint, batch_constraint)
        with pytest.warns(DeprecationWarning, match="will no longer be supported"):
            assert result.to_searchspace().constraints == (
                filtering_constraint,
                batch_constraint,
            )


def test_deprecated_searchspace_constraints_property():
    """Accessing ``constraints`` warns and returns retained constraints."""
    discrete_parameter = CategoricalParameter("p", ["a", "b"])
    continuous_parameter = NumericalContinuousParameter("x", (0, 1))
    filtering_constraint = DiscreteSelectionConstraint(
        ["p"], [SubSelectionCondition(["a"])]
    )
    batch_constraint = DiscreteBatchConstraint(["p"])
    continuous_constraint = ContinuousLinearConstraint(["x"], "=", [1], 0)
    searchspace = SearchSpace.from_product(
        [discrete_parameter, continuous_parameter],
        [filtering_constraint, batch_constraint, continuous_constraint],
    )

    with pytest.warns(
        DeprecationWarning, match="will no longer be supported"
    ) as record:
        constraints = searchspace.constraints

    assert len(record) == 1
    assert constraints == (
        filtering_constraint,
        batch_constraint,
        continuous_constraint,
    )


@pytest.mark.parametrize("method_name", ["from_config", "validate_config"])
def test_deprecated_campaign_config_methods(method_name: str) -> None:
    """Deprecated config methods warn and use normal JSON construction."""
    config = (
        '{"searchspace": {"constructor": "from_product", "parameters": '
        '[{"type": "NumericalDiscreteParameter", "name": "x", "values": [0, 1]}]}}'
    )
    method = getattr(Campaign, method_name)
    with pytest.warns(DeprecationWarning, match=rf"{method_name}.*from_json") as record:
        result = method(config)
    assert len(record) == 1
    if method_name == "from_config":
        assert result == Campaign.from_json(config)
    else:
        assert result is None


@pytest.mark.parametrize(
    ("validator", "constructor", "specs"),
    [
        pytest.param(
            validate_searchspace_from_config,
            SearchSpace.from_dict,
            {
                "constructor": "from_product",
                "parameters": [
                    {
                        "type": "NumericalDiscreteParameter",
                        "name": "x",
                        "values": [0, 1],
                    }
                ],
            },
            id="searchspace",
        ),
        pytest.param(
            validate_simplex_subspace_from_config,
            SubspaceDiscrete.from_dict,
            {
                "constructor": "from_simplex",
                "max_sum": 1.0,
                "simplex_parameters": [
                    {
                        "type": "NumericalDiscreteParameter",
                        "name": name,
                        "values": [0, 1],
                    }
                    for name in ("x", "y")
                ],
            },
            id="simplex",
        ),
    ],
)
def test_deprecated_searchspace_config_validators(
    validator: Callable[[dict, object], None],
    constructor: Callable[[dict], SearchSpace | SubspaceDiscrete],
    specs: dict,
) -> None:
    """Deprecated validators warn, construct, and preserve their input."""
    original = deepcopy(specs)
    with pytest.warns(DeprecationWarning, match=r"deprecated.*from_dict"):
        assert validator(specs, None) is None
    assert specs == original

    invalid = original | {"unknown_argument": True}
    with pytest.warns(DeprecationWarning, match=r"deprecated.*from_dict"):
        with pytest.raises(KeyError, match="unknown_argument"):
            validator(invalid, None)
    assert invalid == original | {"unknown_argument": True}
    with pytest.raises(KeyError, match="unknown_argument"):
        constructor(deepcopy(invalid))
