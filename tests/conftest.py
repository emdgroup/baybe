"""PyTest configuration."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from copy import deepcopy
from itertools import chain
from typing import TypeAlias
from unittest.mock import Mock

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
from botorch.exceptions import ModelFittingError
from hypothesis import settings as hypothesis_settings
from tenacity import (
    retry,
    retry_any,
    retry_if_exception_message,
    retry_if_exception_type,
    stop_after_attempt,
)
from torch._C import _LinAlgError

from baybe import active_settings
from baybe._optional.info import CHEM_INSTALLED
from baybe.acquisition import qLogEI, qLogNEHVI
from baybe.campaign import Campaign
from baybe.constraints import (
    ContinuousCardinalityConstraint,
    ContinuousLinearConstraint,
    DiscreteCardinalityConstraint,
    DiscreteCustomConstraint,
    DiscreteDependenciesConstraint,
    DiscreteLinearConstraint,
    DiscretePermutationInvarianceConstraint,
    DiscreteProductConstraint,
    DiscreteRepetitionLimitConstraint,
    DiscreteSelectionConstraint,
    SubSelectionCondition,
    ThresholdCondition,
)
from baybe.exceptions import IncompatibilityError
from baybe.kernels import MaternKernel
from baybe.objectives import ParetoObjective
from baybe.objectives.desirability import DesirabilityObjective
from baybe.objectives.single import SingleTargetObjective
from baybe.parameters import (
    CategoricalParameter,
    CustomDiscreteParameter,
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
    SubstanceEncoding,
    TaskParameter,
)
from baybe.parameters.enum import TransferLearningMode
from baybe.parameters.substance import SubstanceParameter
from baybe.priors import GammaPrior
from baybe.recommenders.meta.base import MetaRecommender
from baybe.recommenders.meta.sequential import (
    SequentialMetaRecommender,
    StreamingSequentialMetaRecommender,
    TwoPhaseMetaRecommender,
)
from baybe.recommenders.pure.base import PureRecommender
from baybe.recommenders.pure.bayesian.botorch import (
    BotorchRecommender,
)
from baybe.recommenders.pure.llm.llm import LLMRecommender
from baybe.recommenders.pure.nonpredictive.sampling import RandomRecommender
from baybe.searchspace import SearchSpace
from baybe.settings import Settings
from baybe.surrogates import GaussianProcessSurrogate
from baybe.surrogates.custom import CustomONNXSurrogate
from baybe.targets import NumericalTarget
from baybe.targets.binary import BinaryTarget
from baybe.utils.basic import get_subclasses, hilberts_factory
from baybe.utils.boolean import strtobool
from baybe.utils.dataframe import (
    add_fake_measurements,
    add_parameter_noise,
    create_fake_input,
)

FAST_OPTIMIZATION_SETTINGS = {"n_restarts": 2, "n_raw_samples": 16}
"""Reduced acquisition optimization effort for tests not concerned with its quality."""

# Recommenders excluded from automatic subclass enumeration because they cannot be
# default-constructed
RECOMMENDERS_EXCLUDED_FROM_AUTOTEST: set[type] = {LLMRecommender}


def autotestable_recommenders(base: type) -> list[type]:
    """Return subclasses of ``base`` eligible for automatic testing.

    Args:
        base: The recommender base class whose subclasses are enumerated.

    Returns:
        The subclasses of ``base`` excluding those in
        :data:`RECOMMENDERS_EXCLUDED_FROM_AUTOTEST`.
    """
    return [
        cls
        for cls in get_subclasses(base)
        if cls not in RECOMMENDERS_EXCLUDED_FROM_AUTOTEST
    ]


# Hypothesis settings
hypothesis_settings.register_profile("ci", deadline=500, max_examples=100)
if strtobool(os.getenv("CI", "false")):
    hypothesis_settings.load_profile("ci")

# All fixture functions have prefix 'fixture_' and explicitly declared name, so they
# can be reused by other fixtures, see
# https://docs.pytest.org/en/stable/reference/reference.html#pytest-fixture


# Add option to only run fast tests
def pytest_addoption(parser):
    """Changes pytest parser."""
    parser.addoption("--fast", action="store_true", help="fast: Runs reduced tests")


def pytest_configure(config):
    """Changes pytest configuration."""
    config.addinivalue_line("markers", "slow: mark test as slow to run")

    try:
        from pandas.errors import Pandas4Warning
    except ImportError:
        pass
    else:
        category = f"{Pandas4Warning.__module__}.{Pandas4Warning.__name__}"
        config.addinivalue_line("filterwarnings", f"ignore::{category}")


def pytest_collection_modifyitems(config, items):
    """Marks slow tests as skip if flag is set."""
    if not config.getoption("--fast"):
        return

    skip_slow = pytest.mark.skip(reason="skip with --fast")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture(autouse=True)
def reset_settings():
    """Reset the settings object to its original state before each test."""
    original_settings = deepcopy(active_settings)
    yield
    original_settings.overwrite(active_settings)


@pytest.fixture(params=[2], name="n_iterations", ids=["i2"])
def fixture_n_iterations(request):
    """Number of iterations ran in tests."""
    return request.param


@pytest.fixture(
    params=[pytest.param(1, marks=pytest.mark.slow), 2],
    name="batch_size",
    ids=["b1", "b2"],
)
def fixture_batch_size(request):
    """Number of recommendations requested per iteration.

    Testing 1 as edge case and 2 as a case for >1.
    """
    return request.param


@pytest.fixture(name="n_fake_measurements")
def fixture_n_fake_measurements(batch_size):
    """Number of rows for :func:`baybe.utils.dataframe.create_fake_input`."""
    return batch_size


@pytest.fixture(name="fake_measurements")
def fixture_fake_measurements(parameters, targets, batch_size):
    """Artificially created valid measurements."""
    return create_fake_input(parameters, targets, batch_size)


@pytest.fixture
def n_grid_points():
    """Number of grid points used in e.g. the mixture tests."""
    return 5


@pytest.fixture(name="mock_substances")
def fixture_mock_substances():
    """A set of test substances."""
    substances = {
        "Water": "O",
        "THF": "C1CCOC1",
        "DMF": "CN(C)C=O",
        "Hexane": "CCCCCC",
    }

    return substances


@pytest.fixture(name="mock_categories")
def fixture_mock_categories():
    """A set of mock categories for categorical parameters."""
    return ["Type1", "Type2", "Type3"]


@pytest.fixture(name="parameters")
def fixture_parameters(
    parameter_names: list[str], mock_substances, mock_categories, n_grid_points
):
    """Provides example parameters via specified names."""
    # FIXME: n_grid_points causes duplicate test cases if the argument is not used

    # Required for the selection to work as intended (if the input was a single string,
    # the list comprehension would match substrings instead)
    assert isinstance(parameter_names, list)

    valid_parameters = [
        CategoricalParameter(
            name="Categorical_1",
            values=("A", "B", "C"),
            encoding="OHE",
        ),
        CategoricalParameter(
            name="Categorical_1_subset",
            values=("A", "B", "C"),
            encoding="OHE",
            active_values=("A",),
        ),
        CategoricalParameter(
            name="Categorical_2",
            values=("bad", "OK", "good"),
            encoding="INT",
        ),
        CategoricalParameter(
            name="Switch_1",
            values=("on", "off"),
            encoding="OHE",
        ),
        CategoricalParameter(
            name="Switch_2",
            values=("left", "right"),
            encoding="OHE",
        ),
        CategoricalParameter(
            name="Frame_A",
            values=mock_categories,
        ),
        CategoricalParameter(
            name="Frame_B",
            values=mock_categories,
        ),
        CategoricalParameter(
            name="Some_Setting",
            values=("slow", "normal", "fast"),
            encoding="INT",
        ),
        NumericalDiscreteParameter(
            name="Num_disc_1",
            values=(1, 2, 7),
            tolerance=0.3,
        ),
        NumericalDiscreteParameter(
            name="Num_disc_2",
            values=(-1.1, -1, 0, 1, 1.1),
        ),
        NumericalDiscreteParameter(
            name="Fraction_1",
            values=tuple(np.linspace(0, 100, n_grid_points)),
            tolerance=0.5,
        ),
        NumericalDiscreteParameter(
            name="Fraction_2",
            values=tuple(np.linspace(0, 100, n_grid_points)),
            tolerance=0.5,
        ),
        NumericalDiscreteParameter(
            name="Fraction_3",
            values=tuple(np.linspace(0, 100, n_grid_points)),
            tolerance=0.5,
        ),
        NumericalDiscreteParameter(
            name="Temperature",
            values=tuple(np.linspace(100, 200, n_grid_points)),
        ),
        NumericalDiscreteParameter(
            name="Pressure",
            values=tuple(np.linspace(0, 6, n_grid_points)),
        ),
        NumericalContinuousParameter(
            name="Conti_finite1",
            bounds=(0, 1),
        ),
        NumericalContinuousParameter(
            name="Conti_finite2",
            bounds=(-1, 0),
        ),
        NumericalContinuousParameter(
            name="Conti_finite3",
            bounds=(-1, 1),
        ),
        CustomDiscreteParameter(
            name="Custom_1",
            data=pd.DataFrame(
                {
                    "Custom_1": ["mol1", "mol2", "mol3"],
                    "D1": [1.1, 1.4, 1.7],
                    "D2": [11, 23, 55],
                    "D3": [-4, -13, 4],
                },
            ),
        ),
        CustomDiscreteParameter(
            name="Custom_1_subset",
            data=pd.DataFrame(
                {
                    "Custom_1_subset": ["mol1", "mol2", "mol3"],
                    "D1": [1.1, 1.4, 1.7],
                    "D2": [11, 23, 55],
                    "D3": [-4, -13, 4],
                },
            ),
            active_values=("mol1", "mol3"),
        ),
        CustomDiscreteParameter(
            name="Custom_2",
            data=pd.DataFrame(
                {
                    "Custom_2": ["A", "B", "C"],
                    "desc1": [1.1, 1.4, 1.7],
                    "desc2": [55, 23, 3],
                    "desc3": [4, 5, 6],
                },
            ),
        ),
        TaskParameter(
            name="Task",
            values=("A", "B", "C"),
            active_values=("A", "B"),
        ),
        TaskParameter(
            name="Task_index_override",
            values=("A", "B", "C"),
            active_values=("A", "B"),
            override_transfer_learning_mode=TransferLearningMode.INDEX_KERNEL,
        ),
        TaskParameter(
            name="Task_positive_index_override",
            values=("A", "B", "C"),
            active_values=("A", "B"),
            override_transfer_learning_mode=TransferLearningMode.POSITIVE_INDEX_KERNEL,
        ),
    ]

    if CHEM_INSTALLED:
        valid_parameters += [
            *[
                SubstanceParameter(
                    name=f"Solvent_{k + 1}",
                    data=mock_substances,
                )
                for k in range(3)
            ],
            *[
                SubstanceParameter(
                    name=f"Solvent_{k + 1}_subset",
                    data=mock_substances,
                    active_values=(
                        list(mock_substances.keys())[0],
                        list(mock_substances.keys())[-1],
                    ),
                )
                for k in range(3)
            ],
            *[
                SubstanceParameter(
                    name=f"Substance_1_{encoding.name}",
                    data=mock_substances,
                    encoding=encoding,
                )
                for encoding in SubstanceEncoding
            ],
        ]
    else:
        valid_parameters += [
            *[
                CategoricalParameter(
                    name=f"Solvent_{k + 1}",
                    values=tuple(mock_substances.keys()),
                )
                for k in range(3)
            ],
            *[
                CategoricalParameter(
                    name=f"Solvent_{k + 1}_subset",
                    values=tuple(mock_substances.keys()),
                    active_values=(
                        list(mock_substances.keys())[0],
                        list(mock_substances.keys())[-1],
                    ),
                )
                for k in range(3)
            ],
        ]

    # Check that only valid parameter names have been specified, otherwise they would
    # be silently ignored by the test.
    all_valid_names = [p.name for p in valid_parameters]
    invalid_names = [p for p in parameter_names if p not in all_valid_names]
    assert not invalid_names, (
        f"Invalid name in fixture 'parameter_names': {invalid_names}"
    )

    return [p for p in valid_parameters if p.name in parameter_names]


@pytest.fixture(name="targets")
def fixture_targets(target_names: list[str]):
    """Provides example targets via specified names."""
    # Required for the selection to work as intended (if the input was a single string,
    # the list comprehension would match substrings instead)
    assert isinstance(target_names, list)
    assert len(target_names) == len(set(target_names)), (
        "Duplicate target names in fixture 'target_names'."
    )

    valid_targets = [
        NumericalTarget(
            name="Target_max",
        ),
        NumericalTarget(
            name="Target_min",
            minimize=True,
        ),
        NumericalTarget.normalized_sigmoid(
            name="Target_max_bounded",
            anchors=[(0, 0.05), (100, 0.95)],
        ),
        NumericalTarget.normalized_sigmoid(
            name="Target_min_bounded",
            anchors=[(0, 0.95), (100, 0.05)],
        ),
        NumericalTarget.match_bell(
            name="Target_match_bell",
            match_value=50,
            sigma=5,
        ),
        NumericalTarget.match_triangular(
            name="Target_match_triangular",
            cutoffs=(0, 100),
        ),
        BinaryTarget(name="Target_binary"),
    ]
    return [t for t in valid_targets if t.name in target_names]


@pytest.fixture(name="constraints")
def fixture_constraints(constraint_names: list[str], mock_substances, n_grid_points):
    """Provides example constraints via specified names."""
    # Required for the selection to work as intended (if the input was a single string,
    # the list comprehension would match substrings instead)
    assert isinstance(constraint_names, list)

    def custom_function(df: pd.DataFrame) -> pd.Series:
        mask_good = ~(
            (
                (df["Solvent_1"] == "water")
                & (df["Temperature"] > 120)
                & (df["Pressure"] > 5)
            )
            | (
                (df["Solvent_1"] == "C2")
                & (df["Temperature"] > 180)
                & (df["Pressure"] > 3)
            )
            | (
                (df["Solvent_1"] == "C3")
                & (df["Temperature"] < 150)
                & (df["Pressure"] > 3)
            )
        )

        return mask_good

    valid_constraints = {
        "Constraint_1": DiscreteDependenciesConstraint(
            parameters=["Switch_1", "Switch_2"],
            conditions=[
                SubSelectionCondition(selection=["on"]),
                SubSelectionCondition(selection=["right"]),
            ],
            affected_parameters=[
                ["Solvent_1", "Fraction_1"],
                ["Frame_A", "Frame_B"],
            ],
        ),
        "Constraint_2": DiscreteDependenciesConstraint(
            parameters=["Switch_1"],
            conditions=[SubSelectionCondition(selection=["on"])],
            affected_parameters=[["Solvent_1", "Fraction_1"]],
        ),
        "Constraint_3": DiscreteDependenciesConstraint(
            parameters=["Switch_2"],
            conditions=[SubSelectionCondition(selection=["right"])],
            affected_parameters=[["Frame_A", "Frame_B"]],
        ),
        "Constraint_4": DiscreteSelectionConstraint(
            parameters=["Temperature", "Solvent_1"],
            combiner="AND",
            conditions=[
                ThresholdCondition(threshold=151, operator=">"),
                SubSelectionCondition(selection=list(mock_substances)[:2]),
            ],
            exclude=True,
        ),
        "Constraint_5": DiscreteSelectionConstraint(
            parameters=["Pressure", "Solvent_1"],
            combiner="AND",
            conditions=[
                ThresholdCondition(threshold=5, operator=">"),
                SubSelectionCondition(selection=list(mock_substances)[-2:]),
            ],
            exclude=True,
        ),
        "Constraint_6": DiscreteSelectionConstraint(
            parameters=["Pressure", "Temperature"],
            combiner="AND",
            conditions=[
                ThresholdCondition(threshold=3, operator="<"),
                ThresholdCondition(threshold=120, operator=">"),
            ],
            exclude=True,
        ),
        "Constraint_7": DiscreteRepetitionLimitConstraint(
            parameters=["Solvent_1", "Solvent_2", "Solvent_3"],
            n_max_repetitions=1,
        ),
        "Constraint_8": DiscreteLinearConstraint(
            parameters=["Fraction_1", "Fraction_2"],
            operator="<=",
            rhs=150,
        ),
        "Constraint_9": DiscreteProductConstraint(
            parameters=["Fraction_1", "Fraction_2"],
            operator=">=",
            rhs=30,
        ),
        "Constraint_10": DiscreteLinearConstraint(
            parameters=["Fraction_1", "Fraction_2"],
            operator="=",
            rhs=100,
        ),
        "Constraint_11": DiscretePermutationInvarianceConstraint(
            parameters=["Solvent_1", "Solvent_2", "Solvent_3"],
            dependencies=DiscreteDependenciesConstraint(
                parameters=["Fraction_1", "Fraction_2", "Fraction_3"],
                conditions=[
                    ThresholdCondition(threshold=0.0, operator=">"),
                    ThresholdCondition(threshold=0.0, operator=">"),
                    SubSelectionCondition(
                        selection=list(np.linspace(0, 100, n_grid_points)[1:])
                    ),
                ],
                affected_parameters=[["Solvent_1"], ["Solvent_2"], ["Solvent_3"]],
            ),
        ),
        "Constraint_12": DiscreteLinearConstraint(
            parameters=["Fraction_1", "Fraction_2", "Fraction_3"],
            operator="=",
            rhs=100,
            tolerance=0.01,
        ),
        "Constraint_13": DiscreteCustomConstraint(
            parameters=["Pressure", "Solvent_1", "Temperature"],
            validator=custom_function,
        ),
        "Constraint_14": DiscreteCardinalityConstraint(
            parameters=["Fraction_1", "Fraction_2", "Fraction_3"],
            min_cardinality=1,
            max_cardinality=2,
        ),
        "Constraint_15": DiscreteRepetitionLimitConstraint(
            parameters=["Solvent_1", "Solvent_2", "Solvent_3"],
            n_max_repetitions=2,
            exclude=True,
        ),
        "ContiConstraint_1": ContinuousLinearConstraint(
            parameters=["Conti_finite1", "Conti_finite2"],
            operator="=",
            coefficients=[1.0, 1.0],
            rhs=0.3,
        ),
        "ContiConstraint_2": ContinuousLinearConstraint(
            parameters=["Conti_finite1", "Conti_finite2"],
            operator="=",
            coefficients=[1.0, 3.0],
            rhs=0.3,
        ),
        "ContiConstraint_3": ContinuousLinearConstraint(
            parameters=["Conti_finite1", "Conti_finite2"],
            operator=">=",
            coefficients=[1.0, 1.0],
            rhs=0.3,
        ),
        "ContiConstraint_4": ContinuousLinearConstraint(
            parameters=["Conti_finite1", "Conti_finite2"],
            operator=">=",
            coefficients=[1.0, 3.0],
            rhs=0.3,
        ),
        "ContiConstraint_5": ContinuousCardinalityConstraint(
            parameters=["Conti_finite1", "Conti_finite2", "Conti_finite3"],
            min_cardinality=1,
            max_cardinality=2,
        ),
        "ContiConstraint_6": ContinuousLinearConstraint(
            parameters=["Conti_finite1", "Conti_finite2"],
            operator="<=",
            coefficients=[1.0, 3.0],
            rhs=0.3,
        ),
        "InterConstraint_1": ContinuousLinearConstraint(
            parameters=["Conti_finite1"],
            operator="=",
            coefficients=[1],
            rhs=0.3,
            interpoint=True,
        ),
        "InterConstraint_2": ContinuousLinearConstraint(
            parameters=["Conti_finite1"],
            operator=">=",
            coefficients=[2],
            rhs=0.3,
            interpoint=True,
        ),
        "InterConstraint_3": ContinuousLinearConstraint(
            parameters=["Conti_finite1", "Conti_finite2"],
            operator="=",
            coefficients=[1, 2],
            rhs=0.3,
            interpoint=True,
        ),
        "InterConstraint_4": ContinuousLinearConstraint(
            parameters=["Conti_finite1", "Conti_finite2"],
            coefficients=[2, -1],
            operator=">=",
            rhs=0.3,
            interpoint=True,
        ),
        "InterConstraint_5": ContinuousLinearConstraint(
            parameters=["Conti_finite1", "Conti_finite2"],
            coefficients=[2, -1],
            operator="<=",
            rhs=0.3,
            interpoint=True,
        ),
    }
    return [
        c_item
        for c_name, c_item in valid_constraints.items()
        if c_name in constraint_names
    ]


@pytest.fixture(name="target_names")
def fixture_default_target_names():
    """The default targets to be used if not specified differently."""
    return ["Target_max"]


@pytest.fixture(name="parameter_names")
def fixture_default_parameter_names():
    """Default parameters used if not specified differently."""
    return ["Categorical_1", "Categorical_2", "Num_disc_1"]


@pytest.fixture(name="constraint_names")
def fixture_default_constraint_names():
    """Default constraints used if not specified differently."""
    return []


@pytest.fixture(name="objective_cls")
def fixture_default_objective_class(targets):
    """Default objective class used if not specified differently."""
    return SingleTargetObjective if len(targets) == 1 else DesirabilityObjective


@pytest.fixture(name="campaign")
def fixture_campaign(parameters, constraints, recommender, objective):
    """Returns a campaign."""
    return Campaign(
        searchspace=SearchSpace.from_product(
            parameters=parameters, constraints=constraints
        ),
        recommender=recommender,
        objective=objective,
    )


@pytest.fixture(name="campaign_non_sequential")
def fixture_campaign_non_sequential(
    parameters, constraints, non_sequential_recommender, objective
):
    """Returns a campaign using non-sequential recommender."""
    return Campaign(
        searchspace=SearchSpace.from_product(
            parameters=parameters, constraints=constraints
        ),
        recommender=non_sequential_recommender,
        objective=objective,
    )


@pytest.fixture(scope="session", name="ongoing_campaign_cache")
def fixture_ongoing_campaign_cache() -> dict[tuple[str, int, int], Campaign]:
    """Iterated campaigns, keyed by their initial configuration and loop settings."""
    return {}


@pytest.fixture(name="ongoing_campaign")
def fixture_ongoing_campaign(
    campaign, n_iterations, batch_size, ongoing_campaign_cache
):
    """Returns a campaign that already ran for several iterations.

    Iterating a campaign is expensive, but many parametrized test cases request
    identically configured campaigns. Hence, each configuration (identified via the
    serialized initial campaign) is iterated only once per session and every test
    receives an independent deep copy that can be freely mutated.
    """
    key = (campaign.to_json(), n_iterations, batch_size)
    if key not in ongoing_campaign_cache:
        run_iterations(campaign, n_iterations, batch_size)
        ongoing_campaign_cache[key] = campaign
    return deepcopy(ongoing_campaign_cache[key])


@pytest.fixture(name="searchspace")
def fixture_searchspace(parameters, constraints):
    """Returns a searchspace."""
    return SearchSpace.from_product(parameters=parameters, constraints=constraints)


@pytest.fixture(name="twophase_meta_recommender")
def fixture_default_twophase_meta_recommender(recommender, initial_recommender):
    """The default ```TwoPhaseMetaRecommender```."""
    return TwoPhaseMetaRecommender(
        recommender=recommender, initial_recommender=initial_recommender
    )


@pytest.fixture(name="sequential_meta_recommender")
def fixture_default_sequential_meta_recommender():
    """The default ```SequentialMetaRecommender```."""
    return SequentialMetaRecommender(
        recommenders=[RandomRecommender(), BotorchRecommender()],
        mode="reuse_last",
    )


@pytest.fixture(name="streaming_sequential_meta_recommender")
def fixture_default_streaming_sequential_meta_recommender():
    """The default ```StreamingSequentialMetaRecommender```."""
    return StreamingSequentialMetaRecommender(
        recommenders=chain((RandomRecommender(),), hilberts_factory(BotorchRecommender))
    )


@pytest.fixture(name="acqf")
def fixture_default_acquisition_function(objective):
    """The default acquisition function to be used if not specified differently."""
    if isinstance(objective, ParetoObjective):
        return qLogNEHVI()
    else:
        return qLogEI()


@pytest.fixture(name="lengthscale_prior")
def fixture_default_lengthscale_prior():
    """The default lengthscale prior to be used if not specified differently."""
    return GammaPrior(3, 1)


@pytest.fixture(name="kernel")
def fixture_default_kernel(lengthscale_prior):
    """The default kernel to be used if not specified differently."""
    return MaternKernel(nu=5 / 2, lengthscale_prior=lengthscale_prior)


@pytest.fixture(name="surrogate_model")
def fixture_default_surrogate_model(request, kernel):
    """The default surrogate model to be used if not specified differently."""
    if hasattr(request, "param") and request.param == "onnx":
        return request.getfixturevalue("onnx_surrogate")
    return GaussianProcessSurrogate(kernel_or_factory=kernel)


@pytest.fixture(name="initial_recommender")
def fixture_initial_recommender():
    """The default initial recommender to be used if not specified differently."""
    return RandomRecommender()


@pytest.fixture(name="recommender")
def fixture_recommender(initial_recommender, surrogate_model, acqf):
    """The default recommender to be used if not specified differently."""
    return TwoPhaseMetaRecommender(
        initial_recommender=initial_recommender,
        recommender=BotorchRecommender(
            surrogate_model=surrogate_model,
            acquisition_function=acqf,
            **FAST_OPTIMIZATION_SETTINGS,
        ),
    )


@pytest.fixture(name="non_sequential_recommender")
def fixture_non_sequential_recommender(initial_recommender, surrogate_model, acqf):
    """A recommender for non-sequential optimization."""
    return TwoPhaseMetaRecommender(
        initial_recommender=initial_recommender,
        recommender=BotorchRecommender(
            surrogate_model=surrogate_model,
            acquisition_function=acqf,
            sequential_continuous=False,
            **FAST_OPTIMIZATION_SETTINGS,
        ),
    )


@pytest.fixture(name="meta_recommender")
def fixture_meta_recommender(
    request,
    twophase_meta_recommender,
    sequential_meta_recommender,
    streaming_sequential_meta_recommender,
):
    """Returns the requested recommender."""
    if not hasattr(request, "param") or (request.param == TwoPhaseMetaRecommender):
        return twophase_meta_recommender
    if request.param == SequentialMetaRecommender:
        return sequential_meta_recommender
    if request.param == StreamingSequentialMetaRecommender:
        return streaming_sequential_meta_recommender
    raise NotImplementedError("unknown recommender type")


@pytest.fixture(name="objective")
def fixture_default_objective(targets, objective_cls):
    """Provides example objectives via specified names."""
    if objective_cls is None:
        return None
    if objective_cls == SingleTargetObjective:
        if len(targets) != 1:
            raise IncompatibilityError(
                "You can only use single target objectives with one target but you "
                f"provided {len(targets)} targets."
            )
        return SingleTargetObjective(targets[0])
    if objective_cls == ParetoObjective:
        return ParetoObjective(targets)
    if objective_cls == DesirabilityObjective:
        return DesirabilityObjective(targets)
    raise NotImplementedError(f"Unknown objective class: '{objective_cls}'")


@pytest.fixture(name="config")
def fixture_default_config():
    """The default config to be used if not specified differently."""
    # TODO: Once `to_config` is implemented, generate the default config from the
    #   default campaign object instead of hardcoding it here. This avoids redundant
    #   code and automatically keeps them synced.
    cfg = """{
        "searchspace": {
            "constructor": "from_product",
            "parameters": [
                {
                    "type": "NumericalDiscreteParameter",
                    "name": "Temp_C",
                    "values": [10, 20, 30, 40]
                },
                {
                    "type": "NumericalDiscreteParameter",
                    "name": "Concentration",
                    "values": [0.2, 0.3, 1.4]
                },
                __fillin__
                {
                    "type": "CategoricalParameter",
                    "name": "Base",
                    "values": ["base1", "base2", "base3", "base4", "base5"]
                }
            ],
            "constraints": []
        },
        "objective": {
            "type": "SingleTargetObjective",
            "target": {
                "type": "NumericalTarget",
                "name": "Yield"
            }
        },
        "recommender": {
            "type": "TwoPhaseMetaRecommender",
            "initial_recommender": {
                "type": "RandomRecommender"
            },
            "recommender": {
                "type": "BotorchRecommender",
                "acquisition_function": "qEI"
            },
            "switch_after": 1
        }
    }
    """.replace(
        "__fillin__",
        """
                {
                "type": "SubstanceParameter",
                "name": "Solvent",
                "data": {"sol1":"C", "sol2":"CC", "sol3":"CCC"},
                "decorrelate": true,
                "encoding": "MORDRED"
            },"""
        if CHEM_INSTALLED
        else """
                {
                "type": "CategoricalParameter",
                "name": "Solvent",
                "values": ["sol1", "sol2", "sol3"],
                "encoding": "OHE"
            },""",
    )
    return cfg


@pytest.fixture(name="simplex_config")
def fixture_default_simplex_config():
    """The default simplex config to be used if not specified differently."""
    cfg = """{
        "searchspace": {
          "discrete": {
              "constructor": "from_simplex",
              "simplex_parameters": [
                {
                  "type": "NumericalDiscreteParameter",
                  "name": "simplex1",
                  "values": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
                },
                {
                  "type": "NumericalDiscreteParameter",
                  "name": "simplex2",
                  "values": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
                }
              ],
              "product_parameters": [
                {
                  "type": "CategoricalParameter",
                  "name": "Granularity",
                  "values": ["coarse", "medium", "fine"]
                }
              ],
              "max_sum": 1.0,
              "boundary_only": true
            }
        },
        "objective": {
          "type": "SingleTargetObjective",
          "target": {
              "type": "NumericalTarget",
              "name": "Yield"
            }
        }
    }"""

    return cfg


@pytest.fixture(name="onnx_str")
def fixture_default_onnx_str() -> bytes:
    """The default ONNX model string to be used if not specified differently."""
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    from sklearn.linear_model import BayesianRidge

    # Train sklearn model
    train_x = torch.arange(10).view(-1, 1)
    train_y = torch.arange(10)
    model = BayesianRidge()
    model.fit(train_x, train_y)

    # Convert to ONNX string
    input_dim = train_x.size(dim=1)
    onnx_input_name = "input"
    initial_types = [(onnx_input_name, FloatTensorType([None, input_dim]))]
    options = {type(model): {"return_std": True}}
    binary = convert_sklearn(
        model, initial_types=initial_types, options=options
    ).SerializeToString()

    return binary


@pytest.fixture(name="onnx_surrogate")
def fixture_default_onnx_surrogate(onnx_str) -> CustomONNXSurrogate:
    """The default ONNX model to be used if not specified differently."""
    return CustomONNXSurrogate(onnx_input_name="input", onnx_str=onnx_str)


# Reusables


@retry(
    stop=stop_after_attempt(5),
    retry=retry_any(
        retry_if_exception_type((ModelFittingError, _LinAlgError)),
        retry_if_exception_message(
            match=r".*Expected value argument.*to be within the support.*"
        ),
    ),
)
def run_iterations(
    campaign: Campaign, n_iterations: int, batch_size: int, add_noise: bool = True
) -> None:
    """Run a campaign for some fake iterations.

    This function attempts up to five executions if numerical errors were encountered.
    Each retry is done with a different seed to ensure numerical variance.

    Args:
        campaign: The campaign encapsulating the experiments.
        n_iterations: Number of iterations run.
        batch_size: Number of recommended points per iteration.
        add_noise: Flag whether measurement noise should be added every 2nd iteration.
    """
    with Settings(random_seed=int(time.time()), default_dataframe_backend="pandas"):
        for k in range(n_iterations):
            rec = campaign.recommend(batch_size=batch_size)

            rec = add_fake_measurements(rec, campaign.targets)
            if add_noise and (k % 2):
                rec = add_parameter_noise(rec, campaign.parameters, noise_level=0.02)

            campaign.add_measurements(rec)


def select_recommender(
    meta_recommender: MetaRecommender, training_size: int
) -> PureRecommender:
    """Select a recommender for a given training dataset size."""
    searchspace = Mock(spec=SearchSpace)
    df = pd.DataFrame(index=range(training_size))
    return meta_recommender.select_recommender(
        batch_size=1, searchspace=searchspace, measurements=df
    )


# ── Torch dtype ──────────────────────────────────────────────────────────────


@pytest.fixture(
    name="torch_dtype",
    params=[
        pytest.param(False, id="float64"),
        pytest.param(True, id="float32"),
    ],
)
def fixture_torch_dtype(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parametrize over torch float precisions."""
    monkeypatch.setattr(active_settings, "use_single_precision_torch", request.param)


# ── Backend constructors ──────────────────────────────────────────────────────

_AnyDataFrame: TypeAlias = pd.DataFrame | pl.DataFrame | nw.DataFrame
_AnySeries: TypeAlias = pd.Series | pl.Series | nw.Series


def _pandas_dataframe_constructor(data: dict) -> pd.DataFrame:
    return pd.DataFrame(data)


def _polars_dataframe_constructor(data: dict) -> pl.DataFrame:
    return pl.DataFrame(data)


def _narwhals_dataframe_constructor(data: dict) -> nw.DataFrame:
    return nw.from_native(pl.DataFrame(data), eager_only=True)


def _pandas_series_constructor(name: str, values: list) -> pd.Series:
    return pd.Series(values, name=name)


def _polars_series_constructor(name: str, values: list) -> pl.Series:
    return pl.Series(name, values)


def _narwhals_series_constructor(name: str, values: list) -> nw.Series:
    return nw.from_native(pl.Series(name, values), series_only=True)


@pytest.fixture(
    name="dataframe_constructor",
    params=[
        pytest.param(_pandas_dataframe_constructor, id="pandas"),
        pytest.param(_polars_dataframe_constructor, id="polars"),
        pytest.param(_narwhals_dataframe_constructor, id="narwhals"),
    ],
)
def fixture_dataframe_constructor(
    request: pytest.FixtureRequest,
) -> Callable[[dict], _AnyDataFrame]:
    """Parametrize over DataFrame backends."""
    return request.param


@pytest.fixture(
    name="series_constructor",
    params=[
        pytest.param(_pandas_series_constructor, id="pandas"),
        pytest.param(_polars_series_constructor, id="polars"),
        pytest.param(_narwhals_series_constructor, id="narwhals"),
    ],
)
def fixture_series_constructor(
    request: pytest.FixtureRequest,
) -> Callable[[str, list], _AnySeries]:
    """Parametrize over Series backends."""
    return request.param
