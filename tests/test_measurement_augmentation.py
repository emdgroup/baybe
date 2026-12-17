"""Tests for augmentation of measurements."""

import math
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from baybe.acquisition import qLogEI
from baybe.constraints import (
    DiscretePermutationInvarianceConstraint,
    ThresholdCondition,
)
from baybe.parameters import (
    CategoricalParameter,
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.recommenders import BotorchRecommender
from baybe.searchspace import SearchSpace
from baybe.symmetries import DependencySymmetry, MirrorSymmetry
from baybe.utils.dataframe import create_fake_input


@pytest.mark.parametrize("mirror_aug", [True, False], ids=["mirror", "nomirror"])
@pytest.mark.parametrize("perm_aug", [True, False], ids=["perm", "noperm"])
@pytest.mark.parametrize("dep_aug", [True, False], ids=["dep", "nodep"])
@pytest.mark.parametrize(
    "constraint_names", [["Constraint_11", "Constraint_7"]], ids=["c"]
)
@pytest.mark.parametrize(
    "parameter_names",
    [
        [
            "Solvent_1",
            "Solvent_2",
            "Solvent_3",
            "Fraction_1",
            "Fraction_2",
            "Fraction_3",
            "Num_disc_2",
        ]
    ],
    ids=["p"],
)
def test_measurement_augmentation(
    parameters,
    objective,
    constraints,
    dep_aug,
    perm_aug,
    mirror_aug,
):
    """Measurement augmentation is performed for present symmetries."""
    original_to_botorch = qLogEI.to_botorch
    called_args_list = []

    def spy(self, *args, **kwargs):
        called_args_list.append((args, kwargs))
        return original_to_botorch(self, *args, **kwargs)

    with patch.object(qLogEI, "to_botorch", side_effect=spy, autospec=True):
        # Basic setup
        c_perm = next(
            c
            for c in constraints
            if isinstance(c, DiscretePermutationInvarianceConstraint)
        )
        c_dep = c_perm.dependencies

        # Build the list of symmetries based on the parametrization
        symmetries = []
        if dep_aug:
            symmetries.extend(c_dep.to_symmetries())
        if perm_aug:
            symmetries.append(c_perm.to_symmetry())
        s_mirror = MirrorSymmetry("Num_disc_2")
        if mirror_aug:
            symmetries.append(s_mirror)

        searchspace = SearchSpace.from_product(parameters, constraints)
        recommender = BotorchRecommender(
            acquisition_function=qLogEI(),
            symmetries=symmetries,
        )

        # Perform call and watch measurements
        measurements = create_fake_input(parameters, objective.targets, 5)
        recommender.recommend(1, searchspace, objective, measurements)
        measurements_passed = called_args_list[0][0][3]  # take 4th arg from first call

        # Create expectation
        # We calculate how many degenerate points the augmentation should create:
        #  - n_dep: Product of the number of active values for all affected parameters
        #  - n_perm: Number of permutations possible
        #  - n_mirror: 2 if the row is not on the mirror point, else 1
        #  - If augmentation is turned off, the corresponding factor becomes 1
        # We expect a given row to produce n_perm * (n_dep^k) * n_mirror points, where
        # k is the number of "Fraction_*" parameters having the "causing" value 0.0. The
        # total number of expected points after augmentation is the sum over the
        # expectations for all rows.
        dep_affected = [p for p in parameters if p.name in c_dep.affected_parameters[0]]
        n_dep = math.prod(len(p.active_values) for p in dep_affected) if dep_aug else 1
        n_perm = (  # number of permutations
            math.prod(range(1, len(c_perm.parameters) + 1)) if perm_aug else 1
        )
        n_expected = 0
        for _, row in measurements.iterrows():
            n_mirror = (
                2 if (mirror_aug and row["Num_disc_2"] != s_mirror.mirror_point) else 1
            )
            k = row[list(c_dep.parameters)].eq(0).sum()
            n_expected += n_perm * np.pow(n_dep, k) * n_mirror

        # Check expectation
        if any([dep_aug, perm_aug, mirror_aug]):
            assert len(measurements_passed) == n_expected
        else:
            assert_frame_equal(measurements, measurements_passed)


@pytest.mark.parametrize("n_points", [2, 5])
@pytest.mark.parametrize("mixed", [True, False])
def test_continuous_dependency_augmentation(n_points, mixed):
    """Dependency augmentation with continuous affected parameters works correctly."""
    df = pd.DataFrame({"n1": [1, 0, 0.1], "cat1": ["a", "b", "a"], "c1": [1, 2, 3]})
    ps = [
        NumericalDiscreteParameter("n1", (0, 0.5, 1.0)),
        CategoricalParameter("cat1", ("a", "b", "c")),
        NumericalContinuousParameter("c1", (0, 10)),
    ]

    # Model "Affected parameters only matter if n1 is > 0.2"
    s = DependencySymmetry(
        "n1",
        condition=ThresholdCondition(0.2, ">"),
        affected_parameter_names=("cat1", "c1") if mixed else ("c1",),
        n_discretization_points=n_points,
    )
    searchspace = SearchSpace.from_product(ps)
    dfa = s.augment_measurements(df, searchspace)

    # Calculate expectation. The first row is not affected and contributes one point.
    # The other two rows are degenerate (the last one off the value grid) and each
    # contribute `n_points` values for c1 and 3 values for cat1 (if part of the
    # symmetry).
    n_expected = 1 + 2 * n_points * (3 if mixed else 1)

    assert len(dfa) == n_expected
