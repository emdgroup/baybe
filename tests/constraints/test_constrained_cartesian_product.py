"""Tests comparing optimized vs unoptimized constrained product construction."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from itertools import product

import narwhals.stable.v2 as nw
import numpy as np
import pytest
from narwhals.testing import assert_frame_equal as assert_nw_frame_equal

from baybe.constraints import (
    DiscreteCardinalityConstraint,
    DiscreteDependenciesConstraint,
    DiscreteLinearConstraint,
    DiscretePermutationInvarianceConstraint,
    DiscreteRepetitionLimitConstraint,
    DiscreteSelectionConstraint,
    SubSelectionCondition,
    ThresholdCondition,
)
from baybe.constraints.base import DiscreteConstraint
from baybe.parameters import CategoricalParameter, NumericalDiscreteParameter
from baybe.parameters.base import DiscreteParameter
from baybe.searchspace.utils import (
    _apply_evaluable_filters,
    _make_filtered_cartesian_product,
)
from baybe.settings import Settings
from tests.constraints.utils import requires_fulltest

pytestmark = requires_fulltest


def _no_constraints_scenario() -> tuple[
    Sequence[DiscreteParameter], Sequence[DiscreteConstraint]
]:
    params = [
        CategoricalParameter(name="A", values=["a1", "a2"]),
        CategoricalParameter(name="B", values=["b1", "b2", "b3"]),
    ]
    return params, []


def _no_label_duplicates_scenario() -> tuple[
    Sequence[DiscreteParameter], Sequence[DiscreteConstraint]
]:
    values = ["x", "y", "z", "w"]
    params = [CategoricalParameter(name=f"P{i}", values=values) for i in range(4)]
    constraints = [
        DiscreteRepetitionLimitConstraint(
            parameters=[p.name for p in params], n_max_repetitions=1
        )
    ]
    return params, constraints


def _linked_parameters_scenario() -> tuple[
    Sequence[DiscreteParameter], Sequence[DiscreteConstraint]
]:
    values = ["a", "b", "c"]
    params = [CategoricalParameter(name=f"P{i}", values=values) for i in range(3)]
    constraints = [
        DiscreteRepetitionLimitConstraint(
            parameters=[p.name for p in params],
            n_max_repetitions=len(params) - 1,
            exclude=True,
        )
    ]
    return params, constraints


def _repetition_limit_scenario(
    n_max: int,
    exclude: bool,
) -> tuple[Sequence[DiscreteParameter], Sequence[DiscreteConstraint]]:
    values = ["a", "b", "c", "d"]
    params = [CategoricalParameter(name=f"P{i}", values=values) for i in range(4)]
    constraints = [
        DiscreteRepetitionLimitConstraint(
            parameters=[p.name for p in params],
            n_max_repetitions=n_max,
            exclude=exclude,
        )
    ]
    return params, constraints


def _filtering_scenario(
    combiner: str, exclude: bool
) -> tuple[Sequence[DiscreteParameter], Sequence[DiscreteConstraint]]:
    params = [
        CategoricalParameter(name="A", values=["a1", "a2", "a3"]),
        CategoricalParameter(name="B", values=["b1", "b2", "b3"]),
        CategoricalParameter(name="C", values=["c1", "c2", "c3"]),
    ]
    constraints = [
        DiscreteSelectionConstraint(
            parameters=["A", "B"],
            conditions=[
                SubSelectionCondition(selection=["a1"]),
                SubSelectionCondition(selection=["b1"]),
            ],
            combiner=combiner,
            exclude=exclude,
        )
    ]
    return params, constraints


def _cardinality_scenario() -> tuple[
    Sequence[DiscreteParameter], Sequence[DiscreteConstraint]
]:
    params = [
        NumericalDiscreteParameter(name=f"P{i}", values=[0.0, 1.0, 2.0])
        for i in range(4)
    ]
    constraints = [
        DiscreteCardinalityConstraint(
            parameters=[p.name for p in params],
            min_cardinality=1,
            max_cardinality=2,
        )
    ]
    return params, constraints


def _sum_scenario() -> tuple[Sequence[DiscreteParameter], Sequence[DiscreteConstraint]]:
    params = [
        NumericalDiscreteParameter(name=f"P{i}", values=[0.0, 25.0, 50.0, 75.0, 100.0])
        for i in range(3)
    ]
    constraints = [
        DiscreteLinearConstraint(
            parameters=[p.name for p in params],
            operator="=",
            rhs=100,
            tolerance=0.1,
        )
    ]
    return params, constraints


def _dependencies_scenario() -> tuple[
    Sequence[DiscreteParameter], Sequence[DiscreteConstraint]
]:
    params = [
        CategoricalParameter(name="Switch", values=["on", "off"]),
        CategoricalParameter(name="Label", values=["a", "b", "c"]),
        NumericalDiscreteParameter(name="Amount", values=[1.0, 2.0, 3.0]),
    ]
    constraints = [
        DiscreteDependenciesConstraint(
            parameters=["Switch"],
            conditions=[SubSelectionCondition(selection=["on"])],
            affected_parameters=[["Label"]],
        )
    ]
    return params, constraints


def _permutation_invariance_scenario() -> tuple[
    Sequence[DiscreteParameter], Sequence[DiscreteConstraint]
]:
    values = ["a", "b", "c", "d"]
    params = [CategoricalParameter(name=f"P{i}", values=values) for i in range(3)]
    constraints = [
        DiscretePermutationInvarianceConstraint(parameters=[p.name for p in params])
    ]
    return params, constraints


def _permutation_invariance_with_dependencies_scenario() -> tuple[
    Sequence[DiscreteParameter], Sequence[DiscreteConstraint]
]:
    solvents = ["water", "ethanol", "methanol", "acetone"]
    labels = [
        CategoricalParameter(name=f"Slot{i}_Label", values=solvents) for i in range(3)
    ]
    amounts = [
        NumericalDiscreteParameter(
            name=f"Slot{i}_Amount", values=list(np.linspace(0, 100, 5))
        )
        for i in range(3)
    ]
    params = labels + amounts
    label_names = [lbl.name for lbl in labels]
    amount_names = [amt.name for amt in amounts]

    constraints = [
        DiscretePermutationInvarianceConstraint(
            parameters=label_names,
            dependencies=DiscreteDependenciesConstraint(
                parameters=amount_names,
                conditions=[
                    ThresholdCondition(threshold=0.0, operator=">"),
                    ThresholdCondition(threshold=0.0, operator=">"),
                    ThresholdCondition(threshold=0.0, operator=">"),
                ],
                affected_parameters=[[n] for n in label_names],
            ),
        ),
        DiscreteLinearConstraint(
            parameters=amount_names,
            operator="=",
            rhs=100,
            tolerance=0.1,
        ),
        DiscreteRepetitionLimitConstraint(parameters=label_names, n_max_repetitions=1),
    ]
    return params, constraints


def test_incremental_filter_rejects_unevaluable_complete_constraint(monkeypatch):
    """Raise if a constraint cannot evaluate despite all its columns being present."""
    constraint = DiscreteLinearConstraint(["a", "b"], operator="<=", rhs=100)
    monkeypatch.setattr(
        DiscreteLinearConstraint,
        "_can_evaluate",
        lambda self, available: False,
    )
    frame = nw.from_dicts([{"a": 1, "b": 2}], backend=nw.Implementation.POLARS).lazy()

    with pytest.raises(RuntimeError, match="all required columns are available"):
        _apply_evaluable_filters(frame, [constraint])


def _mixed_scenario() -> tuple[
    Sequence[DiscreteParameter], Sequence[DiscreteConstraint]
]:
    params = [
        CategoricalParameter(name="Cat1", values=["a", "b", "c"]),
        CategoricalParameter(name="Cat2", values=["a", "b", "c"]),
        CategoricalParameter(name="Cat3", values=["a", "b", "c"]),
        NumericalDiscreteParameter(name="Num1", values=[0.0, 50.0, 100.0]),
        NumericalDiscreteParameter(name="Num2", values=[0.0, 50.0, 100.0]),
    ]
    constraints = [
        DiscreteRepetitionLimitConstraint(
            parameters=["Cat1", "Cat2", "Cat3"], n_max_repetitions=1
        ),
        DiscreteLinearConstraint(
            parameters=["Num1", "Num2"],
            operator="<=",
            rhs=100,
        ),
    ]
    return params, constraints


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(_no_constraints_scenario, id="no_constraints"),
        pytest.param(_no_label_duplicates_scenario, id="no_label_duplicates"),
        pytest.param(_linked_parameters_scenario, id="linked_parameters"),
        pytest.param(partial(_filtering_scenario, "OR", False), id="filtering_or_keep"),
        pytest.param(
            partial(_filtering_scenario, "OR", True), id="filtering_or_exclude"
        ),
        pytest.param(
            partial(_filtering_scenario, "AND", False), id="filtering_and_keep"
        ),
        pytest.param(
            partial(_filtering_scenario, "AND", True), id="filtering_and_exclude"
        ),
        pytest.param(
            partial(_filtering_scenario, "XOR", False), id="filtering_xor_keep"
        ),
        pytest.param(
            partial(_filtering_scenario, "XOR", True), id="filtering_xor_exclude"
        ),
        pytest.param(_cardinality_scenario, id="cardinality"),
        pytest.param(_sum_scenario, id="sum"),
        pytest.param(_dependencies_scenario, id="dependencies"),
        pytest.param(
            _permutation_invariance_with_dependencies_scenario,
            id="permutation_invariance_with_deps",
        ),
        pytest.param(_mixed_scenario, id="mixed"),
        pytest.param(
            partial(_repetition_limit_scenario, 1, True),
            id="repetition_limit_exclude",
        ),
        pytest.param(
            partial(_repetition_limit_scenario, 2, False),
            id="repetition_limit_keep",
        ),
        pytest.param(
            partial(_repetition_limit_scenario, 2, True),
            id="repetition_limit_exclude_general",
        ),
    ],
)
@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_constrained_cartesian_product(scenario, backend):
    """Compare incremental construction against the full-product reference."""
    parameters, constraints = scenario()

    with Settings(default_dataframe_backend=backend):
        df_reference = nw.from_native(
            _make_filtered_cartesian_product(parameters, constraints, incremental=False)
        )
        df_result = nw.from_native(
            _make_filtered_cartesian_product(parameters, constraints, incremental=True)
        )
        assert (
            df_reference.implementation
            == df_result.implementation
            == nw.Implementation(backend)
        )

    assert_nw_frame_equal(df_result, df_reference, check_row_order=False)


@pytest.mark.parametrize("incremental", [False, True], ids=["full", "incremental"])
# TODO: The constraint currently groups by value sets, ignoring multiplicities: (a, a,
# b) and (a, b, b) are treated as equivalent even though they are not permutations. The
# parametrization is only temporary to show the functioning and non-functioning part of
# the constraint. Once fixed, remove it and compare sorted tuples only.
@pytest.mark.parametrize(
    "make_key",
    [
        pytest.param(frozenset, id="legacy-value-sets"),
        pytest.param(
            lambda row: tuple(sorted(row)),
            id="permutations",
            marks=pytest.mark.xfail(
                raises=AssertionError,
                reason="Legacy permutation filtering ignores value multiplicities.",
                strict=True,
            ),
        ),
    ],
)
def test_constrained_cartesian_product_permutation_invariance(
    backend, incremental, make_key
):
    """Retain one valid representative per group in the Cartesian product."""
    # TODO: Cross-join row order can differ between construction paths, and the
    # constraint keeps the first representative, so the resulting rows need not be
    # identical. Because our representatives do not represent the equivalency class in a
    # deterministic way, this currently prevents a direct comparison of full and
    # incremental results. Hence, we cannot run this test as a parametrization of
    # `test_constrained_cartesian_product`. Once representatives are deterministic, move
    # this scenario back into parametrization.
    parameters, constraints = _permutation_invariance_scenario()
    expected = {
        make_key(row) for row in product(*(p.active_values for p in parameters))
    }

    with Settings(default_dataframe_backend=backend):
        result = _make_filtered_cartesian_product(
            parameters, constraints, incremental=incremental
        ).collect()

    rows = result.rows()
    assert all(
        all(value in p.active_values for p, value in zip(parameters, row, strict=True))
        for row in rows
    )
    classes = [make_key(row) for row in rows]
    assert len(classes) == len(expected)
    assert set(classes) == expected
