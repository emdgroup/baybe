"""Hypothesis strategies for constraints."""

from functools import partial

import hypothesis.strategies as st
from hypothesis import assume

from baybe.constraints.conditions import (
    _LOGIC_OPERATORS,
    _THRESHOLD_OPERATORS,
    _TOLERANCE_OPERATORS,
)
from baybe.constraints.continuous import (
    ContinuousLinearConstraint,
)
from baybe.constraints.discrete import (
    DiscreteBatchConstraint,
    DiscreteCardinalityConstraint,
    DiscreteDependenciesConstraint,
    DiscreteLinearConstraint,
    DiscretePermutationInvarianceConstraint,
    DiscreteProductConstraint,
    DiscreteRepetitionLimitConstraint,
    DiscreteSelectionConstraint,
)
from baybe.parameters.base import DiscreteParameter
from baybe.parameters.numerical import NumericalDiscreteParameter
from tests.hypothesis_strategies.basic import finite_floats, positive_finite_floats
from tests.hypothesis_strategies.conditions import (
    sub_selection_conditions,
    threshold_conditions,
)
from tests.hypothesis_strategies.parameters import (
    parameter_names as _parameter_names,
)

_nonzero_finite_floats = finite_floats().filter(lambda x: x != 0.0)
"""A strategy producing non-zero finite floats."""


@st.composite
def discrete_selection_constraints(
    draw: st.DrawFn, parameters: list[DiscreteParameter] | None = None
):
    """Generate :class:`baybe.constraints.discrete.DiscreteSelectionConstraint`."""
    if parameters is None:
        parameter_names = draw(st.lists(_parameter_names, unique=True, min_size=1))
        conditions = draw(
            st.lists(
                st.one_of(sub_selection_conditions(), threshold_conditions()),
                min_size=len(parameter_names),
                max_size=len(parameter_names),
            )
        )

    else:
        parameter_names = [p.name for p in parameters]

        # Threshold conditions only make sense for numerical parameters
        conditions = [
            draw(st.one_of(sub_selection_conditions(p.values), threshold_conditions()))
            if isinstance(p, NumericalDiscreteParameter)
            else draw(sub_selection_conditions(p.values))
            for p in parameters
        ]

    combiner = draw(st.sampled_from(list(_LOGIC_OPERATORS)))
    exclude = draw(st.booleans())
    return DiscreteSelectionConstraint(
        parameter_names, conditions, combiner, exclude=exclude
    )


@st.composite
def discrete_dependencies_constraints(
    draw: st.DrawFn,
    parameters: list[DiscreteParameter] | None = None,
    affected_parameter_names: list[list[str]] | None = None,
    exclude: bool | None = None,
):
    if parameters is None:
        # Draw random unique parameter names, disjoint from the affected ones
        # If affected parameters are given the list length must be respected
        affected = (
            {name for group in affected_parameter_names for name in group}
            if affected_parameter_names is not None
            else set()
        )
        parameter_names = draw(
            st.lists(
                _parameter_names.filter(lambda x: x not in affected),
                unique=True,
                min_size=1
                if affected_parameter_names is None
                else len(affected_parameter_names),
                max_size=None
                if affected_parameter_names is None
                else len(affected_parameter_names),
            )
        )

        conditions = draw(
            st.lists(
                st.one_of(sub_selection_conditions(), threshold_conditions()),
                min_size=len(parameter_names),
                max_size=len(parameter_names),
            )
        )
    else:
        parameter_names = [p.name for p in parameters]

        # Threshold conditions only make sense for numerical parameters
        conditions = [
            draw(st.one_of(sub_selection_conditions(p.values), threshold_conditions()))
            if isinstance(p, NumericalDiscreteParameter)
            else draw(sub_selection_conditions(p.values))
            for p in parameters
        ]

    if affected_parameter_names is None:
        # Draw a pool of distinct affected parameter names disjoint from the causing
        # parameters and split it evenly, so that no name appears in multiple groups
        affected_parameter_names = draw(
            st.lists(
                _parameter_names.filter(lambda x: x not in parameter_names),
                unique=True,
                min_size=len(parameter_names),
            )
        )
        affected_parameter_names = [
            affected_parameter_names[i :: len(parameter_names)]
            for i in range(len(parameter_names))
        ]
    else:
        # Affected and dependent parameters cannot overlap
        assert all(
            p not in affected_parameter_names[k] for k, p in enumerate(parameter_names)
        ), "Affected parameters cannot overlap with the parameters they depend on"

    if exclude is None:
        exclude = draw(st.booleans())
    return DiscreteDependenciesConstraint(
        parameter_names, conditions, affected_parameter_names, exclude=exclude
    )


@st.composite
def discrete_permutation_invariance_constraints(
    draw: st.DrawFn,
    parameters: list[DiscreteParameter] | None = None,
    dependencies: DiscreteDependenciesConstraint | None = None,
):
    if parameters is None:
        # Draw random unique parameter names
        parameter_names = draw(st.lists(_parameter_names, unique=True, min_size=1))
    else:
        parameter_names = [p.name for p in parameters]

    if dependencies is None:
        dependencies = draw(
            st.one_of(
                [
                    st.none(),
                    discrete_dependencies_constraints(
                        parameters=None,
                        affected_parameter_names=[[p] for p in parameter_names],
                        exclude=False,
                    ),
                ]
            )
        )

    exclude = draw(st.booleans())
    return DiscretePermutationInvarianceConstraint(
        parameter_names, dependencies, exclude=exclude
    )


@st.composite
def discrete_linear_constraints(
    draw: st.DrawFn,
    parameter_names: list[str] | None = None,
):
    """Generate :class:`baybe.constraints.discrete.DiscreteLinearConstraint`."""
    if parameter_names is None:
        params = draw(st.lists(_parameter_names, unique=True, min_size=1))
    else:
        assert len(parameter_names) > 0
        assert len(parameter_names) == len(set(parameter_names))
        params = parameter_names

    operator = draw(st.sampled_from(list(_THRESHOLD_OPERATORS.keys())))
    rhs = draw(finite_floats())
    exclude = draw(st.booleans())

    # Optionally add tolerance for tolerance-enabled operators
    tolerance = None
    if operator in _TOLERANCE_OPERATORS:
        tolerance = draw(st.one_of(st.none(), positive_finite_floats()))

    # Optionally add coefficients
    if draw(st.booleans()):
        coefficients = draw(st.tuples(*([_nonzero_finite_floats] * len(params))))
        return DiscreteLinearConstraint(
            params,
            operator,
            coefficients,
            rhs=rhs,
            tolerance=tolerance,
            exclude=exclude,
        )
    return DiscreteLinearConstraint(
        params, operator, rhs=rhs, tolerance=tolerance, exclude=exclude
    )


@st.composite
def discrete_product_constraints(
    draw: st.DrawFn,
    parameter_names: list[str] | None = None,
):
    """Generate :class:`baybe.constraints.discrete.DiscreteProductConstraint`."""
    if parameter_names is None:
        params = draw(st.lists(_parameter_names, unique=True, min_size=1))
    else:
        assert len(parameter_names) > 0
        assert len(parameter_names) == len(set(parameter_names))
        params = parameter_names

    operator = draw(st.sampled_from(list(_THRESHOLD_OPERATORS.keys())))
    rhs = draw(finite_floats())
    exclude = draw(st.booleans())

    # Optionally add tolerance for tolerance-enabled operators
    tolerance = None
    if operator in _TOLERANCE_OPERATORS:
        tolerance = draw(st.one_of(st.none(), positive_finite_floats()))

    return DiscreteProductConstraint(
        params, operator=operator, rhs=rhs, tolerance=tolerance, exclude=exclude
    )


@st.composite
def discrete_repetition_limit_constraints(
    draw: st.DrawFn, parameter_names: list[str] | None = None
):
    """Generate a :class:`~baybe.constraints.DiscreteRepetitionLimitConstraint`."""
    if parameter_names is None:
        params = draw(st.lists(_parameter_names, unique=True, min_size=2))
    else:
        assert len(parameter_names) >= 2
        params = parameter_names

    n_max = draw(st.integers(min_value=1, max_value=len(params) - 1))
    exclude = draw(st.booleans())
    return DiscreteRepetitionLimitConstraint(
        params, n_max_repetitions=n_max, exclude=exclude
    )


@st.composite
def discrete_cardinality_constraints(
    draw: st.DrawFn, parameter_names: list[str] | None = None
):
    """Generate a :class:`~baybe.constraints.DiscreteCardinalityConstraint`."""
    if parameter_names is None:
        params = draw(st.lists(_parameter_names, unique=True, min_size=2))
    else:
        assert len(parameter_names) >= 2
        params = parameter_names

    n = len(params)
    min_cardinality = draw(st.integers(min_value=0, max_value=n))
    max_cardinality = draw(st.integers(min_value=min_cardinality, max_value=n))
    assume(not (min_cardinality == 0 and max_cardinality == n))
    exclude = draw(st.booleans())
    return DiscreteCardinalityConstraint(
        params,
        min_cardinality=min_cardinality,
        max_cardinality=max_cardinality,
        exclude=exclude,
    )


@st.composite
def discrete_batch_constraints(
    draw: st.DrawFn, parameter_names: list[str] | None = None
):
    """Generate a :class:`~baybe.constraints.DiscreteBatchConstraint`."""
    if parameter_names is None:
        params = draw(st.lists(_parameter_names, unique=True, min_size=1, max_size=1))
    else:
        assert len(parameter_names) >= 1
        params = [draw(st.sampled_from(parameter_names))]
    return DiscreteBatchConstraint(params)


@st.composite
def continuous_linear_constraints(
    draw: st.DrawFn,
    operators: list[str] | None = None,
    parameter_names: list[str] | None = None,
):
    """Generate continuous linear constraints."""  # noqa:E501
    if parameter_names is None:
        parameter_names = draw(st.lists(_parameter_names, unique=True, min_size=1))
    else:
        assert len(parameter_names) > 0
        assert len(parameter_names) == len(set(parameter_names))

    coefficients = draw(st.tuples(*([_nonzero_finite_floats] * len(parameter_names))))
    rhs = draw(finite_floats())
    is_interpoint = draw(st.booleans())

    # Optionally add the operator
    operators = operators or ["=", ">=", "<="]
    operator = draw(st.sampled_from(operators))

    return ContinuousLinearConstraint(
        parameter_names, operator, coefficients, rhs, is_interpoint
    )


continuous_linear_equality_constraints = partial(
    continuous_linear_constraints, operators=["="]
)
"""Generate linear equality constraints."""

continuous_linear_inequality_constraints = partial(
    continuous_linear_constraints, operators=[">=", "<="]
)
"""Generate linear inequality constraints."""

constraints = st.one_of(
    [
        discrete_selection_constraints(),
        discrete_dependencies_constraints(),
        discrete_permutation_invariance_constraints(),
        discrete_linear_constraints(),
        discrete_product_constraints(),
        discrete_repetition_limit_constraints(),
        continuous_linear_equality_constraints(),
        continuous_linear_inequality_constraints(),
    ]
)
"""A strategy that generates constraints."""
