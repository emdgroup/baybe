"""Tests for the searchspace module."""

from collections.abc import Iterable
from contextlib import nullcontext
from itertools import islice, product

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest
from attrs import evolve
from exceptiongroup import ExceptionGroup
from pytest import param

from baybe.constraints import (
    ContinuousCardinalityConstraint,
    ContinuousLinearConstraint,
    DiscreteBatchConstraint,
    DiscreteLinearConstraint,
    DiscretePermutationInvarianceConstraint,
    DiscreteSelectionConstraint,
    ThresholdCondition,
)
from baybe.constraints.base import DiscreteConstraint
from baybe.exceptions import (
    DataFrameBackendError,
    EmptySearchSpaceError,
    IncompatibilityError,
    InputDataTypeWarning,
)
from baybe.parameters import (
    CategoricalEncoding,
    CategoricalParameter,
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
    TaskParameter,
)
from baybe.searchspace import (
    SearchSpace,
    SearchSpaceType,
    SubspaceContinuous,
    SubspaceDiscrete,
)
from baybe.searchspace.utils import _make_filtered_cartesian_product
from baybe.settings import Settings
from baybe.utils.basic import is_all_instance


def test_empty_parameters():
    """Creation of a search space with no parameters raises an exception."""
    with pytest.raises(EmptySearchSpaceError):
        SearchSpace()


def test_bounds_order():
    """Asserts that the bounds are created in the correct order.

    The correct order is discrete parameters first, continuous next.
    """
    parameters = [
        NumericalDiscreteParameter(name="A_disc", values=[1.0, 2.0, 3.0]),
        NumericalContinuousParameter(name="A_cont", bounds=(4.0, 6.0)),
        NumericalDiscreteParameter(name="B_disc", values=[7.0, 8.0, 9.0]),
        NumericalContinuousParameter(name="B_cont", bounds=(10.0, 12.0)),
    ]
    searchspace = SearchSpace.from_product(parameters=parameters)
    expected = np.array([[1.0, 7.0, 4.0, 10.0], [3.0, 9.0, 6.0, 12.0]])
    assert np.array_equal(
        searchspace.comp_rep_bounds.to_numpy(),
        expected,
    )


def test_empty_parameter_bounds():
    """Asserts that bounds can be evaluated for empty search spaces."""
    searchspace_discrete = SubspaceDiscrete.empty()
    searchspace_continuous = SubspaceContinuous.empty()
    for bounds in [
        searchspace_discrete.comp_rep_bounds,
        searchspace_continuous.comp_rep_bounds,
    ]:
        assert nw.from_native(bounds, eager_only=True).is_empty()


@pytest.mark.parametrize(
    "dataframe_factory", [pd.DataFrame, pl.DataFrame], ids=["pandas", "polars"]
)
@pytest.mark.parametrize(
    "subspace",
    [
        pytest.param(
            SubspaceContinuous.from_parameter(
                NumericalContinuousParameter("x", (0, 1))
            ),
            id="continuous-missing",
        ),
        pytest.param(SubspaceContinuous.empty(), id="continuous-empty"),
        pytest.param(
            SubspaceDiscrete.from_parameter(NumericalDiscreteParameter("x", (0, 1))),
            id="discrete-missing",
        ),
        pytest.param(SubspaceDiscrete.empty(), id="discrete-empty"),
    ],
)
def test_subspace_transform_without_matching_columns(dataframe_factory, subspace):
    """Preserve rows when no parameter columns are transformed."""
    df = dataframe_factory({"other": [1, 2]})
    if isinstance(df, pd.DataFrame):
        df.index = [10, 20]

    result = subspace.transform(df, allow_missing=True, allow_extra=True)

    assert isinstance(result, dataframe_factory)
    assert result.shape == (2, 0)
    if isinstance(result, pd.DataFrame):
        pd.testing.assert_index_equal(result.index, df.index)


def test_from_product_rejects_unclassified_discrete_constraints() -> None:
    """Reject discrete constraints that are neither filtering nor batch constraints."""

    class UnclassifiedDiscreteConstraint(DiscreteConstraint):
        """Represent a future discrete constraint category."""

    with pytest.raises(TypeError, match=(r"type 'UnclassifiedDiscreteConstraint'\.")):
        SubspaceDiscrete.from_product(
            parameters=[NumericalDiscreteParameter("p", values=(1.0, 2.0))],
            constraints=[UnclassifiedDiscreteConstraint(parameters=("p",))],
        )


@pytest.fixture(name="subset_subspace")
def fixture_subset_subspace():
    """A discrete subspace with subsets."""
    parameters = [
        NumericalDiscreteParameter("d0", values=(0.0, 0.5, 1.0)),
        NumericalDiscreteParameter("d1", values=(10.0, 20.0)),
        NumericalDiscreteParameter("d2", values=(100.0, 200.0)),
    ]
    constraints = [
        DiscreteBatchConstraint(parameters=["d0"]),
        DiscreteBatchConstraint(parameters=["d1"]),
    ]
    return SubspaceDiscrete.from_product(parameters, constraints)


def _subset_signatures(subsets: Iterable[SubspaceDiscrete]) -> list[tuple[float, ...]]:
    """Extract the constrained parameter values identifying each subset."""
    signatures = []
    for subspace in subsets:
        rows = subspace._make_subset_keys().collect().rows()
        assert len(rows) == 1
        signatures.append(tuple(float(value) for value in rows[0]))
    return signatures


def test_iter_subsets_ordered(subset_subspace):
    """Ordered iteration yields all subsets in deterministic order."""
    signatures = _subset_signatures(subset_subspace.iter_subsets(mode="ordered"))

    assert signatures == list(product((0.0, 0.5, 1.0), (10.0, 20.0)))


def test_iter_subsets_shuffled(subset_subspace):
    """Shuffled iteration yields each subset exactly once."""
    ordered = _subset_signatures(subset_subspace.iter_subsets(mode="ordered"))
    shuffled = _subset_signatures(subset_subspace.iter_subsets(mode="shuffled"))

    assert len(shuffled) == len(ordered)
    assert set(shuffled) == set(ordered)


def test_iter_subsets_with_replacement(subset_subspace):
    """With-replacement iteration produces valid draws indefinitely."""
    signatures = _subset_signatures(
        islice(subset_subspace.iter_subsets(mode="with_replacement"), 10)
    )

    assert len(signatures) == 10
    assert set(signatures) <= set(product((0.0, 0.5, 1.0), (10.0, 20.0)))


_DISCRETE_SUBSETS = [frozenset({0.0}), frozenset({1.0})]
_CONTINUOUS_SUBSETS = [
    frozenset({"c0"}),
    frozenset({"c1"}),
    frozenset({"c0", "c1"}),
]
_BATCH_CONSTRAINT = DiscreteBatchConstraint(["d"])
_CARDINALITY_CONSTRAINT = ContinuousCardinalityConstraint(
    ["c0", "c1"], max_cardinality=1
)


@pytest.mark.parametrize(
    ("constraints", "candidate_limit", "expected", "n_subsets"),
    [
        pytest.param(
            [_BATCH_CONSTRAINT, _CARDINALITY_CONSTRAINT],
            2,
            list(product(_DISCRETE_SUBSETS, _CONTINUOUS_SUBSETS)),
            6,
            id="both-filtered",
        ),
        pytest.param(
            [_BATCH_CONSTRAINT],
            2,
            list(product(_DISCRETE_SUBSETS, [frozenset()])),
            2,
            id="discrete-filtered",
        ),
        pytest.param(
            [_CARDINALITY_CONSTRAINT],
            2,
            list(product([frozenset({0.0, 1.0})], _CONTINUOUS_SUBSETS)),
            3,
            id="continuous-filtered",
        ),
        pytest.param([], 2, [], 0, id="neither-filtered"),
        pytest.param(
            [_BATCH_CONSTRAINT, _CARDINALITY_CONSTRAINT], 0, [], 0, id="both-empty"
        ),
        pytest.param([_BATCH_CONSTRAINT], 0, [], 0, id="discrete-empty"),
        pytest.param([_CARDINALITY_CONSTRAINT], 0, [], 3, id="continuous-empty"),
        pytest.param([], 0, [], 0, id="neither-empty"),
    ],
)
def test_iter_subset_pairs(constraints, candidate_limit, expected, n_subsets):
    """Hybrid iteration visits the expected pairs of effective subsets."""
    searchspace = SearchSpace.from_product(
        [
            NumericalDiscreteParameter("d", (0, 1, 2)),
            NumericalContinuousParameter("c0", (0, 1)),
            NumericalContinuousParameter("c1", (0, 1)),
        ],
        constraints,
    )
    searchspace = evolve(
        searchspace, discrete=searchspace.discrete.filter(nw.col("d") < candidate_limit)
    )
    assert searchspace.n_subsets == n_subsets

    def signatures(pairs):
        return [
            (
                frozenset(subspace._get_candidates_nw().collect()["d"].to_list()),
                inactive,
            )
            for subspace, inactive in pairs
        ]

    # Ordered iteration visits every pair exactly once in deterministic order
    actual = signatures(searchspace._iter_subset_pairs(mode="ordered"))
    assert actual == expected

    # Shuffled iteration visits every pair exactly once
    actual = signatures(searchspace._iter_subset_pairs(mode="shuffled"))
    assert len(actual) == len(expected)
    assert set(actual) == set(expected)

    # With-replacement iteration produces valid draws indefinitely
    actual = signatures(
        islice(searchspace._iter_subset_pairs(mode="with_replacement"), 12)
    )
    assert len(actual) == (12 if expected else 0)
    assert set(actual) <= set(expected)


@pytest.mark.parametrize(
    "backend",
    [nw.Implementation.PANDAS, nw.Implementation.POLARS],
    ids=["pandas", "polars"],
)
def test_discrete_searchspace_creation_from_dataframe(backend):
    """A purely discrete search space is created from an example dataframe."""
    num_specified = NumericalDiscreteParameter(name="num_specified", values=[1, 2, 3])
    num_unspecified = NumericalDiscreteParameter(
        name="num_unspecified", values=[4, 5, 6]
    )
    cat_specified = CategoricalParameter(name="cat_specified", values=["a", "b", "c"])
    cat_unspecified = CategoricalParameter(
        name="cat_unspecified", values=["d", "e", "f"]
    )
    bool_specified = CategoricalParameter(name="flag_specified", values=[False, True])
    bool_unspecified = CategoricalParameter(
        name="flag_unspecified", values=[False, True], encoding=CategoricalEncoding.INT
    )

    all_params = (
        cat_specified,
        cat_unspecified,
        bool_specified,
        bool_unspecified,
        num_specified,
        num_unspecified,
    )

    df = nw.from_dict(
        {
            "cat_specified": ["a", "b", "c"],
            "cat_unspecified": ["d", "e", "f"],
            "flag_specified": [False, True, False],
            "flag_unspecified": [False, True, False],
            "num_specified": [1, 2, 3],
            "num_unspecified": [4, 5, 6],
        },
        backend=backend,
    ).to_native()
    searchspace = SearchSpace(
        SubspaceDiscrete.from_dataframe(
            df, parameters=[num_specified, cat_specified, bool_specified]
        )
    )

    assert searchspace.type == SearchSpaceType.DISCRETE
    assert searchspace.parameters == all_params
    candidates = searchspace.discrete._get_candidates_nw().collect()
    assert candidates.implementation == backend
    assert candidates.rows(named=True) == nw.from_native(df).rows(named=True)


def test_discrete_from_dataframe_dtype_consistency():
    """Inconsistent but valid dtypes are correctly converted."""
    df = pd.DataFrame(
        {
            "A": [1, 2, 3],
            "B": ["x", "y", "z"],
            "C": [int(1), 2.2, True],  # Valid but inconsistent dtypes
        }
    )
    with pytest.warns(InputDataTypeWarning, match=r"unexpected data types: \['C'\]"):
        subspace = SubspaceDiscrete.from_dataframe(df)

    assert isinstance(
        next(p for p in subspace.parameters if p.name == "C"),
        NumericalDiscreteParameter,
    )
    assert pd.api.types.is_float_dtype(subspace.get_candidates()["C"])


def test_invalid_simplex_creating_with_overlapping_parameters():
    """Creating a simplex searchspace with overlapping simplex and product parameters
    raises an error."""  # noqa
    parameters = [NumericalDiscreteParameter(name="x_1", values=(0, 1, 2))]

    with pytest.raises(
        ValueError,
        match="'simplex_parameters' and 'product_parameters' must be disjoint",
    ):
        SearchSpace(
            SubspaceDiscrete.from_simplex(
                max_sum=1.0,
                simplex_parameters=parameters,
                product_parameters=parameters,
            )
        )


@Settings(default_dataframe_backend="pandas")
@pytest.mark.parametrize(
    ("simplex_parameters", "expected_len"),
    [
        pytest.param([], 3, id="zero_simplex"),
        pytest.param(
            [NumericalDiscreteParameter("x", values=[0.0, 0.5, 1.0, 1.5, 2.0])],
            9,
            id="one_simplex",
        ),
    ],
)
def test_from_simplex_with_degenerate_parameter_count(simplex_parameters, expected_len):
    """Calling from_simplex with less than 2 simplex parameters emits a warning."""
    product_parameters = [CategoricalParameter(name="C", values=["a", "b", "c"])]

    with pytest.warns(UserWarning, match="less than 2 simplex parameters"):
        subspace = SubspaceDiscrete.from_simplex(
            max_sum=1.0,
            simplex_parameters=simplex_parameters,
            product_parameters=product_parameters,
        )

    candidates = subspace.get_candidates()
    assert len(candidates) == expected_len

    if simplex_parameters:
        simplex_cols = [p.name for p in simplex_parameters]
        assert all(candidates[simplex_cols].sum(axis=1) <= 1.0)


@pytest.mark.parametrize(
    "backend",
    [nw.Implementation.PANDAS, nw.Implementation.POLARS],
    ids=["pandas", "polars"],
)
@pytest.mark.parametrize("single_precision", [False, True], ids=["float64", "float32"])
def test_from_simplex_uses_only_active_values(backend, single_precision):
    """Simplex construction is restricted to the exact active parameter values."""
    simplex_parameters = [
        NumericalDiscreteParameter("x", values=(0.1, 0.2, 0.3)),
        NumericalDiscreteParameter("y", values=(0.1, 0.2, 0.3)),
    ]
    product_parameters = [
        CategoricalParameter("C", values=("a", "b", "c"), active_values=("a", "b")),
        NumericalDiscreteParameter("z", values=(0.1, 0.25)),
    ]

    with Settings(
        default_dataframe_backend=backend,
        use_single_precision_numpy=single_precision,
        use_single_precision_dataframes=single_precision,
    ):
        subspace = SubspaceDiscrete.from_simplex(
            max_sum=0.4,
            simplex_parameters=simplex_parameters,
            product_parameters=product_parameters,
        )
        candidates = nw.from_native(subspace.get_candidates(), eager_only=False)
        if isinstance(candidates, nw.LazyFrame):
            candidates = candidates.collect()

        for parameter in [*simplex_parameters, *product_parameters]:
            column = candidates[parameter.name]
            assert set(column.to_list()) <= set(parameter.active_values)
            if parameter.is_numerical:
                expected = np.asarray(parameter.active_values).dtype
                assert column.to_numpy().dtype == expected


def test_cartesian_product_rejects_lazy_initial_backend_conversion():
    """Reject lazy initial frames that would need cross-backend conversion."""
    parameters = [CategoricalParameter(name="letter", values=["a", "b"])]
    initial_df = nw.from_dict({"initial": [0, 1]}, backend="pandas").lazy()

    with pytest.raises(
        DataFrameBackendError,
        match="backend of a lazy initial dataframe is not supported.*collecting it",
    ):
        _make_filtered_cartesian_product(
            parameters,
            [],
            initial_df=initial_df,
            backend=nw.Implementation.POLARS,
        )


@pytest.mark.parametrize(
    "dataframe_factory", [pd.DataFrame, pl.DataFrame], ids=["pandas", "polars"]
)
def test_continuous_searchspace_creation_from_bounds(dataframe_factory):
    """A purely continuous search space is created from example bounds."""
    parameters = (
        NumericalContinuousParameter("param1", (0, 1)),
        NumericalContinuousParameter("param2", (-1, 1)),
    )
    bounds = dataframe_factory({p.name: p.bounds.to_tuple() for p in parameters})
    searchspace = SearchSpace(continuous=SubspaceContinuous.from_bounds(bounds))

    assert searchspace.type == SearchSpaceType.CONTINUOUS
    assert searchspace.parameters == parameters


@pytest.mark.parametrize(
    "dataframe_factory", [pd.DataFrame, pl.DataFrame], ids=["pandas", "polars"]
)
@pytest.mark.parametrize(
    ("values", "message"),
    [
        pytest.param([0], "two rows", id="row-count"),
        pytest.param(["a", "b"], "numeric", id="non-numeric"),
        pytest.param([1, 0], "ordered", id="reversed"),
        pytest.param([None, 1.0], "ordered", id="null"),
        pytest.param([float("nan"), 1.0], "ordered", id="nan"),
    ],
)
def test_continuous_searchspace_creation_from_invalid_bounds(
    dataframe_factory, values, message
):
    """Passing invalid bounds raises a corresponding error."""
    with pytest.raises(ValueError, match=message):
        SubspaceContinuous.from_bounds(dataframe_factory({"x": values}))


@pytest.mark.parametrize(
    "dataframe_factory", [pd.DataFrame, pl.DataFrame], ids=["pandas", "polars"]
)
@pytest.mark.parametrize("use_parameter", [False, True], ids=["inferred", "specified"])
def test_hyperrectangle_searchspace_creation(dataframe_factory, use_parameter):
    """A purely continuous search space is created that spans a certain set of points.

    As the name suggests, this searchspace is hyperrectangle- shaped
    """
    points = dataframe_factory(
        {
            "param1": [0, 1, 2],
            "param2": [-1, 0, 1],
        }
    )
    specified = NumericalContinuousParameter("param1", (-1, 3))
    searchspace = SearchSpace(
        continuous=SubspaceContinuous.from_dataframe(
            points, parameters=[specified] if use_parameter else None
        )
    )

    parameters = (
        specified if use_parameter else NumericalContinuousParameter("param1", (0, 2)),
        NumericalContinuousParameter("param2", (-1, 1)),
    )

    assert searchspace.type == SearchSpaceType.CONTINUOUS
    assert searchspace.parameters == parameters


@pytest.mark.parametrize(
    ("space", "names", "error", "match"),
    [
        param("full", ("x_cont", "x"), None, None, id="full_input_order"),
        param("discrete", ("x_disc", "x"), None, None, id="discrete_input_order"),
        param("continuous", ("x_cont",), None, None, id="continuous"),
        param("full", "x", ValueError, "not a string", id="full_string"),
        param("discrete", "x", ValueError, "not a string", id="discrete_string"),
        param(
            "full", ("unknown",), ValueError, "no parameters named", id="full_unknown"
        ),
        param(
            "discrete",
            ("x_cont",),
            ValueError,
            "no parameters named",
            id="discrete_unknown",
        ),
    ],
)
def test_get_parameters_by_name(space, names, error, match):
    """Parameters are returned in input order, invalid names are rejected."""
    searchspace = SearchSpace.from_product(
        [
            NumericalDiscreteParameter("x", (1, 2)),
            NumericalDiscreteParameter("x_disc", (1, 2)),
            NumericalContinuousParameter("x_cont", (0, 1)),
        ]
    )
    space = searchspace if space == "full" else getattr(searchspace, space)
    with pytest.raises(error, match=match) if error else nullcontext():
        assert tuple(p.name for p in space.get_parameters_by_name(names)) == names


def test_invalid_constraint_parameter_combos():
    """Testing invalid constraint-parameter combinations."""
    parameters = [
        CategoricalParameter("cat1", values=("c1", "c2")),
        NumericalDiscreteParameter("d1", values=[1, 2, 3]),
        NumericalDiscreteParameter("d2", values=[0, 1, 2]),
        NumericalContinuousParameter("c1", (0, 2)),
        NumericalContinuousParameter("c2", (-1, 1)),
    ]

    # Attempting continuous constraint over hybrid parameter set
    with pytest.raises(ValueError):
        SearchSpace.from_product(
            parameters=parameters,
            constraints=[ContinuousLinearConstraint(["c1", "c2", "d1"], "=")],
        )

    # Attempting continuous constraint over hybrid parameter set
    with pytest.raises(ValueError):
        SearchSpace.from_product(
            parameters=parameters,
            constraints=[ContinuousLinearConstraint(["c1", "c2", "d1"], "=")],
        )

    # Attempting discrete constraint over hybrid parameter set
    with pytest.raises(ValueError):
        SearchSpace.from_product(
            parameters=parameters,
            constraints=[
                DiscreteLinearConstraint(
                    parameters=["d1", "d2", "c1"],
                    operator=">",
                    rhs=1.0,
                )
            ],
        )

    # Attempting constraints over parameter set where a parameter does not exist
    with pytest.raises(ValueError):
        SearchSpace.from_product(
            parameters=parameters,
            constraints=[
                DiscreteLinearConstraint(
                    parameters=["d1", "e7", "c1"],
                    operator=">",
                    rhs=1.0,
                )
            ],
        )

    # Attempting constraints over parameter set where a parameter does not exist
    with pytest.raises(ValueError):
        SearchSpace.from_product(
            parameters=parameters,
            constraints=[ContinuousLinearConstraint(["c1", "e7", "d1"], "=")],
        )

    # Attempting constraints over parameter sets containing non-numerical discrete
    # parameters.
    with pytest.raises(
        ValueError, match="valid only for numerical discrete parameters"
    ):
        SearchSpace.from_product(
            parameters=parameters,
            constraints=[
                DiscreteLinearConstraint(
                    parameters=["cat1", "d1", "d2"],
                    operator=">",
                    rhs=1.0,
                )
            ],
        )


@pytest.mark.parametrize(
    "parameter_names",
    [
        [
            "Categorical_1",
            "Categorical_2",
            "Frame_A",
            "Some_Setting",
            "Num_disc_1",
            "Fraction_1",
            "Solvent_1",
            "Custom_1",
        ],
        [
            "Categorical_1_subset",
            "Categorical_2",
            "Frame_A",
            "Some_Setting",
            "Num_disc_1",
            "Fraction_1",
            "Solvent_1_subset",
            "Custom_1_subset",
            "Task",
        ],
    ],
    ids=["simple", "with_active_values"],
)
@Settings(default_dataframe_backend="pandas")
def test_searchspace_memory_estimate(searchspace: SearchSpace):
    """The memory estimate doesn't differ by more than 5% from the actual memory."""
    estimate = searchspace.estimate_product_space_size(searchspace.parameters)
    estimate_exp = estimate.exp_rep_bytes
    estimate_comp = estimate.comp_rep_bytes

    candidates = searchspace.discrete.get_candidates()
    candidates_comp = searchspace.discrete.transform(candidates)
    actual_exp = candidates.memory_usage(deep=True, index=False).sum()
    actual_comp = candidates_comp.memory_usage(deep=True, index=False).sum()

    assert 0.95 <= estimate_exp / actual_exp <= 1.05, (
        "Exp: ",
        estimate_exp,
        actual_exp,
    )
    assert 0.95 <= estimate_comp / actual_comp <= 1.05, (
        "Comp: ",
        estimate_comp,
        actual_comp,
    )


def test_task_parameter_active_values_validation():
    """Test SearchSpace.from_dataframe with TaskParameter active_values validation."""
    df = pd.DataFrame(
        [
            {"task": "source", "method": "old", "x1": 1.0},
            {"task": "source", "method": "old", "x1": 2.0},
            {"task": "source", "method": "new", "x1": 1.0},
            {"task": "target", "method": "new", "x1": 2.0},
        ]
    )

    num_param = NumericalDiscreteParameter(name="x1", values=[1.0, 2.0])
    task_param = TaskParameter(
        name="task", values=["source1", "source2", "target"], active_values=["target"]
    )
    cat_param = CategoricalParameter(
        name="method", values=["old", "new"], active_values=["new"]
    )

    # Two parameters invalid
    with pytest.raises(ExceptionGroup) as exc_info:
        SearchSpace.from_dataframe(df, parameters=[num_param, task_param, cat_param])

    exceptions = exc_info.value.exceptions
    assert len(exceptions) == 2
    assert is_all_instance(exceptions, IncompatibilityError)
    assert all("contains the following invalid values" in str(e) for e in exceptions)

    # One parameter invalid
    single_source_df = df[df["method"] == "new"]
    with pytest.raises(ExceptionGroup) as exc_info:
        SearchSpace.from_dataframe(
            single_source_df, parameters=[num_param, task_param, cat_param]
        )

    exceptions = exc_info.value.exceptions
    assert len(exceptions) == 1
    assert is_all_instance(exceptions, IncompatibilityError)
    assert all("contains the following invalid values" in str(e) for e in exceptions)

    # All parameters valid
    target_df = df[(df["task"] == "target") & (df["method"] == "new")]
    searchspace = SearchSpace.from_dataframe(
        target_df, parameters=[num_param, task_param, cat_param]
    )
    candidates = searchspace.discrete.get_candidates()
    assert len(candidates) == 1
    assert all(candidates["task"] == "target")


@pytest.mark.parametrize("parameter_names", [["Conti_finite1", "Conti_finite2"]])
@pytest.mark.parametrize(
    ("constraint_names", "calculation", "assertion_func"),
    [
        (
            ["InterConstraint_3"],
            lambda samples: (
                samples["Conti_finite1"].sum() + 2 * samples["Conti_finite2"].sum()
            ),
            lambda result: np.isclose(result, 0.3, atol=1e-6),
        ),
        (
            ["InterConstraint_4"],
            lambda samples: (
                2 * samples["Conti_finite1"].sum() - samples["Conti_finite2"].sum()
            ),
            lambda result: result >= 0.3 - 1e-6,
        ),
    ],
    ids=["equality", "inequality"],
)
def test_sample_from_polytope_with_interpoint_constraints(
    searchspace, calculation, assertion_func
):
    """Test _sample_from_polytope method with interpoint constraints."""
    subspace = searchspace.continuous

    assert subspace.has_interpoint_constraints

    # Test batch_size=1 and batch_size>1 as those the first one is a special case
    for batch_size in [1, 42]:
        bounds = subspace.comp_rep_bounds.to_numpy()
        samples = subspace._sample_from_polytope(batch_size, bounds)

        constraint_result = calculation(samples)
        assert assertion_func(constraint_result)


def test_sample_from_polytope_mixed_constraints_with_interpoint():
    """Test _sample_from_polytope method with regular and interpoint constraints."""
    # NOTE: This test does not use our fixtures as those seem to create an infeasible
    # space
    parameters = [
        NumericalContinuousParameter("Conti_finite1", (0, 1)),
        NumericalContinuousParameter("Conti_finite2", (-1, 0)),
    ]

    regular_constraint = ContinuousLinearConstraint(
        parameters=["Conti_finite2"],
        operator=">=",
        coefficients=[1.0],
        rhs=-0.8,
    )
    interpoint_constraint = ContinuousLinearConstraint(
        parameters=["Conti_finite1"],
        operator="=",
        coefficients=[1],
        rhs=0.6,
        interpoint=True,
    )

    subspace = SubspaceContinuous(
        parameters=parameters,
        constraints=[regular_constraint, interpoint_constraint],
    )

    assert subspace.has_interpoint_constraints

    # Test batch size of 1 as well as one small and one large batch size
    for batch_size in [1, 2, 42]:
        bounds = nw.from_native(subspace.comp_rep_bounds, eager_only=True).to_numpy()
        samples = subspace._sample_from_polytope(batch_size, bounds)

        # Verify regular constraint is satisfied for each row
        assert (samples["Conti_finite2"] >= -0.8 - 1e-6).all()

        # Verify interpoint constraint is satisfied across the batch
        interpoint_constraint_result = samples["Conti_finite1"].sum()
        assert np.isclose(interpoint_constraint_result, 0.6, atol=1e-6)


_CAT_NUM_PARAMETERS = [
    CategoricalParameter("Cat", ("A", "B")),
    NumericalDiscreteParameter("Num", (1.0, 2.0, 3.0)),
]
_PRODUCT_SEARCHSPACE = SearchSpace.from_product(_CAT_NUM_PARAMETERS)
_CONTINUOUS_PARAMETER = NumericalContinuousParameter("x", (0.0, 1.0))


@pytest.mark.parametrize(
    ("searchspace", "configurations"),
    [
        pytest.param(
            _PRODUCT_SEARCHSPACE,
            [{"Cat": "A", "Num": 1.0}, {"Cat": "B", "Num": 3.0}],
            id="candidates",
        ),
        pytest.param(
            _PRODUCT_SEARCHSPACE,
            [{"Cat": "A", "Num": 1.0, "Extra": "ignored"}],
            id="extra_column",
        ),
        pytest.param(
            # Of the equivalent configurations (1, 2) and (2, 1), only the first is
            # represented in the candidate set to represent the equivalence class, but
            # the second is also part of the equivalence class and thus valid
            SearchSpace.from_product(
                [
                    NumericalDiscreteParameter("p1", (1.0, 2.0)),
                    NumericalDiscreteParameter("p2", (1.0, 2.0)),
                ],
                [DiscretePermutationInvarianceConstraint(["p1", "p2"])],
            ),
            [{"p1": 2.0, "p2": 1.0}],
            id="equivalence_class",
        ),
        pytest.param(
            SearchSpace.from_product([_CONTINUOUS_PARAMETER]),
            [{"x": 0.5}],
            id="continuous_only",
        ),
        pytest.param(
            SearchSpace.from_product(
                [CategoricalParameter("Cat", ("A", "B")), _CONTINUOUS_PARAMETER]
            ),
            [{"Cat": "A", "x": 0.5}],
            id="hybrid",
        ),
    ],
)
def test_get_invalid_configurations_passes(searchspace, configurations):
    """Configurations belonging to the search space are not reported as invalid."""
    assert searchspace._get_invalid_configurations(pd.DataFrame(configurations)).empty


@pytest.mark.parametrize(
    ("searchspace", "configurations", "n_invalid"),
    [
        pytest.param(
            _PRODUCT_SEARCHSPACE,
            [{"Cat": "A", "Num": "abc"}],
            1,
            id="non_numeric",
        ),
        pytest.param(
            _PRODUCT_SEARCHSPACE,
            [{"Cat": "A", "Num": 999}],
            1,
            id="out_of_tolerance",
        ),
        pytest.param(
            _PRODUCT_SEARCHSPACE,
            [{"Cat": "Z", "Num": 1.0}],
            1,
            id="invalid_category",
        ),
        pytest.param(
            SearchSpace.from_product(
                [CategoricalParameter("Cat", ("A", "B"), active_values=("A",))]
            ),
            [{"Cat": "B"}],
            1,
            id="inactive_value",
        ),
        pytest.param(
            _PRODUCT_SEARCHSPACE,
            [{"Cat": "A", "Num": 1.0}, {"Cat": "B"}],
            1,
            id="missing_value",
        ),
        pytest.param(
            SearchSpace.from_product(
                _CAT_NUM_PARAMETERS,
                [
                    DiscreteSelectionConstraint(
                        parameters=["Num"],
                        conditions=[ThresholdCondition(threshold=1.5, operator=">=")],
                    )
                ],
            ),
            [{"Cat": "A", "Num": 1.0}],
            1,
            id="constraint_violation",
        ),
        pytest.param(
            evolve(
                _PRODUCT_SEARCHSPACE,
                discrete=_PRODUCT_SEARCHSPACE.discrete.filter(nw.col("Cat") != "B"),
            ),
            [{"Cat": "B", "Num": 1.0}],
            1,
            id="filtered",
        ),
        pytest.param(
            SearchSpace.from_product(
                [CategoricalParameter("Cat", ("A", "B")), _CONTINUOUS_PARAMETER]
            ),
            [{"Cat": "A", "x": 1.7}],
            1,
            id="continuous_out_of_bounds",
        ),
        pytest.param(
            _PRODUCT_SEARCHSPACE,
            [{"Cat": "A", "Num": "abc"}, {"Cat": "A", "Num": 1.0}],
            1,
            id="mixed_types",
        ),
        pytest.param(
            _PRODUCT_SEARCHSPACE,
            [
                {"Cat": "Z", "Num": 1.0},
                {"Cat": "A", "Num": 1.0},
                {"Cat": "Y", "Num": 1.0},
            ],
            2,
            id="multiple_invalid",
        ),
        pytest.param(
            # Both equivalent configurations satisfy the filters individually, but
            # only one of them survives the deduplicating constraint as a batch
            SearchSpace.from_product(
                [
                    NumericalDiscreteParameter("p1", (1.0, 2.0)),
                    NumericalDiscreteParameter("p2", (1.0, 2.0)),
                ],
                [DiscretePermutationInvarianceConstraint(["p1", "p2"])],
            ),
            [{"p1": 1.0, "p2": 2.0}, {"p1": 2.0, "p2": 1.0}],
            1,
            id="duplicate_permutation",
        ),
    ],
)
def test_get_invalid_configurations_flags_invalid(
    searchspace, configurations, n_invalid
):
    """Configurations outside the search space are reported as invalid."""
    invalid = searchspace._get_invalid_configurations(pd.DataFrame(configurations))
    assert len(invalid) == n_invalid


@pytest.mark.parametrize(
    "parameter_names",
    [
        pytest.param(["Categorical_1", "Num_disc_1", "Custom_1"], id="discrete"),
        pytest.param(["Categorical_1", "Num_disc_1", "Conti_finite1"], id="hybrid"),
    ],
)
def test_transforming_dataframe_without_rows(searchspace):
    """Transforming a dataframe without rows yields all comp rep columns."""
    # Take a valid configuration and strip its rows to get properly typed columns
    df = searchspace.discrete.get_candidates().head(1)
    for p in searchspace.continuous.parameters:
        df = df.assign(**{p.name: p.bounds.lower})
    df = df.iloc[:0]

    comp_rep = searchspace.transform(df)

    assert len(comp_rep) == 0
    assert tuple(comp_rep.columns) == searchspace.comp_rep_columns
    assert all(pd.api.types.is_float_dtype(dtype) for dtype in comp_rep.dtypes)


@pytest.mark.parametrize(
    "parameter_names", [["Categorical_1", "Num_disc_1", "Custom_1", "Conti_finite1"]]
)
@pytest.mark.parametrize(
    "missing",
    [
        pytest.param(["Num_disc_1"], id="one_discrete"),
        pytest.param(["Categorical_1", "Custom_1"], id="several_discrete"),
        pytest.param(["Categorical_1", "Num_disc_1", "Custom_1"], id="all_discrete"),
        pytest.param(["Num_disc_1", "Conti_finite1"], id="discrete_and_continuous"),
    ],
)
@pytest.mark.parametrize("n_rows", [0, 2], ids=["no_rows", "with_rows"])
def test_transforming_dataframe_with_missing_parameters(searchspace, missing, n_rows):
    """Omitted parameters only remove their own columns from the comp rep."""
    df = searchspace.discrete.get_candidates().head(n_rows)
    for p in searchspace.continuous.parameters:
        df = df.assign(**{p.name: p.bounds.lower})
    df = df.drop(columns=missing)

    comp_rep = searchspace.transform(df, allow_missing=True)

    expected_columns = tuple(
        column
        for p in searchspace.parameters
        if p.name not in missing
        for column in p.comp_rep_columns
    )
    assert len(comp_rep) == n_rows
    assert sorted(comp_rep.columns) == sorted(expected_columns)
    assert tuple(comp_rep.columns) == tuple(
        c for c in searchspace.comp_rep_columns if c in expected_columns
    )
