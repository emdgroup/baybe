"""Dataframe utilities."""

from __future__ import annotations

import functools
import operator
import warnings
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeAlias,
    TypeVar,
    assert_never,
    cast,
    overload,
)

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from narwhals.stable.v2.dependencies import is_into_dataframe, is_into_lazyframe
from narwhals.stable.v2.typing import IntoDataFrame, IntoSeries
from narwhals.testing import assert_frame_equal

from baybe.constraints.base import DiscreteFilteringConstraint
from baybe.exceptions import DataFrameBackendError, InputDataTypeWarning
from baybe.serialization import converter
from baybe.settings import active_settings
from baybe.utils._types import _NarwhalsFrame

if TYPE_CHECKING:
    from narwhals.stable.v2.typing import (
        FrameT,
        IntoDataFrameT,
        IntoFrame,
        IntoFrameT,
    )
    from narwhals.typing import IntoBackend
    from torch import Tensor

    from baybe.parameters.base import Parameter
    from baybe.targets.base import Target

    _T = TypeVar("_T", bound=Parameter | Target)
    _ArrayLike = TypeVar("_ArrayLike", np.ndarray, Tensor)

    _IntoTensor: TypeAlias = (
        int | float | np.ndarray | nw.Series | nw.DataFrame | IntoSeries | IntoDataFrame
    )

Filter: TypeAlias = nw.Expr | DiscreteFilteringConstraint | IntoDataFrame
"""A criterion for filtering a dataframe.

* :class:`narwhals.stable.v2.Expr`: A Boolean expression.
* :class:`~baybe.constraints.base.DiscreteFilteringConstraint`: Applies the
  constraint's validity criterion.
* A dataframe (:class:`~narwhals.stable.v2.typing.IntoDataFrame`): Selects
  rows whose values match a row of the given dataframe in all of its
  columns (semi-join semantics). Must use the same dataframe backend as
  the filtered frame.
"""

_SeriesOrFrameT = TypeVar("_SeriesOrFrameT", nw.Series, nw.DataFrame)


def _to_narwhals_frame(dataframe: IntoFrame | _NarwhalsFrame, /) -> _NarwhalsFrame:
    """Convert a native frame to a Narwhals frame, resetting any pandas index."""
    if isinstance(dataframe, (nw.DataFrame, nw.LazyFrame)):
        frame = dataframe
    else:
        frame = nw.from_native(dataframe)
    return nw.maybe_reset_index(frame)


# TODO: https://github.com/emdgroup/baybe/issues/974
#  Replace this temporary join-key workaround when proper dtype compatibility and
#  coercion semantics have been defined
def _join_with_aligned_dtypes(
    left: nw.LazyFrame,
    right: nw.LazyFrame,
    columns: Sequence[str],
    /,
    *,
    how: Literal["semi", "anti", "inner"],
) -> nw.LazyFrame:
    """Join frames with compatible key dtypes, preserving categorical columns.

    Args:
        left: The left side of the join.
        right: The right side of the join.
        columns: The join key columns.
        how: The join strategy.

    Returns:
        The joined lazyframe.

    Raises:
        ValueError: If a join key has incompatible dtypes.
    """
    left_schema = left.collect_schema()
    right_schema = right.collect_schema()
    float_casts: dict[str, type[nw.dtypes.NumericType]] = {}
    right_casts: dict[str, nw.dtypes.DType] = {}
    used_names = set(left_schema.names()) | set(right_schema.names())
    keys = list(columns)
    temporary_keys = []

    for i, column in enumerate(columns):
        if column not in left_schema or column not in right_schema:
            continue

        left_dtype = left_schema[column]
        right_dtype = right_schema[column]
        if left_dtype == right_dtype:
            continue

        if (left_dtype.is_integer() and right_dtype.is_float()) or (
            left_dtype.is_float() and right_dtype.is_integer()
        ):
            float_casts[column] = active_settings.DTypeFloatDataFrame
        elif left_dtype.is_numeric() and right_dtype.is_numeric():
            right_casts[column] = left_dtype
        elif isinstance(
            left_dtype, (nw.String, nw.Categorical, nw.Enum)
        ) and isinstance(right_dtype, (nw.String, nw.Categorical, nw.Enum)):
            key = f"__baybe_join_key_{i}"
            while key in used_names:
                key += "_"
            used_names.add(key)
            keys[i] = key
            temporary_keys.append(key)
            left = left.with_columns(nw.col(column).cast(nw.Categorical).alias(key))
            right = right.with_columns(
                nw.col(column).cast(nw.Categorical).alias(key)
            ).drop(column)
        else:
            raise ValueError(
                f"Join key {column!r} has incompatible dtypes: "
                f"{left_dtype} and {right_dtype}."
            )

    if float_casts:
        left = left.with_columns(
            nw.col(column).cast(dtype).alias(column)
            for column, dtype in float_casts.items()
        )
        right = right.with_columns(
            nw.col(column).cast(dtype).alias(column)
            for column, dtype in float_casts.items()
        )
    if right_casts:
        right = right.with_columns(
            nw.col(column).cast(dtype).alias(column)
            for column, dtype in right_casts.items()
        )

    return left.join(right, on=keys, how=how).drop(*temporary_keys)


def _unstructure_filter(filter_: Filter, /) -> dict[str, Any]:
    """Unstructure a serializable filter.

    Args:
        filter_: The filter to unstructure.

    Raises:
        ValueError: If the given filter is not serializable.

    Returns:
        The unstructured filter.
    """
    # IMPROVE: Generalize to other union members such as nw.Expr:
    #     https://github.com/narwhals-dev/narwhals/issues/2704
    if not isinstance(filter_, DiscreteFilteringConstraint):
        raise ValueError(
            f"Only '{DiscreteFilteringConstraint.__name__}' filters can be serialized, "
            f"but received: {filter_!r}."
        )
    return converter.unstructure(filter_, unstructure_as=DiscreteFilteringConstraint)


def _structure_filter(data: dict[str, Any], _) -> DiscreteFilteringConstraint:
    """Structure a serialized filter.

    Args:
        data: The serialized filter.

    Returns:
        The structured filter.
    """
    return converter.structure(data, DiscreteFilteringConstraint)


converter.register_unstructure_hook(Filter, _unstructure_filter)
converter.register_structure_hook(Filter, _structure_filter)


def _is_filter(x: Any, /) -> bool:
    """Determine whether an object can be used as a dataframe filter."""
    return isinstance(x, nw.Expr | DiscreteFilteringConstraint) or is_into_dataframe(x)


def _partition_filters(
    filters: Sequence[Filter], /
) -> tuple[list[Filter], list[Filter]]:
    """Partition filters for row-wise-first application, preserving group order."""
    rowwise: list[Filter] = []
    other: list[Filter] = []
    for filter_ in filters:
        if (
            isinstance(filter_, DiscreteFilteringConstraint) and filter_._is_rowwise
        ) or is_into_dataframe(filter_):
            rowwise.append(filter_)
        else:
            other.append(filter_)
    return rowwise, other


def _validate_filter_types(*filters: Filter) -> None:
    """Raise if any of the given objects cannot be used as a filter criterion.

    Args:
        *filters: The filter criteria to validate.

    Raises:
        TypeError: If at least one of the objects is not a valid filter criterion.
    """
    if invalid := [filter_ for filter_ in filters if not _is_filter(filter_)]:
        raise TypeError(f"Invalid arguments provided as 'filters': {invalid!r}.")


@overload
def to_tensor(x: _IntoTensor, /) -> Tensor: ...


@overload
def to_tensor(*x: _IntoTensor) -> tuple[Tensor, ...]: ...


def to_tensor(*x: _IntoTensor) -> Tensor | tuple[Tensor, ...]:
    """Convert ints, floats, numpy arrays and series/dataframes to tensors.

    Args:
        *x: The int(s)/float(s)/array(s)/series/dataframe(s) to be converted.

    Returns:
        The provided inputs represented as tensor(s).

        If possible, returns views of the original data, otherwise creates copies.
        The latter will be the case if the input data is not contiguous in memory, not
        of the configured Torch dtype, or uses negative strides.
    """
    import torch

    from baybe.utils.torch import torch_to_numpy_dtype_mapping

    torch_dtype = active_settings.DTypeFloatTorch
    nw_dtype = nw.Float32 if torch_dtype == torch.float32 else nw.Float64
    numpy_dtype = torch_to_numpy_dtype_mapping[torch_dtype]

    def _convert(x: _IntoTensor, /) -> Tensor:
        match x:
            case int() | float():
                return torch.tensor(x, dtype=active_settings.DTypeFloatTorch)
            case np.ndarray():
                # tensors with negative strides are not supported by PyTorch
                fix_strides = any(s < 0 for s in x.strides)
                x = x.astype(numpy_dtype, copy=fix_strides)
                # Copy if read-only (possible under pandas 3 Copy-on-Write)
                if not x.flags.writeable:
                    x = x.copy()
                tensor = torch.from_numpy(x)
            case nw.DataFrame():
                return _convert(x.select(nw.all().cast(nw_dtype)).to_numpy())
            case nw.Series():
                return _convert(x.cast(nw_dtype).to_numpy())
            case _ if is_into_lazyframe(x):
                raise TypeError("Lazy frames are not supported. Collect them first.")
            case _:
                return _convert(nw.from_native(x, allow_series=True, eager_only=True))

        # The `contiguous` call brings us closest to getting reproducible
        # results downstream in the torch ecosystem
        # https://github.com/meta-pytorch/botorch/issues/3046
        return tensor.contiguous()

    converted = tuple(_convert(xi) for xi in x)

    if len(x) == 1:
        return converted[0]

    return converted


def add_fake_measurements(  # noqa: DOC501
    data: IntoDataFrameT, targets: Iterable[Target]
) -> IntoDataFrameT:
    """Add fake target values to a given dataframe.

    Args:
        data: The dataframe which to augment with fake target values.
        targets: The targets for which fake results should be added.

    Returns:
        A new dataframe with the fake target values.

    """
    from baybe.targets.binary import BinaryTarget
    from baybe.targets.numerical import NumericalTarget

    data_nw = nw.from_native(data, eager_only=True)
    for target in targets:
        if isinstance(target, BinaryTarget):
            values = np.random.choice(
                [target.failure_value, target.success_value], size=len(data_nw)
            )
        elif isinstance(target, NumericalTarget):
            values = np.random.uniform(-100, 100, size=len(data_nw))
        else:
            raise TypeError(f"Unsupported target type: {type(target).__name__}.")
        data_nw = data_nw.with_columns(
            nw.new_series(target.name, values, backend=nw.get_native_namespace(data_nw))
        )

    return data_nw.clone().to_native()


def add_parameter_noise(
    data: IntoDataFrameT,
    parameters: Iterable[Parameter],
    noise_type: Literal["absolute", "relative_percent"] = "absolute",
    noise_level: float = 1.0,
) -> IntoDataFrameT:
    """Apply uniform noise to the parameter values of a recommendation frame.

    The noise can be additive or multiplicative.
    This can be used to simulate experimental noise or imperfect user input containing
    numerical parameter values that differ from the recommendations.

    Args:
        data: Output of the ``recommend`` function of a ``Campaign`` object, see
            :func:`baybe.campaign.Campaign.recommend`.
        parameters: The parameters for which the values shall be corrupted.
        noise_type: Defines whether the noise should be additive or multiplicative.
        noise_level: Level/magnitude of the noise. Must be provided as numerical value
            for noise type ``absolute`` and as percentage for noise type
            ``relative_percent``.

    Returns:
        A new dataframe with the noisy parameter values.

    Raises:
        ValueError: If ``noise_type`` is neither ``absolute`` nor
            ``relative_percent``.
    """
    from baybe.parameters.numerical import NumericalContinuousParameter

    # Validate input
    if noise_type not in ("relative_percent", "absolute"):
        raise ValueError(
            f"Parameter 'noise_type' was {noise_type} but must be either "
            "'absolute' or 'relative_percent'."
        )

    data_nw = nw.from_native(data, eager_only=True)
    for param in (p for p in parameters if p.is_numerical):
        column = data_nw.get_column(param.name)
        # Add selected noise type
        if noise_type == "relative_percent":
            noise = np.random.uniform(
                1.0 - noise_level / 100.0, 1.0 + noise_level / 100.0, len(data_nw)
            )
            column *= nw.new_series(
                param.name, noise, backend=nw.get_native_namespace(data_nw)
            )
        elif noise_type == "absolute":
            noise = np.random.uniform(-noise_level, noise_level, len(data_nw))
            column += nw.new_series(
                param.name, noise, backend=nw.get_native_namespace(data_nw)
            )
        else:
            assert_never(noise_type)

        # Respect continuous intervals
        if isinstance(param, NumericalContinuousParameter):
            column = column.clip(param.bounds.lower, param.bounds.upper)
        data_nw = data_nw.with_columns(column)

    return data_nw.clone().to_native()


def create_fake_input(
    parameters: Iterable[Parameter],
    targets: Iterable[Target],
    n_rows: int = 1,
    **kwargs: Any,
) -> IntoDataFrame:
    """Create fake valid input for :meth:`baybe.campaign.Campaign.add_measurements`.

    If noisy parameter values are desired, it is recommended to apply
    :func:`baybe.utils.dataframe.add_parameter_noise` to the output of this function.

    Args:
        parameters: The parameters.
        targets: The targets.
        n_rows: Number of desired rows.
        **kwargs: Additional arguments to be passed to
            :func:`baybe.utils.dataframe.add_fake_measurements`.

    Returns:
        Dataframe corresponding to fake measurement input.

    Raises:
        ValueError: If less than one row was requested.
    """
    from baybe.parameters.base import DiscreteParameter
    from baybe.parameters.numerical import NumericalContinuousParameter

    # Assert at least one fake entry is being generated
    if n_rows < 1:
        raise ValueError(
            f"'{create_fake_input.__name__}' must at least create one row, but the "
            f"requested number was: {n_rows}."
        )

    # Create fake parameter values from their definitions
    content = {}
    for p in parameters:
        if isinstance(p, DiscreteParameter):
            vals = np.random.choice(p.values, n_rows, replace=True)
        elif isinstance(p, NumericalContinuousParameter):
            vals = np.random.uniform(p.bounds.lower, p.bounds.upper, n_rows)
        else:
            raise NotImplementedError(f"Unsupported parameter type: {type(p).__name__}")

        content[p.name] = vals

    data = nw.from_dict(content, backend=active_settings.default_dataframe_backend)

    # Add fake target values
    return add_fake_measurements(data, targets, **kwargs)


def df_drop_single_value_columns(
    df: IntoDataFrameT, lst_exclude: list | None = None
) -> IntoDataFrameT:
    """Drop dataframe columns with zero variance.

    Args:
        df: The dataframe to be cleaned.
        lst_exclude: List of column names that are excluded from this filter.

    Returns:
        The cleaned dataframe.
    """
    df_nw = nw.from_native(df, eager_only=True)
    to_drop = []
    for col in df_nw.columns:
        if col in (lst_exclude or []):
            continue
        series = df_nw[col]
        if series.dtype.is_float():
            series = series.fill_nan(None)
        if series.drop_nulls().n_unique() <= 1:
            to_drop.append(col)

    return df_nw.drop(to_drop).to_native()


def df_drop_string_columns(
    df: IntoDataFrameT, ignore_list: list[str] | None = None
) -> IntoDataFrameT:
    """Drop dataframe columns with string dtype.

    Args:
        df: The dataframe to be cleaned.
        ignore_list: List of columns that should not be dropped, even if they have
            string dtype.

    Returns:
        The cleaned dataframe.
    """
    ignore_list = ignore_list or []
    df_nw = nw.from_native(df, eager_only=True)
    to_drop = [
        col
        for col, dtype in df_nw.schema.items()
        if dtype == nw.String and col not in ignore_list
    ]
    return df_nw.drop(to_drop).to_native()


def df_uncorrelated_features(
    df: IntoDataFrameT, exclude_list: list[str] | None = None, threshold: float = 0.7
) -> IntoDataFrameT:
    """Return an uncorrelated set of features.

    Adapted from edbo (https://github.com/b-shields/edbo ,
    https://doi.org/10.1038/s41586-021-03213-y).

    Args:
        df: The dataframe to be cleaned
        exclude_list: If provided this defines the columns that should be ignored
        threshold: Threshold for column-column correlation above which columns should
            be dropped

    Returns:
        A new dataframe
    """
    # TODO[narwhalify]: replace pandas shims

    df_nw = nw.from_native(df, eager_only=True)
    df = df_nw.to_pandas()

    if exclude_list is None:
        data = df.copy()
    else:
        data = df.drop(columns=exclude_list)

    corr = data.corr().abs()
    to_keep = []
    for i in range(len(corr.iloc[:, 0])):
        above = corr.iloc[:i, i]
        if len(to_keep) > 0:
            above = above[to_keep]
        if len(above[above < threshold]) == len(above):
            to_keep.append(corr.columns.values[i])

    data = data[to_keep]

    if exclude_list is not None:
        data[exclude_list] = df.loc[:, exclude_list]

    return cast(
        "IntoDataFrameT",
        _df_with_backend(
            nw.from_native(data), nw.get_native_namespace(df_nw)
        ).to_native(),
    )


def add_noise_to_perturb_degenerate_rows(
    df: IntoDataFrameT, noise_ratio: float = 0.001
) -> IntoDataFrameT:
    """Add noise to degenerate rows to make them numerically distinguishable.

    If no rows are degenerate, the returned dataframe is unchanged.

    Args:
        df: The input dataframe.
        noise_ratio: The magnitude of generated uniform noise relative to the
            min-max range of values for each column.

    Returns:
        A new dataframe with noise added to degenerate rows.

    Raises:
        TypeError: If the provided dataframe has non-numerical content.
    """
    # TODO[narwhalify]: Replace the pandas shim
    df_nw = nw.from_native(df, eager_only=True).clone()
    df = df_nw.to_pandas()

    # Find degenerate rows, exit if there are none
    degen_rows = df.duplicated(keep=False)
    if not degen_rows.any():
        return df_nw.to_native()

    # Assert that the input is purely numerical
    if any(df[col].dtype.kind not in "iufb" for col in df.columns):
        raise TypeError(
            f"'{add_noise_to_perturb_degenerate_rows.__name__}' only supports purely "
            f"numerical dataframes."
        )

    # Find the min-max range for each column. Constant columns will be assigned a range
    # of 1 as fallback as otherwise they would be left untouched
    column_ranges = df.max() - df.min()
    column_ranges = column_ranges.replace(0, 1)

    # Generate noise
    noise = np.random.uniform(
        -noise_ratio, noise_ratio, size=(degen_rows.sum(), df.shape[1])
    )
    noise_df = pd.DataFrame(noise, columns=df.columns, index=df.index[degen_rows])

    # Scale noise by column ranges and add it to the original dataframe
    noise_df = noise_df * column_ranges
    df.loc[degen_rows] += noise_df

    return cast(
        "IntoDataFrameT",
        _df_with_backend(
            nw.from_native(df), nw.get_native_namespace(df_nw)
        ).to_native(),
    )


def _filter_by_dataframe(
    left: FrameT,
    right: nw.DataFrame,
    /,
    tolerances: dict[str, float] | None = None,
    *,
    exclude: bool = False,
) -> FrameT:
    """Filter a frame by matching dataframe rows.

    Columns with a tolerance match when their absolute deviation is within that
    tolerance. All other columns require an exact match.

    Args:
        left: The frame to filter.
        right: The dataframe containing values to match.
        tolerances: Optional absolute matching tolerances by column.
        exclude: Whether to exclude matches instead of keeping them.

    Returns:
        The filtered frame.

    Raises:
        DataFrameBackendError: If the dataframes use different backends.
        ValueError: If the right dataframe has no columns.
        ValueError: If a right dataframe column is missing from the left frame.
        ValueError: If a column with a specified tolerance is missing from either frame.
        ValueError: If a column with a specified tolerance in either frame has a
            non-numeric dtype.
    """
    left_backend = nw.get_native_namespace(left)
    right_backend = nw.get_native_namespace(right)
    if left_backend != right_backend:
        raise DataFrameBackendError(
            f"The dataframe passed as a filter uses the '{right_backend.__name__}' "
            f"backend, but the filtered frame uses '{left_backend.__name__}'. Convert "
            "the filter dataframe to the matching backend before passing it."
        )
    columns = set(right.columns)
    if not columns:
        raise ValueError("The right dataframe must have at least one column.")

    left_schema = left.collect_schema()
    if missing := columns - set(left_schema.names()):
        raise ValueError(
            f"The right dataframe contains columns missing from the left: {missing}"
        )

    tolerances = {} if tolerances is None else tolerances
    if missing := set(tolerances) - columns:
        raise ValueError(
            "Columns with specified tolerances must be present in both the filtered "
            f"frame and the matching dataframe. Missing columns: {missing}"
        )

    how = "anti" if exclude else "semi"
    if not tolerances:
        result = _join_with_aligned_dtypes(
            left.lazy(), right.lazy(), right.columns, how=how
        )
        return result if isinstance(left, nw.LazyFrame) else result.collect()

    if non_numeric := sorted(
        column for column in tolerances if not left_schema[column].is_numeric()
    ):
        raise ValueError(
            f"Columns with matching tolerances must be numerical in the filtered "
            f"frame: {non_numeric}."
        )

    if right.is_empty():
        return left if exclude else left.head(0)

    right_schema = right.schema
    if non_numeric := sorted(
        column for column in tolerances if not right_schema[column].is_numeric()
    ):
        raise ValueError(
            f"Columns with matching tolerances must be numerical in the matching "
            f"dataframe: {non_numeric}."
        )

    fuzzy_cols = set(tolerances)
    exact_cols = columns - fuzzy_cols

    def tolerance_match(other: Mapping[str, Any], /) -> nw.Expr:
        """Make an expression checking whether all fuzzy columns match ``other``."""
        return nw.all_horizontal(
            *(
                (nw.col(col) - other[col]).abs() <= tolerances[col]
                for col in fuzzy_cols
            ),
            ignore_nulls=True,
        )

    left_lazy = left.lazy()
    if exact_cols:
        joined = _join_with_aligned_dtypes(
            left_lazy, right.lazy(), list(exact_cols), how="inner"
        )
        joined = joined.filter(
            tolerance_match({col: nw.col(f"{col}_right") for col in fuzzy_cols})
        )
        matched = joined.select(list(columns)).unique()
        result = _join_with_aligned_dtypes(left_lazy, matched, list(columns), how=how)
    else:
        # IMPROVE: This creates one expression per matching row. When candidates use
        #   discrete parameter values, measurements could be matched to those values
        #   within tolerance before filtering, allowing an exact join instead.
        row_exprs = [tolerance_match(row) for row in right.iter_rows(named=True)]
        matching = nw.any_horizontal(*row_exprs, ignore_nulls=True)
        result = left_lazy.filter(~matching if exclude else matching)

    if isinstance(left, nw.LazyFrame):
        return result
    return result.collect()


def pretty_print_df(
    df: IntoDataFrame,
    max_rows: int | None = 6,
    max_columns: int | None = 4,
    max_colwidth: int | None = 16,
    precision: int = 3,
) -> str:
    """Convert a dataframe into a pretty/readable format.

    This function returns a customized str representation of the dataframe.
    In case the dataframe is empty, it returns a corresponding statement.

    Args:
        df: The dataframe to be printed.
        max_rows: Maximum number of rows to display.
        max_columns: Maximum number of columns to display.
        max_colwidth: Maximum width of an individual column.
        precision: Number of digits to which numbers should be rounded.

    Returns:
        The values to be printed as a str table.
    """
    # TODO[narwhalify]: Decide how to print non-pandas dataframes / unify the printing
    #    approach via narwhals / drop the function.

    if not isinstance(df, pd.DataFrame):
        return str(nw.from_native(df, eager_only=True).to_native())

    # Get custom str representation via pandas option_context
    with pd.option_context(
        "display.max_rows",
        max_rows,
        "display.max_columns",
        max_columns,
        "display.max_colwidth",
        max_colwidth,
        "display.precision",
        precision,
        "expand_frame_repr",
        False,
    ):
        # Pandas does not truncate the names of columns with long names, which makes
        # computational representations barely readable in some of the examples. Hence,
        # we truncate them manually. For details, see
        # https://stackoverflow.com/questions/64976267/pandas-truncate-column-names)
        str_df = df.rename(
            columns=lambda x: x[:max_colwidth],
        )
        str_df = str(str_df)
    return str_df


def get_transform_objects(
    df: IntoDataFrame,
    objects: Sequence[_T],
    /,
    *,
    allow_missing: bool = False,
    allow_extra: bool = False,
) -> list[_T]:
    """Extract the objects relevant for transforming a given dataframe.

    The passed objects are assumed to have corresponding columns in the given dataframe,
    identified through their name attribute. The function returns the subset of objects
    that have a corresponding column in the dataframe and thus provide the necessary
    information for transforming the dataframe.

    Args:
        df: The dataframe to be searched for corresponding columns.
        objects: A collection of objects to be considered for transformation (provided
            they have a match in the given dataframe).
        allow_missing: Flag controlling if objects are allowed to have no corresponding
            columns in the dataframe.
        allow_extra: Flag controlling if the dataframe is allowed to have columns
            that have no corresponding objects.

    Raises:
        ValueError: If the given objects and dataframe are not compatible
            under the specified values for the Boolean flags.

    Returns:
        The (subset of) objects that need to be considered for the transformation.
    """
    columns = set(df.columns)
    names = [p.name for p in objects]

    if (not allow_missing) and (missing := set(names) - columns):
        raise ValueError(
            f"The object(s) named {missing} cannot be matched against "
            f"the provided dataframe. If you want to transform a subset of "
            f"columns, explicitly set 'allow_missing=True'."
        )

    if (not allow_extra) and (extra := columns - set(names)):
        raise ValueError(
            f"The provided dataframe column(s) {extra} cannot be matched against "
            f"the given objects. If you want to transform a dataframe "
            f"with additional columns, explicitly set 'allow_extra=True'."
        )

    return [p for p in objects if p.name in columns]


def transform_target_columns(
    df: IntoDataFrameT,
    targets: Sequence[Target],
    /,
    *,
    allow_missing: bool = False,
    allow_extra: bool = False,
) -> IntoDataFrameT:
    """Transform the columns of a dataframe that correspond to objects of type :class:`~baybe.targets.base.Target`.

    For more details, see :func:`baybe.utils.dataframe.get_transform_objects`.
    """  # noqa: E501
    targets = get_transform_objects(
        df, targets, allow_missing=allow_missing, allow_extra=allow_extra
    )
    df_nw = nw.from_native(df, eager_only=True)

    if not targets:
        # select([]) would lose the pandas index, so we use drop instead
        return df_nw.drop(df_nw.columns).clone().to_native()

    return (
        df_nw.select([t.name for t in targets])
        .with_columns(
            nw.from_native(target.transform(df[target.name]), series_only=True)
            for target in targets
        )
        .clone()
        .to_native()
    )


def _apply_filter(lf: nw.LazyFrame, filter_: Filter, /) -> nw.LazyFrame:
    """Narrow a lazyframe down to the rows matching a filter criterion.

    Args:
        lf: The lazyframe to be filtered.
        filter_: The filter criterion.

    Returns:
        The filtered lazyframe.

    Raises:
        TypeError: If the filter criterion cannot be interpreted as a filter or if a
            filter expression does not evaluate to a single Boolean column.
    """
    match filter_:
        case nw.Expr():
            # Narwhals does not enforce that the expression evaluates to a single
            # Boolean column, and the backends disagree on what happens otherwise:
            # Polars silently casts to truthiness, whereas pandas raises a `KeyError`.
            dtypes = lf.select(filter_).collect_schema().dtypes()
            if dtypes != [nw.Boolean]:
                raise TypeError(
                    f"The filter expression must evaluate to a single Boolean column, "
                    f"but it evaluates to {len(dtypes)} column(s) of type {dtypes}."
                )
            return lf.filter(filter_)

        case DiscreteFilteringConstraint():
            return filter_._filter(lf)

        case _ if is_into_dataframe(filter_):
            return _filter_by_dataframe(lf, nw.from_native(filter_, eager_only=True))

        case _:
            raise TypeError(
                f"'{filter_!r}' of type '{type(filter_).__name__}' cannot be used as "
                f"a filter. See '{Filter}' for the supported types."
            )


def _filter_dataframe(
    lf: nw.LazyFrame, /, *filters: Filter, exclude: bool = False
) -> nw.LazyFrame:
    """Filter a lazyframe based on one or more filter criteria.

    Multiple filters are combined conjunctively (logical AND), mirroring
    :meth:`narwhals.stable.v2.LazyFrame.filter`. Row-wise filters are applied first,
    followed by the other filters. The provided order is preserved within each group.

    Args:
        lf: The lazyframe to be filtered.
        *filters: One or more filter criteria.
        exclude: If ``True``, exclude rows matching all given filters. Otherwise,
            keep only the matching rows.

    Returns:
        The filtered lazyframe.
    """
    rowwise, other = _partition_filters(filters)
    matched = functools.reduce(_apply_filter, [*rowwise, *other], lf)
    if not exclude:
        return matched
    return _join_with_aligned_dtypes(lf, matched, lf.columns, how="anti")


def arrays_to_dataframes(
    input_labels: Sequence[str],
    output_labels: Sequence[str],
    /,
    use_torch: bool = False,
) -> Callable[
    [Callable[[_ArrayLike], _ArrayLike]], Callable[[IntoDataFrameT], IntoDataFrameT]
]:
    """Make a decorator for labeling the input/output columns of array-based callables.

    Useful for creating parameter-to-target lookups from array-based logic.
    The decorator transforms a callable designed to work with unlabelled arrays such
    that it can operate with dataframes instead. The original callable is expected to
    accept and return two-dimensional arrays. When decorated, the callable accepts and
    returns dataframes whose columns are mapped to the corresponding arrays based on the
    specified label sequences.

    Args:
        input_labels: The sequence of labels for the input columns.
        output_labels: The sequence of labels for the output columns.
        use_torch: Flag indicating if the callable is to be called with a numpy array
            or with a torch tensor.

    Returns:
        The decorator for the given input and output labels.
    """

    def decorator(
        fn: Callable[[_ArrayLike], _ArrayLike], /
    ) -> Callable[[IntoDataFrameT], IntoDataFrameT]:
        """Turn an array-based callable into a dataframe-based callable."""

        @functools.wraps(fn)
        def wrapper(df: IntoDataFrameT, /) -> IntoDataFrameT:
            """Translate to/from an array-based callable using dataframes."""
            df_nw = nw.from_native(df, eager_only=True)
            array_in = df_nw.select(input_labels).to_numpy()
            if use_torch:
                import torch

                # Copy if read-only (possible under pandas 3 Copy-on-Write)
                if not array_in.flags.writeable:
                    array_in = array_in.copy()
                with torch.no_grad():
                    array_out = fn(torch.from_numpy(array_in)).numpy()
            else:
                array_out = fn(array_in)
            if array_out.ndim == 1:
                array_out = array_out.reshape(-1, 1)
            if array_out.shape != (len(df_nw), len(output_labels)):
                raise ValueError(
                    "The output shape must match the input rows and output labels."
                )
            output = nw.from_numpy(
                array_out,
                schema=output_labels,
                backend=nw.get_native_namespace(df_nw),
            )
            return _copy_index(output, df_nw).to_native()

        return wrapper

    return decorator


def handle_missing_values(
    data: IntoDataFrameT, columns: Collection[str], drop: bool = False
) -> IntoDataFrameT:
    """Handle missing inputs by dropping corresponding rows or raising an error.

    Args:
        data: Data to be checked.
        columns: The column names to check.
        drop: Whether to drop the corresponding rows instead of raising an error.

    Raises:
        ValueError: If any row contains missing values in the target columns.
            Only relevant if ``drop=False``.

    Returns:
        A new dataframe with the rows containing NaN dropped.
    """
    data_nw = nw.from_native(data, eager_only=True)
    if not columns:
        return data_nw.clone().to_native()

    missing = []
    for col in columns:
        column = data_nw[col]
        is_missing = column.is_null()
        if column.dtype.is_float():
            is_missing = is_missing | column.is_nan()
        missing.append(is_missing)
    mask = functools.reduce(operator.or_, missing)

    if (not drop) and mask.any():
        positions = [i for i, is_missing in enumerate(mask.to_list()) if is_missing]
        raise ValueError(
            "Incomplete measurements with missing values were found in the input, "
            f"but are not supported. Invalid row positions (zero-based): {positions}."
        )

    return data_nw.filter(~mask).to_native()


def normalize_input_dtypes(
    df: IntoFrameT, objects: Iterable[Parameter | Target], /
) -> IntoFrameT:
    """Ensure that the input dataframe has the expected dtypes for all columns.

    Args:
        df: The input dataframe to be checked.
        objects: The objects for which to check the corresponding column dtypes.

    Returns:
        The original dataframe if there are no dtype issues. Otherwise, a copy with
        columns converted to expected dtypes.
    """

    def needs_float_dtype(obj) -> bool:
        """Check if the object requires float dtype column representation."""
        from baybe.parameters.base import Parameter
        from baybe.targets.numerical import NumericalTarget

        return (isinstance(obj, Parameter) and obj.is_numerical) or isinstance(
            obj, NumericalTarget
        )

    df_nw = nw.from_native(df)
    schema = df_nw.collect_schema()

    # Find columns that need conversion to float
    cols_to_convert = [
        o.name
        for o in objects
        if needs_float_dtype(o) and o.name in schema and not schema[o.name].is_float()
    ]

    if not cols_to_convert:
        return df

    # Warn only about truly problematic types (not integers)
    warn_cols = [col for col in cols_to_convert if not schema[col].is_integer()]
    if warn_cols:
        warnings.warn(
            f"The following columns have unexpected data types: {warn_cols}. "
            f"Converting to float internally.",
            InputDataTypeWarning,
        )

    float_dtype = active_settings.DTypeFloatDataFrame
    return df_nw.cast({col: float_dtype for col in cols_to_convert}).to_native()


def _infer_backend(*frames: IntoFrame | None) -> IntoBackend:
    """Infer the dataframe backend from the first non-``None`` frame.

    Falls back to :attr:`~baybe.settings.Settings.default_dataframe_backend` if all
    provided frames are ``None``.

    Args:
        *frames: The frames to inspect. Accepts both eager and lazy frames.
            Any of them may be ``None``.

    Returns:
        The inferred backend.
    """
    for frame in frames:
        if frame is not None:
            return nw.get_native_namespace(frame)
    return active_settings.default_dataframe_backend


def _copy_index(
    output: _SeriesOrFrameT, source: nw.DataFrame | nw.Series, /
) -> _SeriesOrFrameT:
    """Copy the pandas index from one series/dataframe to another.

    For non-pandas backends this is a no-op, since they have no index concept.

    Args:
        output: The narwhals Series or DataFrame to copy the index onto.
        source: The narwhals Series or DataFrame whose index is to be copied.

    Returns:
        The output with the index copied from the source.
    """
    # TODO: Replace once built-in solution is available
    # https://github.com/narwhals-dev/narwhals/issues/3693
    # https://github.com/narwhals-dev/narwhals/issues/3864
    if (index := nw.maybe_get_index(source)) is not None:
        return nw.maybe_set_index(
            output, index=nw.from_native(pd.Series(index), series_only=True)
        )
    return output


def _df_with_backend(obj: _SeriesOrFrameT, backend: IntoBackend, /) -> _SeriesOrFrameT:
    """Convert a narwhals Series/DataFrame to a different native backend.

    Args:
        obj: The narwhals Series/DataFrame to convert.
        backend: The target backend to convert to.

    Returns:
        The input object converted to the specified backend.
    """
    # TODO: Replace once built-in solution is available
    # https://github.com/narwhals-dev/narwhals/issues/3812

    incoming = nw.Implementation.from_backend(nw.get_native_namespace(obj))
    target = nw.Implementation.from_backend(backend)
    if incoming == target:
        return obj

    if {incoming, target} == {nw.Implementation.PANDAS, nw.Implementation.POLARS}:
        import polars as pl

        native_obj = obj.to_native()
        if incoming == nw.Implementation.POLARS:
            converted = native_obj.to_pandas()
        else:
            converted = pl.from_pandas(native_obj, rechunk=False)

        if isinstance(obj, nw.Series):
            return nw.from_native(converted, series_only=True)
        return nw.from_native(converted)

    if isinstance(obj, nw.Series):
        name = obj.name
        return nw.from_dict(obj.to_frame().to_dict(), backend=backend)[name]
    return nw.from_dict(obj.to_dict(), backend=backend)


def _df_equals(
    df1: nw.DataFrame | nw.LazyFrame, df2: nw.DataFrame | nw.LazyFrame, /
) -> bool:
    """Compare eager frames by value and lazy frames by native object identity."""
    # https://github.com/narwhals-dev/narwhals/issues/3715

    if any((l1 := isinstance(df1, nw.LazyFrame), l2 := isinstance(df2, nw.LazyFrame))):
        return l1 and l2 and df1.to_native() is df2.to_native()

    try:
        assert_frame_equal(df1, df2, check_exact=True)
        return True
    except AssertionError:
        return False
