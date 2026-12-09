"""Validation utilities."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from attrs import Attribute

from baybe.exceptions import IncompleteMeasurementsError
from baybe.settings import active_settings

if TYPE_CHECKING:
    from narwhals.stable.v2.typing import IntoDataFrameT

    from baybe.objectives.base import Objective
    from baybe.parameters.base import Parameter
    from baybe.searchspace.core import SearchSpace
    from baybe.targets.base import Target


def _validate_same_dtypes(
    schema: Mapping[str, Any], parameters: Iterable[str], /
) -> None:
    """Validate that the available parameter columns have the same dtype."""
    dtypes = {p: schema[p] for p in parameters if p in schema}
    if len(set(dtypes.values())) > 1:
        raise ValueError(f"Columns must have the same dtype, but got: {dtypes}.")


def _validate_no_missing(df: nw.DataFrame, /) -> None:
    """Reject null and NaN values in columns used to identify duplicate rows.

    These constraints use row values as equality keys, and NaN is not equal to itself.
    Missing values therefore cannot be compared consistently across dataframe backends.

    Args:
        df: The dataframe to validate.

    Raises:
        ValueError: If the dataframe contains null or NaN values.
    """
    checks = []
    for name, dtype in df.schema.items():
        missing = nw.col(name).is_null()
        if dtype.is_numeric() and not dtype.is_decimal():
            missing = missing | nw.col(name).is_nan()
        checks.append(missing.any().alias(name))

    if not checks:
        return

    checked = df.select(checks)
    missing_by_column = zip(checked.columns, checked.row(0), strict=True)
    if columns := sorted(
        name for name, has_missing in missing_by_column if has_missing
    ):
        raise ValueError(
            "Null and NaN values are not supported when applying this constraint; "
            f"found missing values in columns {columns}."
        )


def validate_not_nan(self: Any, attribute: Attribute, value: Any) -> None:
    """Attrs-compatible validator to forbid 'nan' values."""
    if isinstance(value, float) and math.isnan(value):
        raise ValueError(
            f"The value passed to attribute '{attribute.name}' of class "
            f"'{self.__class__.__name__}' cannot be 'nan'."
        )


def _make_restricted_float_validator(
    allow_nan: bool, allow_inf: bool
) -> Callable[[Any, Attribute, Any], None]:
    """Make an attrs-compatible validator for restricted floats.

    Args:
        allow_nan: If False, validated values cannot be 'nan'.
        allow_inf: If False, validated values cannot be 'inf' or '-inf'.

    Raises:
        ValueError: If no float range restriction is in place.

    Returns:
        The validator.
    """
    if allow_nan and allow_inf:
        raise ValueError(
            "The requested validator would not restrict the float range. "
            "Hence, you can use `attrs.validators.instance_of(float)` instead."
        )

    def validator(self: Any, attribute: Attribute, value: Any) -> None:
        if not isinstance(value, float):
            raise ValueError(
                f"Values assigned to attribute '{attribute.name}' of class "
                f"'{self.__class__.__name__}' must be of type 'float'. "
                f"Given: {value} (type: {type(value)})"
            )
        if not allow_inf and math.isinf(value):
            raise ValueError(
                f"Values assigned to attribute '{attribute.name}' of class "
                f"'{self.__class__.__name__}' cannot be 'inf' or '-inf'."
            )
        if not allow_nan and math.isnan(value):
            raise ValueError(
                f"Values assigned to attribute '{attribute.name}' of class "
                f"'{self.__class__.__name__}' cannot be 'nan'."
            )

    return validator


finite_float = _make_restricted_float_validator(allow_nan=False, allow_inf=False)
"""Validator for finite (i.e., non-nan and non-infinite) floats."""

non_nan_float = _make_restricted_float_validator(allow_nan=False, allow_inf=True)
"""Validator for non-nan floats."""

non_inf_float = _make_restricted_float_validator(allow_nan=True, allow_inf=False)
"""Validator for non-infinite floats."""


def validate_target_input(data: pd.DataFrame, targets: Iterable[Target]) -> None:
    """Validate input dataframe columns corresponding to targets.

    Args:
        data: The input dataframe to be validated.
        targets: The allowed targets.

    Raises:
        ValueError: If the data is empty.
        ValueError: If the data misses columns for a target.
        TypeError: If any numerical target data contain non-numeric values.
        ValueError: If any binary target data contain values not part of the targets'
            allowed values or NaN.
    """
    from baybe.targets import BinaryTarget, NumericalTarget

    if data.empty:
        raise ValueError("The provided input dataframe cannot be empty.")

    if missing := {t.name for t in targets} - set(data.columns):
        raise ValueError(
            f"The input dataframe is missing columns for the following targets: "
            f"{missing}"
        )

    for t in targets:
        if isinstance(t, NumericalTarget):
            if data[t.name].dtype.kind not in "iufb":
                raise TypeError(
                    f"The numerical target '{t.name}' has non-numeric entries in the "
                    f"provided dataframe."
                )
        elif isinstance(t, BinaryTarget):
            allowed = {t.failure_value, t.success_value, np.nan}
            if invalid := set(data[t.name].unique()) - allowed:
                raise ValueError(
                    f"The binary target '{t.name}' has invalid entries {invalid} "
                    f"in the provided dataframe. Allowed values are: {allowed}."
                )


def validate_objective_input(data: pd.DataFrame, objective: Objective) -> None:
    """Validate the input dataframe for the given objective.

    Args:
        data: The input dataframe to be validated.
        objective: The objective to validate against.

    Raises:
        IncompleteMeasurementsError: If the objective requires complete measurements
            but the input dataframe contains missing target values.
    """
    data = data[[t.name for t in objective.targets]]
    if not objective.supports_partial_measurements and (
        cols := data.columns[data.isna().any()].tolist()
    ):
        raise IncompleteMeasurementsError(
            f"The used objective requires complete measurements of all "
            f"involved targets but the provided dataframe contains missing "
            f"values for the following targets: {cols}"
        )


def validate_parameter_input(
    data: pd.DataFrame,
    parameters: Sequence[Parameter],
    numerical_measurements_must_be_within_tolerance: bool = False,
    *,
    allow_extra: bool = True,
    allow_empty: bool = False,
    allow_duplicates: bool = False,
) -> None:
    """Validate input dataframe columns corresponding to parameters.

    Args:
        data: The input dataframe to be validated.
        parameters: The allowed parameters.
        numerical_measurements_must_be_within_tolerance: If ``True``, numerical
            parameter values must match to parameter values within the
            parameter-specific tolerance.
        allow_extra: If ``False``, the dataframe is not allowed to contain columns that
            do not correspond to any parameter.
        allow_empty: If ``True``, an empty dataframe with the correct columns is
            accepted. If ``False``, an empty dataframe always raises.
        allow_duplicates: If ``False``, the dataframe is not allowed to contain
            duplicate parameter configurations (i.e., rows where the corresponding
            parameter values coincide).

    Raises:
        ValueError: If the data is empty and ``allow_empty`` is ``False``.
        ValueError: If the data misses columns for a parameter.
        ValueError: If the data contains columns that do not correspond to any parameter
            and the corresponding check is enabled.
        ValueError: If the dataframe contains duplicate column names.
        ValueError: If the data contains duplicate parameter configurations and the
            corresponding check is enabled.
        ValueError: If a parameter contains NaN.
        TypeError: If a parameter contains non-numeric values.
    """
    if data.empty and not allow_empty:
        raise ValueError("The provided input dataframe cannot be empty.")

    if len(data.columns) != len(set(data.columns)):
        raise ValueError("The input dataframe contains duplicate column names.")

    if missing := {p.name for p in parameters} - set(data.columns):
        raise ValueError(
            f"The input dataframe is missing columns for the following parameters: "
            f"{missing}"
        )

    if not allow_extra and (extra := set(data.columns) - {p.name for p in parameters}):
        raise ValueError(
            f"The input dataframe contains columns that do not correspond to any "
            f"parameter: {extra}"
        )

    if data.empty:
        return

    for p in parameters:
        if data[p.name].isna().any():
            raise ValueError(
                f"The parameter '{p.name}' has missing values in the provided "
                f"dataframe."
            )
        if p.is_numerical and (data[p.name].dtype.kind not in "iufb"):
            raise TypeError(
                f"The numerical parameter '{p.name}' has non-numeric entries in the "
                f"provided dataframe."
            )

        # Check if all rows have valid inputs matching allowed parameter values
        if p.is_numerical:
            valid = (
                not numerical_measurements_must_be_within_tolerance
                or data[p.name].map(p.is_in_range).all()
            )
        else:
            from baybe.parameters.base import _EncodedDiscreteParameter

            assert isinstance(p, _EncodedDiscreteParameter)
            valid = data[p.name].isin(p.values).all()
        if not valid:
            raise ValueError(
                f"The provided dataframe has invalid values for parameter '{p.name}'. "
                f"For categorical parameters, values need to exactly match a "
                f"valid choice defined in your config. "
                f"For numerical parameters, a match is accepted only if "
                f"the input value is within the specified tolerance/range. Set "
                f"the flag 'numerical_measurements_must_be_within_tolerance' "
                f"to 'False' to disable this behavior."
            )

    if (
        not allow_duplicates
        and data.duplicated(subset=[p.name for p in parameters]).any()
    ):
        raise ValueError(
            "The input dataframe must not contain duplicate parameter configurations."
        )


def validate_object_names(objects: Iterable[Parameter | Target], /) -> None:
    """Validate that the provided objects have unique names.

    Args:
        objects: An iterable containing a combination of parameters and targets.

    Raises:
        ValueError: If two or more objects have the same name.
    """
    names = [obj.name for obj in objects]
    if len(names) != len(set(names)):
        duplicates = {name for name in names if names.count(name) > 1}
        raise ValueError(
            f"All parameters and targets must have unique names. The following names "
            f"appear multiple times: {duplicates}."
        )


def preprocess_dataframe(
    df: IntoDataFrameT,
    /,
    searchspace: SearchSpace,
    objective: Objective | None = None,
    numerical_measurements_must_be_within_tolerance: bool = True,
    *,
    allow_extra: bool = True,
) -> IntoDataFrameT:
    """Preprocess an experimental dataframe by validating and normalizing its contents.

    Checks that the dataframe contains all required columns for the given
    parameters/objective and adjusts their dtypes accordingly.
    No-op if dataframe preprocessing is disabled in the settings.

    Args:
        df: The dataframe to preprocess.
        searchspace: The search space to validate the dataframe columns against.
        objective: The objective to validate the dataframe columns against.
        numerical_measurements_must_be_within_tolerance:
            See :meth:`validate_parameter_input`.
        allow_extra: Whether to allow columns that do not correspond to parameters.

    Returns:
        The preprocessed dataframe.
    """
    from baybe.utils.dataframe import _df_with_backend, normalize_input_dtypes

    df_nw = nw.from_native(df, eager_only=True)
    df_pd = df_nw.to_pandas()

    if not active_settings.preprocess_dataframes:
        return df

    validate_parameter_input(
        df_pd,
        searchspace.parameters,
        numerical_measurements_must_be_within_tolerance,
        allow_extra=allow_extra,
        allow_duplicates=True,
    )
    if objective is not None:
        targets = objective.targets
        validate_target_input(df_pd, targets)
        validate_objective_input(df_pd, objective)
    else:
        targets = ()

    result_pd = normalize_input_dtypes(df_pd, [*searchspace.parameters, *targets])
    return _df_with_backend(
        nw.from_native(result_pd, eager_only=True), df_nw.implementation
    ).to_native()


def validate_is_finite(  # noqa: DOC101, DOC103
    _: Any, attribute: Attribute, value: float | Sequence[float]
) -> None:
    """Validate that ``value`` contains no resp. is not infinity/nan.

    Raises:
        ValueError: If ``value`` contains infinity/nan.
    """
    if not np.isfinite(value).all():
        raise ValueError(
            f"Cannot assign the following values containing infinity/nan to "
            f"'{attribute.alias}': {value}."
        )


def validate_unique_values(  # noqa: DOC101, DOC103
    _: Any, attribute: Attribute, value: Collection
) -> None:
    """Validate that there are no duplicates in ``value``.

    Raises:
        ValueError: If there are duplicates in ``value``.
    """
    duplicates = [item for item, count in Counter(value).items() if count > 1]
    if duplicates:
        raise ValueError(
            f"Entries appearing multiple times: {duplicates}. "
            f"All entries of '{attribute.alias}' must be unique."
        )
