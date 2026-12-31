"""Validation utilities."""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import narwhals.stable.v2 as nw
import numpy as np
from attrs import Attribute

from baybe.exceptions import IncompleteMeasurementsError, InvalidRowsError
from baybe.settings import active_settings

if TYPE_CHECKING:
    from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

    from baybe.objectives.base import Objective
    from baybe.parameters.base import Parameter
    from baybe.searchspace.core import SearchSpace
    from baybe.targets.base import Target


INVALID_NAME_CHARACTER_CATEGORIES: tuple[str, ...] = ("Cc", "Cs")
"""Unicode categories of characters that are not allowed in names.

``Cc`` covers control characters (including the NUL character) and ``Cs`` covers
surrogates, which cannot be encoded as UTF-8."""


def _is_column_pattern(name: str, /) -> bool:
    """Determine if a name would be interpreted as a dataframe column pattern."""
    return name == "*" or (name.startswith("^") and name.endswith("$"))


def _validate_same_dtypes(
    schema: Mapping[str, Any], parameters: Iterable[str], /
) -> None:
    """Validate that the available parameter columns have the same dtype."""
    dtypes = {p: schema[p] for p in parameters if p in schema}
    if len(set(dtypes.values())) > 1:
        raise ValueError(f"Columns must have the same dtype, but got: {dtypes}.")


def validate_not_nan(self: Any, attribute: Attribute, value: Any) -> None:
    """Attrs-compatible validator to forbid 'nan' values."""
    if isinstance(value, float) and math.isnan(value):
        raise ValueError(
            f"The value passed to attribute '{attribute.name}' of class "
            f"'{self.__class__.__name__}' cannot be 'nan'."
        )


def validate_name(  # noqa: DOC101, DOC103
    self: Any, attribute: Attribute, value: str
) -> None:
    """Attrs-compatible validator to forbid names unsupported by dataframe backends.

    Names are used as dataframe column labels and must therefore be handled
    consistently by all backends. The following names are rejected:

    * Empty names.
    * Names containing characters from the Unicode categories listed in
      :data:`INVALID_NAME_CHARACTER_CATEGORIES`, such as the NUL character, which
      cannot be exchanged between backends.
    * The name ``*`` and names starting with ``^`` and ending with ``$``, which
      `polars <https://pola.rs/>`_ interprets as column patterns instead of literal
      labels.

    Raises:
        ValueError: If the name is not supported.
    """
    prefix = (
        f"The name {value!r} passed to attribute '{attribute.alias}' of class "
        f"'{self.__class__.__name__}' is not supported"
    )
    if not value:
        raise ValueError(f"{prefix} because names cannot be empty.")
    if invalid := sorted(
        {
            c
            for c in value
            if unicodedata.category(c) in INVALID_NAME_CHARACTER_CATEGORIES
        }
    ):
        raise ValueError(
            f"{prefix} because it contains characters that cannot be used in "
            f"dataframe column labels: {invalid}. Characters from the following "
            f"Unicode categories are not allowed: "
            f"{INVALID_NAME_CHARACTER_CATEGORIES}."
        )
    if _is_column_pattern(value):
        raise ValueError(
            f"{prefix} because it would be interpreted as a column pattern "
            f"instead of a literal dataframe column label. Names cannot be '*' and "
            f"cannot both start with '^' and end with '$'."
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


def validate_target_input(data: IntoDataFrame, targets: Iterable[Target]) -> None:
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

    data_nw = nw.from_native(data, eager_only=True)
    if data_nw.is_empty():
        raise ValueError("The provided input dataframe cannot be empty.")

    if missing := {t.name for t in targets} - set(data_nw.columns):
        raise ValueError(
            f"The input dataframe is missing columns for the following targets: "
            f"{missing}"
        )

    for t in targets:
        if isinstance(t, NumericalTarget):
            dtype = data_nw[t.name].dtype
            if not (dtype.is_integer() or dtype.is_float() or dtype == nw.Boolean):
                raise TypeError(
                    f"The numerical target '{t.name}' has non-numeric entries in the "
                    f"provided dataframe."
                )
        elif isinstance(t, BinaryTarget):
            allowed = {t.failure_value, t.success_value, np.nan}
            if invalid := set(data_nw[t.name].unique()) - allowed:
                raise ValueError(
                    f"The binary target '{t.name}' has invalid entries {invalid} "
                    f"in the provided dataframe. Allowed values are: {allowed}."
                )


def validate_objective_input(
    data: IntoDataFrame,
    objective: Objective,
    *,
    allow_partial_measurements: bool = False,
) -> None:
    """Validate the input dataframe for the given objective.

    Args:
        data: The input dataframe to be validated.
        objective: The objective to validate against.
        allow_partial_measurements: Whether missing target values are allowed.

    Raises:
        IncompleteMeasurementsError: If the objective requires complete measurements
            but the input dataframe contains missing target values.
    """
    data_nw = nw.from_native(data, eager_only=True).select(
        [t.name for t in objective.targets]
    )
    if (
        not objective.supports_partial_measurements
        and not allow_partial_measurements
        and (
            cols := [
                name
                for name in data_nw.columns
                if (column := data_nw[name]).is_null().any()
                or (column.dtype.is_float() and column.is_nan().any())
            ]
        )
    ):
        raise IncompleteMeasurementsError(
            f"The used objective requires complete measurements of all "
            f"involved targets but the provided dataframe contains missing "
            f"values for the following targets: {cols}"
        )


def validate_parameter_input(
    data: IntoDataFrame,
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
        InvalidRowsError: If a parameter contains values outside its allowed values.
        TypeError: If a parameter contains non-numeric values.
    """
    try:
        data_nw = nw.from_native(data, eager_only=True)
    except nw.exceptions.DuplicateError as ex:
        raise ValueError("The input dataframe contains duplicate column names.") from ex

    is_empty = data_nw.is_empty() or not data_nw.columns
    if is_empty and not allow_empty:
        raise ValueError("The provided input dataframe cannot be empty.")

    if missing := {p.name for p in parameters} - set(data_nw.columns):
        raise ValueError(
            f"The input dataframe is missing columns for the following parameters: "
            f"{missing}"
        )

    if not allow_extra and (
        extra := set(data_nw.columns) - {p.name for p in parameters}
    ):
        raise ValueError(
            f"The input dataframe contains columns that do not correspond to any "
            f"parameter: {extra}"
        )

    if is_empty:
        return

    invalid_positions: set[int] = set()
    for p in parameters:
        column = data_nw[p.name]
        if column.is_null().any() or (
            column.dtype.is_float() and column.is_nan().any()
        ):
            raise ValueError(
                f"The parameter '{p.name}' has missing values in the provided "
                f"dataframe."
            )
        if p.is_numerical and not (
            column.dtype.is_integer()
            or column.dtype.is_float()
            or column.dtype == nw.Boolean
        ):
            raise TypeError(
                f"The numerical parameter '{p.name}' has non-numeric entries in the "
                f"provided dataframe."
            )

        # Check if all rows have valid inputs matching allowed parameter values
        is_valid: Callable[[Any], bool]
        if p.is_numerical:
            if not numerical_measurements_must_be_within_tolerance:
                continue
            is_valid = p.is_in_range
            valid = all(map(is_valid, column.to_list()))
        else:
            from baybe.parameters.base import _EncodedDiscreteParameter

            assert isinstance(p, _EncodedDiscreteParameter)
            values = p.values
            is_valid = values.__contains__
            if (
                isinstance(column.dtype, (nw.String, nw.Categorical, nw.Enum))
                and isinstance(values[0], str)
            ) or (column.dtype == nw.Boolean and isinstance(values[0], bool)):
                valid = column.is_in(values).all()
            else:
                valid = all(map(is_valid, column.to_list()))
        if not valid:
            invalid_positions.update(
                i for i, value in enumerate(column.to_list()) if not is_valid(value)
            )

    if invalid_positions:
        raise InvalidRowsError(
            f"The provided dataframe has {len(invalid_positions)} row(s) containing "
            "invalid parameter values. "
            "The invalid rows are available via the exception's 'invalid_rows' "
            "attribute. "
            "For categorical parameters, values need to exactly match a "
            "valid choice defined in your config. "
            "For numerical parameters, a match is accepted only if "
            "the input value is within the specified tolerance/range. Set "
            "the flag 'numerical_measurements_must_be_within_tolerance' "
            "to 'False' to disable this behavior.",
            data_nw[sorted(invalid_positions)].to_native(),
        )

    if (
        not allow_duplicates
        and data_nw.select([p.name for p in parameters]).is_duplicated().any()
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
    allow_partial_measurements: bool = False,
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
        allow_partial_measurements: Whether missing target values are allowed.

    Returns:
        The preprocessed dataframe.
    """
    if not active_settings.preprocess_dataframes:
        return df

    from baybe.utils.dataframe import _df_with_backend, normalize_input_dtypes

    df_nw = nw.from_native(df, eager_only=True)
    validate_parameter_input(
        df,
        searchspace.parameters,
        numerical_measurements_must_be_within_tolerance,
        allow_extra=allow_extra,
        allow_duplicates=True,
    )
    if objective is not None:
        targets = objective.targets
        validate_target_input(df, targets)
        validate_objective_input(
            df, objective, allow_partial_measurements=allow_partial_measurements
        )
    else:
        targets = ()

    result_pd = normalize_input_dtypes(
        df_nw.to_pandas(), [*searchspace.parameters, *targets]
    )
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
