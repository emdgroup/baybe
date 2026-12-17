"""Validation functionality for search spaces."""

from __future__ import annotations

import warnings
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, TypeVar

import narwhals.stable.v2 as nw
import pandas as pd
from exceptiongroup import ExceptionGroup

from baybe.exceptions import EmptySearchSpaceError, IncompatibilityError
from baybe.parameters.base import Parameter, _EncodedDiscreteParameter
from baybe.parameters.categorical import TaskParameter
from baybe.utils.dataframe import get_transform_objects

if TYPE_CHECKING:
    from narwhals.stable.v2.typing import IntoDataFrame

_T = TypeVar("_T", bound=Parameter)


def validate_parameters(
    parameters: Collection[Parameter], *, allow_empty: bool = False
) -> None:  # noqa: DOC101, DOC103
    """Validate the parameters.

    Args:
        parameters: The parameters to validate.
        allow_empty: Whether to allow an empty parameter collection.

    Raises:
        ValueError: If the given list contains parameters with the same name.
        EmptySearchSpaceError: If no parameter is provided and empty
            collections are explicitly disallowed.
        NotImplementedError: If more than one
            :class:`baybe.parameters.categorical.TaskParameter` is requested.
    """
    if not allow_empty and not parameters:
        raise EmptySearchSpaceError("At least one parameter must be provided.")

    if len([p for p in parameters if isinstance(p, TaskParameter)]) > 1:
        raise NotImplementedError(
            "Currently, at most one task parameter can be considered."
        )

    param_names = [p.name for p in parameters]
    if len(set(param_names)) != len(param_names):
        raise ValueError("All parameters must have unique names.")


def validate_dataframe_active_values(
    df: IntoDataFrame, /, parameters: Sequence[Parameter]
) -> None:
    """Validate a dataframe content against the active values of certain parameters.

    Args:
        df: The dataframe to validate.
        parameters: The parameters to check against.

    Raises:
        ExceptionGroup: Contains a :class:`~baybe.exceptions.IncompatibilityError`
            for each dataframe column with values outside the active values set of
            the corresponding parameter.
    """
    df_nw = nw.from_native(df, eager_only=True)
    exceptions: list[IncompatibilityError] = []

    for param in parameters:
        if isinstance(param, _EncodedDiscreteParameter):
            df_values = set(df_nw[param.name])
            active_values = set(param.active_values)
            if invalid_values := df_values - active_values:
                exceptions.append(
                    IncompatibilityError(
                        f"Dataframe column '{param.name}' contains the following "
                        f"invalid values: {invalid_values}. Only values from the "
                        f"active values of the corresponding parameter are allowed: "
                        f"{param.active_values}."
                    )
                )
    if exceptions:
        raise ExceptionGroup("Dataframe validation errors", exceptions)


def get_transform_parameters(
    parameters: Sequence[_T],
    df: pd.DataFrame,
    allow_missing: bool = False,
    allow_extra: bool = False,
) -> list[_T]:
    """Deprecated!"""  # noqa: D401
    warnings.warn(
        f"The function 'get_transform_parameters' has been deprecated and will be "
        f"removed in a future version. Use '{get_transform_objects.__name__}' instead.",
        DeprecationWarning,
    )
    return get_transform_objects(
        df, parameters, allow_missing=allow_missing, allow_extra=allow_extra
    )
