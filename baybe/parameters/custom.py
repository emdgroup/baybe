"""Custom parameters."""

import gc
from functools import cached_property
from typing import Any

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from attrs import define, field
from attrs.validators import instance_of, min_len
from typing_extensions import override

from baybe.parameters.base import _JOIN_KEY, _EncodedDiscreteParameter
from baybe.parameters.validation import validate_decorrelation
from baybe.settings import active_settings
from baybe.utils.boolean import eq_dataframe
from baybe.utils.dataframe import _df_with_backend, df_uncorrelated_features


def _encoding_table_from_comp_df(
    comp_df: pd.DataFrame, values: nw.Series, /
) -> nw.DataFrame:
    """Build a narwhals encoding table from a pandas-backed exhaustive encoding table.

    Args:
        comp_df: A pandas dataframe whose index holds all experimental parameter values
            and whose columns hold the encoded representation.
        values: The unique experimental values to include in the table.

    Returns:
        A narwhals dataframe with :data:`~baybe.parameters.base._JOIN_KEY` as the
        key column, converted to the same backend as ``values``.

    Raises:
        ValueError: If any values cannot be found in the given dataframe index.
    """
    if invalid := set(values.to_list()) - set(comp_df.index):
        raise ValueError(
            f"Cannot encode the value(s) {invalid}. "
            f"Valid choices are: {set(comp_df.index)}."
        )

    table = nw.from_native(
        comp_df.reset_index(names=_JOIN_KEY), eager_only=True
    ).filter(nw.col(_JOIN_KEY).is_in(values))
    return _df_with_backend(table, nw.get_native_namespace(values)).with_columns(
        nw.col(_JOIN_KEY).cast(values.dtype)
    )


@define(frozen=True, slots=False)
class CustomDiscreteParameter(_EncodedDiscreteParameter):
    """Custom parameters.

    For these parameters, the user can read in a precomputed representation for labels,
    e.g. from quantum chemistry.
    """

    # object variables
    data: pd.DataFrame = field(
        validator=(instance_of(pd.DataFrame), min_len(2)), eq=eq_dataframe
    )
    """A mapping that provides the encoding for all available parameter values."""

    decorrelate: bool | float = field(
        default=True, validator=validate_decorrelation, kw_only=True
    )
    """Specifies the used decorrelation mode for the parameter encoding.

        - ``False``: The encoding is used as is.
        - ``True``: The encoding is decorrelated using a default correlation threshold.
        - float in (0, 1): The encoding is decorrelated using the specified threshold.
    """

    @data.validator
    def _validate_custom_data(  # noqa: DOC101, DOC103
        self, _: Any, value: pd.DataFrame
    ) -> None:
        """Validate the dataframe with the custom representation.

        Raises:
            ValueError: If the dataframe contains non-numeric values.
            ValueError: If the dataframe index contains non-string values.
            ValueError: If the dataframe index contains empty strings.
            ValueError: If the dataframe contains ``NaN``.
            ValueError: If the dataframe index contains duplicates.
            ValueError: If the dataframe contains columns with only one unique value.
            ValueError: If the dataframe contains duplicated rows.
        """
        if value.select_dtypes("number").shape[1] != value.shape[1]:
            raise ValueError(
                f"The custom dataframe for parameter {self.name} contains "
                f"non-numeric values."
            )
        if not all(isinstance(x, str) for x in value.index):
            raise ValueError(
                f"The custom dataframe for parameter {self.name} contains non-string "
                f"index values."
            )
        if not all(len(x) > 0 for x in value.index):
            raise ValueError(
                f"The custom dataframe for parameter {self.name} contains empty string "
                f"index values."
            )
        if not np.isfinite(value.values).all():
            raise ValueError(
                f"The custom dataframe for parameter {self.name} contains nan/infinity "
                f"entries."
            )
        if len(value) != len(set(value.index)):
            raise ValueError(
                f"The custom dataframe for parameter {self.name} contains "
                f"duplicated indices."
            )
        if any(value.nunique() == 1):
            raise ValueError(
                f"The custom dataframe for parameter {self.name} has columns "
                "that contain only a single value and hence carry no information."
            )
        if value.duplicated().any():
            raise ValueError(
                f"The custom dataframe for parameter {self.name} has duplicated rows. "
                f"This is not supported because it can lead to ambiguous computational "
                f"representations of candidate points. Please ensure all labels have a "
                f"unique numerical representation."
            )

    @override
    @property
    def values(self) -> tuple:
        """Returns the representing labels of the parameter."""
        return tuple(self.data.index)

    @cached_property
    def _comp_df(self) -> pd.DataFrame:
        # The encoding is directly provided by the user
        # We prepend the parameter name to the columns names to avoid potential
        # conflicts with other parameters
        comp_df = self.data.rename(columns=lambda x: f"{self.name}_{x}").astype(
            active_settings.DTypeFloatNumpy
        )

        # Get a decorrelated subset of the provided features
        if self.decorrelate:
            if isinstance(self.decorrelate, bool):
                comp_df = df_uncorrelated_features(comp_df)
            else:
                comp_df = df_uncorrelated_features(comp_df, threshold=self.decorrelate)

        return comp_df

    @override
    @property
    def comp_rep_columns(self) -> tuple[str, ...]:
        return tuple(self._comp_df.columns)

    @override
    def _encoding_table(self, values: nw.Series, /) -> nw.DataFrame:
        return _encoding_table_from_comp_df(self._comp_df, values)


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
