"""Custom parameters."""

from __future__ import annotations

import gc
import warnings
from functools import cached_property
from typing import Any, cast

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
from attrs import Converter, cmp_using, define, evolve, field, fields
from cattrs.gen import make_dict_unstructure_fn
from cattrs.gen import override as cattrs_override
from narwhals.stable.v2.typing import IntoDataFrame
from typing_extensions import override

from baybe.parameters.base import _JOIN_KEY, Parameter, _EncodedDiscreteParameter
from baybe.parameters.validation import validate_decorrelation
from baybe.serialization import converter
from baybe.settings import active_settings
from baybe.utils.dataframe import (
    _df_equals,
    _df_with_backend,
    _to_narwhals_frame,
    df_uncorrelated_features,
)

_NAME_KEY = "__name__"
"""Internal placeholder for the parameter name."""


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


def _convert_custom_data(
    data: IntoDataFrame, parameter: CustomDiscreteParameter
) -> IntoDataFrame:
    """Convert the provided data into the internal, name-independent format.

    Args:
        data: The labels and their numerical encodings, with the labels provided in a
            column named after the parameter or under the internal placeholder.
        parameter: The parameter the data belongs to.

    Returns:
        The data with the labels stored under the internal placeholder.

    Raises:
        ValueError: If the dataframe contains no label column.
        ValueError: If the dataframe contains both a label and a placeholder column.
    """
    # >>>>>>>>>> Deprecation
    if (
        isinstance(data, pd.DataFrame)
        and parameter.name not in data.columns
        and _NAME_KEY not in data.columns
        and not isinstance(data.index, pd.RangeIndex)
    ):
        warnings.warn(
            "Using a pandas index for custom parameter labels is deprecated and will "
            f"be removed in a future version. Put the labels in a '{parameter.name}' "
            "column instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        data = data.rename(columns=str).rename_axis(parameter.name).reset_index()
    # <<<<<<<<<< Deprecation
    df = _to_narwhals_frame(data)
    has_name, has_key = parameter.name in df.columns, _NAME_KEY in df.columns
    if has_name and has_key:
        raise ValueError(
            f"The custom dataframe for parameter {parameter.name} contains both a "
            f"'{parameter.name}' and a '{_NAME_KEY}' column. Provide the labels in "
            f"the '{parameter.name}' column only."
        )
    if not (has_name or has_key):
        raise ValueError(
            f"The custom dataframe for parameter {parameter.name} must contain a "
            f"'{parameter.name}' column with parameter labels."
        )
    if has_name:
        df = df.rename({parameter.name: _NAME_KEY})
    return df.to_native()


@define(frozen=True, slots=False)
class CustomDiscreteParameter(_EncodedDiscreteParameter):
    """Custom parameters.

    For these parameters, the user can read in a precomputed representation for labels,
    e.g. from quantum chemistry. The dataframe must contain a column named after the
    parameter holding its labels; the remaining columns contain numeric descriptors.
    """

    _data: IntoDataFrame = field(
        alias="data",
        converter=Converter(_convert_custom_data, takes_self=True),  # type: ignore[misc, call-overload]
        eq=cmp_using(eq=lambda x, y: _df_equals(nw.from_native(x), nw.from_native(y))),
    )
    """The labels and their numerical encodings, independent of the parameter name."""

    decorrelate: bool | float = field(
        default=True, validator=validate_decorrelation, kw_only=True
    )
    """Specifies the used decorrelation mode for the parameter encoding.

        - ``False``: The encoding is used as is.
        - ``True``: The encoding is decorrelated using a default correlation threshold.
        - float in (0, 1): The encoding is decorrelated using the specified threshold.
    """

    @_data.validator
    def _validate_custom_data(  # noqa: DOC101, DOC103, DOC503
        self, _: Any, value: IntoDataFrame
    ) -> None:
        """Validate the dataframe with the custom representation.

        Raises:
            ValueError: If the descriptors are not numeric.
            ValueError: If the labels are not strings.
            ValueError: If the labels contain empty strings.
            ValueError: If the descriptors contain missing or infinite values.
            ValueError: If the labels contain duplicates.
            ValueError: If a descriptor column contains only one unique value.
            ValueError: If there are no descriptors or their rows are duplicated.
            ValueError: If the dataframe has fewer than two rows.
        """
        value = nw.from_native(value, eager_only=True)
        if len(value) < 2:
            raise ValueError("The custom dataframe must contain at least two rows.")
        labels = value[_NAME_KEY].to_list()
        features = value.drop(_NAME_KEY)
        if any(not dtype.is_numeric() for dtype in features.schema.values()):
            raise ValueError(
                f"The custom dataframe for parameter {self.name} contains "
                f"non-numeric values."
            )
        if not all(isinstance(x, str) for x in labels):
            raise ValueError(
                f"The custom dataframe for parameter {self.name} contains non-string "
                f"label values."
            )
        if not all(len(x) > 0 for x in labels):
            raise ValueError(
                f"The custom dataframe for parameter {self.name} contains empty string "
                f"label values."
            )
        if (
            features.null_count().to_numpy().sum()
            or not np.isfinite(features.to_numpy().astype(float)).all()
        ):
            raise ValueError(
                f"The custom dataframe for parameter {self.name} contains nan/infinity "
                f"entries."
            )
        if len(labels) != len(set(labels)):
            raise ValueError(
                f"The custom dataframe for parameter {self.name} contains "
                f"duplicated labels."
            )
        if any(features[col].n_unique() == 1 for col in features.columns):
            raise ValueError(
                f"The custom dataframe for parameter {self.name} has columns "
                "that contain only a single value and hence carry no information."
            )
        if not features.columns or features.is_duplicated().any():
            raise ValueError(
                f"The custom dataframe for parameter {self.name} has duplicated rows. "
                f"This is not supported because it can lead to ambiguous computational "
                f"representations of candidate points. Please ensure all labels have a "
                f"unique numerical representation."
            )

    @property
    def data(self) -> IntoDataFrame:
        """The labels (in a column named after the parameter) and their encodings."""
        # NOTE: A copy is returned so that in-place edits cannot alter the stored
        #   data, keeping it consistent with the cached encoding
        return (
            nw.from_native(self._data, eager_only=True)
            .rename({_NAME_KEY: self.name})
            .clone()
            .to_native()
        )

    @override
    @property
    def values(self) -> tuple:
        """Returns the representing labels of the parameter."""
        return tuple(nw.from_native(self.data, eager_only=True)[self.name].to_list())

    @cached_property
    def _comp_df(self) -> IntoDataFrame:
        # The encoding is directly provided by the user
        # We prepend the parameter name to the columns names to avoid potential
        # conflicts with other parameters
        data = nw.from_native(self.data, eager_only=True).drop(self.name)
        comp_df = (
            data.rename({c: f"{self.name}_{c}" for c in data.columns})
            .with_columns(
                nw.all().cast(
                    nw.Float32
                    if active_settings.use_single_precision_numpy
                    else nw.Float64
                )
            )
            .to_native()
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
        return tuple(nw.from_native(self._comp_df, eager_only=True).columns)

    @override
    def _encoding_table(self, values: nw.Series, /) -> nw.DataFrame:
        labels = nw.from_native(self.data, eager_only=True)[self.name].rename(_JOIN_KEY)
        table = nw.from_native(self._comp_df, eager_only=True).with_columns(labels)
        if invalid := set(values.to_list()) - set(self.values):
            raise ValueError(
                f"Cannot encode the value(s) {invalid}. Valid choices are: "
                f"{set(self.values)}."
            )
        return (
            _df_with_backend(table, nw.get_native_namespace(values))
            .filter(nw.col(_JOIN_KEY).is_in(values.to_list()))
            .with_columns(nw.col(_JOIN_KEY).cast(values.dtype))
        )

    @override
    def is_equivalent(self, other: Parameter) -> bool:
        if type(self) is not type(other):
            return False
        if other.name != self.name and other.name in nw.from_native(self.data).columns:
            return False
        data = nw.from_native(self.data, eager_only=True).rename(
            {self.name: other.name}
        )
        aligned = evolve(self, name=other.name, data=data.to_native())
        return super(CustomDiscreteParameter, aligned).is_equivalent(other)


# Serialize the data with the labels in a column named after the parameter
_unstructure_custom_parameter_fields = make_dict_unstructure_fn(
    CustomDiscreteParameter, converter, _data=cattrs_override(omit=True)
)


def _unstructure_custom_parameter(parameter: CustomDiscreteParameter) -> dict:
    """Unstructure a custom parameter, serializing its data in the public format."""
    dct = _unstructure_custom_parameter_fields(parameter)
    # TODO[typing]: attrs resolves all aliases during class creation, see
    #   https://github.com/python-attrs/attrs/issues/1540
    alias = cast(str, fields(CustomDiscreteParameter)._data.alias)
    dct[alias] = converter.unstructure(parameter.data, IntoDataFrame)
    return dct


converter.register_unstructure_hook(
    CustomDiscreteParameter, _unstructure_custom_parameter
)

# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
