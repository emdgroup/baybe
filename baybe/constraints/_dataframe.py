"""Dataframe-based filtering constraint."""

from __future__ import annotations

import gc
import math
from typing import TYPE_CHECKING, Self

import narwhals.stable.v2 as nw
from attrs import Attribute, cmp_using, define, field
from attrs.validators import instance_of
from typing_extensions import override

from baybe.constraints.base import DiscreteFilteringConstraint
from baybe.utils.dataframe import (
    _df_equals,
    _df_with_backend,
    _filter_by_dataframe,
    _to_narwhals_frame,
)

if TYPE_CHECKING:
    from narwhals.stable.v2.typing import FrameT, IntoDataFrame


# TODO: Keep private until constraints are refactored. The current design requires
#   an unnecessary parameters argument and, consequently, a from_dataframe factory.
@define(frozen=True)
class _DataFrameConstraint(DiscreteFilteringConstraint):
    """Filter parameter configurations by matching rows of an eager dataframe.

    The dataframe and tolerances must not be mutated while used as a cache key.
    """

    dataframe: nw.DataFrame = field(
        converter=_to_narwhals_frame,
        validator=instance_of(nw.DataFrame),
        eq=cmp_using(eq=_df_equals),
        hash=False,
    )
    """The rows to match, possibly referencing only a subset of parameters."""

    tolerances: dict[str, float] = field(
        factory=dict, converter=dict, hash=False, kw_only=True
    )
    """Absolute matching tolerances for the specified columns."""

    @dataframe.validator
    def _validate_dataframe(self, _: Attribute, value: nw.DataFrame) -> None:
        if not value.columns:
            raise ValueError("The dataframe must have at least one column.")
        if set(value.columns) != set(self.parameters):
            raise ValueError(
                "The dataframe columns must match the constraint parameters."
            )

    @tolerances.validator
    def _validate_tolerances(self, _: Attribute, value: dict[str, float]) -> None:
        if not set(value) <= set(self.parameters):
            raise ValueError("Tolerance columns must be dataframe columns.")
        invalid = {
            name: tolerance
            for name, tolerance in value.items()
            if not math.isfinite(tolerance) or tolerance < 0
        }
        if invalid:
            raise ValueError(
                f"Tolerances must be finite and non-negative. Invalid: {invalid}."
            )
        if not self.dataframe.is_empty() and any(
            not self.dataframe.schema[name].is_numeric() for name in value
        ):
            raise ValueError("Tolerance columns must contain numerical values.")

    @property
    @override
    def _is_rowwise(self) -> bool:
        return True

    @classmethod
    def from_dataframe(
        cls,
        dataframe: IntoDataFrame | nw.DataFrame,
        /,
        *,
        exclude: bool = False,
        tolerances: dict[str, float] | None = None,
    ) -> Self:
        """Create a constraint from an eager dataframe."""
        frame = nw.from_native(dataframe, eager_only=True)
        return cls(
            parameters=tuple(frame.columns),
            dataframe=frame,
            exclude=exclude,
            tolerances=tolerances or {},  # type: ignore[arg-type]  # mypy inference
        )

    @override
    def _can_evaluate(self, available: set[str], /) -> bool:
        return self._required_parameters <= available or (
            not self.exclude and bool(self._required_parameters & available)
        )

    @override
    def _filter(self, df: FrameT, /) -> FrameT:
        available = set(df.collect_schema().names())
        if not self._can_evaluate(available):
            missing = self._required_parameters - available
            raise ValueError(
                f"'{self.__class__.__name__}' requires columns {missing}, "
                f"which are missing from the provided dataframe."
            )
        columns = [name for name in self.dataframe.columns if name in available]
        tolerances = {
            name: self.tolerances[name] for name in columns if name in self.tolerances
        }
        return _filter_by_dataframe(
            df,
            _df_with_backend(
                self.dataframe.select(columns), nw.get_native_namespace(df)
            ),
            exclude=self.exclude,
            tolerances=tolerances,
        )


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
