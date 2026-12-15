"""Row-wise expression constraint."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING, Any

import narwhals.stable.v2 as nw
from attrs import cmp_using, define, field
from attrs.validators import instance_of
from typing_extensions import override

from baybe.constraints.base import DiscreteFilteringConstraint
from baybe.serialization import (
    block_deserialization_hook,
    block_serialization_hook,
    converter,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from narwhals.stable.v2.typing import FrameT


# TODO: Call sites currently must provide the redundant parameters argument inherited
#   from the base class. Remove this requirement when constraints are refactored.
@define(frozen=True)
class _RowwiseExpression(DiscreteFilteringConstraint):
    """An expression explicitly known to select rows independently."""

    expression: nw.Expr = field(
        validator=instance_of(nw.Expr),
        # Narwhals expressions overload equality to construct expressions, hence
        # we compare by identity instead of equality
        eq=cmp_using(eq=lambda left, right: left is right),
        hash=False,
    )
    """The wrapped expression."""

    supports_partial_schema: bool = field(validator=instance_of(bool), kw_only=True)
    """Whether the expression can be evaluated before all columns are present."""

    @property
    @override
    def _is_rowwise(self) -> bool:
        return True

    @override
    def _filter(self, df: FrameT, /) -> FrameT:
        if self._can_evaluate(set(df.columns)):
            dtypes = df.select(self.expression).collect_schema().dtypes()
            if dtypes != [nw.Boolean]:
                raise TypeError(
                    f"The filter expression must evaluate to a single Boolean column, "
                    f"but it evaluates to {len(dtypes)} column(s) of type {dtypes}."
                )
        return super()._filter(df)

    @override
    def _to_matching_expr(self, schema: Mapping[str, Any], /) -> nw.Expr:
        return self.expression.fill_null(False)


converter.register_unstructure_hook(_RowwiseExpression, block_serialization_hook)
converter.register_structure_hook(_RowwiseExpression, block_deserialization_hook)


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
