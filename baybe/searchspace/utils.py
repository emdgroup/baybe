"""Utilities for search space construction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeVar

import narwhals.stable.v2 as nw
import numpy as np
from narwhals.stable.v2.dependencies import is_into_dataframe

from baybe.constraints.base import DiscreteConstraint, DiscreteFilteringConstraint
from baybe.exceptions import IncompatibleArgumentError
from baybe.parameters.base import DiscreteParameter
from baybe.settings import active_settings
from baybe.utils.dataframe import (
    Filter,
    _apply_filter,
    _df_with_backend,
    _filter_dataframe,
    _infer_backend,
    _partition_filters,
)

if TYPE_CHECKING:
    from narwhals.stable.v2.typing import (
        EagerAllowed,
        IntoBackend,
        IntoDataFrame,
        IntoFrame,
    )

_T = TypeVar("_T")


def select_via_flat_index(flat_idx: int, /, groups: Sequence[Sequence[_T]]) -> list[_T]:
    """Select one element per group using a flat Cartesian-product index.

    Maps a single integer index over the Cartesian product of ``groups`` to the
    corresponding element from each group via :func:`numpy.unravel_index`.

    Examples:
        >>> groups = [[0, 1], ["a", "b"]]
        >>> select_via_flat_index(0, groups)
        [0, 'a']
        >>> select_via_flat_index(1, groups)
        [0, 'b']
        >>> select_via_flat_index(2, groups)
        [1, 'a']
        >>> select_via_flat_index(3, groups)
        [1, 'b']

    Args:
        flat_idx: The flat index into the Cartesian product of all groups.
        groups: The groups to select from, one element selected per group.

    Returns:
        A list of selected elements, one per group.
    """
    shape = tuple(len(g) for g in groups)
    indices = np.unravel_index(flat_idx, shape)
    return [group[int(idx)] for group, idx in zip(groups, indices)]


def optimize_parameter_order(
    parameters: Sequence[DiscreteParameter],
    constraints: Sequence[DiscreteConstraint],
) -> list[DiscreteParameter]:
    """Determine a heuristic parameter ordering for Cartesian-product construction.

    Parameters involved in constraints are placed first, ordered so that the
    parameters completing the most constraints come earliest. Parameters not
    involved in any constraint are placed last.

    Args:
        parameters: The discrete parameters.
        constraints: The discrete constraints.

    Returns:
        The parameters in an order optimized for incremental constraint
        filtering.
    """
    if not constraints:
        return list(parameters)

    # Compute which parameter names each constraint needs
    constraint_params = [c._required_parameters for c in constraints]

    # Separate constrained from unconstrained parameters
    all_constrained_names = set().union(*constraint_params)
    unconstrained = [p for p in parameters if p.name not in all_constrained_names]

    # Greedy ordering: at each step, pick the parameter whose addition
    # completes (is the last missing parameter for) the most constraints.
    # Ties are broken by picking the parameter with fewest active values
    # (smallest expansion factor during cross-merging).
    ordered: list[DiscreteParameter] = []
    available: set[str] = set()
    remaining = [p for p in parameters if p.name in all_constrained_names]

    while remaining:
        best_param = None
        best_score = (-1, float("inf"))  # (completions, -active_values)

        for param in remaining:
            candidate_available = available | {param.name}
            completions = sum(
                1
                for cp in constraint_params
                if cp <= candidate_available and not cp <= available
            )
            n_values = len(param.active_values)
            score = (completions, -n_values)
            if score > best_score:
                best_score = score
                best_param = param

        assert best_param is not None
        ordered.append(best_param)
        available.add(best_param.name)
        remaining.remove(best_param)

    # Unconstrained parameters go last
    ordered.extend(unconstrained)
    return ordered


def _can_apply_filter(frame: nw.LazyFrame, filter_: nw.Expr | IntoDataFrame, /) -> bool:
    """Indicate whether a non-constraint filter can be applied to the frame."""
    if isinstance(filter_, nw.Expr):
        try:
            frame.select(filter_).collect_schema()
        except nw.exceptions.ColumnNotFoundError:
            return False
        return True

    available = set(frame.collect_schema().names())
    return set(nw.from_native(filter_, eager_only=True).columns) <= available


def _apply_evaluable_filters(
    frame: nw.LazyFrame,
    filters: Sequence[Filter],
    *,
    sequential: bool = False,
) -> tuple[nw.LazyFrame, list[Filter]]:
    """Apply evaluable filters and return those still pending.

    Args:
        frame: The frame to filter.
        filters: The filters to consider.
        sequential: If ``True``, stop at the first filter that cannot yet be fully
            applied so that the given order is preserved. Otherwise, all evaluable
            filters are applied.

    Returns:
        The filtered frame and the filters that are not yet fully applied.

    Raises:
        RuntimeError: If a constraint cannot be evaluated despite all required columns
            being available.
    """
    available = set(frame.collect_schema().names())
    pending: list[Filter] = []
    for index, filter_ in enumerate(filters):
        if isinstance(filter_, DiscreteFilteringConstraint):
            missing = filter_._required_parameters - available
            evaluable = filter_._can_evaluate(available)
            if not evaluable and not missing:
                raise RuntimeError(
                    f"{filter_.__class__.__name__} at index position {index} cannot "
                    f"be evaluated even though all required columns are available."
                )
        else:
            missing = set()
            evaluable = _can_apply_filter(frame, filter_)

        if evaluable:
            frame = _apply_filter(frame, filter_)

        if missing or not evaluable:
            if sequential:
                return frame, list(filters[index:])
            pending.append(filter_)
    return frame, pending


def _make_filtered_cartesian_product(
    parameters: Sequence[DiscreteParameter],
    filters: Sequence[Filter],
    initial_df: IntoFrame | None = None,
    *,
    backend: EagerAllowed | None = None,
    incremental: bool = True,
) -> nw.LazyFrame:
    """Create a filtered Cartesian product.

    Commutative filters are applied before non-commutative filters, preserving the
    provided order within each group.

    Args:
        parameters: The discrete parameters to combine.
        filters: The filters to apply to the product.
        initial_df: An optional starting frame, whose columns are cross-joined with the
            parameter values. Lazy frames must already use the construction backend.
        backend: An optional backend to use while constructing the product. If omitted,
            the backend is inferred from the initial frame (when provided) or from the
            active settings (when no initial frame is provided).
        incremental: If ``True``, apply constraints as soon as they can be evaluated.
            Set to ``False`` to build the full Cartesian product before filtering.

    Returns:
        The filtered Narwhals lazy frame.

    Raises:
        ValueError: If the initial dataframe contains a column with the same name as
            one of the parameters.
        IncompatibleArgumentError: If a lazy initial dataframe requires cross-backend
            conversion.
    """
    # Resolve backends
    construction_backend: IntoBackend = backend or _infer_backend(initial_df)
    return_backend = active_settings.default_dataframe_backend

    # Prepare the optional starting frame
    initial_columns: list[str] = []
    if initial_df is not None:
        initial_frame = nw.from_native(initial_df)
        initial_columns = initial_frame.columns
        initial_column_names = set(initial_columns)
        parameter_names = {parameter.name for parameter in parameters}
        if overlap := initial_column_names.intersection(parameter_names):
            raise ValueError(
                "The column names of the initial dataframe must be disjoint from the "
                f"parameter names, but these names overlap: {sorted(overlap)}."
            )

        if initial_frame.implementation != nw.Implementation.from_backend(
            construction_backend
        ):
            if isinstance(initial_frame, nw.LazyFrame):
                raise IncompatibleArgumentError(
                    "Changing the backend of a lazy initial dataframe is not "
                    "supported because conversion would require collecting it."
                )
            initial_frame = _df_with_backend(initial_frame, construction_backend)
    else:
        initial_frame = None

    # Normalize dataframe filters
    filters = [
        _df_with_backend(
            # TODO: https://github.com/narwhals-dev/narwhals/issues/4064
            # pyrefly: ignore[no-matching-overload]
            nw.from_native(filter_, eager_only=True),
            construction_backend,
        )
        if is_into_dataframe(filter_)
        else filter_
        for filter_ in filters
    ]

    # Prepare one frame per parameter
    constraints = [f for f in filters if isinstance(f, DiscreteFilteringConstraint)]
    ordered_parameters = optimize_parameter_order(parameters, constraints)
    frames = [
        nw.from_dict(
            {parameter.name: parameter.active_values}, backend=construction_backend
        ).lazy()
        for parameter in ordered_parameters
    ]

    if initial_frame is not None:
        frames.insert(0, initial_frame.lazy())

    if not frames:
        return nw.from_dict({}, backend=return_backend).lazy()

    # Construct the product and apply filters
    product = frames[0]
    if not incremental:
        for frame in frames[1:]:
            product = product.join(frame, how="cross")
        product = _filter_dataframe(product, *filters)

    else:
        commutative_filters, non_commutative_filters = _partition_filters(filters)
        pending_commutative = list(commutative_filters)
        pending_non_commutative = list(non_commutative_filters)

        for next_frame in [None, *frames[1:]]:
            if next_frame is not None:
                product = product.join(next_frame, how="cross")

            if pending_commutative:
                product, pending_commutative = _apply_evaluable_filters(
                    product, pending_commutative
                )
            if not pending_commutative and pending_non_commutative:
                product, pending_non_commutative = _apply_evaluable_filters(
                    product, pending_non_commutative, sequential=True
                )

        # The full schema is now available, so remaining filters cannot become
        # evaluable later. Apply them once to raise the usual error for invalid filters.
        pending_filters = [*pending_commutative, *pending_non_commutative]
        if pending_filters:
            product = _filter_dataframe(product, *pending_filters)

    # Restore the original column order after parameter reordering
    if parameters:
        columns = [*initial_columns, *(parameter.name for parameter in parameters)]
        product = product.select(columns)

    # Return the product in the configured backend
    if nw.Implementation.from_backend(construction_backend) != return_backend:
        return _df_with_backend(product.collect(), return_backend).lazy()
    return product
