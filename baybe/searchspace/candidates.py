"""Candidates module for managing lazy candidate generation."""

from __future__ import annotations

import gc
import warnings
from collections.abc import Collection
from typing import Annotated, Protocol, assert_never, get_args, runtime_checkable

import narwhals.stable.v2 as nw
from attr.validators import deep_iterable, instance_of, min_len
from attrs import Attribute, cmp_using, define, evolve, field
from cattrs import override as serialization_override
from narwhals.stable.v2.dependencies import is_into_dataframe
from narwhals.typing import LazyAllowed
from typing_extensions import override

from baybe.constraints import validate_constraints
from baybe.constraints._dataframe import _DataFrameConstraint
from baybe.constraints._rowwise import _RowwiseExpression
from baybe.constraints.base import DiscreteFilteringConstraint
from baybe.exceptions import InfiniteSpaceError
from baybe.parameters.base import DiscreteParameter
from baybe.parameters.utils import sort_parameters
from baybe.searchspace.utils import _make_filtered_cartesian_product
from baybe.searchspace.validation import validate_parameters
from baybe.settings import active_settings
from baybe.utils._types import _NarwhalsFrame
from baybe.utils.basic import to_tuple
from baybe.utils.dataframe import (
    Filter,
    _df_equals,
    _filter_dataframe,
    _join_with_aligned_dtypes,
    _to_narwhals_frame,
    _validate_filter_types,
)
from baybe.utils.validation import validate_parameter_input


@define
class _CandidateCache:
    """Cache the most recently generated candidate frame."""

    @define(frozen=True)
    class _Context:
        """Context used for determining cache invalidation."""

        backend: nw.Implementation
        use_single_precision_numpy: bool
        use_single_precision_dataframes: bool

    _item: tuple[_Context, nw.LazyFrame] | None = field(
        init=False, default=None, repr=False
    )
    """The cached frame and the settings under which it was generated."""

    @property
    def _context(self) -> _Context:
        """The current settings affecting candidate generation."""
        return self._Context(
            backend=nw.Implementation.from_backend(
                active_settings.default_dataframe_backend
            ),
            use_single_precision_numpy=active_settings.use_single_precision_numpy,
            use_single_precision_dataframes=active_settings.use_single_precision_dataframes,
        )

    def get(self) -> nw.LazyFrame | None:
        """Get the cached frame if it matches the current context."""
        item = self._item
        if item is None:
            return None
        context = self._context
        if context != item[0] or context.backend in get_args(LazyAllowed):
            self._item = None
            return None
        return item[1].collect().clone().lazy()

    def set(self, frame: nw.LazyFrame) -> nw.LazyFrame:
        """Cache and copy matching eager-backend frames; otherwise pass through."""
        context = self._context
        if (
            context.backend in get_args(LazyAllowed)
            or frame.implementation != context.backend
        ):
            self._item = None
            return frame
        self._item = (context, frame)
        return frame.collect().clone().lazy()


@runtime_checkable
class CandidatesProtocol(Protocol):
    """Type protocol specifying the interface candidate generators need to implement."""

    # Use slots so that derived classes also remain slotted
    # See also: https://www.attrs.org/en/stable/glossary.html#term-slotted-classes
    __slots__ = ()

    @property
    def parameters(self) -> tuple[DiscreteParameter, ...]:
        """The parameters spanning the space from which candidates are generated."""

    @property
    def is_finite(self) -> bool:
        """Indicates whether the candidate set is finite or infinite."""

    def filter(self, *filters: Filter, exclude: bool = False) -> CandidatesProtocol:
        """Filter the candidate set.

        Multiple filters are combined conjunctively (logical AND), mirroring
        :meth:`narwhals.stable.v2.LazyFrame.filter`.

        Args:
            *filters: One or more filter criteria.
            exclude: If ``True``, exclude rows matching all given filters. Otherwise,
                keep only the matching rows.

        Returns:
            A new candidate representation narrowed by the given filters.
        """

    def _to_lazy(self) -> nw.LazyFrame:
        """Generate all candidates."""


def _validate_filters(
    filters: Collection[Filter], parameters: Collection[DiscreteParameter]
) -> None:
    """Validate filters against candidate parameters.

    Args:
        filters: The filter criteria to validate.
        parameters: The parameters spanning the candidate set.

    Raises:
        ValueError: If a dataframe filter contains unknown columns.
    """
    _validate_filter_types(*filters)
    constraints: list[DiscreteFilteringConstraint] = []
    parameter_names = {parameter.name for parameter in parameters}
    for filter_ in filters:
        match filter_:
            case DiscreteFilteringConstraint():
                constraints.append(filter_)
            case nw.Expr():
                # TODO: https://github.com/emdgroup/baybe/issues/990
                pass
            case _ if is_into_dataframe(filter_):
                columns = set(nw.from_native(filter_, eager_only=True).columns)
                if unknown := columns - parameter_names:
                    raise ValueError(
                        "The dataframe filter contains columns that do not correspond "
                        f"to any parameter: {sorted(unknown)}."
                    )
            case _:
                # TODO[typing]: https://github.com/narwhals-dev/narwhals/issues/4064
                assert_never(filter_)  # type: ignore[arg-type]
    validate_constraints(constraints, parameters)


def _filter_into_table_candidates(
    candidates: CandidatesProtocol, *filters: Filter, exclude: bool
) -> TableCandidates:
    """Filter a candidate set into a new lazy :class:`TableCandidates`.

    Generic fallback used by candidate representations that cannot express the
    given filters as part of their native representation.

    Args:
        candidates: The candidate representation to be filtered.
        *filters: One or more filter criteria.
        exclude: If ``True``, exclude rows matching all given filters. Otherwise,
            keep only the matching rows.

    Returns:
        A new :class:`TableCandidates` object holding the filtered lazy frame.
    """
    _validate_filters(filters, candidates.parameters)
    filtered = _filter_dataframe(candidates._to_lazy(), *filters, exclude=exclude)
    return TableCandidates(candidates.parameters, filtered)


@define(frozen=True)
class NullCandidates(CandidatesProtocol):
    """Sentinel class representing an empty candidate set with no parameters."""

    @override
    @property
    def parameters(self) -> tuple[DiscreteParameter, ...]:
        return ()

    @override
    @property
    def is_finite(self) -> bool:
        return True

    @override
    def filter(self, *filters: Filter, exclude: bool = False) -> CandidatesProtocol:
        _validate_filters(filters, self.parameters)
        return self

    @override
    def _to_lazy(self) -> nw.LazyFrame:
        backend = active_settings.default_dataframe_backend
        return nw.from_dict({}, backend=backend).lazy()


@define(frozen=True)
class ProductCandidates(CandidatesProtocol):
    """Class for managing candidates from (filtered) Cartesian product spaces."""

    parameters: tuple[DiscreteParameter, ...] = field(
        converter=sort_parameters,
        validator=[
            min_len(1),
            deep_iterable(member_validator=instance_of(DiscreteParameter)),
            lambda _, __, x: validate_parameters(x),
        ],
    )
    """See :attr:`CandidatesProtocol.parameters`."""

    filters: tuple[Filter, ...] = field(default=(), converter=to_tuple)
    """Filters to apply to the Cartesian product."""

    _cache: Annotated[_CandidateCache, serialization_override(omit=True)] = field(
        factory=_CandidateCache, init=False, eq=False, repr=False
    )
    """Candidates cache for eager dataframe backends."""

    @filters.validator
    def _validate_filters(self, _: Attribute, value: tuple[Filter, ...]) -> None:  # noqa: DOC101, DOC103
        """Validate filters."""
        _validate_filters(value, self.parameters)

    @override
    @property
    def is_finite(self) -> bool:
        return all(p.is_finite for p in self.parameters)

    @override
    def filter(self, *filters: Filter, exclude: bool = False) -> CandidatesProtocol:
        if not filters:
            raise ValueError("At least one filter must be provided.")

        _validate_filters(filters, self.parameters)
        if not exclude:
            return evolve(self, filters=self.filters + tuple(filters))

        if len(filters) == 1:
            filter_ = filters[0]
            # IMPROVE: Potentially it makes sense to introduce a `negate_filter`
            #    function or even turn the filter type union into an own type declaring
            #    the corresponding methods.
            inverted: DiscreteFilteringConstraint | nw.Expr
            match filter_:
                case DiscreteFilteringConstraint():
                    inverted = evolve(filter_, exclude=not filter_.exclude)
                case nw.Expr():
                    inverted = ~filter_
                case _ if is_into_dataframe(filter_):
                    inverted = _DataFrameConstraint.from_dataframe(
                        filter_, exclude=True
                    )
                case _:
                    # TODO[typing]: https://github.com/narwhals-dev/narwhals/issues/4064
                    assert_never(filter_)  # type: ignore
            return evolve(self, filters=self.filters + (inverted,))

        # TODO: Complementing a multiple filters amounts to a disjunction (De Morgan),
        #   which is not yet expressible symbolically. A composite constraint could
        #   close this gap; until then, use a lazy table.
        backend = active_settings.default_dataframe_backend
        if backend not in get_args(LazyAllowed):
            warnings.warn(
                "Setting 'exclude=True' with multiple filters on an eager-only backend "
                f"like '{backend}' currently requires eager materialization of product "
                "spaces before applying the exclusion filters, which can result in "
                "significant computational overhead.",
                UserWarning,
                stacklevel=2,
            )
        return _filter_into_table_candidates(self, *filters, exclude=exclude)

    @override
    def _to_lazy(self) -> nw.LazyFrame:
        if not self.is_finite:
            raise InfiniteSpaceError(
                "Cannot generate all candidates from an infinite space."
            )
        if (cached := self._cache.get()) is not None:
            return cached
        return self._cache.set(
            _make_filtered_cartesian_product(
                self.parameters, self.filters, backend=nw.Implementation.POLARS
            )
        )


@define(frozen=True)
class TableCandidates(CandidatesProtocol):
    """Class for managing candidates provided in a tabular format.

    .. warning::
        Lazy input receives schema validation only. Content defects (e.g., invalid
        parameter values or duplicate configurations) are not detected.
        If content validation is required, use an eager frame for automatic validation
        or validate lazy input manually before use.
    """

    parameters: tuple[DiscreteParameter, ...] = field(
        converter=sort_parameters,
        validator=[
            min_len(1),
            deep_iterable(member_validator=instance_of(DiscreteParameter)),
            lambda _, __, x: validate_parameters(x),
        ],
    )
    """See :attr:`CandidatesProtocol.parameters`."""

    _dataframe: _NarwhalsFrame = field(
        converter=_to_narwhals_frame,
        eq=cmp_using(eq=_df_equals),
    )
    """The dataframe containing the candidates."""

    @_dataframe.validator
    def _validate_dataframe(self, _: Attribute, value: _NarwhalsFrame) -> None:  # noqa: DOC101, DOC103
        if isinstance(value, nw.LazyFrame):
            columns = set(value.collect_schema().names())
            parameter_names = {parameter.name for parameter in self.parameters}
            if missing := parameter_names - columns:
                raise ValueError(
                    f"The input dataframe is missing columns for the following "
                    f"parameters: {missing}"
                )
            if extra := columns - parameter_names:
                raise ValueError(
                    f"The input dataframe contains columns that do not correspond to "
                    f"any parameter: {extra}"
                )
            # IMPROVE: Content checks require executing the lazy plan. For now, we skip
            #   them to avoid scanning or materializing the input.
            return

        validate_parameter_input(
            value.to_native(),
            self.parameters,
            allow_extra=False,
            allow_empty=True,
        )

        # We need to ensure that all provided values actually comply with the parameter
        # definitions since the latter are taken as source of truth for many downstream
        # operations (e.g. iterating candidates subsets)
        # TODO: This is yet another place where refactored semantics of
        #   `validate_parameter_input` would be needed, i.e. the current tolerance
        #   handling argument is useless here
        for parameter in self.parameters:
            if invalid := set(value[parameter.name]) - set(parameter.active_values):
                raise ValueError(
                    f"The provided dataframe contains values for parameter "
                    f"'{parameter.name}' that are not among its active values. "
                    f"Invalid values: {list(invalid)}. Active values: "
                    f"{parameter.active_values}."
                )

    @override
    @property
    def is_finite(self) -> bool:
        return True

    @override
    def filter(self, *filters: Filter, exclude: bool = False) -> CandidatesProtocol:
        return _filter_into_table_candidates(self, *filters, exclude=exclude)

    @override
    def _to_lazy(self) -> nw.LazyFrame:
        if isinstance(self._dataframe, nw.LazyFrame):
            return self._dataframe
        return self._dataframe.lazy()


def _get_invalid_configurations(
    configurations: nw.DataFrame, candidates: CandidatesProtocol, /
) -> nw.LazyFrame:
    """Return the configurations not contained in a candidate set.

    Args:
        configurations: The parameter configurations to validate.
        candidates: The candidate set to validate against.

    Returns:
        The lazy subset of configurations not contained in the candidates.
    """
    # IMPROVE: For now, we use a generic join-based approach on the lazy dataframe
    #   representation, which works for all candidate types. If needed, we may
    #   specialize the implementation per candidate type and potentially extend the
    #   CandidatesProtocol itself.

    names = [p.name for p in candidates.parameters]
    if not names:
        return configurations.lazy()

    lf = configurations.lazy()
    if not isinstance(candidates, ProductCandidates):
        return lf.join(candidates._to_lazy(), on=names, how="anti")

    # >>>>> Workaround for equivalence class constraints
    # Candidate generation stores only one representative per equivalence class, so a
    # pure membership test rejects equivalent configurations (e.g. permutations).
    # Re-applying the filters avoids those false positives and does not require
    # materializing the product.

    # TODO: This part needs to be reworked, but we wait until the corresponding
    #   constraints are refactored since the "store-one-arbitrary-representative"
    #   approach may be replaced altogether. Potentially, this will allow us to
    #   go back to a pure membership test in the future, provided the candidate
    #   representation can answer it.
    in_grid = _RowwiseExpression(
        names,
        nw.all_horizontal(
            *(
                nw.col(p.name).is_in(list(p.active_values))
                for p in candidates.parameters
            ),
            ignore_nulls=False,
        ),
        supports_partial_schema=True,
    )
    valid = _filter_dataframe(lf, in_grid, *candidates.filters)
    return _join_with_aligned_dtypes(lf, valid, names, how="anti")
    # <<<<<


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
