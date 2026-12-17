"""Functionality for managing search spaces."""

from __future__ import annotations

import gc
import warnings
from collections.abc import Collection, Iterable, Iterator, Sequence
from enum import Enum
from itertools import repeat
from typing import TYPE_CHECKING, ClassVar, Self, assert_never

import narwhals.stable.v2 as nw
import pandas as pd
from attrs import define, field, fields
from typing_extensions import override

from baybe.constraints import validate_constraints
from baybe.constraints.base import Constraint
from baybe.exceptions import _UnsupportedSearchSpaceAttributeError
from baybe.parameters import TaskParameter
from baybe.parameters.base import ContinuousParameter, DiscreteParameter, Parameter
from baybe.searchspace.candidates import ProductCandidates, TableCandidates
from baybe.searchspace.continuous import SubspaceContinuous
from baybe.searchspace.discrete import (
    MemorySize,
    SubspaceDiscrete,
    validate_simplex_subspace_from_config,
)
from baybe.searchspace.validation import (
    validate_dataframe_active_values,
    validate_parameters,
)
from baybe.serialization import SerialMixin, converter, select_constructor_hook
from baybe.serialization.core import _CONSTRUCTOR_FIELD
from baybe.utils.basic import IterationMode, iter_indices
from baybe.utils.conversion import to_string

if TYPE_CHECKING:
    from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

    from baybe.parameters.selectors import ParameterSelectorProtocol


class SearchSpaceType(Enum):
    """Enum class for different types of search spaces and respective compatibility."""

    DISCRETE = "DISCRETE"
    """Flag for discrete search spaces resp. compatibility with discrete search
    spaces."""

    CONTINUOUS = "CONTINUOUS"
    """Flag for continuous search spaces resp. compatibility with continuous
    search spaces."""

    EITHER = "EITHER"
    """Flag compatibility with either discrete or continuous, but not hybrid
    search spaces."""

    HYBRID = "HYBRID"
    """Flag for hybrid search spaces resp. compatibility with hybrid search spaces."""


@define(frozen=True)
class SearchSpace(SerialMixin):
    """Class for managing the overall search space.

    The search space might be purely discrete, purely continuous, or hybrid.
    Note that created objects related to the computational representations of parameters
    (e.g., parameter bounds, computational dataframes, etc.) may use a different
    parameter order than what is specified through the constructor: While the
    passed parameter list can contain parameters in arbitrary order, the
    aforementioned objects (by convention) list discrete parameters first, followed
    by continuous ones.
    """

    discrete: SubspaceDiscrete = field(factory=SubspaceDiscrete.empty)
    """The (potentially empty) discrete subspace of the overall search space."""

    continuous: SubspaceContinuous = field(factory=SubspaceContinuous.empty)
    """The (potentially empty) continuous subspace of the overall search space."""

    @override
    def __str__(self) -> str:
        fields = [
            to_string("Search Space Type", self.type.name, single_line=True),
        ]
        if not self.discrete.is_empty:
            fields.append(str(self.discrete))
        if not self.continuous.is_empty:
            fields.append(str(self.continuous))
        return to_string(self.__class__.__name__, *fields)

    def __attrs_post_init__(self):
        validate_parameters(self.parameters)

    def _get_invalid_configurations(self, df: IntoDataFrame, /) -> IntoDataFrame:
        """Return the configurations that do not belong to the search space."""
        df_nw = nw.from_native(df, eager_only=True)
        invalid = [
            nw.from_native(subspace._get_invalid_configurations(df_nw), eager_only=True)
            for subspace in (self.discrete, self.continuous)
            if not subspace.is_empty
        ]
        return nw.concat([df_nw.head(0), *invalid], how="vertical").unique().to_native()

    @classmethod
    def from_parameter(cls, parameter: Parameter) -> SearchSpace:
        """Create a search space from a single parameter.

        Args:
            parameter: The parameter to span the search space.

        Returns:
            The created search space.
        """
        return cls.from_product([parameter])

    @classmethod
    def from_product(
        cls,
        parameters: Sequence[Parameter],
        constraints: Sequence[Constraint] | None = None,
    ) -> Self:
        """Create a search space from a cartesian product.

        In the search space, optional subsequent constraints are applied.
        That is, the discrete subspace becomes the (filtered) cartesian product
        containing all discrete parameter combinations while, analogously, the
        continuous subspace represents the (filtered) cartesian product of all
        continuous parameters.

        Args:
            parameters: The parameters spanning the search space.
            constraints: An optional set of constraints restricting the valid parameter
                space.

        Returns:
            The constructed search space.

        """
        validate_parameters(parameters)
        if constraints:
            validate_constraints(constraints, parameters)
        else:
            constraints = []

        discrete = SubspaceDiscrete.from_product(
            parameters=[p for p in parameters if p.is_discrete],  # type:ignore[misc]
            constraints=[c for c in constraints if c.is_discrete],  # type:ignore[misc]
        )
        continuous = SubspaceContinuous.from_product(
            parameters=[p for p in parameters if p.is_continuous],  # type:ignore[misc]
            constraints=[c for c in constraints if c.is_continuous],  # type:ignore[misc]
        )

        return cls(discrete=discrete, continuous=continuous)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        parameters: Sequence[Parameter],
    ) -> Self:
        """Create a search space from a specified set of parameter configurations.

        The way in which the contents of the columns are interpreted depends on the
        types of the corresponding parameter objects provided. For details, see
        :meth:`baybe.searchspace.discrete.SubspaceDiscrete.from_dataframe` and
        :meth:`baybe.searchspace.continuous.SubspaceContinuous.from_dataframe`.

        Args:
            df: A dataframe whose parameter configurations are used as
                search space specification.
            parameters: The corresponding parameter objects, one for each column
                in the provided dataframe.

        Returns:
            The created search space.

        Raises:
            ValueError: If the dataframe columns do not match with the parameters.
        """
        if {p.name for p in parameters} != set(df.columns.values):
            raise ValueError(
                "The provided dataframe columns must match exactly with the specified "
                "parameter names."
            )

        disc_params = [p for p in parameters if p.is_discrete]
        cont_params = [p for p in parameters if p.is_continuous]

        validate_dataframe_active_values(df, disc_params)

        return cls(
            discrete=SubspaceDiscrete.from_dataframe(
                df[[p.name for p in disc_params]],
                disc_params,  # type:ignore[arg-type]
            ),
            continuous=SubspaceContinuous.from_dataframe(
                df[[p.name for p in cont_params]],
                cont_params,  # type:ignore[arg-type]
            ),
        )

    @property
    def parameters(self) -> tuple[Parameter, ...]:
        """Return the list of parameters of the search space."""
        return (*self.discrete.parameters, *self.continuous.parameters)

    @property
    def constraints(self) -> tuple[Constraint, ...]:
        """Deprecated!"""
        filters_field = fields(ProductCandidates).filters.name
        constraints_field = fields(SubspaceContinuous).constraints.name
        batch_field = fields(SubspaceDiscrete).batch_constraints.name
        warnings.warn(
            f"Accessing '{type(self).__name__}.constraints' is deprecated and "
            f"will no longer be supported in a future version. For discrete spaces, "
            f"the concept of space-filtering constraints is only meaningful when "
            f"working with filtered candidate set representations. For product "
            f"spaces, they can still be accessed via "
            f"'{ProductCandidates.__name__}.{filters_field}'. Discrete batch "
            f"constraints can be retrieved via "
            f"'{SubspaceDiscrete.__name__}.{batch_field}'. For "
            f"continuous constraints, use "
            f"'{SubspaceContinuous.__name__}.{constraints_field}'.",
            DeprecationWarning,
            stacklevel=2,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    rf"Accessing '{type(self.discrete).__name__}\.constraints' "
                    rf"is deprecated and will no longer be supported "
                    rf"in a future version\."
                ),
                category=DeprecationWarning,
            )
            discrete_constraints = self.discrete.constraints
        return (*discrete_constraints, *self.continuous.constraints)

    @property
    def type(self) -> SearchSpaceType:
        """Return the type of the search space."""
        if self.discrete.is_empty and not self.continuous.is_empty:
            return SearchSpaceType.CONTINUOUS
        if not self.discrete.is_empty and self.continuous.is_empty:
            return SearchSpaceType.DISCRETE
        if not self.discrete.is_empty and not self.continuous.is_empty:
            return SearchSpaceType.HYBRID
        raise RuntimeError("This line should be impossible to reach.")

    @property
    def comp_rep_columns(self) -> tuple[str, ...]:
        """The columns spanning the computational representation."""
        return self.discrete.comp_rep_columns + self.continuous.comp_rep_columns

    @property
    def comp_rep_bounds(self) -> IntoDataFrame:
        """The bounds of the computational representation.

        The first row contains the minima and the second row contains the maxima.
        """
        frames = [
            nw.from_native(self.discrete.comp_rep_bounds, eager_only=True),
            nw.from_native(self.continuous.comp_rep_bounds, eager_only=True),
        ]
        return nw.concat(
            [f for f in frames if not f.is_empty()], how="horizontal"
        ).to_native()

    @property
    def scaling_bounds(self) -> IntoDataFrame:
        """The bounds used for scaling the surrogate model input.

        The first row contains the minima and the second row contains the maxima.
        """
        frames = [
            nw.from_native(self.discrete.scaling_bounds, eager_only=True),
            nw.from_native(self.continuous.scaling_bounds, eager_only=True),
        ]
        return nw.concat(
            [f for f in frames if not f.is_empty()], how="horizontal"
        ).to_native()

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Return tuple of parameter names."""
        return self.discrete.parameter_names + self.continuous.parameter_names

    @property
    def _task_parameter(self) -> TaskParameter | None:
        """The (single) task parameter of the space, if it exists."""
        # Currently private since only a temporary solution (--> extension to multiple
        # task parameters needed)
        params = [p for p in self.parameters if isinstance(p, TaskParameter)]

        if not params:
            return None

        assert len(params) == 1  # currently ensured by parameter validation step
        return params[0]

    @property
    def task_idx(self) -> int | None:
        """The column index of the task parameter in computational representation."""
        if (task_param := self._task_parameter) is None:
            return None
        # TODO[11611]: The current approach has three limitations:
        #   1.  It matches by column name and thus assumes that the parameter name
        #       is used as the column name.
        #   2.  It relies on the current implementation detail that discrete parameters
        #       appear first in the computational dataframe.
        #   3.  It assumes there exists exactly one task parameter
        #   --> Fix this when refactoring the data
        return self.discrete.comp_rep_columns.index(task_param.name)

    @property
    def n_tasks(self) -> int:
        """The number of tasks encoded in the search space."""
        # TODO [16932]: This approach only works for a single task parameter. For
        #  multiple task parameters, we need to align what the output should even
        #  represent (e.g. number of combinatorial task combinations, number of
        #  tasks per task parameter, etc).
        if (task_param := self._task_parameter) is None:
            # When there are no task parameters, we effectively have a single task
            return 1
        return len(task_param.values)

    @property
    def n_subsets(self) -> int:
        """The number of subsets defined by the subset structure.

        Returns 0 when there is no subset structure.
        """
        if not self._has_subset_structure:
            return 0
        n_discrete = (
            self.discrete.n_subsets if self.discrete._has_subset_structure else 1
        )
        n_continuous = (
            self.continuous.n_subsets if self.continuous._has_subset_structure else 1
        )
        return n_discrete * n_continuous

    @property
    def _has_subset_structure(self) -> bool:
        """Whether the search space has a subset structure."""
        return (
            self.discrete._has_subset_structure or self.continuous._has_subset_structure
        )

    def _iter_subset_pairs(  # noqa: DOC201, DOC405
        self,
        *,
        mode: IterationMode = "ordered",
    ) -> Iterator[tuple[SubspaceDiscrete, frozenset[str]]]:
        r"""Get an iterator over combined subset configurations.

        Temporary helper until subset iteration can return full search spaces.

        Args:
            mode: The iteration strategy.

                * ``"ordered"``: Iterates all configurations in deterministic order.
                * ``"shuffled"``: Iterates all configurations exactly once in random
                  order.
                * ``"with_replacement"``: Samples with replacement, producing an
                  infinite iterator where each draw is independent.

        Yields:
            A discrete subset and continuous inactive parameters pair.
        """
        # TODO: Elevate the interface to return an `Iterator[Self]` and rename to
        #    `iter_subsets` once the continuous subset iteration has been refactored
        # TODO: Once continuous subset generation has been refactored:
        #   - Harmonize subset iteration mode names across search spaces.

        if not self._has_subset_structure:
            return

        discrete_keys = (
            self.discrete._make_subset_keys().collect()
            if self.discrete._has_subset_structure
            else None
        )
        n_discrete_subsets = (
            len(discrete_keys)
            if discrete_keys is not None
            else int(self.discrete.is_empty or self.discrete._has_candidates())
        )
        if not n_discrete_subsets:
            return

        match mode:
            case "with_replacement":
                discrete_subsets = (
                    self.discrete.iter_subsets(mode="with_replacement")
                    if self.discrete._has_subset_structure
                    else repeat(self.discrete)
                )
                continuous_subsets = self.continuous.inactive_parameter_combinations(
                    mode="replace"
                )
                while True:
                    yield next(discrete_subsets), next(continuous_subsets)

            case "ordered" | "shuffled":
                n_continuous_subsets = (
                    self.continuous.n_subsets
                    if self.continuous._has_subset_structure
                    else 1
                )
                n_combined = n_discrete_subsets * n_continuous_subsets
                for combined_subset_idx in iter_indices(n_combined, mode=mode):
                    discrete_subset_idx, continuous_subset_idx = divmod(
                        combined_subset_idx, n_continuous_subsets
                    )
                    yield (
                        self.discrete
                        if discrete_keys is None
                        else self.discrete._make_subset(
                            discrete_keys[discrete_subset_idx : discrete_subset_idx + 1]
                        ),
                        self.continuous._get_nth_inactive_combination(
                            continuous_subset_idx
                        ),
                    )

            case _:
                assert_never(mode)

    def get_comp_rep_parameter_indices(
        self,
        name_or_selector: str | ParameterSelectorProtocol,
        /,
    ) -> tuple[int, ...]:
        """Find comp-rep column indices for a parameter selection.

        When called with a parameter name, returns the indices for that single
        parameter. When called with a
        :class:`~baybe.parameters.selectors.ParameterSelectorProtocol`,
        returns the combined indices for all matching parameters.

        Args:
            name_or_selector: Either the name of a single parameter or a selector
                that filters parameters to be included.

        Returns:
            A tuple containing the integer indices of the columns in the computational
            representation associated with the selected parameter(s). When a selected
            parameter is not part of the computational representation, it contributes
            no indices.
        """
        if isinstance(name_or_selector, str):
            params: list[Parameter] = [
                p for p in self.parameters if p.name == name_or_selector
            ]
        else:
            params = [p for p in self.parameters if name_or_selector(p)]

        return tuple(
            i
            for p in params
            for i, col in enumerate(self.comp_rep_columns)
            if col in p.comp_rep_columns
        )

    def _get_n_comp_rep_columns(
        self,
        name_or_selector: str | ParameterSelectorProtocol,
        /,
    ) -> int:
        """Get the number of comp-rep columns for a parameter selection.

        Args:
            name_or_selector: Either the name of a single parameter or a selector
                that filters parameters to be included.

        Returns:
            The number of columns in the computational representation associated
            with the selected parameter(s).
        """
        return len(self.get_comp_rep_parameter_indices(name_or_selector))

    @staticmethod
    def estimate_product_space_size(parameters: Iterable[Parameter]) -> MemorySize:
        """Estimate an upper bound for the memory size of a product space.

        Continuous parameters are ignored because creating a continuous subspace has
        no considerable memory footprint.

        Args:
            parameters: The parameters spanning the product space.

        Returns:
            The estimated memory size.
        """
        discrete_parameters = [p for p in parameters if p.is_discrete]
        return SubspaceDiscrete.estimate_product_space_size(discrete_parameters)  # type: ignore[arg-type]

    def transform(
        self,
        df: IntoDataFrameT,
        /,
        *,
        allow_missing: bool = False,
        allow_extra: bool = False,
    ) -> IntoDataFrameT:
        """Transform parameters from experimental to computational representation.

        Args:
            df: The dataframe to be transformed. The allowed columns of the dataframe
                are dictated by the ``allow_missing`` and ``allow_extra`` flags.
            allow_missing: If ``False``, each parameter of the space must have
                exactly one corresponding column in the given dataframe. If ``True``,
                the dataframe may contain only a subset of parameter columns.
            allow_extra: If ``False``, each column present in the dataframe must
                correspond to exactly one parameter of the space. If ``True``, the
                dataframe may contain additional non-parameter-related columns, which
                will be ignored.

        Returns:
            A corresponding dataframe with parameters in computational representation.
        """
        # Potentially existing columns of the respective other subspace would trivially
        # be "extra" columns, so we drop them first. However, in this step, we can
        # ignore if columns are not complete since a proper error will be raised in the
        # corresponding transformation step of each space below.
        nw_df = nw.from_native(df, eager_only=True)
        existing = set(nw_df.columns)
        df_disc_in = nw_df.drop(
            [c for c in self.continuous.parameter_names if c in existing]
        )
        df_cont_in = nw_df.drop(
            [c for c in self.discrete.parameter_names if c in existing]
        )

        # Transform subspaces separately and combine
        return nw.concat(
            [
                nw.from_native(
                    self.discrete.transform(
                        df_disc_in, allow_missing=allow_missing, allow_extra=allow_extra
                    ),
                    eager_only=True,
                ),
                nw.from_native(
                    self.continuous.transform(
                        df_cont_in, allow_missing=allow_missing, allow_extra=allow_extra
                    ),
                    eager_only=True,
                ),
            ],
            how="horizontal",
        ).to_native()

    def get_parameters_by_name(self, names: Sequence[str]) -> tuple[Parameter, ...]:
        """Return parameters with the specified names.

        Args:
            names: Sequence of parameter names.

        Raises:
            ValueError: If a single string is passed instead of a sequence of names.
            ValueError: If any of the names does not belong to the search space.

        Returns:
            The named parameters, in the order of the given names.
        """
        if isinstance(names, str):
            raise ValueError(
                f"'names' must be a sequence of parameter names, not a string. "
                f"Use ('{names}',) to select a single parameter."
            )
        if unknown := [n for n in names if n not in self.parameter_names]:
            raise ValueError(
                f"The '{self.__class__.__name__}' has no parameters named {unknown}."
            )
        # Each subspace only receives its own names, and the input order is restored
        # across the two subspaces afterward
        discrete = [n for n in names if n in self.discrete.parameter_names]
        continuous = [n for n in names if n in self.continuous.parameter_names]
        by_name = {
            p.name: p
            for p in self.discrete.get_parameters_by_name(discrete)
            + self.continuous.get_parameters_by_name(continuous)
        }
        return tuple(by_name[n] for n in names)

    def _drop_parameters(self, names: Collection[str], /) -> _ReducedSearchSpace:
        """Return a reduced search space without the named parameters.

        The returned object exposes only parameter information and blocks
        access to constraints, subspaces, and transformation.

        Args:
            names: The names of the parameters to remove.

        Raises:
            ValueError: If any name does not match a parameter in the space.

        Returns:
            A reduced search space containing only parameter information.
        """
        current_names = {p.name for p in self.parameters}
        names_set = set(names)
        if unknown := names_set - current_names:
            raise ValueError(
                f"Parameter name(s) {unknown} not found in the search space. "
                f"Available: {current_names}."
            )
        remaining = [p for p in self.parameters if p.name not in names_set]

        disc_params = [p for p in remaining if isinstance(p, DiscreteParameter)]
        cont_params = [p for p in remaining if isinstance(p, ContinuousParameter)]

        discrete = (
            SubspaceDiscrete(
                candidates=TableCandidates(
                    disc_params, pd.DataFrame(columns=[p.name for p in disc_params])
                )
            )
            if disc_params
            else SubspaceDiscrete.empty()
        )

        continuous = (
            SubspaceContinuous(parameters=cont_params)
            if cont_params
            else SubspaceContinuous.empty()
        )

        return _ReducedSearchSpace(discrete=discrete, continuous=continuous)


@define(frozen=True, slots=False)
class _ReducedSearchSpace(SearchSpace):
    """A lightweight search space exposing only parameter information.

    Provides access to parameter-related properties needed by kernel factory
    calls. Blocks access to transformation, index-based lookups, and other
    functionality requiring actual candidate data.

    This class is not intended for direct construction. Use
    :meth:`SearchSpace._drop_parameters` instead.
    """

    _ALLOWED_ATTRIBUTES: ClassVar[frozenset[str]] = frozenset(
        {
            "discrete",
            "continuous",
            "parameters",
            "parameter_names",
            "comp_rep_columns",
            "constraints",
            "type",
            "_task_parameter",
            "n_tasks",
            "_get_n_comp_rep_columns",
            "get_parameters_by_name",
            "_ALLOWED_ATTRIBUTES",
        }
    )
    """Attributes accessible on this reduced search space."""

    @override
    def __getattribute__(self, name: str):
        """Guard attribute access, allowing only parameter-related attributes."""
        if name.startswith("__"):
            return object.__getattribute__(self, name)
        allowed = object.__getattribute__(self, "_ALLOWED_ATTRIBUTES")
        if name in allowed:
            return object.__getattribute__(self, name)
        raise _UnsupportedSearchSpaceAttributeError(
            f"'{object.__getattribute__(self, '__class__').__name__}' does not "
            f"support attribute '{name}'. Only parameter information is available."
        )

    @override
    def _get_n_comp_rep_columns(
        self,
        name_or_selector: str | ParameterSelectorProtocol,
        /,
    ) -> int:
        """Get the number of comp-rep columns for a parameter selection.

        Args:
            name_or_selector: Either the name of a single parameter or a selector
                that filters parameters to be included.

        Returns:
            The number of columns in the computational representation associated
            with the selected parameter(s).
        """
        if isinstance(name_or_selector, str):
            params: list[Parameter] = [
                p for p in self.parameters if p.name == name_or_selector
            ]
        else:
            params = [p for p in self.parameters if name_or_selector(p)]
        return sum(len(p.comp_rep_columns) for p in params)


def to_searchspace(
    x: Parameter | SubspaceDiscrete | SubspaceContinuous | SearchSpace, /
) -> SearchSpace:
    """Convert a parameter/subspace into a search space (with search space passthrough)."""  # noqa: E501
    return x if isinstance(x, SearchSpace) else x.to_searchspace()


def validate_searchspace_from_config(specs: dict, _) -> None:
    """Validate the search space specifications while skipping costly creation steps."""
    # Validate product inputs without constructing it
    if specs.get(_CONSTRUCTOR_FIELD, None) == SearchSpace.from_product.__name__:
        parameters = converter.structure(specs["parameters"], list[Parameter])
        validate_parameters(parameters)

        constraints = specs.get("constraints", None)
        if constraints:
            constraints = converter.structure(specs["constraints"], list[Constraint])
            validate_constraints(constraints, parameters)

    else:
        discrete_subspace_specs = specs.get("discrete", {})
        if (
            discrete_subspace_specs.get(_CONSTRUCTOR_FIELD, None)
            == SubspaceDiscrete.from_simplex.__name__
        ):
            # Validate discrete simplex subspace
            _validation_converter = converter.copy()
            _validation_converter.register_structure_hook(
                SubspaceDiscrete, validate_simplex_subspace_from_config
            )
            _validation_converter.structure(discrete_subspace_specs, SubspaceDiscrete)
        else:
            # For all other types, validate by construction
            converter.structure(specs, SearchSpace)


# Register deserialization hook
converter.register_structure_hook(SearchSpace, select_constructor_hook)

# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
