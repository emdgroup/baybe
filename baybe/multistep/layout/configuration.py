"""Configuration space and configuration-level acquisitions for multi-step networks."""

from __future__ import annotations

import gc
import hashlib
import inspect
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from attrs import define, evolve, field
from attrs import fields as attrs_fields
from attrs.validators import deep_iterable, instance_of
from typing_extensions import override

from baybe.acquisition.acqfs import (
    qExpectedImprovement as BayBEqExpectedImprovement,
)
from baybe.acquisition.acqfs import (
    qLogExpectedImprovement as BayBEqLogExpectedImprovement,
)
from baybe.acquisition.base import AcquisitionFunction
from baybe.acquisition.utils import convert_acqf
from baybe.exceptions import (
    IncompatibilityError,
    IncompatibleAcquisitionFunctionError,
    ModelNotTrainedError,
    UnidentifiedSubclassError,
)
from baybe.parameters.base import DiscreteParameter, Parameter
from baybe.parameters.categorical import CategoricalParameter, TaskParameter
from baybe.parameters.custom import CustomDiscreteParameter
from baybe.parameters.enum import CategoricalEncoding
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
    _FixedNumericalContinuousParameter,
)
from baybe.parameters.substance import SubstanceParameter
from baybe.parameters.utils import sort_parameters
from baybe.utils.dataframe import get_transform_objects

if TYPE_CHECKING:
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.models.model import Model
    from torch import Tensor

    from baybe.multistep.dag import MultiStepDAG
    from baybe.multistep.model import MultiStepModel
    from baybe.multistep.model.paths import _NetworkSamplingCache
    from baybe.objectives.base import Objective
    from baybe.parameters.selectors import ParameterSelectorProtocol


def _ordered_parameters(parameters: Sequence[Parameter]) -> tuple[Parameter, ...]:
    """Return parameters in search-space order: discrete first, then continuous."""
    return (
        *sort_parameters([p for p in parameters if p.is_discrete]),
        *sort_parameters([p for p in parameters if p.is_continuous]),
    )


def _normalize_comp_rep_column_selection(
    columns: Sequence[str] | None,
) -> tuple[str, ...] | None:
    """Normalize an optional ordered computational-column selection."""
    if columns is None:
        return None
    if isinstance(columns, str):
        raise TypeError("Computational-representation columns must be a sequence.")
    result = tuple(columns)
    if any(not isinstance(column, str) or not column for column in result):
        raise ValueError(
            "Computational-representation column names must be nonempty strings."
        )
    return result


def _derive_seed(base_seed: int, *parts: str) -> int:
    """Derive a stable nonnegative PCG64 seed from explicit components."""
    payload = ":".join((str(base_seed), *parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _validate_supported_parameter(parameter: Parameter) -> None:
    """Reject parameter types and encodings outside the product-free contract.

    Strict fit-context validation accepts continuous inputs with numerical bounds,
    including fixed inputs. Sampling and optimization support are governed
    separately by :meth:`_ConfigurationSpace.validate_sampling_parameters` and
    :meth:`_ConfigurationSpace.validate_optimization_parameters`.

    Args:
        parameter: The parameter whose type and encoding are validated.

    Raises:
        IncompatibilityError: If the parameter type or encoding is unsupported.
    """
    if isinstance(parameter, TaskParameter):
        raise IncompatibilityError(
            f"Parameter '{parameter.name}' is a '{TaskParameter.__name__}', which is "
            f"not supported by the product-free input layout."
        )
    if isinstance(
        parameter,
        (
            NumericalContinuousParameter,
            NumericalDiscreteParameter,
            _FixedNumericalContinuousParameter,
        ),
    ):
        return
    if isinstance(parameter, (CustomDiscreteParameter, SubstanceParameter)):
        return
    if isinstance(parameter, CategoricalParameter):
        if parameter.encoding not in (
            CategoricalEncoding.OHE,
            CategoricalEncoding.INT,
        ):
            raise IncompatibilityError(
                f"Parameter '{parameter.name}' uses the unsupported categorical "
                f"encoding '{parameter.encoding}'."
            )
        return
    raise IncompatibilityError(
        f"Parameter '{parameter.name}' of type '{type(parameter).__name__}' is not "
        f"supported by the product-free input layout. Supported types are "
        f"'{NumericalContinuousParameter.__name__}', "
        f"'{_FixedNumericalContinuousParameter.__name__}', "
        f"'{NumericalDiscreteParameter.__name__}', and "
        f"'{CategoricalParameter.__name__}' with OHE or INT encoding, or "
        f"'{CustomDiscreteParameter.__name__}' or "
        f"'{SubstanceParameter.__name__}'."
    )


def _validate_active_levels(parameter: Parameter) -> None:
    """Check that every declared active level has a complete encoding row.

    Args:
        parameter: The parameter whose active levels are validated.

    Raises:
        IncompatibilityError: If the parameter declares no active levels or an
            active level is missing from the parameter's computational
            representation.
    """
    if not isinstance(parameter, DiscreteParameter):
        return

    active_values = parameter.active_values
    if not active_values:
        raise IncompatibilityError(
            f"Discrete parameter '{parameter.name}' must declare at least one active "
            f"level."
        )

    encoded_levels = set(parameter.comp_df.index)
    unknown = [value for value in active_values if value not in encoded_levels]
    if unknown:
        raise IncompatibilityError(
            f"Parameter '{parameter.name}' declares active levels without a "
            f"computational-representation row: {unknown}."
        )


def _validate_parameter_definitions(parameters: Sequence[Parameter]) -> None:
    """Validate names, levels, encodings, and generated columns parameter-wise.

    Args:
        parameters: The parameter definitions to validate.

    Raises:
        IncompatibilityError: If names or generated comp-rep columns are not
            unique, or a parameter is unsupported.
    """
    duplicate_names = sorted(
        name for name, count in Counter(p.name for p in parameters).items() if count > 1
    )
    if duplicate_names:
        raise IncompatibilityError(
            f"Parameter names must be unique in the product-free input layout, but "
            f"found duplicates: {duplicate_names}."
        )

    for parameter in parameters:
        _validate_supported_parameter(parameter)
        _validate_active_levels(parameter)

    columns = [
        column for parameter in parameters for column in parameter.comp_rep_columns
    ]
    duplicate_columns = sorted(
        column for column, count in Counter(columns).items() if count > 1
    )
    if duplicate_columns:
        raise IncompatibilityError(
            f"Computational-representation columns of the product-free input layout "
            f"collide: {duplicate_columns}."
        )


@define(frozen=True, slots=False)
class _DiscreteParameterView:
    """Read-only parameter view used by factories that inspect discrete inputs.

    This is deliberately not a :class:`~baybe.searchspace.discrete.SubspaceDiscrete`:
    it exposes the parameter definitions already owned by the layout and never a
    candidate table or product.
    """

    parameters: tuple[DiscreteParameter, ...] = field(converter=tuple)
    """The discrete parameter definitions of the underlying layout."""


@define(frozen=True, slots=False)
class _ConfigurationSpace:
    """Describe configuration columns without enumerating their global product.

    The layout serves both complete-configuration workflows and the product-free
    surrogate fit. It uses the parameter definitions and their complete
    computational-representation data frames as the single source for names,
    ordering, columns, scaling bounds, and transformations.
    """

    parameters: tuple[Parameter, ...] = field(
        converter=tuple, validator=deep_iterable(instance_of(Parameter))
    )
    """Parameters in constructor order."""

    _selected_comp_rep_columns: tuple[str, ...] | None = field(
        default=None,
        converter=_normalize_comp_rep_column_selection,
        kw_only=True,
        repr=False,
    )
    """Optional ordered projection of the full parameter representations."""

    parameter_names: tuple[str, ...] = field(init=False)
    """Experimental parameter names in constructor order."""

    comp_rep_columns: tuple[str, ...] = field(init=False)
    """Computational representation column names."""

    _comp_parameters: tuple[Parameter, ...] = field(init=False, repr=False)
    """Parameters in computational representation order."""

    discrete_dims: Mapping[int, tuple[float, ...]] = field(init=False)
    """Numerical discrete values keyed by their computational dimension."""

    _bounds: pd.DataFrame = field(init=False, repr=False, eq=False)
    """The private bounds frame returned defensively by :attr:`bounds`."""

    def __deepcopy__(self, memo: dict[int, Any]) -> _ConfigurationSpace:
        """Share the immutable layout instead of copying a mapping proxy.

        The layout is frozen and exposes defensive copies of its only mutable
        member, so a deep copy of a retained surrogate can safely reference the
        same layout.
        """
        return self

    def __attrs_post_init__(self) -> None:
        """Derive immutable layout metadata from the owned parameters."""
        comp_parameters = _ordered_parameters(self.parameters)
        discrete = tuple(p for p in comp_parameters if isinstance(p, DiscreteParameter))
        continuous = tuple(
            p
            for p in comp_parameters
            if isinstance(
                p, (NumericalContinuousParameter, _FixedNumericalContinuousParameter)
            )
        )
        object.__setattr__(self, "_comp_parameters", comp_parameters)
        object.__setattr__(
            self, "parameter_names", tuple(p.name for p in self.parameters)
        )

        full_columns = tuple(
            column for p in comp_parameters for column in p.comp_rep_columns
        )
        selected_columns = self._selected_comp_rep_columns
        if selected_columns is None:
            columns = full_columns
        else:
            duplicates = sorted(
                column
                for column, count in Counter(selected_columns).items()
                if count > 1
            )
            unknown = sorted(set(selected_columns) - set(full_columns))
            if duplicates or unknown:
                raise IncompatibilityError(
                    "The computational-representation projection contains "
                    f"duplicate columns {duplicates} or unknown columns {unknown}."
                )
            columns = selected_columns
        object.__setattr__(self, "comp_rep_columns", columns)

        bounds_by_column: dict[str, tuple[float, float]] = {}
        dims: dict[int, tuple[float, ...]] = {}
        for parameter in discrete:
            comp_values = parameter.comp_df
            lower_values = comp_values.min(axis=0).astype(float)
            upper_values = comp_values.max(axis=0).astype(float)
            bounds_by_column.update(
                {
                    column: (float(lower_values[column]), float(upper_values[column]))
                    for column in parameter.comp_rep_columns
                }
            )
            if isinstance(parameter, NumericalDiscreteParameter):
                if parameter.name in columns:
                    dims_index = columns.index(parameter.name)
                    dims.setdefault(
                        dims_index, tuple(float(value) for value in parameter.values)
                    )
        for continuous_parameter in continuous:
            bounds = getattr(continuous_parameter, "bounds", None)
            if bounds is None:
                raise IncompatibilityError(
                    "Continuous parameter "
                    f"'{continuous_parameter.name}' has no numerical bounds."
                )
            lo, hi = bounds.to_tuple()
            bounds_by_column[continuous_parameter.name] = (float(lo), float(hi))

        lower = [bounds_by_column[column][0] for column in columns]
        upper = [bounds_by_column[column][1] for column in columns]

        object.__setattr__(self, "discrete_dims", MappingProxyType(dims))
        object.__setattr__(
            self,
            "_bounds",
            pd.DataFrame([lower, upper], index=["min", "max"], columns=columns),
        )

    @classmethod
    def from_dag(cls, dag: MultiStepDAG) -> _ConfigurationSpace:
        """Create a factorized layout from every DAG-owned parameter.

        This permissive constructor also covers parameter types that the
        product-free surrogate fit does not support. Use :meth:`from_parameters`
        for fit contexts.

        Args:
            dag: The multi-step DAG supplying node-owned parameters.

        Returns:
            A factorized layout in the established BayBE computational order.
        """
        return cls(parameters=tuple(dag.parameter_by_name.values()))

    @classmethod
    def from_parameters(
        cls,
        parameters: Sequence[Parameter],
        *,
        comp_rep_columns: Sequence[str] | None = None,
    ) -> _ConfigurationSpace:
        """Create a strict fit-context layout from parameter definitions.

        Unlike :meth:`from_dag`, this constructor enforces the product-free fit
        contract: only supported parameter types and encodings are accepted, every
        discrete parameter needs an active level, and parameter names and generated
        comp-rep columns must be unique. An optional projection may retain an ordered
        subset of the generated comp-rep columns without changing the experimental
        parameter identities.

        Args:
            parameters: The parameters spanning the layout.
            comp_rep_columns: Optional ordered subset of generated computational
                columns.

        Returns:
            The immutable fit-context layout.

        Raises:
            IncompatibilityError: If parameters or the computational-representation
                projection are unsupported or inconsistent.
            TypeError: If ``comp_rep_columns`` is not a sequence.
            ValueError: If a computational-representation column name is invalid.
        """
        parameters = tuple(parameters)
        _validate_parameter_definitions(parameters)
        selected_columns = _normalize_comp_rep_column_selection(comp_rep_columns)
        ordered_parameters = _ordered_parameters(parameters)
        if selected_columns is not None:
            full_columns = tuple(
                column
                for parameter in ordered_parameters
                for column in parameter.comp_rep_columns
            )
            duplicates = sorted(
                column
                for column, count in Counter(selected_columns).items()
                if count > 1
            )
            unknown = sorted(set(selected_columns) - set(full_columns))
            if duplicates or unknown:
                raise IncompatibilityError(
                    "The computational-representation projection contains "
                    f"duplicate columns {duplicates} or unknown columns {unknown}."
                )
        return cls(
            parameters=ordered_parameters,
            selected_comp_rep_columns=selected_columns,
        )

    @property
    def _continuous_parameters(
        self,
    ) -> tuple[NumericalContinuousParameter | _FixedNumericalContinuousParameter, ...]:
        """The continuous parameters in computational representation order."""
        return tuple(
            parameter
            for parameter in self._comp_parameters
            if isinstance(
                parameter,
                (NumericalContinuousParameter, _FixedNumericalContinuousParameter),
            )
        )

    @property
    def _discrete_parameters(self) -> tuple[DiscreteParameter, ...]:
        """The discrete parameters in computational representation order."""
        return tuple(
            parameter
            for parameter in self._comp_parameters
            if isinstance(parameter, DiscreteParameter)
        )

    @property
    def _task_parameter(self) -> TaskParameter | None:
        """The task parameter of the layout, if it has one."""
        parameters = [
            parameter
            for parameter in self.parameters
            if isinstance(parameter, TaskParameter)
        ]
        if not parameters:
            return None
        if len(parameters) > 1:
            raise IncompatibilityError(
                "The input layout must not contain more than one task parameter."
            )
        return parameters[0]

    def active_levels(self, name: str) -> tuple[Any, ...]:
        """Return the active levels of a discrete parameter.

        Args:
            name: The parameter name.

        Returns:
            The active levels in the parameter's stable level order.

        Raises:
            IncompatibilityError: If the parameter is unknown or not discrete.
        """
        try:
            parameter = next(
                parameter for parameter in self.parameters if parameter.name == name
            )
        except StopIteration as ex:
            raise IncompatibilityError(f"Unknown parameter '{name}'.") from ex

        if not isinstance(parameter, DiscreteParameter):
            raise IncompatibilityError(
                f"Parameter '{name}' is not a discrete parameter and has no levels."
            )
        return tuple(parameter.active_values)

    @property
    def bounds(self) -> pd.DataFrame:
        """Return computational-representation bounds as a defensive copy."""
        return self._bounds.copy(deep=True)

    @property
    def discrete(self) -> _DiscreteParameterView:
        """The discrete-parameter view of the layout."""
        return _DiscreteParameterView(self._discrete_parameters)

    @property
    def n_tasks(self) -> int:
        """The number of tasks encoded in the layout."""
        if (task_param := self._task_parameter) is None:
            return 1
        return len(task_param.values)

    @property
    def scaling_bounds(self) -> pd.DataFrame:
        """The bounds used for scaling the surrogate model input."""
        return self.bounds

    @property
    def task_idx(self) -> int | None:
        """The computational column index of the task parameter, if available."""
        if (task_param := self._task_parameter) is None:
            return None
        if task_param.name not in self.comp_rep_columns:
            return None
        return self.comp_rep_columns.index(task_param.name)

    def _drop_parameters(self, names: Collection[str], /) -> _ConfigurationSpace:
        """Return a layout without the named parameters.

        Args:
            names: The names of the parameters to remove.

        Raises:
            ValueError: If any name does not match a parameter in the layout.

        Returns:
            A new layout containing only the remaining parameter definitions.
        """
        current_names = set(self.parameter_names)
        names_set = set(names)
        if unknown := names_set - current_names:
            raise ValueError(
                f"Parameter name(s) {sorted(unknown)} not found in the input layout. "
                f"Available: {sorted(current_names)}."
            )
        remaining = tuple(
            parameter
            for parameter in self.parameters
            if parameter.name not in names_set
        )
        if self._selected_comp_rep_columns is None:
            selected_columns = None
        else:
            remaining_columns = {
                column
                for parameter in remaining
                for column in parameter.comp_rep_columns
            }
            selected_columns = tuple(
                column
                for column in self._selected_comp_rep_columns
                if column in remaining_columns
            )
        return _ConfigurationSpace(
            remaining,
            selected_comp_rep_columns=selected_columns,
        )

    def get_comp_rep_parameter_indices(
        self,
        name_or_selector: str | ParameterSelectorProtocol,
        /,
    ) -> tuple[int, ...]:
        """Find comp-rep column indices for a parameter selection.

        Unknown parameter names and selectors without matches yield an empty tuple,
        matching :class:`~baybe.searchspace.core.SearchSpace`.

        Args:
            name_or_selector: Either the name of a single parameter or a selector
                that filters parameters to be included.

        Returns:
            The integer indices of the selected comp-rep columns.
        """
        if isinstance(name_or_selector, str):
            parameters = [
                parameter
                for parameter in self.parameters
                if parameter.name == name_or_selector
            ]
        else:
            parameters = [
                parameter
                for parameter in self.parameters
                if name_or_selector(parameter)
            ]

        columns = self.comp_rep_columns
        return tuple(
            index
            for parameter in parameters
            for index, column in enumerate(columns)
            if column in parameter.comp_rep_columns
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
            The number of selected comp-rep columns.
        """
        return len(self.get_comp_rep_parameter_indices(name_or_selector))

    def get_parameters_by_name(self, names: Sequence[str]) -> tuple[Parameter, ...]:
        """Return parameters with the specified names.

        Unknown names are ignored, matching
        :class:`~baybe.searchspace.core.SearchSpace`.

        Args:
            names: Sequence of parameter names.

        Returns:
            The named parameters in computational representation order.
        """
        return tuple(
            parameter for parameter in self._comp_parameters if parameter.name in names
        )

    def sample(self, *, sampling_seed: int, n_rows: int = 1) -> pd.DataFrame:
        """Draw independent uniform samples per parameter.

        Args:
            sampling_seed: Non-negative integer seed for the local random generator.
            n_rows: The number of configuration rows to sample.

        Returns:
            Experimental-representation configuration rows.

        Raises:
            TypeError: If the seed is not an integer.
            ValueError: If the seed is negative or the row count is less than one.
        """
        if isinstance(sampling_seed, bool) or not isinstance(sampling_seed, int):
            raise TypeError("sampling_seed must be a non-negative integer.")
        if sampling_seed < 0:
            raise ValueError("sampling_seed must be a non-negative integer.")
        if n_rows < 1:
            raise ValueError("n_rows must be at least 1.")

        rng = np.random.default_rng(sampling_seed)
        values: dict[str, Any] = {}
        for parameter in self.parameters:
            if isinstance(parameter, DiscreteParameter):
                allowed = parameter.active_values
                values[parameter.name] = [
                    allowed[int(index)]
                    for index in rng.integers(len(allowed), size=n_rows)
                ]
            else:
                assert isinstance(parameter, NumericalContinuousParameter)
                lower, upper = parameter.bounds.to_tuple()
                values[parameter.name] = rng.uniform(lower, upper, size=n_rows)
        return pd.DataFrame(values, index=range(n_rows), columns=self.parameter_names)

    def transform(
        self,
        frame: pd.DataFrame,
        /,
        *,
        allow_missing: bool = False,
        allow_extra: bool = False,
    ) -> pd.DataFrame:
        """Transform parameters from experimental to computational representation.

        Args:
            frame: The dataframe to be transformed.
            allow_missing: If ``False``, each parameter of the layout must have
                exactly one corresponding column in the given dataframe. If ``True``,
                the dataframe may contain only a subset of parameter columns.
            allow_extra: If ``False``, each column present in the dataframe must
                correspond to exactly one parameter of the layout. If ``True``, the
                dataframe may contain additional non-parameter-related columns,
                which will be ignored.

        Returns:
            A corresponding dataframe with parameters in computational
            representation.

        Raises:
            IncompatibilityError: If parameter columns are invalid.
            TypeError: If ``frame`` is not a dataframe.
            ValueError: If the frame columns do not match the layout.
        """
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Configurations to transform must be a pandas DataFrame.")
        if not frame.columns.is_unique:
            raise IncompatibilityError(
                "Configuration frame parameter columns must be unique."
            )

        discrete_names = [parameter.name for parameter in self._discrete_parameters]
        continuous_names = [parameter.name for parameter in self._continuous_parameters]
        discrete_input = frame.drop(columns=continuous_names, errors="ignore")
        continuous_input = frame.drop(columns=discrete_names, errors="ignore")
        discrete = self._transform_discrete(
            discrete_input, allow_missing=allow_missing, allow_extra=allow_extra
        )
        continuous = self._transform_continuous(
            continuous_input, allow_missing=allow_missing, allow_extra=allow_extra
        )
        comp_rep = pd.concat([discrete, continuous], axis=1)
        columns = [column for column in self.comp_rep_columns if column in comp_rep]
        return comp_rep[columns]

    def _transform_discrete(
        self,
        frame: pd.DataFrame,
        /,
        *,
        allow_missing: bool,
        allow_extra: bool,
    ) -> pd.DataFrame:
        """Transform the discrete part like :class:`SubspaceDiscrete`."""
        parameters = get_transform_objects(
            frame,
            self._discrete_parameters,
            allow_missing=allow_missing,
            allow_extra=allow_extra,
        )
        if len(frame) < 1:
            return pd.DataFrame(index=frame.index)

        frames = [
            parameter.transform(frame[parameter.name]) for parameter in parameters
        ]
        comp_rep = pd.concat(frames, axis=1) if frames else pd.DataFrame()
        available = {
            column for parameter in parameters for column in parameter.comp_rep_columns
        }
        columns = [column for column in self.comp_rep_columns if column in available]
        return comp_rep[columns]

    def _transform_continuous(
        self,
        frame: pd.DataFrame,
        /,
        *,
        allow_missing: bool,
        allow_extra: bool,
    ) -> pd.DataFrame:
        """Transform the continuous part like :class:`SubspaceContinuous`."""
        parameters = get_transform_objects(
            frame,
            self._continuous_parameters,
            allow_missing=allow_missing,
            allow_extra=allow_extra,
        )
        available = {parameter.name for parameter in parameters}
        columns = [column for column in self.comp_rep_columns if column in available]
        return frame[columns]

    def validate(self, configuration: Mapping[str, Any]) -> None:
        """Validate exact parameter keys and values without mutating the input.

        Args:
            configuration: A mapping from every owned parameter name to a value.

        Raises:
            IncompatibilityError: If keys, types, finiteness, or values are invalid.
        """
        if not isinstance(configuration, Mapping):
            raise TypeError("A configuration must be a mapping of parameter values.")
        expected = set(self.parameter_names)
        received = set(configuration)
        if missing := sorted(expected - received):
            raise IncompatibilityError(
                f"Configuration is missing parameter(s): {missing}."
            )
        if extra := sorted(received - expected):
            raise IncompatibilityError(
                f"Configuration contains unknown parameter(s): {extra}."
            )

        for parameter in self.parameters:
            value = configuration[parameter.name]
            if parameter.is_numerical:
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise IncompatibilityError(
                        f"Numerical parameter '{parameter.name}' requires a real value."
                    )
                if not isfinite(float(value)):
                    raise IncompatibilityError(
                        f"Numerical parameter '{parameter.name}' must be finite."
                    )
            if isinstance(parameter, NumericalDiscreteParameter):
                is_valid = value in parameter.values
            else:
                is_valid = parameter.is_in_range(value)
            if not is_valid:
                raise IncompatibilityError(
                    f"Value {value!r} is outside the allowed values or bounds of "
                    f"parameter '{parameter.name}'."
                )

    def validate_sampling_parameters(self) -> None:
        """Reject parameter kinds unsupported by random configuration sampling.

        Raises:
            IncompatibilityError: If an owned parameter is neither discrete nor
                numerical continuous, or is a task parameter.
        """
        unsupported = [
            parameter.name
            for parameter in self.parameters
            if isinstance(parameter, TaskParameter)
            or not isinstance(
                parameter, (DiscreteParameter, NumericalContinuousParameter)
            )
        ]
        if unsupported:
            raise IncompatibilityError(
                "Full-configuration random sampling supports non-task discrete "
                "parameters and numerical continuous parameters; "
                f"unsupported: {unsupported}."
            )

    def validate_optimization_parameters(self) -> None:
        """Reject parameter kinds that cannot be optimized as full configurations.

        Discrete parameters are optimized through one integer code per active level,
        while numerical continuous parameters retain their native bounded coordinate.

        Raises:
            IncompatibilityError: If a parameter is unsupported by the configuration
                optimizer.
        """
        unsupported = [
            parameter.name
            for parameter in self.parameters
            if isinstance(parameter, TaskParameter)
            or not isinstance(
                parameter, (DiscreteParameter, NumericalContinuousParameter)
            )
        ]
        if unsupported:
            raise IncompatibilityError(
                "Full-configuration optimization supports discrete parameters and "
                "numerical continuous parameters; "
                f"unsupported: {unsupported}."
            )


_ALLOWED_ACQUISITIONS = (BayBEqExpectedImprovement, BayBEqLogExpectedImprovement)
_LOG_EI_OPTIONS: dict[str, Any] = {
    "fat": True,
    "tau_relu": 1e-6,
    "tau_max": 1e-2,
}
_MIXED_OPTIMIZER_OPTIONS = frozenset(
    {
        "initialization_strategy",
        "maxiter_alternating",
        "maxiter_discrete",
        "maxiter_continuous",
        "tol",
        "batch_limit",
        "init_batch_limit",
        "num_spray_points",
        "max_discrete_values",
    }
)


def _require_parameters(function: Any, required: set[str], *, label: str) -> None:
    """Raise a compatibility error when an installed API lacks required keywords."""
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError) as ex:
        raise IncompatibleAcquisitionFunctionError(
            f"Cannot verify the installed BoTorch API for {label}."
        ) from ex
    if not required <= set(parameters):
        missing = sorted(required - set(parameters))
        raise IncompatibleAcquisitionFunctionError(
            f"The installed BoTorch API for {label} lacks required options {missing}."
        )


def _require_documented_options(
    function: Any, required: frozenset[str], *, label: str
) -> None:
    """Require explicit documentation for every option passed through a mapping."""
    documentation = inspect.getdoc(function)
    missing = sorted(
        option
        for option in required
        if documentation is None or option not in documentation
    )
    if missing:
        raise IncompatibleAcquisitionFunctionError(
            f"Cannot verify required {label} options {missing} from the installed API."
        )


def validate_configuration_optimization_api(
    acquisition_function: AcquisitionFunction | str,
    *,
    has_discrete_parameters: bool,
    batch_size: int = 1,
    has_multi_output: bool = False,
    has_feasibility: bool = False,
    allow_general: bool = True,
) -> AcquisitionFunction:
    """Resolve an acquisition and verify configuration-optimization capabilities.

    Args:
        acquisition_function: BayBE acquisition instance or its registered name.
        has_discrete_parameters: Whether mixed alternating optimization is required.
        batch_size: Number of configurations optimized jointly.
        has_multi_output: Whether the DAG objective returns multiple outputs.
        has_feasibility: Whether global feasibility weighting is required.
        allow_general: Whether acquisitions other than qEI/qLogEI may be used.

    Returns:
        The resolved BayBE acquisition.

    Raises:
        IncompatibleAcquisitionFunctionError: If the acquisition, requested batch,
            objective, feasibility contract, or installed BoTorch API is unsupported.
        TypeError: If ``batch_size`` is not an integer.
        ValueError: If ``batch_size`` is less than one.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    try:
        acquisition = convert_acqf(acquisition_function)
    except (TypeError, ValueError, KeyError) as ex:
        raise IncompatibleAcquisitionFunctionError(
            f"Cannot resolve configuration acquisition {acquisition_function!r}."
        ) from ex
    if not allow_general and type(acquisition) not in _ALLOWED_ACQUISITIONS:
        raise IncompatibleAcquisitionFunctionError(
            "Complete-configuration recommendations support only BayBE qEI and "
            "qLogEI acquisitions."
        )
    if batch_size > 1 and not acquisition.supports_batching:
        raise IncompatibleAcquisitionFunctionError(
            f"Acquisition '{type(acquisition).__name__}' does not support the "
            f"requested batch_size={batch_size}."
        )
    if (
        has_discrete_parameters
        and batch_size > 1
        and not (acquisition.supports_pending_experiments)
    ):
        raise IncompatibleAcquisitionFunctionError(
            f"Acquisition '{type(acquisition).__name__}' does not support pending "
            "experiments required for mixed-space batch optimization."
        )
    if has_multi_output and not acquisition.supports_multi_output:
        raise IncompatibleAcquisitionFunctionError(
            f"Acquisition '{type(acquisition).__name__}' does not support the DAG's "
            "multi-output objective."
        )
    if has_feasibility:
        from ..acquisition.base import _resolve_score_scale

        try:
            _resolve_score_scale(acquisition)
        except IncompatibilityError as ex:
            raise IncompatibleAcquisitionFunctionError(
                f"Acquisition '{type(acquisition).__name__}' does not declare a "
                "supported nonnegative gain scale for global feasibility weighting."
            ) from ex

    if isinstance(acquisition, _ALLOWED_ACQUISITIONS):
        try:
            from botorch.acquisition.logei import qLogExpectedImprovement
            from botorch.acquisition.monte_carlo import qExpectedImprovement
            from botorch.sampling.get_sampler import get_sampler
        except ImportError as ex:
            raise IncompatibleAcquisitionFunctionError(
                "The installed BoTorch version lacks an API required for complete-"
                "configuration optimization."
            ) from ex

        _require_parameters(
            get_sampler, {"posterior", "sample_shape", "seed"}, label="get_sampler"
        )
        acquisition_class = (
            qExpectedImprovement
            if isinstance(acquisition, BayBEqExpectedImprovement)
            else qLogExpectedImprovement
        )
        required_acquisition_args = {"model", "best_f", "sampler", "objective"}
        if isinstance(acquisition, BayBEqLogExpectedImprovement):
            required_acquisition_args.update(_LOG_EI_OPTIONS)
        _require_parameters(
            acquisition_class,
            required_acquisition_args,
            label=acquisition_class.__name__,
        )
    else:
        _validate_general_acquisition_api(acquisition)

    _validate_optimizer_api(
        has_discrete_parameters=has_discrete_parameters, batch_size=batch_size
    )
    return acquisition


def _validate_general_acquisition_api(acquisition: AcquisitionFunction) -> None:
    """Verify that the registered BoTorch acquisition can be built from DAG data.

    Args:
        acquisition: The resolved BayBE acquisition to validate.

    Raises:
        IncompatibleAcquisitionFunctionError: If BoTorch cannot provide the
            acquisition or the standard builder cannot supply its required arguments.
    """
    from baybe.acquisition.base import _get_botorch_acqf_class

    try:
        botorch_acquisition = _get_botorch_acqf_class(type(acquisition))
    except (ImportError, UnidentifiedSubclassError) as ex:
        raise IncompatibleAcquisitionFunctionError(
            f"No installed BoTorch acquisition supports BayBE "
            f"'{type(acquisition).__name__}'."
        ) from ex

    parameters = inspect.signature(botorch_acquisition).parameters
    if "model" not in parameters:
        raise IncompatibleAcquisitionFunctionError(
            f"BoTorch acquisition '{botorch_acquisition.__name__}' has no model "
            "argument."
        )

    generated_arguments = {
        "model",
        "best_f",
        "objective",
        "partitioning",
        "posterior_transform",
        "ref_point",
        "X_baseline",
        "X_pending",
        "mc_points",
    }
    matched_attributes = {
        attribute.name
        for attribute in attrs_fields(type(acquisition))
        if attribute.init and attribute.name not in acquisition._non_botorch_attrs
    }
    required = {
        name
        for name, parameter in parameters.items()
        if parameter.default is inspect.Parameter.empty
    }
    missing = sorted(required - generated_arguments - matched_attributes)
    if missing:
        raise IncompatibleAcquisitionFunctionError(
            f"The configuration builder cannot provide required BoTorch acquisition "
            f"arguments {missing} for '{type(acquisition).__name__}'."
        )

    if "sampler" in parameters:
        try:
            from botorch.sampling.get_sampler import get_sampler
        except ImportError as ex:
            raise IncompatibleAcquisitionFunctionError(
                "The installed BoTorch version lacks the sampler API required for "
                "configuration optimization."
            ) from ex
        _require_parameters(
            get_sampler, {"posterior", "sample_shape", "seed"}, label="get_sampler"
        )


def _validate_optimizer_api(
    *, has_discrete_parameters: bool, batch_size: int = 1
) -> None:
    """Verify the installed continuous or mixed optimizer signature."""
    try:
        from botorch.optim import optimize_acqf
    except ImportError as ex:
        raise IncompatibleAcquisitionFunctionError(
            "The installed BoTorch version lacks an API required for complete-"
            "configuration optimization."
        ) from ex
    required = {"acq_function", "bounds", "q", "num_restarts", "raw_samples", "options"}
    if batch_size > 1:
        required.add("sequential")
    if not has_discrete_parameters:
        _require_parameters(optimize_acqf, required, label="optimize_acqf")
        return
    try:
        from botorch.optim import optimize_acqf_mixed_alternating
    except ImportError as ex:
        raise IncompatibleAcquisitionFunctionError(
            "The installed BoTorch version lacks an API required for complete-"
            "configuration optimization."
        ) from ex
    _require_parameters(
        optimize_acqf_mixed_alternating,
        {
            "acq_function",
            "bounds",
            "cat_dims",
            "discrete_dims",
            "options",
            "q",
            "raw_samples",
            "num_restarts",
            "sequential",
            "fixed_features",
        },
        label="optimize_acqf_mixed_alternating",
    )
    _require_documented_options(
        optimize_acqf_mixed_alternating,
        _MIXED_OPTIMIZER_OPTIONS,
        label="optimize_acqf_mixed_alternating",
    )


def make_configuration_acquisition(
    model: MultiStepModel,
    references: pd.DataFrame,
    acquisition_function: AcquisitionFunction | str,
    *,
    sampling_seed: int,
    n_mc_samples: int,
    batch_size: int = 1,
    feasibility_scope: Literal["node", "dag"] = "node",
    allow_general: bool = True,
    cost: float = 1.0,
    _apply_fwa: bool = True,
) -> BoAcquisitionFunction:
    """Construct a stock acquisition over complete DAG configurations.

    qEI and qLogEI preserve their configuration-specific posterior-mean reference.
    Other registered acquisitions use BayBE's standard BoTorch acquisition builder,
    with the DAG-wide model, objective, and complete successful references.

    Args:
        model: The fitted multi-step network model.
        references: Complete successful process measurements in experimental form.
        acquisition_function: BayBE acquisition instance or registered name.
        sampling_seed: Nonnegative integer seed for the fixed MC sample set.
        n_mc_samples: Positive integer number of acquisition samples.
        batch_size: Number of configurations optimized together.
        feasibility_scope: Use the existing per-node path probability (``"node"``)
            or the optional classifier for complete DAG configurations (``"dag"``).
        allow_general: Whether acquisitions other than qEI/qLogEI may be used.
        cost: Positive cost used by the stock feasibility-weighted scorer.
        _apply_fwa: Internal switch for returning raw acquisition values to FCA/FIA;
            those policies apply their own scoring and cost handling.

    Returns:
        A BoTorch acquisition over complete configurations, optionally wrapped with
        the selected execution-path feasibility and cost weighting.

    Raises:
        IncompatibilityError: If references, the scoring cost, or the computed model
            reference are invalid.
        IncompatibleAcquisitionFunctionError: If the acquisition or BoTorch API is
            unsupported.
        ModelNotTrainedError: If DAG-scoped feasibility is requested before the
            global classifier has been fitted.
        TypeError: If seed or sample count is not a genuine integer.
        ValueError: If seed or sample count is outside its valid range.
    """
    import torch
    from botorch.sampling.get_sampler import get_sampler

    from baybe.multistep.model import (
        _AcquisitionSurrogateAdapter,
        _make_acquisition_model_adapter,
    )

    dag = model.dag
    if isinstance(sampling_seed, bool) or not isinstance(sampling_seed, int):
        raise TypeError("sampling_seed must be a non-negative integer.")
    if sampling_seed < 0:
        raise ValueError("sampling_seed must be a non-negative integer.")
    if isinstance(n_mc_samples, bool) or not isinstance(n_mc_samples, int):
        raise TypeError("n_mc_samples must be a positive integer.")
    if n_mc_samples < 1:
        raise ValueError("n_mc_samples must be a positive integer.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be a positive integer.")
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if feasibility_scope not in ("node", "dag"):
        raise IncompatibilityError("feasibility_scope must be either 'node' or 'dag'.")
    if (
        isinstance(cost, bool)
        or not isinstance(cost, Real)
        or not isfinite(float(cost))
        or cost <= 0
    ):
        raise IncompatibilityError(
            "Configuration scoring cost must be finite and strictly positive."
        )
    if (
        feasibility_scope == "dag"
        and any(node.feasibility_conditions for node in dag.nodes)
        and (
            model._dag_feasibility_model is None
            or model._dag_feasibility_model._model is None
        )
    ):
        raise ModelNotTrainedError(
            "The global DAG feasibility classifier must be fitted before creating "
            "a DAG-scoped configuration acquisition."
        )
    if references.empty:
        raise IncompatibilityError(
            "Configuration acquisition requires at least one complete successful "
            "process "
            "reference."
        )

    configuration_space = dag._configuration_space
    required_columns = {
        *configuration_space.parameter_names,
        *(target.name for target in dag.objective.targets),
    }
    missing = sorted(required_columns - set(references.columns))
    if missing:
        raise IncompatibilityError(
            f"Complete configuration references are missing columns {missing}."
        )

    has_discrete_parameters = any(
        isinstance(parameter, DiscreteParameter) and len(parameter.active_values) > 1
        for parameter in configuration_space.parameters
    )
    acquisition = validate_configuration_optimization_api(
        acquisition_function,
        has_discrete_parameters=has_discrete_parameters,
        batch_size=batch_size,
        has_multi_output=dag.objective.is_multi_output,
        has_feasibility=any(node.feasibility_conditions for node in dag.nodes),
        allow_general=allow_general,
    )
    comp_references = configuration_space.transform(
        references.loc[:, list(configuration_space.parameter_names)]
    )
    reference_parameter = next(model.parameters())
    reference_candidates = torch.as_tensor(
        comp_references.to_numpy(copy=True),
        dtype=reference_parameter.dtype,
        device=reference_parameter.device,
    ).unsqueeze(-2)
    model_adapter = _make_acquisition_model_adapter(model)

    if isinstance(acquisition, BayBEqExpectedImprovement):
        from botorch.acquisition.monte_carlo import qExpectedImprovement

        botorch_acquisition = _make_configuration_ei(
            model_adapter,
            reference_candidates,
            dag.objective,
            acquisition,
            n_mc_samples=n_mc_samples,
            sampling_seed=sampling_seed,
        )
        assert isinstance(botorch_acquisition, qExpectedImprovement)
    elif isinstance(acquisition, BayBEqLogExpectedImprovement):
        from botorch.acquisition.logei import qLogExpectedImprovement

        botorch_acquisition = _make_configuration_ei(
            model_adapter,
            reference_candidates,
            dag.objective,
            acquisition,
            n_mc_samples=n_mc_samples,
            sampling_seed=sampling_seed,
        )
        assert isinstance(botorch_acquisition, qLogExpectedImprovement)
    else:
        from baybe.acquisition._builder import BotorchAcquisitionFunctionBuilder
        from baybe.acquisition.base import _get_botorch_acqf_class
        from baybe.searchspace.core import SearchSpace

        surrogate_adapter = _AcquisitionSurrogateAdapter(model)
        # This search space validates historical references, not active choices.
        reference_parameters = tuple(
            evolve(parameter, active_values=None)
            if isinstance(
                parameter,
                (CategoricalParameter, CustomDiscreteParameter, SubstanceParameter),
            )
            else parameter
            for parameter in configuration_space.parameters
        )
        builder_searchspace = SearchSpace.from_dataframe(
            references.loc[:, list(configuration_space.parameter_names)],
            reference_parameters,
        )
        botorch_acquisition_class = _get_botorch_acqf_class(type(acquisition))
        sampler = None
        if "sampler" in inspect.signature(botorch_acquisition_class).parameters:
            posterior = model_adapter.posterior(reference_candidates)
            sampler = get_sampler(
                cast(Any, posterior),
                sample_shape=torch.Size(
                    [getattr(acquisition, "n_mc_samples", n_mc_samples)]
                ),
                seed=sampling_seed,
            )
        devices = (
            [
                reference_parameter.device.index
                if reference_parameter.device.index is not None
                else torch.cuda.current_device()
            ]
            if reference_parameter.device.type == "cuda"
            else []
        )
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(sampling_seed)
            if reference_parameter.device.type == "cuda":
                with torch.cuda.device(reference_parameter.device):
                    torch.cuda.manual_seed(sampling_seed)
            botorch_acquisition = BotorchAcquisitionFunctionBuilder(
                acqf=acquisition,
                surrogate=surrogate_adapter,
                searchspace=builder_searchspace,
                objective=dag.objective,
                measurements=references,
                sampler=sampler,
            ).build()

    has_feasibility = any(node.feasibility_conditions for node in dag.nodes)
    if _apply_fwa and (has_feasibility or cost != 1.0):
        from ..acquisition.base import _resolve_score_scale

        botorch_acquisition = _make_configuration_scoring_acquisition(
            model,
            botorch_acquisition,
            _resolve_score_scale(acquisition),
            cost=cost,
            n_mc_samples=n_mc_samples,
            sampling_seed=_derive_seed(sampling_seed, "global-feasibility"),
            feasibility_scope=feasibility_scope,
            apply_feasibility=has_feasibility,
        )
    return botorch_acquisition


def _make_configuration_ei(
    model_adapter: Model,
    reference_candidates: Tensor,
    objective: Objective,
    acquisition: AcquisitionFunction,
    *,
    sampling_seed: int,
    n_mc_samples: int,
) -> BoAcquisitionFunction:
    """Build BayBE's legacy qEI/qLogEI reference from network posterior means.

    Args:
        model_adapter: The objective-ordered BoTorch view of the DAG model.
        reference_candidates: Complete successful configurations in comp-rep form.
        objective: The objective evaluated over terminal network outputs.
        acquisition: The resolved qEI or qLogEI acquisition.
        sampling_seed: The seed for posterior Monte Carlo samples.
        n_mc_samples: Number of Monte Carlo posterior samples.

    Returns:
        The corresponding standard BoTorch qEI or qLogEI acquisition.

    Raises:
        IncompatibilityError: If the posterior or model-mean reference is invalid.
    """
    import torch
    from botorch.acquisition.logei import qLogExpectedImprovement
    from botorch.sampling.get_sampler import get_sampler

    posterior = model_adapter.posterior(reference_candidates)
    if not hasattr(posterior, "mean"):
        raise IncompatibilityError(
            "Complete-configuration EI requires a posterior with a mean."
        )
    objective_function = objective.to_botorch()
    reference_utilities = objective_function(posterior.mean, reference_candidates)
    if (
        reference_utilities.numel() != len(reference_candidates)
        or not torch.isfinite(reference_utilities).all()
    ):
        raise IncompatibilityError(
            "Complete-process model references must yield one finite scalar utility "
            "per real measurement."
        )
    sampler = get_sampler(
        cast(Any, posterior),
        sample_shape=torch.Size([n_mc_samples]),
        seed=sampling_seed,
    )
    if isinstance(acquisition, BayBEqExpectedImprovement):
        from botorch.acquisition.monte_carlo import qExpectedImprovement

        return qExpectedImprovement(
            model=model_adapter,
            best_f=reference_utilities.max(),
            sampler=sampler,
            objective=objective_function,
        )
    assert isinstance(acquisition, BayBEqLogExpectedImprovement)
    return qLogExpectedImprovement(
        model=model_adapter,
        best_f=reference_utilities.max(),
        sampler=sampler,
        objective=objective_function,
        **_LOG_EI_OPTIONS,
    )


def _make_configuration_scoring_acquisition(
    model: MultiStepModel,
    acquisition: BoAcquisitionFunction,
    score_scale: Literal["linear", "log"],
    *,
    cost: float,
    n_mc_samples: int,
    sampling_seed: int,
    feasibility_scope: Literal["node", "dag"] = "node",
    apply_feasibility: bool = True,
) -> BoAcquisitionFunction:
    """Apply feasibility and cost to one full-DAG acquisition.

    Args:
        model: The fitted multi-step network model.
        acquisition: The unweighted BoTorch acquisition over full configurations.
        score_scale: The representation of the acquisition's nonnegative gain.
        cost: Positive cost used to normalize the acquisition score.
        n_mc_samples: Number of network paths used to estimate success probability.
        sampling_seed: Seed for reproducible network paths.
        feasibility_scope: Whether to compose per-node predictions or use the
            classifier trained on complete DAG entries.
        apply_feasibility: Whether to multiply the gain by joint DAG feasibility.

    Returns:
        A BoTorch acquisition with feasibility and cost applied to each q-batch.
    """
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.utils.transforms import t_batch_mode_transform

    from ..model.paths import _NetworkSamplingCache

    sampling_cache = _NetworkSamplingCache()

    class _ConfigurationScoringAcquisition(BoAcquisitionFunction):
        """Apply the selected feasibility and cost weighting to an acquisition."""

        def __init__(self, model: Model) -> None:
            super().__init__(model=model)
            # BoTorch reads this before its first set_X_pending call in mixed batches.
            self.X_pending = cast(Any, None)

        @override
        @cast(
            "Callable[[Callable[..., Tensor]], Callable[..., Tensor]]",
            t_batch_mode_transform(expected_q=None),
        )
        def forward(self, X: Tensor) -> Tensor:
            import torch

            if feasibility_scope not in ("node", "dag"):
                raise IncompatibilityError(
                    "feasibility_scope must be either 'node' or 'dag'."
                )

            if apply_feasibility:
                candidates = X
                pending_points = getattr(self, "X_pending", None)
                if pending_points is not None:
                    pending = pending_points.to(X)
                    while pending.ndim < X.ndim:
                        pending = pending.unsqueeze(0)
                    pending = pending.expand(*X.shape[:-2], *pending.shape[-2:])
                    candidates = torch.cat((pending, X), dim=-2)
                joint_success_probability = _configuration_success_probability(
                    model,
                    candidates,
                    feasibility_scope=feasibility_scope,
                    n_mc_samples=n_mc_samples,
                    sampling_seed=sampling_seed,
                    _sampling_cache=sampling_cache,
                )
            else:
                joint_success_probability = None
            raw_score = acquisition(X)
            if joint_success_probability is None:
                joint_success_probability = torch.ones_like(raw_score)
            if raw_score.shape != joint_success_probability.shape:
                raise IncompatibilityError(
                    "Global acquisition scores and execution-path success "
                    "probabilities must have identical batch shapes."
                )
            from ..acquisition.base import _score_actions

            return _score_actions(
                raw_score,
                joint_success_probability.to(raw_score),
                cost,
                scale=score_scale,
            )

        @override
        def set_X_pending(self, X_pending: Tensor | None = None) -> None:
            acquisition.set_X_pending(X_pending)
            super().set_X_pending(X_pending)

    return _ConfigurationScoringAcquisition(model=acquisition.model)


def _configuration_success_probability(
    model: MultiStepModel,
    candidates: Tensor,
    *,
    feasibility_scope: Literal["node", "dag"],
    n_mc_samples: int,
    sampling_seed: int,
    _sampling_cache: _NetworkSamplingCache | None = None,
) -> Tensor:
    """Return one complete-configuration success probability per batch item.

    Args:
        model: The fitted multi-step network model.
        candidates: Complete configurations with shape ``(batch..., q, d)``.
        feasibility_scope: Select composed node paths or the global DAG classifier.
        n_mc_samples: Number of sampled node paths for node scope.
        sampling_seed: Seed for sampled node paths.
        _sampling_cache: Optional acquisition-local random-base cache.

    Returns:
        One success probability for each optimizer batch item.

    Raises:
        IncompatibilityError: If the scope or returned probabilities are invalid.
    """
    import torch

    if feasibility_scope == "dag":
        probabilities = model._predict_dag_feasibility_tensor(candidates).prod(dim=-1)
    elif feasibility_scope == "node":
        _, path_success = model.draw_network_outcomes(
            candidates,
            n_mc_samples,
            sampling_seed=sampling_seed,
            _sampling_cache=_sampling_cache,
        )
        probabilities = path_success.prod(dim=-1).mean(dim=0)
    else:
        raise IncompatibilityError("feasibility_scope must be either 'node' or 'dag'.")

    if probabilities.shape != candidates.shape[:-2]:
        raise IncompatibilityError(
            "Execution-path success probabilities must match the optimizer batch shape."
        )
    if (
        not torch.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise IncompatibilityError(
            "Execution-path success probabilities must be finite and in [0, 1]."
        )
    return probabilities


def make_comp_rep_acquisition(
    model: MultiStepModel,
    value: Callable[[Tensor], Tensor],
) -> BoAcquisitionFunction:
    """Wrap a comp-rep value function as a q=1 BoTorch acquisition.

    Args:
        model: The fitted multi-step network model.
        value: Maps ``(batch, d)`` comp-rep rows to ``(batch,)`` values.

    Returns:
        A BoTorch acquisition evaluating ``value`` on each candidate.
    """
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.utils.transforms import t_batch_mode_transform

    class _CompRepAcquisition(BoAcquisitionFunction):
        @override
        @cast(
            "Callable[[Callable[..., Tensor]], Callable[..., Tensor]]",
            t_batch_mode_transform(expected_q=1),
        )
        def forward(self, X: Tensor) -> Tensor:
            result = value(X[..., 0, :])
            if result.shape != X.shape[:-2]:
                raise IncompatibilityError(
                    "A comp-rep value function must return one value per "
                    f"candidate, got shape {tuple(result.shape)} for "
                    f"{tuple(X.shape[:-2])} candidates."
                )
            return result

    return _CompRepAcquisition(model=model)


def _validate_optimizer_arguments(
    *, sampling_seed: int, num_restarts: int, raw_samples: int, batch_size: int = 1
) -> None:
    """Validate the shared seed and optimization budget arguments."""
    for name, value, minimum in (
        ("sampling_seed", sampling_seed, 0),
        ("batch_size", batch_size, 1),
        ("num_restarts", num_restarts, 1),
        ("raw_samples", raw_samples, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum}.")
    if raw_samples < num_restarts:
        raise ValueError("raw_samples must be at least num_restarts.")


_MIXED_OPTIMIZER_SETTINGS: dict[str, Any] = {
    "initialization_strategy": "random",
    "maxiter_alternating": 64,
    "maxiter_discrete": 4,
    "maxiter_continuous": 8,
    "tol": 1e-8,
    "batch_limit": 1,
    "init_batch_limit": 64,
    "num_spray_points": 0,
    "max_discrete_values": 10**6,
}
"""Settings enumerating every active level instead of relaxing discrete codes."""

_CODE_TOLERANCE: float = 1e-6
"""Maximum numerical deviation of a returned level code."""


@define(frozen=True, slots=False)
class _ConfigurationCodeSpace:
    """Encode every discrete parameter as one integer level coordinate.

    A discrete parameter's computational representation may expand one level into
    several columns. Optimizing such columns independently can leave the parameter's
    representation manifold, so this space gives each discrete parameter one
    coordinate over the indices of its active levels and decodes a candidate into the
    exact computational row of that level before it is evaluated.
    """

    layout: _ConfigurationSpace = field()
    """The computational-representation layout being optimized."""

    pinned: Mapping[str, Any] = field(
        factory=dict, converter=lambda x: MappingProxyType(dict(x))
    )
    """Fixed experimental values keyed by parameter name."""

    pinned_tables: Mapping[str, np.ndarray] = field(init=False, repr=False)
    """Computational rows corresponding to pinned discrete values."""

    discrete: tuple[DiscreteParameter, ...] = field(init=False, repr=False)
    """The discrete parameters with more than one active level."""

    continuous: tuple[NumericalContinuousParameter, ...] = field(init=False, repr=False)
    """The continuous parameters in computational-representation order."""

    tables: Mapping[str, np.ndarray] = field(init=False, repr=False)
    """The active-level computational rows of every discrete parameter."""

    discrete_dims: Mapping[int, tuple[float, ...]] = field(init=False)
    """BoTorch discrete coordinates and their admissible level indices."""

    cat_dims: Mapping[int, tuple[float, ...]] = field(init=False)
    """BoTorch categorical coordinates and their admissible level indices."""

    _bounds: np.ndarray = field(init=False, repr=False, eq=False)
    """The private code bounds returned by :meth:`bounds_as_tensor`."""

    def __attrs_post_init__(self) -> None:
        """Derive the code coordinates from the computational order."""
        layout = self.layout
        if unknown := set(self.pinned) - set(layout.parameter_names):
            raise IncompatibilityError(
                f"Unknown fixed parameter(s): {sorted(unknown)}."
            )
        for parameter in layout._comp_parameters:
            if parameter.name not in self.pinned:
                continue
            value = self.pinned[parameter.name]
            if isinstance(parameter, DiscreteParameter):
                if value not in parameter.active_values:
                    raise IncompatibilityError(
                        f"Fixed value for '{parameter.name}' must be an active level."
                    )
            elif (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(float(value))
            ):
                raise IncompatibilityError(
                    f"Fixed value for '{parameter.name}' must be a finite real number."
                )
        discrete = tuple(
            parameter
            for parameter in layout._discrete_parameters
            if parameter.name not in self.pinned and len(parameter.active_values) > 1
        )
        continuous = tuple(
            parameter
            for parameter in layout._continuous_parameters
            if parameter.name not in self.pinned
        )
        tables = {
            parameter.name: parameter.comp_df.loc[
                list(parameter.active_values), list(parameter.comp_rep_columns)
            ].to_numpy(dtype=float, copy=True)
            for parameter in layout._discrete_parameters
        }
        lower: list[float] = []
        upper: list[float] = []
        discrete_dims: dict[int, tuple[float, ...]] = {}
        cat_dims: dict[int, tuple[float, ...]] = {}
        for position, parameter in enumerate(discrete):
            count = len(parameter.active_values)
            levels = tuple(float(level) for level in range(count))
            lower.append(0.0)
            upper.append(float(count - 1))
            if isinstance(
                parameter,
                (CategoricalParameter, CustomDiscreteParameter, SubstanceParameter),
            ):
                cat_dims[position] = levels
            else:
                discrete_dims[position] = levels
        for parameter in continuous:
            low, high = parameter.bounds.to_tuple()
            lower.append(float(low))
            upper.append(float(high))
        object.__setattr__(self, "discrete", discrete)
        object.__setattr__(self, "continuous", continuous)
        object.__setattr__(self, "tables", MappingProxyType(tables))
        object.__setattr__(
            self,
            "pinned_tables",
            MappingProxyType(
                {
                    parameter.name: tables[parameter.name][
                        parameter.active_values.index(self.pinned[parameter.name])
                    ]
                    for parameter in layout._discrete_parameters
                    if parameter.name in self.pinned
                }
            ),
        )
        object.__setattr__(self, "discrete_dims", MappingProxyType(discrete_dims))
        object.__setattr__(self, "cat_dims", MappingProxyType(cat_dims))
        object.__setattr__(self, "_bounds", np.asarray([lower, upper], dtype=float))

    @classmethod
    def from_layout(
        cls, layout: _ConfigurationSpace, *, fixed: Mapping[str, Any] | None = None
    ) -> _ConfigurationCodeSpace:
        """Build the code space of one computational-representation layout.

        Args:
            layout: The layout to encode.
            fixed: Experimental parameter values to hold fixed.

        Returns:
            The corresponding code space. Validation errors raised during
            construction propagate unchanged.
        """
        return cls(layout=layout, pinned={} if fixed is None else fixed)

    @property
    def has_choices(self) -> bool:
        """Whether any discrete parameter has more than one active level."""
        return bool(self.discrete)

    @property
    def dimension(self) -> int:
        """The number of code coordinates."""
        return len(self.discrete) + len(self.continuous)

    def bounds_as_tensor(self, *, dtype: Any, device: Any) -> Tensor:
        """Return the ``(2, d)`` code bounds for one tensor dtype and device.

        Args:
            dtype: The tensor dtype.
            device: The tensor device.

        Returns:
            The lower and upper code bounds.
        """
        import torch

        return torch.as_tensor(self._bounds.copy(), dtype=dtype, device=device)

    def decode(self, codes: Tensor) -> Tensor:
        """Map code rows to exact computational-representation rows.

        Args:
            codes: Code rows with shape ``(*batch, d)``.

        Returns:
            Computational-representation rows with shape ``(*batch, n_columns)``.
        """
        import torch

        position = 0
        pieces: list[Tensor] = []
        for parameter in self.layout._comp_parameters:
            if not isinstance(parameter, DiscreteParameter):
                if parameter.name in self.pinned:
                    pieces.append(
                        codes.new_full(
                            (*codes.shape[:-1], 1), self.pinned[parameter.name]
                        )
                    )
                else:
                    pieces.append(codes[..., position].unsqueeze(-1))
                    position += 1
                continue
            if parameter.name in self.pinned:
                row = torch.as_tensor(
                    self.pinned_tables[parameter.name],
                    dtype=codes.dtype,
                    device=codes.device,
                )
                pieces.append(row.expand(*codes.shape[:-1], -1))
                continue
            table = torch.as_tensor(
                self.tables[parameter.name], dtype=codes.dtype, device=codes.device
            )
            if len(parameter.active_values) > 1:
                index = codes[..., position].round().long().clamp(0, table.shape[0] - 1)
                position += 1
            else:
                index = torch.zeros(
                    codes.shape[:-1], dtype=torch.long, device=codes.device
                )
            pieces.append(table[index])
        return (
            torch.cat(pieces, dim=-1)
            if pieces
            else codes.new_empty((*codes.shape[:-1], 0))
        )

    def validate_codes(self, codes: Tensor) -> None:
        """Reject code rows whose discrete coordinates are not exact levels.

        Args:
            codes: Code rows with shape ``(*batch, d)``.

        Raises:
            IncompatibilityError: If a discrete coordinate is non-integral or
                outside the active level range.
        """
        for position, parameter in enumerate(self.discrete):
            column = codes[..., position]
            count = len(parameter.active_values)
            rounded = column.round()
            if (
                ((column - rounded).abs() > _CODE_TOLERANCE).any()
                or (rounded < 0).any()
                or (rounded > count - 1).any()
            ):
                raise IncompatibilityError(
                    "Configuration optimization returned a discrete code outside "
                    f"the allowed values for parameter '{parameter.name}'."
                )


def _validated_candidate(
    candidate: Tensor, dimension: int, *, batch_size: int = 1
) -> Tensor:
    """Return finite candidate rows of the expected dimension.

    Args:
        candidate: Optimizer output containing ``batch_size`` candidates.
        dimension: The expected number of coordinates.
        batch_size: The expected number of candidates.

    Returns:
        The candidates as a ``(batch_size, dimension)`` tensor.

    Raises:
        IncompatibilityError: If the candidate is nonfinite or has another size.
    """
    if candidate.numel() != batch_size * dimension or not candidate.isfinite().all():
        raise IncompatibilityError(
            "Configuration optimization returned an invalid candidate shape or "
            "nonfinite values."
        )
    return candidate.reshape(batch_size, dimension)


def _make_code_space_acquisition(
    acquisition: BoAcquisitionFunction,
    code_space: _ConfigurationCodeSpace,
    *,
    nonlinear_inequality_constraints: (
        list[tuple[Callable[[Tensor], Tensor], bool]] | None
    ) = None,
) -> BoAcquisitionFunction:
    """Wrap a comp-rep acquisition so it evaluates decoded configurations.

    Args:
        acquisition: The acquisition defined on computational-representation rows.
        code_space: The code space supplying the decoding.
        nonlinear_inequality_constraints: Optional constraints for mixed-space search.

    Returns:
        An acquisition accepting code-space candidates with shape
        ``(*batch, q, d)``.

    Raises:
        IncompatibilityError: If a mixed constraint returns invalid values.
    """
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from botorch.utils.transforms import t_batch_mode_transform

    class _CodeSpaceAcquisition(BoAcquisitionFunction):
        """Decode code-space candidates before evaluating the acquisition."""

        def __init__(self, model: Model) -> None:
            super().__init__(model=model)
            # BoTorch reads this before its first set_X_pending call in mixed batches.
            self.X_pending = cast(Any, None)

        @override
        @cast(
            "Callable[[Callable[..., Tensor]], Callable[..., Tensor]]",
            t_batch_mode_transform(expected_q=None),
        )
        def forward(self, X: Tensor) -> Tensor:
            candidates = code_space.decode(X)
            scores = acquisition(candidates)
            if not nonlinear_inequality_constraints:
                return scores

            import torch

            margins = []
            for constraint, intra_point in nonlinear_inequality_constraints:
                values = (
                    torch.stack(
                        [
                            constraint(candidate)
                            for candidate in candidates.unbind(dim=-2)
                        ],
                        dim=-1,
                    ).amin(dim=-1)
                    if intra_point
                    else constraint(candidates)
                )
                if values.shape != scores.shape or not torch.isfinite(values).all():
                    raise IncompatibilityError(
                        "Mixed configuration constraints must return finite values "
                        "matching the optimizer batch shape."
                    )
                margins.append(values)

            margin = torch.stack(margins, dim=-1).amin(dim=-1)
            if torch.isnan(scores).any():
                raise IncompatibilityError(
                    "Mixed configuration objective scores must not contain NaN."
                )

            # Prioritize feasible points without changing their objective order.
            # shortcut: mixed search is heuristic for nonlinear constraints, upgrade
            # when BoTorch supports them directly.
            return torch.where(
                margin >= 0,
                1.5 + torch.atan(scores) / torch.pi,
                torch.sigmoid(margin),
            )

        @override
        def set_X_pending(self, X_pending: Tensor | None = None) -> None:
            pending = None if X_pending is None else code_space.decode(X_pending)
            acquisition.set_X_pending(pending)
            super().set_X_pending(X_pending)

    return _CodeSpaceAcquisition(model=acquisition.model)


_NONLINEAR_CONSTRAINT_MARGIN = 1e-8
"""Small interior margin for gradient-based nonlinear constraint optimization.

BoTorch's continuous optimizer can stop a few ulps on the negative side of an
active constraint; the returned candidate is still validated against the original
exact constraint afterwards.
"""


def _code_space_nonlinear_constraints(
    constraints: list[tuple[Callable[[Tensor], Tensor], bool]],
    code_space: _ConfigurationCodeSpace,
    *,
    margin: float = 0.0,
) -> list[tuple[Callable[[Tensor], Tensor], bool]]:
    """Map nonlinear constraints from code-space candidates to comp-rep rows."""
    wrapped_constraints: list[tuple[Callable[[Tensor], Tensor], bool]] = []
    for constraint, intra_point in constraints:

        def wrapped(
            point: Tensor,
            /,
            _constraint: Callable[[Tensor], Tensor] = constraint,
        ) -> Tensor:
            return _constraint(code_space.decode(point)) - margin

        wrapped_constraints.append((wrapped, intra_point))
    return wrapped_constraints


def _make_configuration_ic_generator(
    constraints: list[tuple[Callable[[Tensor], Tensor], bool]],
) -> Callable[..., Tensor]:
    """Create feasible initial conditions for nonlinear configuration constraints."""

    def generate(
        *,
        bounds: Tensor,
        q: int,
        num_restarts: int,
        raw_samples: int | None = None,
        fixed_features: dict[int, float] | None = None,
        acq_function: Any = None,
        options: dict[str, Any] | None = None,
        inequality_constraints: Any = None,
        equality_constraints: Any = None,
    ) -> Tensor:
        """Draw uniform candidates until enough satisfy every constraint."""
        import torch
        from botorch.exceptions.errors import CandidateGenerationError

        del acq_function, options, inequality_constraints, equality_constraints

        required = num_restarts * q
        n_samples = max(raw_samples or 0, 64 * required, 256)
        budget = n_samples * 31
        feasible_parts: list[Tensor] = []
        drawn = 0
        for _ in range(5):
            n = min(n_samples, budget - drawn)
            low, high = bounds[0], bounds[-1]
            samples = low + torch.rand(
                (n, bounds.shape[-1]), dtype=bounds.dtype, device=bounds.device
            ) * (high - low)
            if fixed_features:
                for index, value in fixed_features.items():
                    samples[:, index] = value
            mask = torch.ones(n, dtype=torch.bool, device=bounds.device)
            with torch.no_grad():
                for constraint, _ in constraints:
                    values = constraint(samples)
                    if values.numel() != n:
                        raise ValueError(
                            f"A constraint returned {values.numel()} values for "
                            f"{n} candidates."
                        )
                    mask &= values.reshape(n) >= 0
            feasible_parts.append(samples[mask])
            drawn += n
            feasible = torch.cat(feasible_parts)
            if len(feasible) >= required:
                return feasible[:required].reshape(num_restarts, q, bounds.shape[-1])
            n_samples *= 2
        raise CandidateGenerationError(
            f"Could not generate {required} initial conditions satisfying the "
            f"nonlinear constraints after drawing {drawn} configurations in 5 "
            "attempts."
        )

    return generate


def optimize_configuration_comp_rep(
    model: MultiStepModel,
    acquisition: BoAcquisitionFunction,
    *,
    sampling_seed: int,
    num_restarts: int,
    raw_samples: int,
    batch_size: int = 1,
    fixed: Mapping[str, Any] | None = None,
    nonlinear_inequality_constraints: (
        list[tuple[Callable[[Tensor], Tensor], bool]] | None
    ) = None,
) -> tuple[Tensor, Tensor]:
    """Optimize a batch over a factorized DAG parameter space.

    Discrete parameters are optimized in a code space with one integer
    coordinate per parameter. Every coordinate is decoded into the exact
    computational representation of one active level before it is evaluated, so
    the search never visits an inconsistent one-hot encoding or an inactive
    numerical level.

    Args:
        model: The fitted multi-step network model.
        acquisition: The wrapped comp-rep acquisition.
        sampling_seed: The optimizer seed, independent from the MC sample seed.
        num_restarts: Positive number of continuous optimizer restarts.
        raw_samples: Number of raw initial candidates, at least ``num_restarts``.
        batch_size: Number of configurations to optimize.
        fixed: Experimental parameter values to hold fixed. Continuous values
            must be finite and may lie outside the declared bounds; discrete
            values must be active levels.
        nonlinear_inequality_constraints: Optional BoTorch constraints, with
            nonnegative values indicating feasible candidates.

    Returns:
        Comp-rep rows with shape ``(batch_size, d)`` and an acquisition value.
        Validation and optimizer errors propagate unchanged.

    Raises:
        IncompatibilityError: If the optimizer returns no candidate.
    """
    import torch

    _validate_optimizer_arguments(
        sampling_seed=sampling_seed,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
        batch_size=batch_size,
    )

    configuration_space = model.dag._configuration_space
    reference = next(model.parameters())
    code_space = _ConfigurationCodeSpace.from_layout(configuration_space, fixed=fixed)
    if code_space.dimension == 0:
        codes = torch.empty(
            (batch_size, 0), dtype=reference.dtype, device=reference.device
        )
        point = _validate_comp_rep_candidate(
            code_space.decode(codes),
            configuration_space,
            fixed=code_space.pinned,
            batch_size=batch_size,
        )
        _validate_nonlinear_inequality_constraints(
            point, nonlinear_inequality_constraints
        )
        value = acquisition(point.unsqueeze(0))
        return point, value.reshape(-1)[0].detach()
    _validate_optimizer_api(
        has_discrete_parameters=code_space.has_choices, batch_size=batch_size
    )

    devices = (
        [
            reference.device.index
            if reference.device.index is not None
            else torch.cuda.current_device()
        ]
        if reference.device.type == "cuda"
        else []
    )
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(sampling_seed)
        if reference.device.type == "cuda":
            with torch.cuda.device(reference.device):
                torch.cuda.manual_seed(sampling_seed)
        if code_space.has_choices:
            from botorch.optim import optimize_acqf_mixed_alternating

            candidate, value = optimize_acqf_mixed_alternating(
                acq_function=_make_code_space_acquisition(
                    acquisition,
                    code_space,
                    nonlinear_inequality_constraints=nonlinear_inequality_constraints,
                ),
                bounds=code_space.bounds_as_tensor(
                    dtype=reference.dtype, device=reference.device
                ),
                discrete_dims=dict(code_space.discrete_dims) or None,
                cat_dims=dict(code_space.cat_dims) or None,
                q=batch_size,
                sequential=True,
                num_restarts=num_restarts,
                raw_samples=raw_samples,
                options=dict(_MIXED_OPTIMIZER_SETTINGS),
                fixed_features=None,
            )
            if candidate is None:
                raise IncompatibilityError(
                    "Configuration optimization did not return a candidate."
                )
            candidate = _validated_candidate(
                candidate, code_space.dimension, batch_size=batch_size
            )
            code_space.validate_codes(candidate)
            point = code_space.decode(candidate)
        else:
            from botorch.optim import optimize_acqf

            optimizer_arguments: dict[str, Any] = {
                "acq_function": _make_code_space_acquisition(acquisition, code_space),
                "bounds": code_space.bounds_as_tensor(
                    dtype=reference.dtype, device=reference.device
                ),
                "q": batch_size,
                "num_restarts": num_restarts,
                "raw_samples": raw_samples,
                "options": {"maxiter": 200, "batch_limit": 1},
            }
            if nonlinear_inequality_constraints is not None:
                optimizer_constraints = _code_space_nonlinear_constraints(
                    nonlinear_inequality_constraints,
                    code_space,
                    margin=_NONLINEAR_CONSTRAINT_MARGIN,
                )
                optimizer_arguments["nonlinear_inequality_constraints"] = (
                    optimizer_constraints
                )
                optimizer_arguments["ic_generator"] = _make_configuration_ic_generator(
                    optimizer_constraints
                )
            if batch_size > 1:
                optimizer_arguments["sequential"] = False
            candidate, value = optimize_acqf(**cast(Any, optimizer_arguments))
            if candidate is None:
                raise IncompatibilityError(
                    "Configuration optimization did not return a candidate."
                )
            point = code_space.decode(
                _validated_candidate(
                    candidate, code_space.dimension, batch_size=batch_size
                )
            )

    point = _validate_comp_rep_candidate(
        point,
        configuration_space,
        fixed=code_space.pinned,
        batch_size=batch_size,
    )
    _validate_nonlinear_inequality_constraints(point, nonlinear_inequality_constraints)
    if value is None:
        value = acquisition(point.unsqueeze(0))
    return point, value.reshape(-1)[0].detach()


def _validate_nonlinear_inequality_constraints(
    point: Tensor,
    constraints: list[tuple[Callable[[Tensor], Tensor], bool]] | None,
) -> None:
    """Fail closed if an optimized complete configuration violates a constraint."""
    if constraints is None:
        return
    import torch

    for constraint, intra_point in constraints:
        values = (
            (constraint(candidate) for candidate in point)
            if intra_point
            else (constraint(point),)
        )
        if any(
            not torch.isfinite(value).all() or (value < 0).any() for value in values
        ):
            raise IncompatibilityError(
                "Configuration optimization returned a candidate that violates "
                "a nonlinear feasibility constraint."
            )


def _validate_comp_rep_candidate(
    point: Tensor,
    space: _ConfigurationSpace,
    *,
    fixed: Collection[str] = (),
    batch_size: int = 1,
) -> Tensor:
    """Validate comp-rep candidates against the free-parameter layout bounds.

    Args:
        point: The candidate rows to validate.
        space: The complete computational layout.
        fixed: Parameter names pinned to known historical values.
        batch_size: Number of candidate rows.

    Returns:
        Detached valid candidate rows.

    Raises:
        IncompatibilityError: If the candidate is invalid or free columns lie
            outside their bounds.
    """
    import torch

    point = _validated_candidate(
        point, len(space.comp_rep_columns), batch_size=batch_size
    ).detach()

    bounds = torch.as_tensor(
        space.bounds.to_numpy(copy=True), dtype=point.dtype, device=point.device
    )
    free_indices = [
        index
        for parameter in space._comp_parameters
        if parameter.name not in fixed
        for index in space.get_comp_rep_parameter_indices(parameter.name)
    ]
    if (
        (point[:, free_indices] < bounds[0, free_indices])
        | (point[:, free_indices] > bounds[1, free_indices])
    ).any():
        raise IncompatibilityError(
            "Configuration optimization returned a candidate outside the bounds."
        )
    return point


def maximize_configuration_value(
    model: MultiStepModel,
    *,
    value: Callable[[Tensor], Tensor],
    num_restarts: int,
    raw_samples: int,
    seed: int,
    part: str,
) -> tuple[Tensor, Tensor]:
    """Globally maximize one terminal value function over the DAG layout.

    Args:
        model: The fitted multi-step network model.
        value: The value function on computational-representation rows.
        num_restarts: The number of optimizer restarts.
        raw_samples: The number of raw initial candidates.
        seed: The seed used to derive the optimizer seed.
        part: A label used in optimizer error messages.

    Returns:
        The scalar maximum value and its point with shape ``(1, 1, d)``.

    Raises:
        IncompatibilityError: If the optimizer returns an invalid point or value.
    """
    import torch

    point, _ = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=_derive_seed(seed, "optimizer"),
        num_restarts=num_restarts,
        raw_samples=raw_samples,
    )
    space = model.dag._configuration_space
    expected_shape = (1, len(space.comp_rep_columns))
    if point.shape != expected_shape or not torch.isfinite(point).all():
        raise IncompatibilityError(
            f"The '{part}' optimizer returned an invalid point with shape "
            f"{tuple(point.shape)}."
        )

    point_value = value(point)
    if point_value.numel() != 1 or not torch.isfinite(point_value).all():
        raise IncompatibilityError(
            f"The '{part}' optimizer returned a non-finite terminal value."
        )
    return point_value.reshape(()), point.unsqueeze(-2)


def configuration_from_comp_rep(
    space: _ConfigurationSpace, point: Tensor
) -> pd.DataFrame:
    """Decode one comp-rep row into experimental parameter values.

    Discrete parameters are snapped onto their active levels: a numerical
    discrete value becomes the nearest active value, and a categorical becomes
    the active value with the strongest comp-rep component (or nearest index
    for integer encoding).

    Args:
        space: The configuration layout to decode.
        point: One computational-representation row.

    Returns:
        One experimental-representation configuration row.

    Raises:
        IncompatibilityError: If the point or a parameter cannot be decoded.
    """
    coordinates = point.detach().reshape(-1).cpu().tolist()
    if len(coordinates) != len(space.comp_rep_columns):
        raise IncompatibilityError(
            f"Cannot decode {len(coordinates)} comp-rep values into "
            f"{len(space.comp_rep_columns)} columns."
        )
    if not all(np.isfinite(value) for value in coordinates):
        raise IncompatibilityError("Cannot decode a non-finite comp-rep row.")
    mapping = dict(zip(space.comp_rep_columns, coordinates, strict=True))
    row: dict[str, Any] = {}
    for parameter in space.parameters:
        if isinstance(parameter, NumericalContinuousParameter):
            row[parameter.name] = float(mapping[parameter.name])
        elif isinstance(parameter, NumericalDiscreteParameter):
            requested = float(mapping[parameter.name])
            row[parameter.name] = float(
                min(
                    parameter.active_values,
                    key=lambda value: abs(float(value) - requested),
                )
            )
        elif isinstance(parameter, CategoricalParameter):
            levels = parameter.values
            active_indices = [
                index
                for index, value in enumerate(levels)
                if value in parameter.active_values
            ]
            if parameter.encoding is CategoricalEncoding.OHE:
                block = [mapping[column] for column in parameter.comp_rep_columns]
                index = max(active_indices, key=lambda candidate: block[candidate])
            else:
                requested = float(mapping[parameter.comp_rep_columns[0]])
                index = min(
                    active_indices,
                    key=lambda candidate: abs(candidate - requested),
                )
            row[parameter.name] = levels[index]
        elif isinstance(parameter, DiscreteParameter):
            levels = tuple(parameter.active_values)
            representations = parameter.comp_df.loc[
                list(levels), list(parameter.comp_rep_columns)
            ].to_numpy(dtype=float, copy=True)
            requested_representation = np.asarray(
                [mapping[column] for column in parameter.comp_rep_columns], dtype=float
            )
            distances = np.linalg.norm(
                representations - requested_representation, axis=-1
            )
            row[parameter.name] = levels[int(np.argmin(distances))]
        else:
            raise IncompatibilityError(
                f"Cannot decode parameter '{parameter.name}' of type "
                f"'{type(parameter).__name__}' from the comp-rep row."
            )
    return pd.DataFrame([row], columns=space.parameter_names)


def optimize_configuration(
    model: MultiStepModel,
    acquisition: BoAcquisitionFunction,
    *,
    sampling_seed: int,
    num_restarts: int,
    raw_samples: int,
    batch_size: int = 1,
    fixed: Mapping[str, Any] | None = None,
    nonlinear_inequality_constraints: (
        list[tuple[Callable[[Tensor], Tensor], bool]] | None
    ) = None,
) -> pd.DataFrame:
    """Optimize complete configurations over a factorized DAG parameter space.

    Args:
        model: The fitted multi-step network model.
        acquisition: The BoTorch acquisition defined over the complete DAG posterior.
        sampling_seed: The optimizer seed, independent from the MC sample seed.
        num_restarts: Positive number of continuous optimizer restarts.
        raw_samples: Number of raw initial candidates, at least ``num_restarts``.
        batch_size: Number of configurations to optimize together.
        fixed: Experimental parameter values to hold fixed.
        nonlinear_inequality_constraints: Optional BoTorch constraints, with
            nonnegative values indicating feasible candidates.

    Returns:
        One row per configuration in DAG parameter declaration order.
        Validation and optimizer errors propagate unchanged.
    """
    _validate_optimizer_arguments(
        sampling_seed=sampling_seed,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
        batch_size=batch_size,
    )

    configuration_space = model.dag._configuration_space
    if not configuration_space.parameter_names:
        return pd.DataFrame(
            [{} for _ in range(batch_size)], columns=configuration_space.parameter_names
        )
    point, _ = optimize_configuration_comp_rep(
        model,
        acquisition,
        sampling_seed=sampling_seed,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
        batch_size=batch_size,
        fixed=fixed,
        nonlinear_inequality_constraints=nonlinear_inequality_constraints,
    )
    configurations = pd.concat(
        [configuration_from_comp_rep(configuration_space, row) for row in point],
        ignore_index=True,
    )
    for configuration in cast(
        list[dict[str, Any]], configurations.to_dict(orient="records")
    ):
        configuration_space.validate(configuration)
    return configurations


__all__ = [
    "configuration_from_comp_rep",
    "make_comp_rep_acquisition",
    "make_configuration_acquisition",
    "maximize_configuration_value",
    "optimize_configuration",
    "optimize_configuration_comp_rep",
    "validate_configuration_optimization_api",
]

gc.collect()
