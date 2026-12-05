"""Definitions for fixed-point loop blocks inside multi-step networks."""

from __future__ import annotations

import gc
from collections import Counter
from collections.abc import Mapping
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any

import cattrs
from attrs import define, field
from attrs.validators import and_, deep_iterable, gt, instance_of, min_len

from baybe.exceptions import IncompatibilityError
from baybe.parameters.base import Parameter
from baybe.serialization import SerialMixin, converter
from baybe.surrogates.base import SurrogateProtocol
from baybe.surrogates.gaussian_process.core import GaussianProcessSurrogate
from baybe.utils.basic import to_tuple
from baybe.utils.validation import finite_float


def _normalize_names(value: Any, *, name: str) -> tuple[str, ...]:
    """Normalize a non-string sequence of nonempty names."""
    if isinstance(value, str):
        raise TypeError(f"'{name}' must be a sequence of strings, not a string.")
    try:
        names = tuple(value)
    except TypeError as ex:
        raise TypeError(f"'{name}' must be a sequence of strings.") from ex
    if any(not isinstance(item, str) or not item for item in names):
        raise ValueError(f"Every entry in '{name}' must be a nonempty string.")
    duplicates = sorted(item for item, count in Counter(names).items() if count > 1)
    if duplicates:
        raise IncompatibilityError(f"'{name}' contains duplicate names: {duplicates}.")
    return names


def _normalize_output(
    value: str | tuple[str, ...] | list[str],
) -> str | tuple[str, ...]:
    """Normalize one or more output names while retaining the scalar form."""
    if isinstance(value, str):
        output: str | tuple[str, ...] = value
    elif isinstance(value, (tuple, list)):
        output = tuple(value)
    else:
        raise TypeError("A loop-component output must be a string or a sequence.")
    names = (output,) if isinstance(output, str) else output
    if not names:
        raise ValueError("A loop component must declare at least one output.")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Loop-component output names must be nonempty strings.")
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise IncompatibilityError(
            f"Loop-component output names must be unique: {duplicates}."
        )
    return output


def _output_names(value: str | tuple[str, ...]) -> tuple[str, ...]:
    """Return an output declaration in its canonical tuple form."""
    return (value,) if isinstance(value, str) else value


def _normalize_initial_state(value: Mapping[str, Real]) -> Mapping[str, float]:
    """Copy and validate the named starting values for fixed-point iteration."""
    if not isinstance(value, Mapping):
        raise TypeError("'initial_state' must map output names to finite real values.")
    result: dict[str, float] = {}
    for name, number in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Initial-state output names must be nonempty strings.")
        if isinstance(number, bool) or not isinstance(number, Real):
            raise TypeError("Initial-state values must be finite real numbers.")
        converted = float(number)
        if not isfinite(converted):
            raise ValueError("Initial-state values must be finite real numbers.")
        result[name] = converted
    return MappingProxyType(result)


def _validate_positive_integer(_instance: Any, _attribute: Any, value: int) -> None:
    """Require a genuine positive integer iteration limit."""
    if type(value) is not int:
        raise TypeError("'max_iterations' must be a positive integer.")
    if value < 1:
        raise ValueError("'max_iterations' must be a positive integer.")


@define(frozen=True, slots=False)
class MultiStepLoopComponent(SerialMixin):
    """Configure one learned function inside a cyclic fixed-point block.

    Internal and boundary dependencies are named by output column. A dependency
    matching an output of another component is a loop-state input; any other
    dependency must be supplied by the enclosing loop node's historical context.
    Use the historical feature's local column name when that context path qualifies
    an output name.
    """

    name: str = field(validator=and_(instance_of(str), min_len(1)))
    """The unique identifier of this function within its loop block."""

    output: str | tuple[str, ...] = field(converter=_normalize_output)
    """The output column or columns produced by this function."""

    inputs: tuple[Parameter, ...] = field(
        factory=tuple,
        converter=to_tuple,
        validator=deep_iterable(instance_of(Parameter)),
    )
    """The design parameters directly consumed by this function."""

    parent_outputs: tuple[str, ...] = field(
        factory=tuple,
        converter=lambda value: _normalize_names(value, name="parent_outputs"),
    )
    """Output columns consumed from the loop state or its boundary.

    Internal references use the output names declared by this block. External
    references use the local history-feature names made available to the enclosing
    node by its :class:`~baybe.multistep.dag.MultiStepContext`.
    """

    surrogate_model: SurrogateProtocol = field(
        factory=GaussianProcessSurrogate,
        hash=False,
    )
    """The unfitted surrogate template for each output of this function."""

    model_feature_columns: tuple[str, ...] | None = field(
        default=None,
        converter=lambda value: (
            None
            if value is None
            else _normalize_names(value, name="model_feature_columns")
        ),
    )
    """Optional ordered subset of this function's own computational columns."""

    @property
    def output_names(self) -> tuple[str, ...]:
        """The output names in their declared order."""
        return _output_names(self.output)

    def __attrs_post_init__(self) -> None:
        """Validate local names and optional feature projection."""
        input_names = [parameter.name for parameter in self.inputs]
        duplicates = sorted(
            name for name, count in Counter(input_names).items() if count > 1
        )
        if duplicates:
            raise IncompatibilityError(
                f"Loop component '{self.name}' lists duplicate inputs: {duplicates}."
            )
        collisions = set(input_names) & set(self.output_names)
        if collisions:
            raise IncompatibilityError(
                f"Loop component '{self.name}' uses its output as an input "
                f"parameter: {sorted(collisions)}."
            )
        if self.model_feature_columns is not None:
            own_columns = {
                column
                for parameter in self.inputs
                for column in parameter.comp_rep_columns
            }
            unknown = sorted(set(self.model_feature_columns) - own_columns)
            if unknown:
                raise IncompatibilityError(
                    f"Loop component '{self.name}' selects model features that are "
                    f"not generated by its inputs: {unknown}."
                )

    @model_feature_columns.validator
    def _validate_model_feature_columns(self, _attribute: Any, value: Any) -> None:
        """Require a nonempty selection when feature columns are configured."""
        if value is not None and not value:
            raise ValueError("Model feature columns must not be empty.")


@define(frozen=True, slots=False)
class MultiStepLoopBlock(SerialMixin):
    """Define a strongly connected set of functions solved as one atomic block.

    The enclosing :class:`~baybe.multistep.dag.MultiStepNode` supplies the outer
    DAG boundary and exposes all component outputs. Every component is modeled
    separately, while their internal dependencies are solved together as a root
    system using Broyden's method. Posterior evaluation draws each component function
    once per network path and reuses that draw for every update and the bounded
    retry. The starting state and retry can affect which local root is reached when
    multiple roots exist. Broyden's method does not guarantee existence, uniqueness,
    or global convergence. A block that does not converge raises
    :class:`~baybe.exceptions.IncompatibilityError`; no partial block outputs are
    returned.
    """

    components: tuple[MultiStepLoopComponent, ...] = field(
        converter=to_tuple,
        validator=and_(min_len(1), deep_iterable(instance_of(MultiStepLoopComponent))),
    )
    """The learned functions participating in the loop."""

    initial_state: Mapping[str, float] = field(converter=_normalize_initial_state)
    """Finite starting values for every component output, keyed by output name."""

    tolerance: float = field(
        default=1e-6,
        converter=float,
        validator=and_(finite_float, gt(0.0)),
    )
    """Absolute fixed-point residual tolerance."""

    max_iterations: int = field(default=100, validator=_validate_positive_integer)
    """Maximum number of Broyden updates per attempt."""

    def __attrs_post_init__(self) -> None:
        """Validate names, starting values, and strong connectivity."""
        component_names = [component.name for component in self.components]
        duplicates = sorted(
            name for name, count in Counter(component_names).items() if count > 1
        )
        if duplicates:
            raise IncompatibilityError(
                f"Loop-component names must be unique: {duplicates}."
            )

        outputs = [
            output for component in self.components for output in component.output_names
        ]
        duplicates = sorted(
            name for name, count in Counter(outputs).items() if count > 1
        )
        if duplicates:
            raise IncompatibilityError(
                f"Loop-block output names must be unique: {duplicates}."
            )
        if set(self.initial_state) != set(outputs):
            raise IncompatibilityError(
                "The loop initial state must define exactly the component outputs; "
                f"expected {sorted(outputs)}, got {sorted(self.initial_state)}."
            )

        owner_by_output = {
            output: component.name
            for component in self.components
            for output in component.output_names
        }
        children: dict[str, set[str]] = {
            component.name: set() for component in self.components
        }
        for component in self.components:
            for output in component.parent_outputs:
                parent = owner_by_output.get(output)
                if parent is not None:
                    children[parent].add(component.name)

        expected = set(component_names)
        if len(expected) == 1:
            (only_component,) = expected
            if only_component not in children[only_component]:
                raise IncompatibilityError(
                    "A one-component loop block must feed at least one of its own "
                    "outputs back into the component."
                )

        for start in component_names:
            reached = {start}
            frontier = [start]
            while frontier:
                for child in children[frontier.pop()] - reached:
                    reached.add(child)
                    frontier.append(child)
            if reached != expected:
                raise IncompatibilityError(
                    "Loop-block components must form one strongly connected "
                    f"component; '{start}' reaches {sorted(reached)}, expected "
                    f"{sorted(expected)}."
                )

    @property
    def output_names(self) -> tuple[str, ...]:
        """The block outputs in component declaration order."""
        return tuple(
            output for component in self.components for output in component.output_names
        )

    @property
    def component_by_name(self) -> dict[str, MultiStepLoopComponent]:
        """Look up component definitions by their local names."""
        return {component.name: component for component in self.components}

    @property
    def component_by_output(self) -> dict[str, MultiStepLoopComponent]:
        """Look up the component producing each output column."""
        return {
            output: component
            for component in self.components
            for output in component.output_names
        }


def _unstructure_output(value: str | tuple[str, ...]) -> Any:
    """Preserve the scalar-or-sequence output declaration in serialized data."""
    return value


def _structure_output(value: Any, _: Any) -> str | tuple[str, ...]:
    """Normalize serialized scalar and sequence output declarations."""
    return _normalize_output(value)


def _unstructure_initial_state(value: Mapping[str, float]) -> dict[str, float]:
    """Serialize the immutable state mapping as a plain defensive dictionary."""
    return dict(value)


_component_unstructure_hook = cattrs.gen.make_dict_unstructure_fn(
    MultiStepLoopComponent,
    converter,
    output=cattrs.gen.override(unstruct_hook=_unstructure_output),
)
_component_structure_hook = cattrs.gen.make_dict_structure_fn(
    MultiStepLoopComponent,
    converter,
    output=cattrs.gen.override(struct_hook=_structure_output),
)
_loop_unstructure_hook = cattrs.gen.make_dict_unstructure_fn(
    MultiStepLoopBlock,
    converter,
    initial_state=cattrs.gen.override(unstruct_hook=_unstructure_initial_state),
)

converter.register_unstructure_hook(MultiStepLoopComponent, _component_unstructure_hook)
converter.register_structure_hook(
    MultiStepLoopComponent,
    lambda specs, _: _component_structure_hook(dict(specs), MultiStepLoopComponent),
)
converter.register_unstructure_hook(MultiStepLoopBlock, _loop_unstructure_hook)


gc.collect()  # Collect leftover original slotted classes...
