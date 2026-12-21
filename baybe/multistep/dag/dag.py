"""DAG topology for multi-step campaigns."""

from __future__ import annotations

import copy
import gc
from collections import Counter
from collections.abc import Mapping
from functools import cached_property
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING, Any

import cattrs
from attrs import define, evolve, field
from attrs.validators import and_, deep_iterable, instance_of, min_len
from pandas.testing import assert_frame_equal

from baybe.exceptions import IncompatibilityError
from baybe.objectives.base import Objective
from baybe.parameters.base import DiscreteParameter, Parameter
from baybe.parameters.categorical import CategoricalParameter, TaskParameter
from baybe.parameters.custom import CustomDiscreteParameter
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
    _FixedNumericalContinuousParameter,
)
from baybe.parameters.substance import SubstanceParameter
from baybe.serialization import SerialMixin, converter
from baybe.targets.base import Target
from baybe.utils.basic import refers_to, to_tuple

from .._columns import LATENT_STATE_COLUMN, RESERVED_COLUMNS
from .context import MultiStepContext
from .node import MultiStepNode

if TYPE_CHECKING:
    from ..layout import _ConfigurationSpace
    from ..model import MultiStepModel


_SHAREABLE_PARAMETER_TYPES: tuple[type[Parameter], ...] = (
    CategoricalParameter,
    TaskParameter,
    CustomDiscreteParameter,
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
    SubstanceParameter,
    _FixedNumericalContinuousParameter,
)
"""Built-in parameter classes whose definitions and representations can be checked."""


def _parameters_are_equivalent(first: Parameter, second: Parameter) -> bool:
    """Check exact equality of parameter definitions and computational data.

    Args:
        first: The canonical parameter definition.
        second: The repeated parameter definition.

    Returns:
        Whether both parameters have the same exact type, definition, and
        computational representation. Unsupported types and comparison failures
        return ``False``.
    """
    if type(first) is not type(second) or type(first) not in _SHAREABLE_PARAMETER_TYPES:
        return False

    try:
        # The parameter API compares definition fields other than the name according
        # to its structural semantics. These checks also pin the exact candidate
        # domain and derived representation, using no approximate numeric equality.
        definitions_match = Parameter.is_equivalent(first, second)
        columns_match = first.comp_rep_columns == second.comp_rep_columns
        representation_matches = True

        if isinstance(first, DiscreteParameter):
            if not isinstance(second, DiscreteParameter):
                return False
            representation_matches = (
                first.values == second.values
                and first.active_values == second.active_values
                and first.encoding == second.encoding
            )
            assert_frame_equal(first.comp_df, second.comp_df, check_exact=True)
        elif isinstance(first, NumericalContinuousParameter):
            if not isinstance(second, NumericalContinuousParameter):
                return False
            representation_matches = first.bounds.to_tuple() == second.bounds.to_tuple()
        elif isinstance(first, _FixedNumericalContinuousParameter):
            if not isinstance(second, _FixedNumericalContinuousParameter):
                return False
            representation_matches = first.value == second.value
        return definitions_match and columns_match and representation_matches
    except Exception:
        # A definition that cannot be compared safely must not be merged.
        return False


@define(frozen=True, slots=False)
class MultiStepDAG(SerialMixin):
    """A directed acyclic graph of node definitions.

    The DAG is the single source of truth for the topology, the per-node model
    configurations, and the optimization objective. It holds no experiment state,
    no inventory, and no fitted models.
    """

    nodes: tuple[MultiStepNode, ...] = field(
        converter=to_tuple,
        validator=and_(min_len(1), deep_iterable(instance_of(MultiStepNode))),
    )
    """All nodes in the DAG. Their order is irrelevant."""

    objective: Objective = field(validator=instance_of(Objective))
    """The optimization objective.

    By default its targets must cover every graph output. With
    :attr:`allow_partial_leaf_objective`, a nonempty subset of the graph outputs
    is sufficient.
    """

    context: MultiStepContext = field(factory=MultiStepContext, kw_only=True)
    """The historical features supplied to every node model."""

    allow_partial_leaf_objective: bool = field(
        default=False, validator=instance_of(bool), kw_only=True
    )
    """Whether the objective may reference a subset of the graph outputs.

    When enabled, the objective may target a nonempty subset of the graph
    outputs. Unknown, duplicate, or non-leaf targets remain invalid. The graph
    outputs and their order are unchanged; the objective selects its targets via
    :attr:`objective_output_indices`.
    """

    use_latent_state: bool = field(
        default=False, validator=instance_of(bool), kw_only=True
    )
    """Whether to fit one scalar latent state per DAG node.

    When enabled, the DAG must be acyclic, contain scalar-output nodes and at least
    one parent-child edge, and contain no loop blocks. Feasibility conditions are
    supported and failed measurements enter training according to each node's
    ``infeasible_measurement_mode``. Non-root node models receive the inferred state
    as one causal feature; the default keeps existing behavior unchanged.
    """

    @use_latent_state.validator
    def _validate_use_latent_state(self, _attribute: Any, value: bool) -> None:
        """Validate the opt-in latent-state topology and feature-name collisions."""
        if not value:
            return
        order = self.topological_order
        if len(order) < 2:
            raise IncompatibilityError(
                "Latent states require a DAG with at least two nodes."
            )
        if any(node.loop_block is not None for node in self.nodes):
            raise IncompatibilityError(
                "Latent states are not supported for DAGs containing loop blocks."
            )
        if any(len(node.output_names) != 1 for node in self.nodes):
            raise IncompatibilityError(
                "Latent states currently require scalar-output nodes."
            )
        if not any(self.parents_of(name) for name in order):
            raise IncompatibilityError(
                "Latent states require at least one parent-child edge."
            )
        names = (
            set(self.parameter_by_name)
            | {output for node in self.nodes for output in node.output_names}
            | {
                column
                for node in self.nodes
                for column in self.context.input_names(node)
            }
            | set(RESERVED_COLUMNS)
        )
        collisions = sorted(names & {LATENT_STATE_COLUMN})
        if collisions:
            raise IncompatibilityError(
                "Configured names collide with generated latent-state features: "
                f"{collisions}."
            )

    @context.validator
    def _validate_context(self, _attribute, value):  # noqa: DOC101, DOC103
        """Validate the DAG-wide feature policy and generated names."""
        if not isinstance(value, MultiStepContext):
            raise TypeError("The DAG context must be a MultiStepContext.")
        reserved = set(RESERVED_COLUMNS) | {
            output for node in self.nodes for output in node.output_names
        }
        reserved.update(
            condition.column
            for node in self.nodes
            for condition in node.feasibility_conditions
        )
        for node in self.nodes:
            names = value.input_names(node)
            generated = {
                feature.name
                for feature in value._features(node)
                if feature.name != feature.source
            }
            collisions = generated & (reserved | set(self.parameter_by_name))
            if collisions:
                raise IncompatibilityError(
                    f"Generated history columns for node '{node.name}' collide with "
                    f"existing DAG columns: {sorted(collisions)}."
                )
            own_output_collisions = set(node.output_names) & set(names)
            if own_output_collisions:
                raise IncompatibilityError(
                    f"Node '{node.name}' cannot use its own output(s) as input: "
                    f"{sorted(own_output_collisions)}."
                )
            columns = [
                column
                for parameter in value._parameters(node)
                for column in parameter.comp_rep_columns
            ] + [
                feature.name
                for feature in value._features(node)
                if feature.parameter is None
            ]
            duplicates = sorted(
                name for name, count in Counter(columns).items() if count > 1
            )
            if duplicates:
                raise IncompatibilityError(
                    f"Computational input columns for node '{node.name}' collide: "
                    f"{duplicates}."
                )

            if node.loop_block is not None:
                available_outputs = {
                    feature.name
                    for feature in value._features(node)
                    if feature.parameter is None
                }
                for component in node.loop_block.components:
                    external_dependencies = set(component.parent_outputs) - set(
                        node.loop_block.output_names
                    )
                    unknown = sorted(external_dependencies - available_outputs)
                    if unknown:
                        raise IncompatibilityError(
                            f"Loop component '{component.name}' of node '{node.name}' "
                            "references boundary outputs that are not available in "
                            f"the node context: {unknown}."
                        )

    @nodes.validator
    def _validate_nodes(self, _attribute, _value):  # noqa: DOC101, DOC103
        """Validate topology, names, and encodings."""
        _ = self.topological_order

        dag_nodes = {id(node) for node in self.nodes}
        for node in self.nodes:
            for parent in node.parents:
                if id(parent) not in dag_nodes:
                    raise IncompatibilityError(
                        f"Node '{node.name}' references parent '{parent.name}' "
                        f"which is not part of the DAG."
                    )

            loop_block = node.loop_block
            if loop_block is None:
                continue
            if node.feasibility_conditions:
                raise IncompatibilityError(
                    f"Node '{node.name}' is a loop block; configure feasibility on "
                    "the enclosing campaign or on ordinary DAG nodes instead."
                )

            component_parameters: dict[str, Parameter] = {}
            for component in loop_block.components:
                for parameter in component.inputs:
                    previous = component_parameters.setdefault(
                        parameter.name, parameter
                    )
                    if not _parameters_are_equivalent(previous, parameter):
                        raise IncompatibilityError(
                            f"Loop components in node '{node.name}' define parameter "
                            f"'{parameter.name}' incompatibly."
                        )
            outer_parameters = {parameter.name: parameter for parameter in node.inputs}
            if set(component_parameters) != set(outer_parameters):
                raise IncompatibilityError(
                    f"The inputs of loop node '{node.name}' must be exactly the union "
                    "of its component inputs; expected "
                    f"{sorted(component_parameters)}, got {sorted(outer_parameters)}."
                )
            for parameter_name, parameter in component_parameters.items():
                if not _parameters_are_equivalent(
                    outer_parameters[parameter_name], parameter
                ):
                    raise IncompatibilityError(
                        f"Loop node '{node.name}' defines parameter "
                        f"'{parameter_name}' differently from its component."
                    )

        for node in self.nodes:
            if not node.inputs and not node.parents and node.loop_block is None:
                raise IncompatibilityError(
                    f"Node '{node.name}' has neither own inputs nor parents. A root "
                    "node must define at least one input parameter."
                )

        outputs = [output for node in self.nodes for output in node.output_names]
        duplicates = sorted(
            name for name, count in Counter(outputs).items() if count > 1
        )
        if duplicates:
            raise IncompatibilityError(
                f"Node output names must be unique, but found duplicates: {duplicates}."
            )

        canonical_parameters = dict(self._canonical_parameter_items)
        parameter_names = [
            parameter.name for node in self.nodes for parameter in node.inputs
        ]

        # Keep each node's local layout validation intact. Across nodes, only the
        # validated canonical definition contributes one global comp-rep dimension.
        for node in self.nodes:
            own_columns = self._node_own_comp_rep_columns(node)
            if node.model_feature_columns is not None:
                unknown = sorted(set(node.model_feature_columns) - set(own_columns))
                if unknown:
                    raise IncompatibilityError(
                        f"Node '{node.name}' selects model feature columns that are "
                        f"not generated by its own inputs: {unknown}."
                    )
        comp_rep_columns = [
            column
            for parameter in canonical_parameters.values()
            for column in parameter.comp_rep_columns
        ]

        auxiliary_columns: dict[str, str] = {}
        for node in self.nodes:
            condition_types: dict[str, bool] = {}
            for condition in node.feasibility_conditions:
                column = condition.column
                if column in node.output_names:
                    if condition.operator == "is_true":
                        raise IncompatibilityError(
                            f"Node '{node.name}' has a numeric output; Boolean "
                            "feasibility conditions must use an auxiliary column."
                        )
                    continue
                is_boolean = condition.operator == "is_true"
                previous_type = condition_types.setdefault(column, is_boolean)
                if previous_type != is_boolean:
                    raise IncompatibilityError(
                        f"Feasibility column '{column}' of node '{node.name}' cannot "
                        "use both Boolean and numerical conditions."
                    )
                if column in outputs or column in parameter_names:
                    raise IncompatibilityError(
                        f"Auxiliary feasibility column '{column}' "
                        f"of node '{node.name}' "
                        "must not collide with another node output or parameter."
                    )
                if column in comp_rep_columns or column in RESERVED_COLUMNS:
                    raise IncompatibilityError(
                        f"Auxiliary feasibility column '{column}' "
                        f"of node '{node.name}' "
                        "must not collide with computational or reserved columns."
                    )
                owner = auxiliary_columns.setdefault(column, node.name)
                if owner != node.name:
                    raise IncompatibilityError(
                        f"Auxiliary feasibility columns must be unique per node; "
                        f"'{column}' is used by both '{owner}' and '{node.name}'."
                    )

        collisions = sorted(
            set(outputs) & (set(parameter_names) | set(comp_rep_columns))
        )
        if collisions:
            raise IncompatibilityError(
                f"Node outputs must not collide with parameter names or "
                f"computational-representation columns: {collisions}."
            )

        collisions = sorted(
            set(RESERVED_COLUMNS)
            & (set(parameter_names) | set(outputs) | set(comp_rep_columns))
        )
        if collisions:
            raise IncompatibilityError(
                f"Parameter and output names must not use reserved columns: "
                f"{collisions}."
            )

        from ..layout import _ConfigurationSpace

        _ConfigurationSpace.from_parameters(tuple(canonical_parameters.values()))

    @objective.validator
    def _validate_objective(self, _attribute, value):  # noqa: DOC101, DOC103
        """Validate the objective against the graph outputs and target names."""
        target_names = [target.name for target in value.targets]
        duplicates = sorted(
            name for name, count in Counter(target_names).items() if count > 1
        )
        if duplicates:
            raise IncompatibilityError(
                f"Objective target names must be unique, but found duplicates: "
                f"{duplicates}."
            )

        leaf_outputs = set(self.graph_output_names)
        unknown = sorted(set(target_names) - leaf_outputs)
        if unknown:
            raise IncompatibilityError(
                f"Objective targets {unknown} do not match any graph output. Only "
                f"the outputs of topological leaf nodes can be optimized, but found "
                f"targets that are not graph outputs. Graph outputs: "
                f"{sorted(leaf_outputs)}."
            )

        missing = sorted(leaf_outputs - set(target_names))
        if missing and not self.allow_partial_leaf_objective:
            raise IncompatibilityError(
                f"The objective must include every graph output, but targets for "
                f"{missing} are missing."
            )

    def _node_own_comp_rep_columns(self, node: MultiStepNode) -> tuple[str, ...]:
        """Return a node's own computational-representation columns.

        Args:
            node: The node whose columns are requested.

        Returns:
            The columns of its own input parameters.
        """
        if not node.inputs:
            return ()
        return node._own_parameter_layout.comp_rep_columns

    @property
    def _complete_measurement_columns(self) -> tuple[str, ...]:
        """The parameter, output, and condition columns of a complete DAG row."""
        auxiliary_columns = dict.fromkeys(
            condition.column
            for node in self.nodes
            for condition in node.feasibility_conditions
            if condition.column not in node.output_names
        )
        return tuple(
            dict.fromkeys(
                (
                    *self.parameter_by_name,
                    *(output for node in self.nodes for output in node.output_names),
                    *auxiliary_columns,
                )
            )
        )

    @property
    def comp_rep_columns(self) -> tuple[str, ...]:
        """The DAG-wide computational-representation columns."""
        return self._configuration_space.comp_rep_columns

    @property
    def final_nodes(self) -> tuple[str, ...]:
        """The topological leaf node names, in topological order.

        The set is defined by the graph topology alone and is independent of the
        order in which the objective lists its targets.
        """
        return self.leaf_nodes

    @property
    def final_output_dim(self) -> int:
        """Total number of outputs produced by all graph leaves."""
        return len(self.graph_output_names)

    @property
    def final_target_names(self) -> tuple[str, ...]:
        """Target names of the objective, in objective order."""
        return tuple(target.name for target in self.objective.targets)

    @property
    def graph_output_names(self) -> tuple[str, ...]:
        """The graph output names in network-output order.

        The order is the topological leaf order. It is independent of the objective
        target order; use :attr:`objective_output_indices` to align the two.
        """
        return tuple(
            output
            for name in self.graph_output_nodes
            for output in self.node_by_name[name].output_names
        )

    @property
    def graph_output_nodes(self) -> tuple[str, ...]:
        """The topological leaf node names, in topological order."""
        return self.leaf_nodes

    @property
    def leaf_nodes(self) -> tuple[str, ...]:
        """The node names without children, in topological order."""
        return tuple(
            name for name in self.topological_order if not self.children_of(name)
        )

    @property
    def objective_output_indices(self) -> tuple[int, ...]:
        """Indices selecting objective targets from the graph output vector.

        The network posterior returns graph outputs in :attr:`graph_output_names`
        order. Applying an objective whose targets are declared in a different order
        therefore requires this index mapping.
        """
        positions = {name: index for index, name in enumerate(self.graph_output_names)}
        return tuple(positions[target.name] for target in self.objective.targets)

    @property
    def node_by_name(self) -> dict[str, MultiStepNode]:
        """Lookup from node name to node object."""
        return {node.name: node for node in self.nodes}

    @cached_property
    def _canonical_parameter_items(self) -> tuple[tuple[str, Parameter], ...]:
        """Store first definitions in order after validating repeated names.

        Repeated names share a dimension only when both definitions and their
        computational representations are exactly equivalent.
        """
        parameters: dict[str, Parameter] = {}
        owners: dict[str, str] = {}
        for node in self.nodes:
            for parameter in node.inputs:
                owner = owners.get(parameter.name)
                if owner is None:
                    parameters[parameter.name] = parameter
                    owners[parameter.name] = node.name
                    continue
                if not _parameters_are_equivalent(
                    parameters[parameter.name], parameter
                ):
                    raise IncompatibilityError(
                        f"Parameter '{parameter.name}' has incompatible definitions "
                        f"in nodes '{owner}' and '{node.name}'; repeated names can "
                        "share a DAG-wide dimension only when their definitions and "
                        "computational representations are exactly equivalent."
                    )
        return tuple(parameters.items())

    @property
    def parameter_by_name(self) -> dict[str, Parameter]:
        """Lookup from parameter name to its first validated definition."""
        return dict(self._canonical_parameter_items)

    @cached_property
    def _parent_map(self) -> dict[str, tuple[str, ...]]:
        """Mapping from child node name to parent node names."""
        return {
            node.name: tuple(parent.name for parent in node.parents)
            for node in self.nodes
            if node.parents
        }

    @cached_property
    def _child_map(self) -> dict[str, tuple[str, ...]]:
        """Mapping from parent node name to child node names."""
        children: dict[str, list[str]] = {}
        for node in self.nodes:
            for parent in node.parents:
                children.setdefault(parent.name, []).append(node.name)
        return {name: tuple(names) for name, names in children.items()}

    @cached_property
    def target_by_output(self) -> dict[str, Target]:
        """Mapping from node output name to the objective target modeling it.

        Only the final nodes are covered. All other node outputs are modeled with
        a plain numerical target of the same name.
        """
        return {target.name: target for target in self.objective.targets}

    @cached_property
    def topological_order(self) -> tuple[str, ...]:
        """All node names in topological order.

        Returns:
            The node names, with every node listed after its parents.

        Raises:
            IncompatibilityError: If node names are duplicated, a parent is
                unknown, or the graph contains a cycle.
        """
        nodes_by_name = self.node_by_name
        if len(nodes_by_name) != len(self.nodes):
            raise IncompatibilityError("The DAG contains duplicate node names.")

        sorter = TopologicalSorter(dict.fromkeys(nodes_by_name, ()))
        for node in self.nodes:
            for parent in node.parents:
                if parent.name not in nodes_by_name:
                    raise IncompatibilityError(
                        f"Node '{node.name}' references unknown parent '{parent.name}'."
                    )
            sorter.add(node.name, *(parent.name for parent in node.parents))

        try:
            return tuple(sorter.static_order())
        except CycleError as ex:
            raise IncompatibilityError("The DAG contains a cycle.") from ex

    @cached_property
    def _configuration_space(self) -> _ConfigurationSpace:
        """Return a factorized layout for all node-owned parameters."""
        from ..layout import _ConfigurationSpace

        return _ConfigurationSpace.from_dag(self)

    def make_model(self) -> MultiStepModel:
        """Build an unfitted multi-step model for this DAG.

        Returns:
            A new model bound to this DAG.
        """
        from ..model import MultiStepModel

        return MultiStepModel(dag=self)

    def owned_parameter_names(self, node: str) -> tuple[str, ...]:
        """Return the names of the parameters owned by a node.

        Args:
            node: The node name.

        Returns:
            The node's own parameter names in search-space order.

        Raises:
            IncompatibilityError: If the node is unknown.
        """
        node_object = self.node_by_name.get(node)
        if node_object is None:
            raise IncompatibilityError(f"Unknown node '{node}'.")
        return tuple(parameter.name for parameter in node_object.inputs)

    def parents_of(self, node: str) -> tuple[str, ...]:
        """Return the parent node names of the given node."""
        return self._parent_map.get(node, ())

    def children_of(self, node: str) -> tuple[str, ...]:
        """Return the child node names of the given node."""
        return self._child_map.get(node, ())

    def ancestors_of(self, node: str) -> tuple[str, ...]:
        """All ancestors of a node in topological order, excluding itself."""
        if node not in self.node_by_name:
            raise IncompatibilityError(f"Unknown node '{node}'.")
        result = {node}
        for name in reversed(self.topological_order):
            if name in result:
                result.update(self.parents_of(name))
        result.remove(node)
        return tuple(name for name in self.topological_order if name in result)

    def descendants_of(self, node: str) -> tuple[str, ...]:
        """All descendants of a node in topological order, excluding itself."""
        if node not in self.node_by_name:
            raise IncompatibilityError(f"Unknown node '{node}'.")
        result = {node}
        for name in self.topological_order:
            if name in result:
                result.update(self.children_of(name))
        result.remove(node)
        return tuple(name for name in self.topological_order if name in result)


def _node_name(spec: Mapping[str, Any], *, context: str) -> str:
    """Extract and validate the name of a serialized node definition."""
    name = spec.get("name")
    if not isinstance(name, str) or not name:
        raise IncompatibilityError(
            f"Every {context} must provide a nonempty string 'name'."
        )
    return name


def _check_nested_node_definitions(
    prototypes: Mapping[str, Mapping[str, Any]],
) -> None:
    """Validate that nested parent definitions agree with their top-level peers.

    Serialized DAGs repeat the complete definition of a parent inside every child.
    The structure hook only uses the top-level entries to construct canonical
    instances, but it rejects contradictory duplicates instead of silently picking
    one of them.

    Args:
        prototypes: The top-level node specifications, keyed by node name.

    Raises:
        IncompatibilityError: If a nested parent has no top-level definition or
            differs from it.
    """
    for child_name, spec in prototypes.items():
        for parent_spec in spec.get("parents", ()):
            if not isinstance(parent_spec, Mapping):
                raise IncompatibilityError(
                    f"Parents of node '{child_name}' must be node definitions."
                )
            parent_name = _node_name(parent_spec, context="parent definition")
            if parent_name not in prototypes:
                raise IncompatibilityError(
                    f"Node '{child_name}' references parent '{parent_name}' which "
                    f"is not part of the DAG."
                )
            if parent_spec != prototypes[parent_name]:
                raise IncompatibilityError(
                    f"The nested definition of node '{parent_name}' referenced by "
                    f"'{child_name}' contradicts its top-level definition."
                )


def _structure_multistep_dag(
    specs: Mapping[str, Any], cls: type[MultiStepDAG]
) -> MultiStepDAG:
    """Restore a DAG while resolving parent references to canonical instances.

    Args:
        specs: The dictionary representation of the DAG.
        cls: The DAG class to instantiate.

    Returns:
        The restored DAG.

    Raises:
        TypeError: If the serialized type marker names a different class.
        IncompatibilityError: If node names are duplicated, a parent is missing,
            nested definitions contradict their top-level peers, or the graph
            contains a cycle.
    """
    if not isinstance(specs, Mapping):
        raise TypeError(f"Expected a mapping to restore '{cls.__name__}'.")

    raw_specs: dict[str, Any] = copy.deepcopy(dict(specs))

    type_ = raw_specs.pop("type", None)
    if type_ is not None and not refers_to(cls, type_):
        raise TypeError(
            f"The type field '{type_}' does not match the target class "
            f"'{cls.__name__}'."
        )

    raw_nodes = raw_specs.pop("nodes", None)
    if not isinstance(raw_nodes, (list, tuple)):
        raise IncompatibilityError(
            "A serialized DAG must provide a sequence of node definitions."
        )

    prototypes: dict[str, Mapping[str, Any]] = {}
    for raw in raw_nodes:
        if not isinstance(raw, Mapping):
            raise IncompatibilityError("Node definitions must be mappings.")
        name = _node_name(raw, context="node definition")
        if name in prototypes:
            raise IncompatibilityError(
                f"The DAG contains duplicate node names: {name!r}."
            )
        prototypes[name] = raw

    if not prototypes:
        raise IncompatibilityError("A serialized DAG must contain at least one node.")

    adjacency: dict[str, tuple[str, ...]] = {}
    for name, raw in prototypes.items():
        parents = raw.get("parents", ())
        if not isinstance(parents, (list, tuple)):
            raise IncompatibilityError(
                f"Parents of node '{name}' must be a sequence of node definitions."
            )
        parent_names: list[str] = []
        for parent in parents:
            if not isinstance(parent, Mapping):
                raise IncompatibilityError(
                    f"Parents of node '{name}' must be node definitions."
                )
            parent_name = _node_name(parent, context="parent definition")
            if parent_name not in prototypes:
                raise IncompatibilityError(
                    f"Node '{name}' references parent '{parent_name}' which is not "
                    f"part of the DAG."
                )
            parent_names.append(parent_name)
        adjacency[name] = tuple(parent_names)

    _check_nested_node_definitions(prototypes)

    sorter = TopologicalSorter(dict.fromkeys(adjacency, ()))
    for name, parents in adjacency.items():
        sorter.add(name, *parents)
    try:
        order = tuple(sorter.static_order())
    except CycleError as ex:
        raise IncompatibilityError("The DAG contains a cycle.") from ex
    base_nodes = {
        name: converter.structure(
            {key: value for key, value in raw.items() if key != "parents"},
            MultiStepNode,
        )
        for name, raw in prototypes.items()
    }
    canonical: dict[str, MultiStepNode] = {}
    for name in order:
        canonical[name] = evolve(
            base_nodes[name],
            parents=tuple(canonical[parent] for parent in adjacency[name]),
        )

    objective = raw_specs.pop("objective", None)
    if objective is None:
        raise IncompatibilityError("A serialized DAG must provide an objective.")

    nodes = tuple(canonical[name] for name in prototypes)
    if "context" in raw_specs:
        raw_specs["context"] = converter.structure(
            raw_specs["context"], MultiStepContext
        )
    return cls(
        nodes=nodes,
        objective=converter.structure(objective, Objective),
        **raw_specs,
    )


_dag_unstructure_hook = cattrs.gen.make_dict_unstructure_fn(
    MultiStepDAG,
    converter,
    allow_partial_leaf_objective=cattrs.gen.override(omit_if_default=True),
    use_latent_state=cattrs.gen.override(omit_if_default=True),
)
converter.register_unstructure_hook(MultiStepDAG, _dag_unstructure_hook)
converter.register_structure_hook(MultiStepDAG, _structure_multistep_dag)


gc.collect()
