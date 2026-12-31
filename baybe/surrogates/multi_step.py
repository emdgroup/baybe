"""Surrogate training with measured outputs as inputs to later steps."""

from __future__ import annotations

import gc
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING, Any

import narwhals.stable.v2 as nw
from attrs import define, field
from attrs.validators import deep_iterable, instance_of, min_len
from typing_extensions import override

from baybe.exceptions import (
    IncompatibleSurrogateError,
    IncompleteMeasurementsError,
)
from baybe.objectives.base import Objective
from baybe.searchspace.core import SearchSpace
from baybe.serialization.mixin import SerialMixin
from baybe.surrogates.base import Surrogate, SurrogateProtocol, _MultiStepFitContext
from baybe.utils.basic import to_tuple
from baybe.utils.dataframe import handle_missing_values
from baybe.utils.validation import validate_name

if TYPE_CHECKING:
    from botorch.models.model import Model
    from narwhals.stable.v2.typing import IntoDataFrame


@define(frozen=True)
class MultiStepNode(SerialMixin):
    """Describe one measured output and the inputs used to model it."""

    output: str = field(validator=(instance_of(str), validate_name))
    """The measurement column produced by this node."""

    surrogate: Surrogate = field(validator=instance_of(Surrogate))
    """The surrogate trained for the output."""

    parameters: tuple[str, ...] = field(
        factory=tuple,
        converter=to_tuple,
        validator=deep_iterable(member_validator=instance_of(str)),
    )
    """The real search-space parameters used as inputs."""

    parent_outputs: tuple[str, ...] = field(
        factory=tuple,
        converter=to_tuple,
        validator=deep_iterable(member_validator=instance_of(str)),
    )
    """Previously measured node outputs used as additional inputs."""

    @surrogate.validator
    def _validate_surrogate(self, _, value: Surrogate) -> None:  # noqa: DOC101, DOC103
        """Validate that the surrogate supports multi-step usage."""
        if not value.supports_multiple_steps:
            raise IncompatibleSurrogateError(
                f"'{type(value).__name__}' does not support multi-step usage."
            )

    @parameters.validator
    def _validate_parameters(  # noqa: DOC101, DOC103
        self, _: Any, value: tuple[str, ...]
    ) -> None:
        """Validate parameter inputs.

        Raises:
            ValueError: If parameters are duplicated or include the node output.
        """
        if len(set(value)) != len(value):
            raise ValueError(f"Node {self.output!r} has duplicate parameters.")
        if self.output in value:
            raise ValueError(
                f"Node {self.output!r} cannot use its own output as an input."
            )

    @parent_outputs.validator
    def _validate_parent_outputs(  # noqa: DOC101, DOC103
        self, _: Any, value: tuple[str, ...]
    ) -> None:
        """Validate parent-output inputs.

        Raises:
            ValueError: If the node has no inputs, parent outputs are duplicated,
                an input reuses the node output, or an input is listed in both input
                fields.
        """
        if not self.parameters and not value:
            raise ValueError(
                f"Node {self.output!r} requires at least one parameter or parent "
                "output."
            )
        if len(set(value)) != len(value):
            raise ValueError(f"Node {self.output!r} has duplicate parent outputs.")
        if self.output in value:
            raise ValueError(
                f"Node {self.output!r} cannot use its own output as an input."
            )
        if set(self.parameters) & set(value):
            raise ValueError(
                f"Node {self.output!r} cannot use a column as both a parameter and a "
                "parent output."
            )


@define
class MultiStepSurrogate(SerialMixin, SurrogateProtocol):
    """Fit a sequence of surrogate nodes using measured parent outputs."""

    nodes: tuple[MultiStepNode, ...] = field(
        converter=to_tuple,
        validator=deep_iterable(
            member_validator=instance_of(MultiStepNode),
            iterable_validator=min_len(1),
        ),
    )
    """The nodes, in any order."""

    _searchspace: SearchSpace | None = field(init=False, default=None, eq=False)
    """The full search space used to lay out the BoTorch model inputs."""

    _objective: Objective | None = field(init=False, default=None, eq=False)
    """The objective associated with the fitted network."""

    @nodes.validator
    def _validate_nodes(  # noqa: DOC101, DOC103
        self, _, nodes: tuple[MultiStepNode, ...]
    ) -> None:
        """Validate output names, dependencies, and surrogate ownership."""
        outputs: set[str] = set()
        surrogates: set[int] = set()
        for node in nodes:
            if node.output in outputs:
                raise ValueError(f"Output {node.output!r} is modeled more than once.")
            if id(node.surrogate) in surrogates:
                raise ValueError(
                    "Each multi-step node must use a distinct surrogate instance."
                )
            outputs.add(node.output)
            surrogates.add(id(node.surrogate))

        for node in nodes:
            if unknown := set(node.parent_outputs) - outputs:
                raise ValueError(
                    f"Node {node.output!r} has unknown parent outputs: "
                    f"{sorted(unknown)}."
                )
        try:
            TopologicalSorter(
                {node.output: node.parent_outputs for node in nodes}
            ).prepare()
        except CycleError as ex:
            raise ValueError(
                f"Multi-step node dependencies contain a cycle: {ex.args[1]}."
            ) from ex

    @property
    def topological_nodes(self) -> tuple[MultiStepNode, ...]:
        """The nodes ordered so that parents precede their children."""
        nodes = {node.output: node for node in self.nodes}
        sorter = TopologicalSorter(
            {node.output: node.parent_outputs for node in self.nodes}
        )
        return tuple(nodes[name] for name in sorter.static_order())

    @override
    @property
    def supports_partial_measurements(self) -> bool:
        return True

    def _make_fit_contexts(
        self,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: IntoDataFrame,
    ) -> tuple[_MultiStepFitContext, ...]:
        """Prepare and validate every node before fitting any of them.

        Args:
            searchspace: The full search space.
            objective: The objective associated with the measurements.
            measurements: The experimental measurements.

        Raises:
            ValueError: If a required parameter or measurement column is missing.
            IncompleteMeasurementsError: If a node has no complete training rows.

        Returns:
            The validated contexts in topological order.
        """
        nodes = self.topological_nodes
        parameters = {
            node.output: searchspace.get_parameters_by_name(node.parameters)
            for node in nodes
        }
        measurements_nw = nw.from_native(measurements, eager_only=True)
        target_sources = objective._model_quantities_to_target_names
        contexts = []
        for node in nodes:
            node_searchspace = (
                SearchSpace.from_product(parameters[node.output])
                if parameters[node.output]
                else None
            )
            if node_searchspace is not None:
                node.surrogate._validate_searchspace(node_searchspace)
            output_columns = target_sources.get(node.output, [node.output])
            required_columns = list(
                dict.fromkeys((*node.parameters, *node.parent_outputs, *output_columns))
            )
            if unknown := set(required_columns) - set(measurements_nw.columns):
                raise ValueError(
                    f"Node {node.output!r} references unknown measurement columns: "
                    f"{sorted(unknown)}."
                )
            required_data = measurements_nw.select(required_columns)
            training_data = nw.from_native(
                handle_missing_values(
                    required_data.to_native(), required_columns, drop=True
                ),
                eager_only=True,
            )
            if training_data.is_empty():
                raise IncompleteMeasurementsError(
                    f"No complete measurements are available for node {node.output!r}."
                )

            context = _MultiStepFitContext(
                node, node_searchspace, objective, training_data
            )
            node.surrogate._make_training_data(
                node_searchspace, objective, training_data, node
            )
            contexts.append(context)
        return tuple(contexts)

    def _validate_searchspace(self, searchspace: SearchSpace) -> None:
        """Validate the nodes against the search space used for fitting.

        Args:
            searchspace: The full search space used to fit the nodes.

        Raises:
            ValueError: If a node output conflicts with a parameter.
            IncompatibleSurrogateError: If a GP node has unsupported multi-step inputs.
        """
        from baybe.surrogates.gaussian_process.core import GaussianProcessSurrogate

        parameter_names = set(searchspace.parameter_names)
        for node in self.nodes:
            if node.output in parameter_names:
                raise ValueError(
                    f"Node output {node.output!r} conflicts with a search-space "
                    "parameter name."
                )
            if isinstance(node.surrogate, GaussianProcessSurrogate):
                if (
                    node.parent_outputs
                    and (task := searchspace._task_parameter) is not None
                    and task.name in node.parameters
                ):
                    raise IncompatibleSurrogateError(
                        "GP multi-step nodes with parent outputs do not support "
                        "task parameters."
                    )
                if not node.parameters and (
                    node.surrogate.symmetries
                    or any(
                        component is not None
                        for component in (
                            node.surrogate.kernel_factory,
                            node.surrogate.mean_factory,
                            node.surrogate.likelihood_factory,
                            node.surrogate.fit_criterion_factory,
                        )
                    )
                ):
                    raise IncompatibleSurrogateError(
                        f"GP node {node.output!r} has no search-space parameters; "
                        "configured GP components or symmetries cannot be applied "
                        "to parent-only inputs."
                    )

    @override
    def fit(  # noqa: DOC502
        self,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: IntoDataFrame,
    ) -> None:
        """Fit each node from measured inputs and outputs.

        Args:
            searchspace: The real search space for experiment parameters.
            objective: The real objective. Only modeled objective outputs are
                pre-transformed; intermediate outputs remain on their measured scale.
            measurements: The experimental data containing node outputs.

        Raises:
            IncompleteMeasurementsError: If a node has no complete training rows.
            IncompatibleSurrogateError: If a surrogate does not support the configured
                multi-step inputs.
            ValueError: If a node references an unknown parameter or measurement, or
                uses unsupported transfer learning or contains non-finite parent
                measurements.
        """
        self._validate_searchspace(searchspace)
        contexts = self._make_fit_contexts(searchspace, objective, measurements)

        objective_changed = self._objective != objective
        self._searchspace = None
        self._objective = None
        for context in contexts:
            if objective_changed:
                # GP component factories may depend on the objective.
                context.node.surrogate._measurements_hash = None
            context.node.surrogate._fit_multi_step(context)
        self._searchspace = searchspace
        self._objective = objective

    @override
    def to_botorch(self) -> Model:
        """Create a BoTorch model that samples through the node graph.

        Its input is the full search-space computational representation. Its outputs
        are the modeled objective quantities in objective order.

        Returns:
            A BoTorch model that propagates samples through the nodes.
        """
        from baybe.surrogates._adapter import MultiStepAdapterModel

        return MultiStepAdapterModel(self)


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
