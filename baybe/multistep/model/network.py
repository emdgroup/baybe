"""The network model core: fitted node models composed by sampling.

An optional DAG-wide feasibility classifier can score complete configurations.

The BoTorch model base is added on first use in
:mod:`baybe.multistep.model` so that importing this module stays light.
"""

from __future__ import annotations

import gc
import math
from collections.abc import Mapping
from functools import cached_property
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from attrs import define, evolve, field, setters
from attrs.validators import ge, instance_of
from typing_extensions import override

from baybe.exceptions import IncompatibilityError, ModelNotTrainedError
from baybe.recommenders.pure.experimental_feasibility import (
    InfeasibleMeasurementMode,
)
from baybe.searchspace.core import SearchSpace
from baybe.surrogates.base import Surrogate, SurrogateProtocol
from baybe.targets.base import Target
from baybe.targets.binary import BinaryTarget
from baybe.targets.numerical import NumericalTarget

from .._columns import (
    EXPERIMENT_GROUP,
    EXPERIMENT_ID,
    FEASIBILITY_LABEL,
    MEASUREMENT_ID,
)
from ..dag import MultiStepContext, MultiStepDAG, MultiStepLoopComponent, MultiStepNode
from ..data import (
    _combine_feasibility_labels,
    _extract_feasibility_values,
    _get_node,
    _make_local_fit_context,
    _validate_finite_input,
    _validate_node_inputs,
)
from ..latent import (
    _latent_columns_for_node,
    _LatentStateModel,
    _prepare_latent_node_frames,
)
from ..layout import (
    _ConfigurationSpace,
    _fit_layout_surrogate,
    _FitInputContext,
    _validate_layout_surrogate,
)
from .fitting import (
    _condition_node_model,
    _conditioned_output_names,
    _interval_probability,
    _make_complete_row_node_frames,
    _make_feasibility_searchspace,
    _make_grouped_folds,
    _make_local_surrogate,
    _make_node_model,
    _make_regression_training_frames,
    _MultiStepGPClassifier,
    _output_probability_features,
    _predicted_mean_auxiliary_used_in_oof,
    _predicted_mean_template_used,
    _validate_network_fit_context,
    validate_network_measurements,
)
from .paths import (
    _derive_seed,
    _draw_network_paths,
    _get_node_sampler,
    _make_network_posterior,
    _make_terminal_path_value,
    _NetworkSamplingCache,
)

if TYPE_CHECKING:
    from botorch.models.model import Model
    from botorch.models.model import Model as _ModelBase
    from botorch.posteriors.posterior import Posterior
    from botorch.posteriors.posterior import Posterior as _PosteriorBase
    from torch import Tensor

    from baybe.objectives.base import Objective

    from ..data import _PendingAction
else:
    _ModelBase = object
    _PosteriorBase = object


def _make_node_fit_context(
    context: MultiStepContext,
    node: MultiStepNode,
    frame: pd.DataFrame,
    latent_columns: tuple[str, ...],
) -> _FitInputContext:
    """Create a local fit context while keeping legacy three-argument overrides."""
    if latent_columns:
        return _make_local_fit_context(
            context, node, frame, latent_columns=latent_columns
        )
    return _make_local_fit_context(context, node, frame)


def _make_loop_component_node(
    block_node: MultiStepNode,
    component: MultiStepLoopComponent,
) -> MultiStepNode:
    """Create a local fit-node view for a loop component's feature layout."""
    parents = tuple(
        MultiStepNode(
            name=f"__loop_input_{index}_{block_node.name}_{component.name}",
            output=output,
        )
        for index, output in enumerate(component.parent_outputs)
    )
    return MultiStepNode(
        name=f"{block_node.name}::{component.name}",
        output=component.output,
        inputs=component.inputs,
        parents=parents,
        surrogate_model=component.surrogate_model,
        model_feature_columns=component.model_feature_columns,
    )


def _loop_component_input_names(
    component: MultiStepLoopComponent,
) -> tuple[str, ...]:
    """Return the experimental columns consumed by one loop component."""
    return (
        *tuple(parameter.name for parameter in component.inputs),
        *component.parent_outputs,
    )


@define(eq=False, repr=False, slots=False, on_setattr=setters.NO_OP)
class _MultiStepModelBase(_ModelBase):
    """Shared implementation of the multi-step network model.

    The model owns one fitted node model per DAG node and composes them by
    forward sampling. Outputs declared by the same node are fitted independently
    and kept in one model-list when needed. Descendants see the sampled outputs of
    their parents, so the resulting posterior reflects the full network
    propagation rather than independent per-node predictions. Node models are
    fitted from per-node training frames or from a complete measurement frame,
    and fitted state is published atomically. A later stock :meth:`fit` call always
    consumes its supplied complete measurements, regardless of how the current
    models were fitted.

    The model implements
    :class:`~baybe.surrogates.base.SurrogateProtocol`, so the stock recommenders
    consume its output posterior like any other surrogate. Feasibility remains a
    separate channel for acquisition constraints and hypothetical observations.
    Complete-configuration acquisition can additionally use a classifier trained
    on the joint success label of complete DAG entries.

    The public :class:`MultiStepModel` adds the BoTorch
    :class:`~botorch.models.model.Model` base only when the model is first
    requested, so importing this module does not load Torch or BoTorch.
    """

    dag: MultiStepDAG = field(validator=instance_of(MultiStepDAG))
    """The DAG topology."""

    num_network_samples: int = field(default=512, validator=ge(1))
    """Number of paths used to estimate posterior moments.

    Acquisition samplers control their own number of complete network draws.
    """

    sampling_seed: int = field(default=0, validator=ge(0))
    """Base seed for the deterministic network draws."""

    _node_models: dict[str, Model] = field(init=False, factory=dict, eq=False)
    """Mapping from node name to a fitted model exposing that node's outputs.

    Single-output models remain unwrapped; multi-output nodes use a model-list
    container in the declared output order. Each model operates on the node's local
    computational representation.
    """

    _loop_component_models: dict[tuple[str, str], Model] = field(
        init=False, factory=dict, eq=False
    )
    """Joint fitted models keyed by enclosing loop node and component name."""

    _has_fixed_path_models: bool = field(init=False, default=False, eq=False)
    """Whether temporary node models already represent fixed posterior paths."""

    _node_surrogates: dict[str, dict[str, SurrogateProtocol]] = field(
        init=False, factory=dict, eq=False
    )
    """Mapping from node and output names to fitted output surrogates.

    The retained surrogates cache their fit context, so refitting unchanged node
    data is a no-op. They are bound to the node configurations of the DAG the
    model was created with.
    """

    _feasibility_models: dict[str, _MultiStepGPClassifier] = field(
        init=False, factory=dict, eq=False
    )
    """Joint node-success classifiers with their local feature spaces."""

    _feasibility_feature_names: dict[str, dict[str, str]] = field(
        init=False, factory=dict, eq=False
    )
    """Output-probability feature names published with each classifier."""

    _dag_feasibility_model: _MultiStepGPClassifier | None = field(
        init=False, default=None, eq=False
    )
    """Classifier predicting joint feasibility from a complete DAG configuration."""

    _latent_model: _LatentStateModel | None = field(init=False, default=None, eq=False)
    """Frozen hidden-state sidecar for latent-enabled chain DAGs."""

    _node_names: tuple[str, ...] = field(init=False)
    """The node names in topological order."""

    def __attrs_post_init__(self) -> None:
        """Initialize the module state and the empty node-model registry."""
        import torch

        super().__init__()

        self._node_names = self.dag.topological_order
        self._node_modules = torch.nn.ModuleList()
        self._feasibility_modules = torch.nn.ModuleList()
        self._loop_component_models = {}

    @classmethod
    def from_node_models(
        cls,
        dag: MultiStepDAG,
        node_models: Mapping[str, Model],
        *,
        num_network_samples: int = 512,
        sampling_seed: int = 0,
    ) -> MultiStepModel:
        """Create a model from already fitted node models.

        This is the advanced entry point for node models that were fitted
        outside the multi-step layer. Each model must expose the outputs of its node
        in the node's declared order. No fitting is performed, and the provided
        models are used until a subsequent fit replaces them.

        Args:
            dag: The DAG topology.
            node_models: Mapping covering every DAG node.
            num_network_samples: Number of network paths used for posterior moments.
            sampling_seed: Base seed for the deterministic network draws.

        Returns:
            The model publishing the provided node models.

        Raises:
            IncompatibilityError: If a DAG node has no model, a model belongs to an
                unknown node, or a model's output count does not match its node.
        """
        model = cls(
            dag=dag,
            num_network_samples=num_network_samples,
            sampling_seed=sampling_seed,
        )
        if dag.use_latent_state:
            raise IncompatibilityError(
                "Latent-enabled DAGs require the multi-step fitting API so that the "
                "sidecar can be fitted and frozen."
            )
        if any(node.loop_block is not None for node in dag.nodes):
            raise IncompatibilityError(
                "Loop blocks require component-specific fitted models; use the "
                "multi-step fitting API instead of 'from_node_models'."
            )
        missing = set(dag.topological_order) - set(node_models)
        if missing:
            raise IncompatibilityError(
                f"Missing fitted models for nodes: {sorted(missing)}."
            )
        model._publish(node_models, {})
        return model

    def _publish(
        self,
        node_models: Mapping[str, Model],
        node_surrogates: Mapping[str, Mapping[str, SurrogateProtocol]],
        *,
        feasibility_models: Mapping[str, _MultiStepGPClassifier] | None = None,
        feasibility_feature_names: Mapping[str, Mapping[str, str]] | None = None,
        dag_feasibility_model: _MultiStepGPClassifier | None = None,
        latent_model: _LatentStateModel | None = None,
    ) -> None:
        """Publish a new fitted-model context atomically.

        This is the single mutation point of any successful fit path. Partially
        fitted models are permitted; completeness is checked when a posterior is
        requested.

        Args:
            node_models: The fitted node models to publish.
            node_surrogates: The fitted surrogates the node models were derived
                from. Node models fitted outside the multi-step layer have no
                corresponding surrogate.
            feasibility_models: Joint node-success classifiers to publish.
            feasibility_feature_names: Output-probability feature layout for each
                fitted classifier.
            dag_feasibility_model: Optional classifier for the global success event.
            latent_model: Optional frozen hidden-state sidecar for the DAG.

        Raises:
            IncompatibilityError: If a model or surrogate belongs to an unknown
                node, a model has the wrong output count, or surrogate mappings do
                not cover the node's outputs exactly.
        """
        feasibility_models = {} if feasibility_models is None else feasibility_models
        feasibility_feature_names = (
            {} if feasibility_feature_names is None else feasibility_feature_names
        )
        unknown = set(feasibility_models) - {
            node.name for node in self.dag.nodes if node.feasibility_conditions
        }
        if unknown:
            raise IncompatibilityError(
                f"Feasibility models provided for unconfigured nodes: "
                f"{sorted(unknown)}."
            )
        if set(feasibility_feature_names) != set(feasibility_models):
            raise IncompatibilityError(
                "Every fitted feasibility classifier must be published with exactly "
                "one output-probability feature layout."
            )
        if not all(
            isinstance(model, _MultiStepGPClassifier)
            for model in feasibility_models.values()
        ):
            raise IncompatibilityError("Feasibility models must be native surrogates.")
        if dag_feasibility_model is not None and not isinstance(
            dag_feasibility_model, _MultiStepGPClassifier
        ):
            raise IncompatibilityError(
                "The DAG feasibility model must be a native surrogate."
            )
        if dag_feasibility_model is not None and not any(
            node.feasibility_conditions for node in self.dag.nodes
        ):
            raise IncompatibilityError(
                "A DAG feasibility model requires at least one configured node "
                "condition."
            )
        unknown = set(node_models) - set(self._node_names)
        if unknown:
            raise IncompatibilityError(
                f"Fitted models provided for unknown nodes: {sorted(unknown)}."
            )
        unknown = set(node_surrogates) - set(self._node_names)
        if unknown:
            raise IncompatibilityError(
                f"Fitted surrogates provided for unknown nodes: {sorted(unknown)}."
            )
        loop_nodes = {
            node.name for node in self.dag.nodes if node.loop_block is not None
        }
        models_for_loops = set(node_models) & loop_nodes
        if models_for_loops:
            raise IncompatibilityError(
                "Loop blocks must be published as component models, not as one model "
                f"per block: {sorted(models_for_loops)}."
            )

        wrong_output_count = [
            name
            for name, model in node_models.items()
            if model.num_outputs != len(self.dag.node_by_name[name].output_names)
        ]
        if wrong_output_count:
            raise IncompatibilityError(
                "Fitted node models must produce exactly the declared outputs; "
                f"models for nodes {sorted(wrong_output_count)} have incompatible "
                "output counts."
            )
        for name, surrogates in node_surrogates.items():
            if name not in node_models and name not in loop_nodes:
                raise IncompatibilityError(
                    f"Fitted surrogates were provided for node '{name}' without a "
                    "fitted model."
                )
            expected_outputs = set(self.dag.node_by_name[name].output_names)
            actual_outputs = set(surrogates)
            if actual_outputs != expected_outputs and name not in loop_nodes:
                raise IncompatibilityError(
                    f"Fitted surrogate outputs for node '{name}' must be "
                    f"{sorted(expected_outputs)}, got {sorted(actual_outputs)}."
                )
            if not actual_outputs <= expected_outputs:
                raise IncompatibilityError(
                    f"Fitted surrogate outputs for node '{name}' must be a subset of "
                    f"{sorted(expected_outputs)}, got {sorted(actual_outputs)}."
                )

        loop_component_models: dict[tuple[str, str], Model] = {}
        for node in self.dag.nodes:
            if node.loop_block is None:
                continue
            surrogates = node_surrogates.get(node.name, {})
            for component in node.loop_block.components:
                if not set(component.output_names) <= set(surrogates):
                    continue
                loop_component_models[(node.name, component.name)] = _make_node_model(
                    tuple(
                        surrogates[output_name].to_botorch()
                        for output_name in component.output_names
                    )
                )

        import torch

        node_modules = torch.nn.ModuleList(
            [node_models[name] for name in self._node_names if name in node_models]
            + list(loop_component_models.values())
        )
        feasibility_modules_list = [
            cast(Surrogate, feasibility_models[name]).to_botorch()
            for name in self._node_names
            if name in feasibility_models
            and feasibility_models[name]._model is not None
        ]
        if (
            dag_feasibility_model is not None
            and dag_feasibility_model._model is not None
        ):
            feasibility_modules_list.append(
                cast(Surrogate, dag_feasibility_model).to_botorch()
            )
        feasibility_modules = torch.nn.ModuleList(feasibility_modules_list)

        self._node_models = dict(node_models)
        self._loop_component_models = loop_component_models
        self._latent_model = latent_model
        self._has_fixed_path_models = False
        self._node_surrogates = {
            name: dict(surrogates) for name, surrogates in node_surrogates.items()
        }
        self._node_modules = node_modules
        self._feasibility_models = dict(feasibility_models)
        self._feasibility_feature_names = {
            name: dict(feature_names)
            for name, feature_names in feasibility_feature_names.items()
        }
        self._dag_feasibility_model = dag_feasibility_model
        self._feasibility_modules = feasibility_modules

    @override
    @property
    def num_outputs(self) -> int:
        """The number of outputs produced by the final nodes."""
        return self.dag.final_output_dim

    @property
    def num_nodes(self) -> int:
        """The number of nodes in the DAG."""
        return len(self._node_names)

    @property
    def fitted_nodes(self) -> tuple[str, ...]:
        """The nodes whose every output has at least one real training value."""
        result = []
        for name in self._node_names:
            node = self.dag.node_by_name[name]
            surrogates = self._node_surrogates.get(name)
            if node.loop_block is not None:
                if any(
                    (name, component.name) not in self._loop_component_models
                    for component in node.loop_block.components
                ):
                    continue
            elif name not in self._node_models:
                continue
            if not surrogates:
                result.append(name)
                continue
            if all(
                (measurements := getattr(surrogate, "_measurements", None)) is not None
                and len(measurements) >= 1
                for surrogate in surrogates.values()
            ):
                result.append(name)
        return tuple(result)

    @property
    def missing_nodes(self) -> tuple[str, ...]:
        """The nodes without any model object required for network prediction."""
        missing: list[str] = []
        for name in self._node_names:
            loop_block = self.dag.node_by_name[name].loop_block
            if loop_block is None:
                if name not in self._node_models:
                    missing.append(name)
            elif any(
                (name, component.name) not in self._loop_component_models
                for component in loop_block.components
            ):
                missing.append(name)
        return tuple(missing)

    @property
    def missing_feasibility_nodes(self) -> tuple[str, ...]:
        """Configured nodes without the models needed for feasibility prediction."""
        return tuple(
            name
            for name in self._node_names
            if self.dag.node_by_name[name].feasibility_conditions
            and not self._has_feasibility_prediction(name)
        )

    def _has_feasibility_prediction(self, node_name: str) -> bool:
        """Check whether a configured node can use its prior or fitted classifier."""
        node = self.dag.node_by_name[node_name]
        if not node.feasibility_conditions:
            return True
        classifier = self._feasibility_models.get(node_name)
        if classifier is None or classifier._model is None:
            return False
        feature_names = self._feasibility_feature_names.get(node_name, {})
        return not feature_names or node_name in self._node_models

    @cached_property
    def _full_comp_rep_index(self) -> dict[str, int]:
        """The indices of the DAG-wide comp-rep columns inside the candidate tensor.

        Returns:
            Mapping from computational-representation column name to its index.
        """
        return {
            column: index
            for index, column in enumerate(
                self.dag._configuration_space.comp_rep_columns
            )
        }

    def _validate_fitted(self) -> None:
        """Validate that every node has a model available for network prediction.

        Raises:
            ModelNotTrainedError: If at least one node has no fitted model.
        """
        missing = self.missing_nodes
        if missing:
            raise ModelNotTrainedError(
                f"The multi-step model must be fitted for all nodes before a "
                f"network posterior can be computed. Missing nodes: "
                f"{sorted(missing)}."
            )

    def fit(  # noqa: DOC502
        self,
        searchspace: SearchSpace | None,
        objective: Objective,
        measurements: pd.DataFrame,
    ) -> None:
        """Fit the node models on complete DAG measurement rows.

        This is the stock-BayBE entry point. The supplied complete-row data always
        replaces the previous fitted context, including one produced by
        :meth:`fit_node_data`; it is never silently ignored.

        Args:
            searchspace: The DAG-wide search space.
            objective: The objective assembled from the final node targets.
            measurements: Complete DAG evaluations in experimental
                representation.

        Raises:
            IncompatibilityError: If the data contract, search space, or objective
                context is incompatible with the DAG.
            ModelNotTrainedError: If a node has no training rows.
        """
        searchspace = _validate_network_fit_context(self.dag, searchspace, objective)
        validate_network_measurements(self.dag, searchspace, objective, measurements)

        node_frames = _make_complete_row_node_frames(self.dag, measurements)
        measurement_ids = list(range(len(measurements)))
        experiment_ids = (
            measurements[EXPERIMENT_ID].tolist()
            if EXPERIMENT_ID in measurements
            else [None] * len(measurements)
        )
        feasibility_frames: dict[str, pd.DataFrame] = {}
        for node in self.dag.nodes:
            if not node.feasibility_conditions:
                continue
            auxiliary = tuple(
                dict.fromkeys(
                    condition.column
                    for condition in node.feasibility_conditions
                    if condition.column not in node.output_names
                )
            )
            raw = node_frames[node.name].copy()
            for column in auxiliary:
                raw[column] = measurements[column] if column in measurements else pd.NA
            labels = _extract_feasibility_values(node, raw)
            frame = raw.copy()
            frame[FEASIBILITY_LABEL] = labels
            groups = []
            for measurement_id, experiment_id in zip(measurement_ids, experiment_ids):
                try:
                    missing_experiment = bool(pd.isna(experiment_id))
                except (TypeError, ValueError):
                    missing_experiment = False
                groups.append(
                    ("measurement", measurement_id)
                    if missing_experiment
                    else ("experiment", experiment_id)
                )
            frame[MEASUREMENT_ID] = measurement_ids
            frame[EXPERIMENT_ID] = experiment_ids
            frame[EXPERIMENT_GROUP] = groups
            feasibility_frames[node.name] = frame

        dag_feasibility_frame = None
        if feasibility_frames:
            node_labels = [
                frame[FEASIBILITY_LABEL].tolist()
                for frame in feasibility_frames.values()
            ]
            global_labels = [
                _combine_feasibility_labels(labels) for labels in zip(*node_labels)
            ]
            dag_feasibility_frame = measurements[
                list(self.dag._configuration_space.parameter_names)
            ].copy()
            dag_feasibility_frame[FEASIBILITY_LABEL] = global_labels
            dag_feasibility_frame[MEASUREMENT_ID] = list(range(len(measurements)))
            dag_feasibility_frame[EXPERIMENT_ID] = experiment_ids
            groups = []
            for measurement_id, experiment_id in enumerate(experiment_ids):
                try:
                    missing_experiment = bool(pd.isna(experiment_id))
                except (TypeError, ValueError):
                    missing_experiment = False
                groups.append(
                    ("measurement", measurement_id)
                    if missing_experiment
                    else ("experiment", experiment_id)
                )
            dag_feasibility_frame[EXPERIMENT_GROUP] = groups

        self._fit_node_frames(
            node_frames,
            allow_partial=False,
            fed_from_node_data=False,
            feasibility_frames=feasibility_frames,
            dag_feasibility_frame=dag_feasibility_frame,
        )

    def _fit_local_model(
        self,
        node: MultiStepNode,
        frame: pd.DataFrame,
        target: Target,
        template: SurrogateProtocol,
        label: str,
        *,
        fit_searchspace: _FitInputContext | None = None,
    ) -> SurrogateProtocol:
        """Fit a copy of a local model on the node's training frame.

        The node's own parameters and configured history jointly form a local
        synthetic fit search space. Historical outputs are continuous dimensions
        of that local space only. Fitting always operates on a deep copy, leaving
        retained contexts and node templates untouched.

        Args:
            node: The node whose local model is fitted.
            frame: Validated training data in experimental representation.
            target: The target whose objective the model is fitted on.
            template: The unfitted model template or retained fitted model.
            label: The target column of the local model.
            fit_searchspace: A shared local search space for sibling output fits, or
                ``None`` to create the ordinary independent fit space.

        Returns:
            The independently fitted model copy.

        """
        if fit_searchspace is None:
            fit_searchspace = _make_local_fit_context(
                self.dag.context,
                node,
                frame[list(self.dag.context.input_names(node))],
            )
        measurement_columns = tuple(
            dict.fromkeys(
                (
                    *self.dag.context.input_names(node),
                    *fit_searchspace.parameter_names,
                    label,
                )
            )
        )
        measurements = frame[list(measurement_columns)].copy()
        return _make_local_surrogate(
            node,
            fit_searchspace,
            target,
            measurements,
            label,
            template,
        )

    def _fit_cross_fitted_classifier(
        self,
        node: MultiStepNode,
        raw_frame: pd.DataFrame,
        *,
        propagated_inputs: pd.DataFrame | None = None,
        output_model: Model | None = None,
    ) -> tuple[_MultiStepGPClassifier, dict[str, str]]:
        """Fit a joint-success classifier on leakage-free regression features."""
        input_names = self.dag.context.input_names(node)
        known = raw_frame[FEASIBILITY_LABEL].notna().to_numpy()
        if propagated_inputs is None:
            propagated_inputs = pd.DataFrame(columns=list(input_names))
        real_inputs = raw_frame[list(input_names)]
        if real_inputs.empty:
            all_inputs = propagated_inputs[list(input_names)].copy()
        elif propagated_inputs.empty:
            all_inputs = real_inputs.copy()
        else:
            all_inputs = pd.concat(
                [real_inputs, propagated_inputs[list(input_names)]], ignore_index=True
            )
        feature_searchspace, feature_names = _make_feasibility_searchspace(
            self.dag, node, all_inputs
        )
        if not known.any() and propagated_inputs.empty:
            classifier = _MultiStepGPClassifier()
            classifier_target = BinaryTarget(
                FEASIBILITY_LABEL, success_value=True, failure_value=False
            )
            classifier.initialize_prior(
                feature_searchspace, classifier_target.to_objective()
            )
            return classifier, feature_names
        constrained_outputs = tuple(feature_names)
        feature_values = {
            output_name: np.full(len(raw_frame), np.nan, dtype=float)
            for output_name in constrained_outputs
        }
        if constrained_outputs:
            import torch

            from baybe.utils.dataframe import to_tensor

            for train_positions, test_positions in _make_grouped_folds(raw_frame):
                known_test_positions = [
                    position for position in test_positions if known[position]
                ]
                if not known_test_positions:
                    continue
                training_raw = raw_frame.iloc[train_positions].reset_index(drop=True)
                training_views = _make_regression_training_frames(
                    self.dag, node, training_raw
                )
                fold_searchspace = _make_local_fit_context(
                    self.dag.context,
                    node,
                    training_raw[list(input_names)],
                )
                test_inputs = raw_frame.iloc[known_test_positions][list(input_names)]
                for output_name in constrained_outputs:
                    target = self.dag.target_by_output.get(
                        output_name, NumericalTarget(name=output_name)
                    )
                    template = self._node_surrogates.get(node.name, {}).get(
                        output_name, node.surrogate_model
                    )
                    try:
                        with torch.random.fork_rng():
                            torch.manual_seed(0)
                            surrogate = _make_local_surrogate(
                                node,
                                fold_searchspace,
                                target,
                                training_views[output_name],
                                output_name,
                                template,
                            )
                            with torch.no_grad():
                                posterior = surrogate.to_botorch().posterior(
                                    to_tensor(
                                        fold_searchspace.transform(test_inputs)
                                    ).unsqueeze(-2)
                                )
                                probability_values = _interval_probability(
                                    node,
                                    output_name,
                                    posterior,
                                    posterior_index=0,
                                ).reshape(-1)
                    except Exception as ex:
                        raise IncompatibilityError(
                            f"Could not create out-of-fold feasibility features for "
                            f"output '{output_name}' of node '{node.name}' using "
                            f"training fold {train_positions}: {ex}"
                        ) from ex
                    if (
                        probability_values.numel() != len(known_test_positions)
                        or not torch.isfinite(probability_values).all()
                    ):
                        raise IncompatibilityError(
                            f"The out-of-fold model for output '{output_name}' of node "
                            f"'{node.name}' returned invalid probability features."
                        )
                    feature_values[output_name][known_test_positions] = (
                        probability_values.detach().cpu().numpy()
                    )

        known_positions = np.flatnonzero(known)
        classifier_frame = raw_frame.iloc[known_positions][list(input_names)].copy()
        for output_name, feature_name in feature_names.items():
            feature_values_for_output = feature_values[output_name][known_positions]
            if not np.isfinite(feature_values_for_output).all():
                raise IncompatibilityError(
                    f"Out-of-fold features for output '{output_name}' of node "
                    f"'{node.name}' are incomplete."
                )
            classifier_frame[feature_name] = feature_values_for_output
        labels = raw_frame.iloc[known_positions][FEASIBILITY_LABEL].map(bool)
        classifier_frame[FEASIBILITY_LABEL] = labels.to_numpy(dtype=bool)

        if not propagated_inputs.empty:
            synthetic_frame = propagated_inputs[list(input_names)].copy()
            if feature_names:
                if output_model is None:
                    raise IncompatibilityError(
                        f"Node '{node.name}' needs an output model to calculate "
                        "propagated feasibility features."
                    )
                if _latent_columns_for_node(self.dag, node.name):
                    raise IncompatibilityError(
                        "Propagated feasibility features require latent state inputs "
                        f"and are not supported for node '{node.name}'."
                    )
                import torch

                from baybe.utils.dataframe import to_tensor

                local_context = _make_local_fit_context(
                    self.dag.context, node, all_inputs
                )
                inputs_comp = to_tensor(local_context.transform(synthetic_frame))
                with torch.no_grad():
                    probabilities = _output_probability_features(
                        node, output_model, inputs_comp.unsqueeze(-2)
                    )
                for output_name, feature_name in feature_names.items():
                    synthetic_frame[feature_name] = (
                        probabilities[output_name].reshape(-1).detach().cpu().numpy()
                    )
            synthetic_frame[FEASIBILITY_LABEL] = False
            classifier_frame = (
                synthetic_frame
                if classifier_frame.empty
                else pd.concat([classifier_frame, synthetic_frame], ignore_index=True)
            )

        target = BinaryTarget(
            FEASIBILITY_LABEL, success_value=True, failure_value=False
        )
        template = self._feasibility_models.get(node.name, _MultiStepGPClassifier())
        classifier = evolve(template)
        if isinstance(feature_searchspace, _ConfigurationSpace):
            _fit_layout_surrogate(
                classifier, feature_searchspace, target.to_objective(), classifier_frame
            )
        else:
            classifier.fit(feature_searchspace, target.to_objective(), classifier_frame)
        return classifier, feature_names

    def _fit_dag_feasibility_classifier(
        self, frame: pd.DataFrame
    ) -> _MultiStepGPClassifier:
        """Fit one classifier to known whole-DAG feasibility labels.

        The classifier uses the complete configuration parameters as features. Unlike
        local classifiers, it does not require node-output posterior features because
        its training label already represents the joint event across the DAG.

        Args:
            frame: Complete parameter configurations and nullable joint labels.

        Returns:
            The fitted classifier or an unconditioned prior when no labels are known.
        """
        layout = self.dag._configuration_space
        target = BinaryTarget(
            FEASIBILITY_LABEL, success_value=True, failure_value=False
        )
        known = frame[FEASIBILITY_LABEL].notna()
        if not known.any():
            classifier = _MultiStepGPClassifier()
            classifier.initialize_prior(layout, target.to_objective())
            return classifier

        classifier = evolve(self._dag_feasibility_model or _MultiStepGPClassifier())
        classifier_frame = frame.loc[
            known, [*layout.parameter_names, FEASIBILITY_LABEL]
        ].copy()
        _fit_layout_surrogate(
            classifier, layout, target.to_objective(), classifier_frame
        )
        return classifier

    def _validate_dag_feasibility_frame(self, frame: pd.DataFrame) -> None:
        """Validate complete configurations and identities for DAG labels.

        Args:
            frame: The caller-supplied global feasibility training view.

        Raises:
            IncompatibilityError: If columns, labels, identities, or parameter values
                violate the global classifier's input contract.
        """
        if not frame.columns.is_unique:
            raise IncompatibilityError(
                "DAG feasibility training columns must be unique."
            )
        layout = self.dag._configuration_space
        required = {
            *layout.parameter_names,
            FEASIBILITY_LABEL,
            MEASUREMENT_ID,
            EXPERIMENT_ID,
            EXPERIMENT_GROUP,
        }
        missing = required - set(frame.columns)
        if missing:
            raise IncompatibilityError(
                f"DAG feasibility data is missing required columns: {sorted(missing)}."
            )
        if (
            frame[MEASUREMENT_ID].isna().any()
            or frame[MEASUREMENT_ID].duplicated().any()
        ):
            raise IncompatibilityError(
                "DAG feasibility measurement identities must be present and unique."
            )

        experiment_groups: dict[Any, Any] = {}
        for value in frame[FEASIBILITY_LABEL]:
            if pd.isna(value):
                continue
            if not isinstance(value, (bool, np.bool_)):
                raise IncompatibilityError("DAG feasibility labels must be Boolean.")
        for experiment_id, group in zip(frame[EXPERIMENT_ID], frame[EXPERIMENT_GROUP]):
            try:
                hash(group)
            except TypeError as ex:
                raise IncompatibilityError(
                    "DAG experiment-group identities must be hashable."
                ) from ex
            try:
                missing_experiment = bool(pd.isna(experiment_id))
            except (TypeError, ValueError):
                missing_experiment = False
            if missing_experiment:
                continue
            previous = experiment_groups.setdefault(experiment_id, group)
            if previous != group:
                raise IncompatibilityError(
                    f"Measurements sharing experiment identity {experiment_id!r} "
                    "must share one cross-fit group."
                )
        for configuration in frame[list(layout.parameter_names)].to_dict(
            orient="records"
        ):
            layout.validate(cast(dict[str, Any], configuration))

    def _validate_layout_fit(  # noqa: DOC502
        self,
        node_frames: Mapping[str, pd.DataFrame],
        feasibility_frames: Mapping[str, pd.DataFrame],
        *,
        include_training_view_auxiliaries: bool,
    ) -> None:
        """Validate every product-free template before any node starts fitting.

        The check covers the retained or configured output templates and the
        configured ``PREDICTED_MEAN`` auxiliary template actually used by the
        subsequent training-view or out-of-fold fits. Directly fitted nodes use
        every output template; nodes that only contribute out-of-fold features use
        the conditioned outputs that the classifier fits. It never evaluates a
        factory and never touches published state.

        Args:
            node_frames: Views for the nodes whose output models or priors will be
                fitted.
            feasibility_frames: Raw-label frames for configured nodes.
            include_training_view_auxiliaries: Whether the subsequent step materializes
                node training views, so every ``PREDICTED_MEAN`` auxiliary fit counts.
                Direct fits only reach the out-of-fold auxiliary path.

        Raises:
            IncompatibilityError: If a used template or parameter override is not
                verified for the product-free input layout.
        """
        layouts: dict[str, _FitInputContext] = {}
        for node_name, frame in node_frames.items():
            node = self.dag.node_by_name[node_name]
            if node.loop_block is not None:
                retained = self._node_surrogates.get(node_name, {})
                for component in node.loop_block.components:
                    component_node = _make_loop_component_node(node, component)
                    input_names = _loop_component_input_names(component)
                    missing = set(input_names) - set(frame.columns)
                    if missing:
                        raise IncompatibilityError(
                            f"Training data for loop component '{component.name}' of "
                            f"node '{node_name}' is missing columns: "
                            f"{sorted(missing)}."
                        )
                    component_layout = _make_local_fit_context(
                        self.dag.context,
                        component_node,
                        frame[list(input_names)],
                    )
                    for output_name in component.output_names:
                        template = retained.get(output_name, component.surrogate_model)
                        _validate_layout_surrogate(template, component_layout)
                continue
            input_names = self.dag.context.input_names(node)
            latent_columns = _latent_columns_for_node(self.dag, node_name)
            layouts[node_name] = _make_node_fit_context(
                self.dag.context,
                node,
                frame[[*input_names, *latent_columns]],
                latent_columns,
            )
        for node_name, frame in feasibility_frames.items():
            if node_name in layouts:
                continue
            node = self.dag.node_by_name[node_name]
            if not frame[FEASIBILITY_LABEL].notna().any():
                continue
            if not any(
                condition.column in node.output_names
                for condition in node.feasibility_conditions
            ):
                continue
            layouts[node_name] = _make_local_fit_context(
                self.dag.context,
                node,
                frame[list(self.dag.context.input_names(node))],
            )
        for node_name, fit_layout in layouts.items():
            node = self.dag.node_by_name[node_name]
            retained = self._node_surrogates.get(node_name, {})
            output_names = (
                node.output_names
                if node_name in node_frames
                else _conditioned_output_names(node)
            )
            templates: list[tuple[SurrogateProtocol, str]] = [
                (retained.get(output_name, node.surrogate_model), output_name)
                for output_name in output_names
            ]
            seen: set[int] = set()
            for template, label in templates:
                if id(template) in seen:
                    continue
                seen.add(id(template))
                _validate_layout_surrogate(template, fit_layout)
        for node_name, frame in feasibility_frames.items():
            node = self.dag.node_by_name[node_name]
            if (
                node.infeasible_measurement_mode
                is not InfeasibleMeasurementMode.PREDICTED_MEAN
            ):
                continue
            if include_training_view_auxiliaries:
                used = _predicted_mean_template_used(node, frame)
            else:
                used = _predicted_mean_auxiliary_used_in_oof(node, frame)
            if not used:
                continue
            predicted_mean_layout = layouts.get(node_name)
            if predicted_mean_layout is None:
                continue
            template = node.surrogate_model
            _validate_layout_surrogate(template, predicted_mean_layout)

    def _fit_node_frames(
        self,
        node_frames: Mapping[str, pd.DataFrame],
        *,
        allow_partial: bool,
        fed_from_node_data: bool,
        initialize_priors: bool = False,
        feasibility_frames: Mapping[str, pd.DataFrame] | None = None,
        propagated_feasibility_inputs: Mapping[str, pd.DataFrame] | None = None,
        dag_feasibility_frame: pd.DataFrame | None = None,
    ) -> None:
        """Fit the node models and publish the resulting context atomically.

        Args:
            node_frames: Mapping from node name to training data in
                experimental representation.
            allow_partial: If ``True``, nodes without enough training rows are
                left unfitted instead of raising an error.
            fed_from_node_data: Whether the frames are authoritative node data
                rather than a complete-row projection.
            initialize_priors: Whether zero-row GP outputs should receive an unfit
                prior. Outputs with one or more rows use the regular fit.
            feasibility_frames: Explicit raw-label frames for configured nodes.
            propagated_feasibility_inputs: Synthetic local inputs representing
                failed ancestor paths, separate from all real training frames.
            dag_feasibility_frame: Optional complete configurations with nullable
                labels for the joint DAG-success event.

        Raises:
            IncompatibilityError: If a frame is missing columns, or raw feasibility
                labels, identities, global configuration values, or out-of-fold data
                contracts are invalid.
            ModelNotTrainedError: If a node has no training rows and
                ``allow_partial`` is ``False``.
        """
        unknown = set(node_frames) - set(self._node_names)
        if unknown:
            raise IncompatibilityError(
                f"Training data provided for unknown nodes: {sorted(unknown)}."
            )

        configured = {
            node.name for node in self.dag.nodes if node.feasibility_conditions
        }
        propagated_feasibility_inputs = (
            {}
            if propagated_feasibility_inputs is None
            else propagated_feasibility_inputs
        )
        if set(propagated_feasibility_inputs) - configured:
            raise IncompatibilityError(
                "Propagated feasibility inputs require configured node classifiers."
            )
        feasibility_frames = {} if feasibility_frames is None else feasibility_frames
        if set(feasibility_frames) != configured:
            raise IncompatibilityError(
                "Provide explicit feasibility_frames for exactly the configured nodes "
                f"{sorted(configured)}, including empty frames."
            )
        normalized_feasibility_frames: dict[str, pd.DataFrame] = {}
        for node_name, frame in feasibility_frames.items():
            node = self.dag.node_by_name[node_name]
            raw_frame = frame.copy()
            for condition in node.feasibility_conditions:
                if (
                    condition.column not in node.output_names
                    and condition.column not in raw_frame
                ):
                    raw_frame[condition.column] = pd.NA
            normalized_feasibility_frames[node_name] = raw_frame
        feasibility_frames = normalized_feasibility_frames
        if dag_feasibility_frame is not None:
            dag_feasibility_frame = dag_feasibility_frame.copy()
            if configured:
                self._validate_dag_feasibility_frame(dag_feasibility_frame)
            elif not dag_feasibility_frame.empty:
                raise IncompatibilityError(
                    "DAG feasibility data requires at least one configured node "
                    "classifier."
                )
            else:
                dag_feasibility_frame = None
        missing_nodes = set(self._node_names) - set(node_frames)
        if missing_nodes and not allow_partial:
            raise ModelNotTrainedError(
                "No output training data was provided for nodes "
                f"{sorted(missing_nodes)}."
            )

        latent_model: _LatentStateModel | None = None
        if self.dag.use_latent_state:
            node_frames, latent_model = _prepare_latent_node_frames(
                self.dag, node_frames
            )

        new_models: dict[str, Model] = {}
        new_surrogates: dict[str, dict[str, SurrogateProtocol]] = {}
        new_feasibility: dict[str, _MultiStepGPClassifier] = {}
        new_feasibility_feature_names: dict[str, dict[str, str]] = {}
        new_dag_feasibility: _MultiStepGPClassifier | None = None
        output_frames: dict[str, dict[str, pd.DataFrame]] = {}
        fit_searchspaces: dict[str, _FitInputContext] = {}
        loop_component_nodes: dict[tuple[str, str], MultiStepNode] = {}
        loop_fit_searchspaces: dict[tuple[str, str], _FitInputContext] = {}

        for node_name, frame in (*node_frames.items(), *feasibility_frames.items()):
            node = self.dag.node_by_name[node_name]
            if not frame.columns.is_unique:
                raise IncompatibilityError(
                    f"Training columns for node '{node_name}' must be unique."
                )
            input_names = self.dag.context.input_names(node)
            missing_inputs = set(input_names) - set(frame.columns)
            if missing_inputs:
                raise IncompatibilityError(
                    f"Training data for node '{node_name}' is missing columns: "
                    f"{sorted(missing_inputs)}."
                )
            _validate_node_inputs(
                node,
                frame[list(input_names)],
                numerical_measurements_must_be_within_tolerance=not fed_from_node_data,
                context=self.dag.context,
            )
            if node.loop_block is not None:
                internal_outputs = set(node.loop_block.output_names)
                for component in node.loop_block.components:
                    for output_name in component.parent_outputs:
                        if output_name not in internal_outputs:
                            continue
                        if output_name not in frame:
                            raise IncompatibilityError(
                                f"Training data for loop node '{node_name}' is missing "
                                f"internal state column '{output_name}'."
                            )
                        for value in frame[output_name]:
                            _validate_finite_input(output_name, value, node_name)
        for node_name, frame in propagated_feasibility_inputs.items():
            node = self.dag.node_by_name[node_name]
            input_names = self.dag.context.input_names(node)
            if not frame.columns.is_unique or set(frame.columns) != set(input_names):
                raise IncompatibilityError(
                    f"Propagated inputs for node '{node_name}' must contain exactly "
                    f"the local input columns {list(input_names)}."
                )
            _validate_node_inputs(
                node,
                frame[list(input_names)],
                numerical_measurements_must_be_within_tolerance=False,
                context=self.dag.context,
            )
        for node_name, frame in feasibility_frames.items():
            node = self.dag.node_by_name[node_name]
            required = {
                *self.dag.context.input_names(node),
                *node.output_names,
                *(
                    condition.column
                    for condition in node.feasibility_conditions
                    if condition.column not in node.output_names
                ),
                FEASIBILITY_LABEL,
                MEASUREMENT_ID,
                EXPERIMENT_ID,
                EXPERIMENT_GROUP,
            }
            missing = required - set(frame.columns)
            if missing:
                raise IncompatibilityError(
                    f"Raw feasibility data for node '{node_name}' is missing columns: "
                    f"{sorted(missing)}. Fold-safe fitting requires raw labels and "
                    "outputs, plus stable measurement/group identities."
                )
            if (
                frame[MEASUREMENT_ID].isna().any()
                or frame[MEASUREMENT_ID].duplicated().any()
            ):
                raise IncompatibilityError(
                    f"Measurement identities for node '{node_name}' must be present "
                    "and unique."
                )
            for value in frame[FEASIBILITY_LABEL]:
                if pd.isna(value):
                    continue
                if not isinstance(value, (bool, np.bool_)):
                    raise IncompatibilityError(
                        f"Feasibility labels for node '{node_name}' must be Boolean."
                    )
            for identity in frame[EXPERIMENT_GROUP]:
                try:
                    hash(identity)
                except TypeError as ex:
                    raise IncompatibilityError(
                        f"Experiment-group identities for node '{node_name}' must be "
                        "hashable."
                    ) from ex
            derived_labels = _extract_feasibility_values(node, frame)
            for index, (derived, supplied) in enumerate(
                zip(derived_labels, frame[FEASIBILITY_LABEL])
            ):
                derived_missing = pd.isna(derived)
                supplied_missing = pd.isna(supplied)
                if derived_missing != supplied_missing or (
                    not derived_missing and bool(derived) != bool(supplied)
                ):
                    raise IncompatibilityError(
                        f"The feasibility label at row {index} for node '{node_name}' "
                        "does not match its raw condition values."
                    )
            for output_name in node.output_names:
                for value in frame[output_name].dropna():
                    _validate_finite_input(output_name, value, node_name)
            experiment_groups: dict[Any, Any] = {}
            for experiment_id, group in zip(
                frame[EXPERIMENT_ID], frame[EXPERIMENT_GROUP]
            ):
                try:
                    missing_experiment = bool(pd.isna(experiment_id))
                except (TypeError, ValueError):
                    missing_experiment = False
                if missing_experiment:
                    continue
                previous = experiment_groups.setdefault(experiment_id, group)
                if previous != group:
                    raise IncompatibilityError(
                        f"Measurements sharing experiment identity {experiment_id!r} "
                        f"for node '{node_name}' must share one cross-fit group."
                    )
        for node_name, frame in node_frames.items():
            node = self.dag.node_by_name[node_name]
            missing_outputs = set(node.output_names) - set(frame.columns)
            if missing_outputs:
                raise IncompatibilityError(
                    f"Training data for node '{node_name}' is missing output columns: "
                    f"{sorted(missing_outputs)}."
                )
            per_output_frames: dict[str, pd.DataFrame] = {}
            too_few_outputs: list[tuple[str, int]] = []
            for output_name in node.output_names:
                if node.loop_block is None:
                    input_names = self.dag.context.input_names(node)
                else:
                    component = node.loop_block.component_by_output[output_name]
                    input_names = _loop_component_input_names(component)
                    missing_inputs = set(input_names) - set(frame.columns)
                    if missing_inputs:
                        raise IncompatibilityError(
                            f"Training data for loop component '{component.name}' of "
                            f"node '{node_name}' is missing columns: "
                            f"{sorted(missing_inputs)}."
                        )
                values = frame[output_name]
                present = values.notna()
                if not fed_from_node_data and not present.all():
                    missing_index = values.index[~present][0]
                    _validate_finite_input(
                        output_name, values.loc[missing_index], node_name
                    )
                for value in values.loc[present]:
                    _validate_finite_input(output_name, value, node_name)
                n_present = present.sum()
                if n_present < 1:
                    too_few_outputs.append((output_name, n_present))
                latent_columns = _latent_columns_for_node(self.dag, node_name)
                columns = list(
                    dict.fromkeys((*input_names, *latent_columns, output_name))
                )
                per_output_frames[output_name] = frame.loc[present, columns].copy()
            if too_few_outputs and not allow_partial:
                output_name, count = too_few_outputs[0]
                raise ModelNotTrainedError(
                    f"Node '{node_name}' requires at least one training row for "
                    f"output '{output_name}', got {count}."
                )
            if too_few_outputs and not initialize_priors:
                continue
            output_frames[node_name] = per_output_frames
            if node.loop_block is None:
                input_names = self.dag.context.input_names(node)
                latent_columns = _latent_columns_for_node(self.dag, node_name)
                fit_searchspaces[node_name] = _make_node_fit_context(
                    self.dag.context,
                    node,
                    frame[[*input_names, *latent_columns]],
                    latent_columns,
                )
            else:
                for component in node.loop_block.components:
                    component_node = _make_loop_component_node(node, component)
                    input_names = _loop_component_input_names(component)
                    loop_component_nodes[(node_name, component.name)] = component_node
                    loop_fit_searchspaces[(node_name, component.name)] = (
                        _make_local_fit_context(
                            self.dag.context,
                            component_node,
                            frame[list(input_names)],
                        )
                    )
        layout_fit_nodes = set(fit_searchspaces) | {
            node_name for node_name, _ in loop_fit_searchspaces
        }
        self._validate_layout_fit(
            {node_name: node_frames[node_name] for node_name in layout_fit_nodes},
            feasibility_frames,
            include_training_view_auxiliaries=False,
        )
        for node_name in self._node_names:
            node = self.dag.node_by_name[node_name]

            if node_name not in node_frames or node_name not in fit_searchspaces:
                if node.loop_block is None or node_name not in output_frames:
                    continue

            if node.loop_block is not None:
                fitted_loop_surrogates: dict[str, SurrogateProtocol] = {}
                retained_surrogates = self._node_surrogates.get(node_name, {})
                for component in node.loop_block.components:
                    component_node_for_fit = loop_component_nodes.get(
                        (node_name, component.name)
                    )
                    fit_searchspace = loop_fit_searchspaces.get(
                        (node_name, component.name)
                    )
                    if component_node_for_fit is None or fit_searchspace is None:
                        continue
                    for output_name in component.output_names:
                        target = self.dag.target_by_output.get(
                            output_name, NumericalTarget(name=output_name)
                        )
                        fitted_loop_surrogates[output_name] = self._fit_local_model(
                            component_node_for_fit,
                            output_frames[node_name][output_name],
                            target,
                            retained_surrogates.get(
                                output_name, component.surrogate_model
                            ),
                            output_name,
                            fit_searchspace=fit_searchspace,
                        )
                if fitted_loop_surrogates:
                    new_surrogates[node_name] = fitted_loop_surrogates
                continue

            fitted_surrogates: dict[str, SurrogateProtocol] = {}
            retained_surrogates = self._node_surrogates.get(node_name, {})
            for output_name in node.output_names:
                target = self.dag.target_by_output.get(
                    output_name, NumericalTarget(name=output_name)
                )
                fitted_surrogates[output_name] = self._fit_local_model(
                    node,
                    output_frames[node_name][output_name],
                    target,
                    retained_surrogates.get(output_name, node.surrogate_model),
                    output_name,
                    fit_searchspace=fit_searchspaces[node_name],
                )

            new_surrogates[node_name] = fitted_surrogates
            new_models[node_name] = _make_node_model(
                tuple(
                    fitted_surrogates[name].to_botorch() for name in node.output_names
                )
            )

        for node_name, frame in feasibility_frames.items():
            node = self.dag.node_by_name[node_name]
            classifier, feature_names = self._fit_cross_fitted_classifier(
                node,
                frame,
                propagated_inputs=propagated_feasibility_inputs.get(node_name),
                output_model=new_models.get(node_name),
            )
            new_feasibility[node_name] = classifier
            new_feasibility_feature_names[node_name] = feature_names

        if dag_feasibility_frame is not None:
            new_dag_feasibility = self._fit_dag_feasibility_classifier(
                dag_feasibility_frame
            )

        self._publish(
            new_models,
            new_surrogates,
            feasibility_models=new_feasibility,
            feasibility_feature_names=new_feasibility_feature_names,
            dag_feasibility_model=new_dag_feasibility,
            latent_model=latent_model,
        )

    def _fit_node_data_with_priors(
        self,
        node_frames: Mapping[str, pd.DataFrame],
        feasibility_frames: Mapping[str, pd.DataFrame],
        *,
        propagated_feasibility_inputs: Mapping[str, pd.DataFrame] | None = None,
        dag_feasibility_frame: pd.DataFrame | None = None,
    ) -> None:
        """Fit available outputs and initialize missing output and classifier models.

        Args:
            node_frames: Authoritative local output-training views for every node.
            feasibility_frames: Raw-label frames for exactly the configured nodes.
                One shared classifier per configured node is cross-fitted from the
                raw joint labels and numeric-output posterior features.
            propagated_feasibility_inputs: Synthetic descendant inputs for failed
                ancestor paths, used only by feasibility classifiers.
            dag_feasibility_frame: Optional complete configurations with nullable
                labels for the joint DAG-success event.
        """
        self._fit_node_frames(
            node_frames,
            allow_partial=True,
            fed_from_node_data=True,
            initialize_priors=True,
            feasibility_frames=feasibility_frames,
            propagated_feasibility_inputs=propagated_feasibility_inputs,
            dag_feasibility_frame=dag_feasibility_frame,
        )

    def fit_node_data(  # noqa: DOC502
        self,
        node_frames: Mapping[str, pd.DataFrame],
        *,
        allow_partial: bool = False,
        feasibility_frames: Mapping[str, pd.DataFrame] | None = None,
        dag_feasibility_frame: pd.DataFrame | None = None,
    ) -> None:
        """Fit the node models from pre-filtered per-node training data.

        This is the direct data path used by the multi-step layer, which
        decides how failed or partial evaluations enter the training data.
        Each frame must contain the node's own parameters, configured history
        columns, and every declared output column. NaN output values represent
        missing observations and are excluded from that output's independent fit.
        The provided data is treated as authoritative, so subsequent :meth:`fit`
        calls do not discard partial node observations.

        Every configured node uses one shared joint-success classifier. Its explicit
        raw ``feasibility_frames`` must include the internal joint label, output and
        auxiliary values, stable ``MEASUREMENT_ID`` and ``EXPERIMENT_GROUP`` columns,
        plus ``EXPERIMENT_ID`` (nullable when unavailable). These raw frames must not
        contain globally imputed output values. Numeric-output probability features
        are generated with experiment-grouped out-of-fold regression fits.

        Optionally, ``dag_feasibility_frame`` fits a second classifier from complete
        DAG configurations and one nullable label for joint success across all nodes.
        It is used by complete-configuration recommendations; local action
        recommendations continue to use the per-node classifiers.

        Each call publishes a complete fitted context: nodes that are skipped
        because of missing or too little data are left unfitted, and their
        previously published models are discarded.

        Args:
            node_frames: Mapping from node name to training data in
                experimental representation.
            allow_partial: If ``True``, nodes without enough training rows are
                left unfitted instead of raising an error. This permits
                recording upstream-only evaluations before a complete network
                can be trained.
            feasibility_frames: Raw condition values, outputs, nullable joint labels,
                and stable measurement/group identities for every configured node,
                including explicitly empty frames. Unconfigured callers need not
                provide this argument.
            dag_feasibility_frame: Optional complete DAG parameter configurations,
                nullable joint labels, and stable measurement/group identities.

        Raises:
            IncompatibilityError: If a frame is missing raw data or stable identities,
                if a label does not match its raw conditions, global configurations
                are invalid, or fold-safe fitting is not possible.
            ModelNotTrainedError: If a node output has no usable training
                rows and ``allow_partial`` is ``False``.
        """
        self._fit_node_frames(
            node_frames,
            allow_partial=allow_partial,
            fed_from_node_data=True,
            feasibility_frames=feasibility_frames,
            dag_feasibility_frame=dag_feasibility_frame,
        )

    def predict_feasibility(self, node_name: str, inputs: pd.DataFrame) -> pd.Series:
        """Predict joint node success from local inputs and output-GP features.

        Args:
            node_name: The configured DAG node.
            inputs: Full experimental local inputs, including configured real history.

        Returns:
            One probability per row with the original index and target name.

        Raises:
            IncompatibilityError: If the node is unknown, unconfigured, or inputs
                violate its local observation contract.
            ModelNotTrainedError: If a fitted classifier requires unavailable output
                models.
        """
        node = _get_node(self.dag, node_name)
        if not node.feasibility_conditions:
            raise IncompatibilityError(
                f"Node '{node_name}' has no feasibility conditions."
            )
        _validate_node_inputs(node, inputs, context=self.dag.context)
        if not self._has_feasibility_prediction(node_name):
            raise ModelNotTrainedError(
                f"Node '{node_name}' lacks an output model needed to calculate its "
                "feasibility features."
            )
        if _latent_columns_for_node(self.dag, node_name):
            raise IncompatibilityError(
                "Feasibility prediction from local inputs without latent state "
                f"features is not supported for node '{node_name}'."
            )
        fit_context = self._get_node_surrogate_searchspace(node_name)
        if fit_context is None:
            fit_context = _make_local_fit_context(
                self.dag.context,
                node,
                inputs[list(self.dag.context.input_names(node))],
            )
        import torch

        from baybe.utils.dataframe import to_tensor

        tensor = to_tensor(fit_context.transform(inputs, allow_extra=True)).unsqueeze(
            -2
        )
        with torch.no_grad():
            probabilities = (
                self._predict_feasibility_tensor(node_name, tensor)
                .detach()
                .cpu()
                .numpy()
            )
        return pd.Series(probabilities, index=inputs.index, name="success_probability")

    def predict_dag_feasibility(self, configurations: pd.DataFrame) -> pd.Series:
        """Predict joint success from complete DAG parameter configurations.

        Args:
            configurations: Experimental parameter assignments containing every
                DAG-owned parameter. Extra columns are ignored.

        Returns:
            One global success probability per row, preserving the original index.

        Raises:
            IncompatibilityError: If the DAG has no feasibility conditions or a
                configuration is missing required parameters or has invalid values.
            ModelNotTrainedError: If no global DAG classifier has been fitted.
        """
        if not any(node.feasibility_conditions for node in self.dag.nodes):
            raise IncompatibilityError("The DAG has no feasibility conditions.")
        if not configurations.columns.is_unique:
            raise IncompatibilityError("DAG feasibility input columns must be unique.")

        layout = self.dag._configuration_space
        missing = set(layout.parameter_names) - set(configurations.columns)
        if missing:
            raise IncompatibilityError(
                "DAG feasibility inputs are missing configuration parameters: "
                f"{sorted(missing)}."
            )
        frame = configurations[list(layout.parameter_names)]
        for configuration in frame.to_dict(orient="records"):
            layout.validate(cast(dict[str, Any], configuration))
        classifier = self._dag_feasibility_model
        if classifier is None or classifier._model is None:
            raise ModelNotTrainedError(
                "The global DAG feasibility classifier has not been fitted."
            )
        if frame.empty:
            return pd.Series(index=frame.index, dtype=float, name="success_probability")

        from baybe.utils.dataframe import to_tensor

        fit_context = classifier._searchspace
        if fit_context is None:
            raise IncompatibilityError(
                "The fitted global DAG feasibility feature space is unavailable."
            )
        inputs_comp = to_tensor(fit_context.transform(frame))
        import torch

        with torch.no_grad():
            probabilities = (
                self._predict_dag_feasibility_tensor(inputs_comp).detach().cpu().numpy()
            )
        return pd.Series(probabilities, index=frame.index, name="success_probability")

    def _predict_dag_feasibility_tensor(self, inputs_comp: Tensor) -> Tensor:
        """Predict global DAG success for complete computational configurations.

        Args:
            inputs_comp: Complete configurations with shape ``(batch..., q, d)``.

        Returns:
            One global success probability per configuration, shaped ``(batch..., q)``.

        Raises:
            IncompatibilityError: If the DAG, classifier layout, input shape, or
                predicted probabilities are invalid.
            ModelNotTrainedError: If no global DAG classifier has been fitted.
        """
        if not any(node.feasibility_conditions for node in self.dag.nodes):
            raise IncompatibilityError("The DAG has no feasibility conditions.")
        if inputs_comp.ndim < 2 or inputs_comp.shape[-1] != len(
            self.dag._configuration_space.comp_rep_columns
        ):
            raise IncompatibilityError(
                "Global feasibility scoring requires complete DAG configurations "
                f"with {len(self.dag._configuration_space.comp_rep_columns)} input "
                f"features, got shape {tuple(inputs_comp.shape)}."
            )
        classifier = self._dag_feasibility_model
        if classifier is None or classifier._model is None:
            raise ModelNotTrainedError(
                "The global DAG feasibility classifier has not been fitted."
            )
        layout = classifier._searchspace
        if layout is None or layout.comp_rep_columns != (
            self.dag._configuration_space.comp_rep_columns
        ):
            raise IncompatibilityError(
                "The fitted input layout for the global DAG classifier is "
                "incompatible with the configuration space."
            )

        import torch

        flat_inputs = inputs_comp.reshape(-1, inputs_comp.shape[-1])
        reference = next(classifier.to_botorch().parameters())
        probabilities = classifier.posterior_probabilities(flat_inputs.to(reference))
        if probabilities.numel() != flat_inputs.shape[0]:
            raise IncompatibilityError(
                "The global DAG classifier returned an incompatible number of "
                "probabilities."
            )
        probabilities = probabilities.reshape(inputs_comp.shape[:-1]).to(inputs_comp)
        if (
            not torch.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise IncompatibilityError(
                "The global DAG classifier returned values outside the probability "
                "interval [0, 1]."
            )
        return probabilities

    def _predict_feasibility_tensor(
        self,
        node_name: str,
        inputs_comp: Tensor,
    ) -> Tensor:
        """Predict the shared success probability while retaining gradients.

        Output-GP interval probabilities are features of one node-level classifier;
        they are not multiplied into its prediction. An unconditioned classifier is
        used until a known joint label is available. Logically empty numeric
        intervals remain impossible and return zero regardless of classifier state.

        Args:
            node_name: The configured DAG node.
            inputs_comp: Computational inputs with shape ``(batch..., 1, d)``.

        Returns:
            One probability per batch item, without the singleton q-axis.

        Raises:
            IncompatibilityError: If the node, input shape, fitted layout, or
                predicted probabilities are invalid.
        """
        if node_name not in self.dag.node_by_name:
            raise IncompatibilityError(f"Unknown DAG node '{node_name}'.")
        node = self.dag.node_by_name[node_name]
        if inputs_comp.ndim < 2 or inputs_comp.shape[-2] != 1:
            raise IncompatibilityError(
                "Feasibility scoring requires local action inputs with a singleton "
                f"q-axis, got shape {tuple(inputs_comp.shape)}."
            )
        if not node.feasibility_conditions:
            return inputs_comp.new_ones(inputs_comp.shape[:-2])
        import torch

        for output_name in node.output_names:
            lower_bounds = [
                cast(float, condition.threshold)
                for condition in node.feasibility_conditions
                if condition.column == output_name and condition.operator == ">="
            ]
            upper_bounds = [
                cast(float, condition.threshold)
                for condition in node.feasibility_conditions
                if condition.column == output_name and condition.operator == "<="
            ]
            if lower_bounds and upper_bounds and max(lower_bounds) > min(upper_bounds):
                return inputs_comp.new_zeros(inputs_comp.shape[:-2])

        classifier = self._feasibility_models.get(node_name)
        if classifier is None:
            raise ModelNotTrainedError(
                f"The feasibility model for node '{node_name}' has not been "
                "initialized."
            )
        fit_context = classifier._searchspace
        if fit_context is None:
            raise IncompatibilityError(
                f"The joint feasibility feature space for node '{node_name}' is "
                "unavailable."
            )
        feature_names = self._feasibility_feature_names[node_name]
        base_columns = tuple(
            column
            for column in fit_context.comp_rep_columns
            if column not in feature_names.values()
        )
        source_columns = (
            self.get_node_model_columns(node_name)
            if node_name in self._node_models
            else base_columns
        )
        if not set(base_columns).issubset(source_columns):
            raise IncompatibilityError(
                f"The fitted input columns for node '{node_name}' do not match its "
                "classifier feature layout."
            )
        if len(source_columns) != inputs_comp.shape[-1]:
            raise IncompatibilityError(
                f"The fitted input layout for node '{node_name}' is incompatible with "
                f"candidate shape {tuple(inputs_comp.shape)}."
            )

        output_features: dict[str, Tensor] = {}
        if feature_names:
            if node_name not in self._node_models:
                raise ModelNotTrainedError(
                    f"Node '{node_name}' requires its output model to calculate "
                    "numeric feasibility features."
                )
            try:
                output_features = _output_probability_features(
                    node, self.get_node_model(node_name), inputs_comp
                )
            except Exception as ex:
                raise IncompatibilityError(
                    f"Could not calculate output-posterior feasibility features for "
                    f"node '{node_name}': {ex}"
                ) from ex
        source_indices = {column: index for index, column in enumerate(source_columns)}
        feature_to_output = {
            feature_name: output_name
            for output_name, feature_name in feature_names.items()
        }
        if fit_context.comp_rep_columns:
            classifier_inputs = torch.cat(
                [
                    output_features[feature_to_output[column]]
                    if column in feature_to_output
                    else inputs_comp[
                        ..., source_indices[column] : source_indices[column] + 1
                    ]
                    for column in fit_context.comp_rep_columns
                ],
                dim=-1,
            )
        else:
            classifier_inputs = inputs_comp
        if classifier._model is not None:
            reference = next(classifier.to_botorch().parameters())
            classifier_inputs = classifier_inputs.to(reference)
        probabilities = classifier.posterior_probabilities(classifier_inputs)
        expected_shape = inputs_comp.shape[:-1]
        if probabilities.numel() != math.prod(expected_shape):
            raise IncompatibilityError(
                f"The joint classifier for node '{node_name}' returned "
                f"{probabilities.numel()} probabilities for input shape "
                f"{tuple(inputs_comp.shape)}."
            )
        probabilities = probabilities.reshape(expected_shape).squeeze(-1)
        if (
            not torch.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise IncompatibilityError(
                f"The joint classifier for node '{node_name}' returned values outside "
                "the probability interval [0, 1]."
            )
        return probabilities

    def to_botorch(self) -> MultiStepModel:
        """Return the BoTorch representation, which is the model itself.

        Returns:
            The model itself, since it already is a BoTorch
            :class:`~botorch.models.model.Model`.
        """
        return self

    @override
    def posterior(  # noqa: DOC502
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform: Any = None,
        **kwargs: Any,
    ) -> Posterior:
        """Compute the joint posterior over the final node outputs.

        Args:
            X: Candidate configurations in computational representation, with
                shape ``(batch..., q, d)``.
            output_indices: Optional graph-output indices to expose, in the
                requested order; ``None`` exposes every graph output.
            observation_noise: Not supported.
            posterior_transform: Optional transform applied to the posterior.
            **kwargs: Additional arguments are rejected.

        Returns:
            A lazy posterior drawing complete network paths using the acquisition
            sampler's node seeds.

        Raises:
            ModelNotTrainedError: If the model is not fitted for all nodes.
            NotImplementedError: For unsupported posterior arguments.
            IncompatibilityError: If the input shape does not match the DAG or
                the output indices are invalid.
        """
        self._validate_posterior_arguments(
            X,
            output_indices,
            observation_noise,
            kwargs,
            allow_output_indices=True,
        )
        indices = None if output_indices is None else tuple(output_indices)
        posterior = _make_network_posterior(self, X, output_indices=indices)
        if posterior_transform is not None:
            posterior = posterior_transform(posterior)
        return posterior

    def draw_network_samples(  # noqa: DOC502
        self,
        X: Tensor,
        n_paths: int,
        *,
        sampling_seed: int | None = None,
        path_batch_size: int | None = None,
        _sampling_cache: _NetworkSamplingCache | None = None,
    ) -> Tensor:
        """Forward-sample complete network paths with deterministic randomness.

        Args:
            X: Global candidate configurations in computational representation.
            n_paths: Number of joint network sample paths.
            sampling_seed: Optional seed overriding the model's default seed.
            path_batch_size: Maximum number of paths evaluated together. By default,
                compatible Gaussian node models are batched automatically; other
                models remain serial. Explicit values greater than 1 require native
                Gaussian base samples. The sample count and per-path seeds are
                unchanged.
            _sampling_cache: Optional acquisition-local random-base cache.

        Returns:
            Samples with shape ``(n_paths, batch..., q, num_outputs)``.

        Raises:
            ValueError: If ``n_paths``, ``sampling_seed``, or ``path_batch_size``
                is invalid.
            ModelNotTrainedError: If the DAG is not fully fitted.
            IncompatibilityError: If the input width is incompatible, a loop's
                posterior paths are unsupported, or a fixed-point loop does not
                converge.
        """
        return self._draw_network_samples(
            X,
            n_paths,
            sampling_seed=sampling_seed,
            path_batch_size=path_batch_size,
            _sampling_cache=_sampling_cache,
        )[0]

    def draw_terminal_path(  # noqa: DOC502
        self,
        X: Tensor,
        *,
        sampling_seed: int | None = None,
    ) -> Tensor:
        """Evaluate one coherent posterior path at the DAG's terminal objective.

        Unlike :meth:`draw_network_samples`, the drawn path is a deterministic
        function of the candidate configuration: the same point always receives
        the same value, independent of its position in the batch. This is the
        function Thompson-sampling maximizers optimize.

        Args:
            X: Global candidate configurations in computational representation.
            sampling_seed: Optional seed overriding the model's default seed.

        Returns:
            Terminal utility values with shape ``(*batch..., q)``.
        """
        self._validate_posterior_arguments(X, None, False, {})
        seed = self.sampling_seed if sampling_seed is None else sampling_seed
        return _make_terminal_path_value(self, seed=seed)(X)

    def draw_network_outcomes(
        self,
        X: Tensor,
        n_paths: int,
        *,
        sampling_seed: int | None = None,
        _sampling_cache: _NetworkSamplingCache | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Sample outputs and their conditional network success weights.

        Each node's feasibility probability uses the parent outputs from the same
        sampled path. Shared ancestors are counted once, not once per downstream
        branch. Each configured node uses its joint-success classifier, with numeric
        output posterior probabilities supplied as classifier features.

        Args:
            X: Global candidate configurations in computational representation.
            n_paths: Number of network paths.
            sampling_seed: Optional sampling seed.
            _sampling_cache: Optional acquisition-local random-base cache.

        Returns:
            Output samples and network success weights, with matching path/batch/q
            axes and without an output axis on the weights.

        Raises:
            ModelNotTrainedError: If a fitted classifier requires unavailable output
                models.
        """
        if self.missing_feasibility_nodes:
            raise ModelNotTrainedError(
                "Missing feasibility models for nodes: "
                f"{list(self.missing_feasibility_nodes)}."
            )
        return self._draw_network_samples(
            X,
            n_paths,
            sampling_seed=sampling_seed,
            include_feasibility=True,
            _sampling_cache=_sampling_cache,
        )

    def _draw_network_samples(
        self,
        X: Tensor,
        n_paths: int,
        *,
        sampling_seed: int | None = None,
        include_feasibility: bool = False,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_kwargs: Mapping[str, Any] | None = None,
        path_batch_size: int | None = None,
        _sampling_cache: _NetworkSamplingCache | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Forward-sample outputs and optionally accumulate feasibility weights."""
        self._validate_posterior_arguments(
            X, output_indices, observation_noise, posterior_kwargs or {}
        )
        seed = self.sampling_seed if sampling_seed is None else sampling_seed
        return _draw_network_paths(
            self,
            X,
            n_paths,
            sampling_seed=seed,
            include_feasibility=include_feasibility,
            path_batch_size=path_batch_size,
            _sampling_cache=_sampling_cache,
        )

    def get_node_model(self, node_name: str) -> Model:
        """Retrieve the fitted model for one node.

        Args:
            node_name: The DAG node whose model is requested.

        Returns:
            The already fitted BoTorch model for the node, exposing one or more
            outputs in the node's declared order.

        Raises:
            KeyError: If the node is not part of the DAG.
            ModelNotTrainedError: If the node has no fitted model.
        """
        if node_name not in self.dag.node_by_name:
            raise KeyError(node_name)
        if self.dag.node_by_name[node_name].loop_block is not None:
            raise IncompatibilityError(
                f"Loop node '{node_name}' contains component-specific models; use "
                "'get_loop_component_model' to retrieve one."
            )
        try:
            return self._node_models[node_name]
        except KeyError as ex:
            raise ModelNotTrainedError(
                f"Node '{node_name}' has no fitted model."
            ) from ex

    def get_loop_component_model(self, node_name: str, component_name: str) -> Model:
        """Retrieve one fitted function model from an atomic loop node.

        Args:
            node_name: The enclosing DAG node for the loop block.
            component_name: The component whose output model is requested.

        Returns:
            The already fitted BoTorch model for that loop component.

        Raises:
            KeyError: If the enclosing node or component is unknown.
            ModelNotTrainedError: If the component has no fitted model.
            IncompatibilityError: If the named node is not a loop block.
        """
        node = self.dag.node_by_name.get(node_name)
        if node is None:
            raise KeyError(node_name)
        if node.loop_block is None:
            raise IncompatibilityError(f"Node '{node_name}' is not a loop block.")
        if component_name not in node.loop_block.component_by_name:
            raise KeyError(component_name)
        try:
            return self._loop_component_models[(node_name, component_name)]
        except KeyError as ex:
            raise ModelNotTrainedError(
                f"Loop component '{component_name}' of node '{node_name}' has no "
                "fitted model."
            ) from ex

    def get_loop_component_model_columns(
        self, node_name: str, component_name: str
    ) -> tuple[str, ...]:
        """Retrieve the fitted computational input order of one loop component.

        Args:
            node_name: The enclosing DAG node for the loop block.
            component_name: The component whose input order is requested.

        Returns:
            The computational input columns in model order.

        Raises:
            KeyError: If the enclosing node or component is unknown.
            ModelNotTrainedError: If a component output has no retained fit context.
            IncompatibilityError: If outputs of the component have inconsistent fit
                contexts.
        """
        node = self.dag.node_by_name.get(node_name)
        if node is None:
            raise KeyError(node_name)
        if node.loop_block is None:
            raise IncompatibilityError(f"Node '{node_name}' is not a loop block.")
        component = node.loop_block.component_by_name.get(component_name)
        if component is None:
            raise KeyError(component_name)
        surrogates = self._node_surrogates.get(node_name, {})
        contexts: list[_FitInputContext] = []
        for output_name in component.output_names:
            surrogate = surrogates.get(output_name)
            if not isinstance(surrogate, Surrogate):
                raise ModelNotTrainedError(
                    f"Loop component '{component_name}' of node '{node_name}' has no "
                    f"fitted surrogate for output '{output_name}'."
                )
            context = surrogate._searchspace
            if context is None:
                raise ModelNotTrainedError(
                    f"Loop component '{component_name}' of node '{node_name}' has no "
                    f"fitted input context for output '{output_name}'."
                )
            contexts.append(context)
        shared = contexts[0]
        if any(
            context != shared or context.comp_rep_columns != shared.comp_rep_columns
            for context in contexts[1:]
        ):
            raise IncompatibilityError(
                f"Outputs of loop component '{component_name}' in node '{node_name}' "
                "do not share one fitted input context."
            )
        return shared.comp_rep_columns

    def _get_node_surrogate_searchspace(
        self, node_name: str
    ) -> _FitInputContext | None:
        """Validate and retrieve the common retained output-fit context."""
        node = self.dag.node_by_name[node_name]
        if node.loop_block is not None:
            raise IncompatibilityError(
                f"Loop node '{node_name}' has component-specific fit contexts."
            )
        surrogates = self._node_surrogates.get(node_name)
        if not surrogates:
            return None
        if set(surrogates) != set(node.output_names):
            raise IncompatibilityError(
                f"The fitted surrogate outputs for node '{node_name}' do not match "
                f"the declared outputs {node.output_names}."
            )

        fit_contexts: list[_FitInputContext] = []
        for output_name in node.output_names:
            surrogate = surrogates[output_name]
            if not isinstance(surrogate, Surrogate):
                raise IncompatibilityError(
                    f"The fitted surrogate for output '{output_name}' of node "
                    f"'{node_name}' cannot transform local inputs."
                )
            fit_context = surrogate._searchspace
            if fit_context is None:
                raise IncompatibilityError(
                    f"The fitted surrogate for output '{output_name}' of node "
                    f"'{node_name}' has no local fit context."
                )
            fit_contexts.append(fit_context)

        shared = fit_contexts[0]
        if any(
            context != shared or context.comp_rep_columns != shared.comp_rep_columns
            for context in fit_contexts[1:]
        ):
            raise IncompatibilityError(
                f"The fitted output surrogates for node '{node_name}' do not share "
                "one local fit context."
            )
        return shared

    def get_node_model_columns(self, node_name: str) -> tuple[str, ...]:  # noqa: DOC502
        """Retrieve the computational input columns of a node model.

        Args:
            node_name: The DAG node whose input order is requested.

        Returns:
            The computational input columns in model order.

        Raises:
            KeyError: If the node is not part of the DAG.
        """
        node = self.dag.node_by_name[node_name]
        searchspace = self._get_node_surrogate_searchspace(node_name)
        if searchspace is not None:
            return searchspace.comp_rep_columns

        outputs = {
            feature.name: 0.0
            for feature in self.dag.context._features(node)
            if feature.parameter is None
        }
        return _make_local_fit_context(
            self.dag.context,
            node,
            pd.DataFrame([outputs]),
        ).comp_rep_columns

    def make_node_fantasies(
        self,
        node: MultiStepNode,
        inputs: Tensor,
        num_fantasies: int,
        sampling_seed: int,
        *,
        _sampling_cache: _NetworkSamplingCache | None = None,
    ) -> MultiStepModel:
        """Create one network model with a batched fantasy node.

        BoTorch samples the selected node's predictive observation distribution as
        one joint output vector and conditions a temporary local model for each
        fantasy sample. The campaign model and real training data remain untouched,
        and no fitting is performed.

        Args:
            node: The node whose action is fantasized.
            inputs: The complete local node input in fitted computational
                representation, with shape ``(batch..., 1, d_node)``.
            num_fantasies: Number of temporary fantasy observations to draw.
            sampling_seed: Base seed for the deterministic fantasy samplers.
            _sampling_cache: Optional acquisition-local random-base cache.

        Returns:
            A temporary network model whose selected node is batched over the
            fantasy and input batch dimensions.

        Raises:
            IncompatibilityError: If the node model cannot condition fantasies or the
                local inputs do not match its computational input shape.
        """
        import torch
        from botorch.models.utils.assorted import fantasize as fantasize_flag
        from botorch.posteriors.torch import TorchPosterior
        from botorch.settings import propagate_grads
        from gpytorch.settings import fast_pred_var

        if self._latent_model is not None:
            raise IncompatibilityError(
                "Fantasies are not supported together with latent states because "
                "sampled observations do not update the sidecar state."
            )
        node_model = self.get_node_model(node.name)
        if not hasattr(node_model, "condition_on_observations"):
            raise IncompatibilityError(
                f"The fitted model of node '{node.name}' does not support fantasy "
                "conditioning."
            )

        model_columns = self.get_node_model_columns(node.name)
        if inputs.shape[-2] != 1 or inputs.shape[-1] != len(model_columns):
            raise IncompatibilityError(
                f"The fantasy input of node '{node.name}' must have shape "
                f"(batch..., 1, {len(model_columns)}), but received "
                f"{tuple(inputs.shape)}."
            )

        with fantasize_flag(), propagate_grads(True), fast_pred_var(False):
            posterior = cast(
                TorchPosterior,
                node_model.posterior(inputs, observation_noise=True),
            )
            sampler = _get_node_sampler(
                posterior,
                torch.Size([num_fantasies]),
                _derive_seed(sampling_seed, node.name, "action-fantasy"),
                _sampling_cache=_sampling_cache,
            )
            observations = sampler(posterior)
            try:
                conditioned = _condition_node_model(node_model, inputs, observations)
            except NotImplementedError as ex:
                raise IncompatibilityError(
                    f"The fitted model of node '{node.name}' does not support "
                    "fantasy conditioning."
                ) from ex
        node_models = dict(self._node_models)
        node_models[node.name] = conditioned
        fantasy_model = self.__class__(
            dag=self.dag,
            num_network_samples=self.num_network_samples,
            sampling_seed=self.sampling_seed,
        )
        fantasy_model._publish(
            node_models,
            self._node_surrogates,
            feasibility_models=self._feasibility_models,
            feasibility_feature_names=self._feasibility_feature_names,
            dag_feasibility_model=self._dag_feasibility_model,
        )
        return fantasy_model

    def sample_node_observations(
        self,
        node_name: str,
        inputs: Tensor,
        num_samples: int,
        sampling_seed: int,
    ) -> Tensor:
        """Draw hypothetical observations of several local node executions.

        The samples come from the node model's predictive observation
        distribution, including observation noise and the correlations between
        all supplied local inputs. They are joint draw paths, not independent
        draws that would erase the GP correlation.

        Args:
            node_name: The node whose executions are sampled.
            inputs: Complete local inputs with shape ``(num_points, 1, d)`` in
                fitted computational representation.
            num_samples: Number of joint observation paths to draw.
            sampling_seed: Seed for the deterministic predictive draw.

        Returns:
            Hypothetical observations with shape ``(num_samples, num_points)`` for a
            single-output node or ``(num_samples, num_points, num_outputs)`` for a
            multi-output node.

        Raises:
            IncompatibilityError: If the node is unknown, the input shape is
                invalid, the model does not support noisy posterior samples, or
                the sampled shape is unsupported.
        """
        if node_name not in self.dag.node_by_name:
            raise IncompatibilityError(f"Node '{node_name}' is not part of the DAG.")
        if self._latent_model is not None:
            raise IncompatibilityError(
                "Pending node observations are not supported together with latent "
                "states."
            )
        if inputs.dim() != 3 or inputs.shape[-2] != 1:
            raise IncompatibilityError(
                f"Pending inputs of node '{node_name}' must have shape "
                f"(num_points, 1, d), but received {tuple(inputs.shape)}."
            )
        if num_samples < 1:
            raise ValueError(
                f"At least one pending sample is required, got {num_samples=}."
            )

        import torch
        from botorch.posteriors.torch import TorchPosterior

        node_model = self.get_node_model(node_name)
        with torch.no_grad():
            posterior = cast(
                TorchPosterior,
                node_model.posterior(inputs.squeeze(-2), observation_noise=True),
            )
            sampler = _get_node_sampler(
                posterior,
                torch.Size([num_samples]),
                _derive_seed(sampling_seed, node_name, "pending-observation"),
            )
            samples = sampler(posterior)
        if samples.shape != (num_samples, inputs.shape[0], node_model.num_outputs):
            raise IncompatibilityError(
                f"Sampling pending executions of node '{node_name}' produced shape "
                f"{tuple(samples.shape)}, expected a"
                f"joint q={inputs.shape[0]} axis and "
                f"{node_model.num_outputs} output(s)."
            )
        return samples.squeeze(-1) if node_model.num_outputs == 1 else samples

    def condition_on_node_observations(
        self, observations: Mapping[str, tuple[Tensor, Tensor]]
    ) -> MultiStepModel:
        """Create a model with hypothetical node observations added.

        No real training data is changed and no hyperparameter fitting is
        performed. Each node model is conditioned on the supplied observations,
        and the resulting node models are composed into a new temporary network
        model. The current model remains untouched.

        Args:
            observations: Mapping from node name to ``(inputs, outputs)``. Inputs
                must have shape ``(num_points, 1, d)`` in fitted computational
                representation; outputs must have shape ``(num_points,)`` or
                ``(num_points, 1)`` for single-output nodes, and
                ``(num_points, num_outputs)`` for multi-output nodes.

        Returns:
            A temporary network model conditioned on the observations.

        Raises:
            IncompatibilityError: If a node is unknown, a model cannot be
                conditioned, or an input or output shape is invalid.
        """
        if not observations:
            return self
        if self._latent_model is not None:
            raise IncompatibilityError(
                "Conditioning on hypothetical node observations is not supported "
                "together with latent states."
            )

        node_models = dict(self._node_models)
        for name, (inputs, outputs) in observations.items():
            if name not in self.dag.node_by_name:
                raise IncompatibilityError(
                    f"Hypothetical observations provided for unknown node '{name}'."
                )
            node_model = self.get_node_model(name)
            if not hasattr(node_model, "condition_on_observations"):
                raise IncompatibilityError(
                    f"The fitted model of node '{name}' does not support "
                    "conditioning on hypothetical observations."
                )
            if inputs.dim() != 3 or inputs.shape[-2] != 1:
                raise IncompatibilityError(
                    f"Hypothetical inputs of node '{name}' must have shape "
                    f"(num_points, 1, d), but received {tuple(inputs.shape)}."
                )
            if node_model.num_outputs == 1:
                if outputs.shape not in {(inputs.shape[0],), (inputs.shape[0], 1)}:
                    raise IncompatibilityError(
                        f"Hypothetical outputs of node '{name}' must have shape "
                        f"({inputs.shape[0]},) or ({inputs.shape[0]}, 1), but received "
                        f"{tuple(outputs.shape)}."
                    )
                outputs_to_condition = outputs.reshape(-1, 1)
            else:
                expected_shape = (inputs.shape[0], node_model.num_outputs)
                if outputs.shape != expected_shape:
                    raise IncompatibilityError(
                        f"Hypothetical outputs of node '{name}' must have shape "
                        f"{expected_shape}, but received {tuple(outputs.shape)}."
                    )
                outputs_to_condition = outputs
            try:
                conditioned = _condition_node_model(
                    node_model, inputs.squeeze(-2), outputs_to_condition
                )
            except NotImplementedError as ex:
                raise IncompatibilityError(
                    f"The fitted model of node '{name}' does not support "
                    "conditioning on hypothetical observations."
                ) from ex
            node_models[name] = conditioned

        conditioned_model = self.__class__(
            dag=self.dag,
            num_network_samples=self.num_network_samples,
            sampling_seed=self.sampling_seed,
        )
        conditioned_model._publish(
            node_models,
            self._node_surrogates,
            feasibility_models=self._feasibility_models,
            feasibility_feature_names=self._feasibility_feature_names,
            dag_feasibility_model=self._dag_feasibility_model,
        )
        return conditioned_model

    def condition_on_pending(
        self,
        pending: tuple[_PendingAction, ...],
        *,
        num_fantasies: int,
        sampling_seed: int,
    ) -> tuple[MultiStepModel, ...]:
        """Create one conditioned network model per joint pending fantasy.

        Pending executions of a node are sampled jointly so that their GP
        correlations and observation noise are retained. Nodes are independent
        given their local data, so joint network fantasies combine node samples
        by index instead of enumerating their Cartesian product.

        Args:
            pending: The reserved local executions.
            num_fantasies: Number of joint pending outcome paths.
            sampling_seed: Base seed for the deterministic predictive draws.

        Returns:
            One conditioned model per pending fantasy. Without pending actions,
            the original model is returned as the only element.

        Raises:
            IncompatibilityError: If a pending node is unknown or a local input
                cannot be transformed.
        """
        if not pending:
            return (self,)
        if getattr(self, "_latent_model", None) is not None:
            raise IncompatibilityError(
                "Pending actions are not supported together with latent states."
            )

        grouped: dict[str, list[_PendingAction]] = {}
        for action in pending:
            grouped.setdefault(action.node, []).append(action)

        node_inputs: dict[str, Tensor] = {}
        node_samples: dict[str, Tensor] = {}
        for node_name in sorted(grouped):
            actions = sorted(
                grouped[node_name],
                key=lambda action: (
                    action.experiment_id,
                    tuple(
                        (name, repr(value))
                        for name, value in sorted(action.inputs.items())
                    ),
                    tuple(
                        (name, repr(reference))
                        for name, reference in sorted(action.parent_refs.items())
                    ),
                ),
            )
            node = self.dag.node_by_name.get(node_name)
            if node is None:
                raise IncompatibilityError(
                    f"Pending action references unknown node '{node_name}'."
                )
            frame = pd.DataFrame(
                [dict(action.inputs) for action in actions],
                columns=list(self.dag.context.input_names(node)),
            )
            inputs = self.transform_node_inputs(node_name, frame).unsqueeze(-2)
            node_inputs[node_name] = inputs
            node_samples[node_name] = self.sample_node_observations(
                node_name,
                inputs,
                num_fantasies,
                sampling_seed,
            )

        return tuple(
            self.condition_on_node_observations(
                {
                    node_name: (
                        node_inputs[node_name],
                        node_samples[node_name][fantasy_index],
                    )
                    for node_name in sorted(grouped)
                }
            )
            for fantasy_index in range(num_fantasies)
        )

    def _transform_local_inputs(
        self,
        inputs: pd.DataFrame,
        fit_context: _FitInputContext | None,
        model: Model,
        *,
        node_name: str,
    ) -> Tensor:
        """Transform experimental local inputs into fitted model inputs.

        Args:
            inputs: The node's own parameters and configured historical features in
                experimental representation.
            fit_context: The common context used to fit the local outputs.
            model: The fitted BoTorch model supplying device and dtype.
            node_name: The node name used in error messages.

        Returns:
            A computational input tensor in the fitted column order and with the
            model's device and dtype.

        Raises:
            IncompatibilityError: If the fitted search space is unavailable.
        """
        if fit_context is None:
            raise IncompatibilityError(
                f"The fitted surrogate for node '{node_name}' has no local fit context."
            )
        comp_rep = fit_context.transform(inputs)
        reference = next(model.parameters())
        from baybe.utils.dataframe import to_tensor

        return to_tensor(comp_rep).to(reference)

    def transform_node_inputs(self, node_name: str, inputs: pd.DataFrame) -> Tensor:
        """Transform experimental local inputs into fitted model inputs.

        Args:
            node_name: The DAG node whose inputs are transformed.
            inputs: The node's own parameters and configured historical features in
                experimental representation.

        Returns:
            A computational input tensor in the fitted column order and with the
            node model's device and dtype.

        Raises:
            IncompatibilityError: If the fitted surrogate is unavailable or the
                transformed inputs are inconsistent with the node model.
        """
        if self._latent_model is not None:
            raise IncompatibilityError(
                "Local inputs without latent state features cannot be transformed "
                "for a latent-enabled network."
            )
        node_model = self.get_node_model(node_name)
        fit_context = self._get_node_surrogate_searchspace(node_name)
        if fit_context is None:
            raise IncompatibilityError(
                f"The fitted surrogate for node '{node_name}' cannot transform "
                f"local inputs."
            )

        return self._transform_local_inputs(
            inputs,
            fit_context,
            node_model,
            node_name=node_name,
        )

    def _validate_posterior_arguments(
        self,
        X: Tensor,
        output_indices: list[int] | None,
        observation_noise: bool | Tensor,
        kwargs: Mapping[str, Any],
        *,
        allow_output_indices: bool = False,
    ) -> None:
        """Validate the shared posterior arguments.

        Args:
            X: Candidate configurations with shape ``(batch..., q, d)``.
            output_indices: Optional graph-output indices.
            observation_noise: Optional observation noise; only ``False`` is
                supported.
            kwargs: Additional keyword arguments; none are supported.
            allow_output_indices: Whether restricted graph-output selection is
                supported by the calling posterior path.

        Raises:
            NotImplementedError: If an unsupported argument is provided.
            IncompatibilityError: If the candidate tensor has too few
                dimensions, the wrong computational-representation width, or
                invalid output indices.
        """
        if output_indices is not None:
            if not allow_output_indices:
                raise NotImplementedError(
                    "Output indices are not supported by this sampling path."
                )
            if not output_indices:
                raise IncompatibilityError(
                    "At least one output index must be requested."
                )
            if any(
                not isinstance(index, int)
                or isinstance(index, bool)
                or index < 0
                or index >= self.num_outputs
                for index in output_indices
            ):
                raise IncompatibilityError(
                    f"Output indices must be integers in "
                    f"[0, {self.num_outputs}), got {output_indices}."
                )
            if len(set(output_indices)) != len(output_indices):
                raise IncompatibilityError(
                    f"Output indices must be unique, got {output_indices}."
                )
        import torch

        if isinstance(observation_noise, torch.Tensor) or observation_noise:
            raise NotImplementedError(
                "Observation noise is not supported by the multi-step model."
            )
        if kwargs:
            raise NotImplementedError(
                f"Unsupported posterior arguments: {sorted(kwargs)}."
            )
        if X.dim() < 2:
            raise IncompatibilityError(
                "Expected candidate configurations with at least two dimensions, "
                f"but received a tensor with {X.dim()} dimension(s)."
            )

        n_input = len(self.dag._configuration_space.comp_rep_columns)
        if X.shape[-1] != n_input:
            raise IncompatibilityError(
                f"Expected candidate configurations with {n_input} comp-rep "
                f"dimensions, but received {X.shape[-1]}."
            )


if TYPE_CHECKING:
    MultiStepModel = _MultiStepModelBase


gc.collect()  # Collect leftover original slotted classes...
