"""Synthetic classifier inputs for continuations of failed process paths."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pandas as pd

from baybe.exceptions import IncompatibilityError
from baybe.recommenders.pure.experimental_feasibility import InfeasibleMeasurementMode

from .data import (
    MultiStepData,
    NodeMeasurement,
    _get_feasibility_label,
    _get_output_values,
    _predicted_mean_rows,
)

if TYPE_CHECKING:
    from ..dag import MultiStepDAG, MultiStepNode


def _make_propagated_feasibility_inputs(  # noqa: DOC502
    dag: MultiStepDAG,
    data: MultiStepData,
    *,
    imputation_mode: InfeasibleMeasurementMode | None,
) -> dict[str, pd.DataFrame]:
    """Make one synthetic descendant input per real failed observation.

    Own parameters of unexecuted nodes are sampled uniformly. Known historical
    values are retained. Missing output features are supplied using the selected
    dummy or predicted-mean mode. Synthetic inputs never enter the
    measurement store or output-regression training views.

    Args:
        dag: The process topology and context configuration.
        data: Real node observations and their concrete lineage.
        imputation_mode: How to replace missing intermediate output features.

    Returns:
        Synthetic local input frames for configured descendant classifiers.

    Raises:
        IncompatibilityError: If a required historical output cannot be imputed or
            the real lineage has conflicting values for a shared predecessor.
    """
    configured = [node for node in dag.nodes if node.feasibility_conditions]
    rows: dict[str, list[dict[str, Any]]] = {node.name: [] for node in configured}

    for index, failure in enumerate(data.measurements):
        failed_node = dag.node_by_name[failure.node]
        if _get_feasibility_label(failed_node, failure) is not False:
            continue
        descendants = [
            node for node in configured if failure.node in dag.ancestors_of(node.name)
        ]
        if not descendants:
            continue

        sampled = dag._configuration_space.sample(sampling_seed=index).iloc[0].to_dict()
        known: dict[tuple[str, str], Any] = {}
        visited: set[int] = set()

        def remember(node_name: str, name: str, value: Any) -> None:
            """Keep real lineage values without silently merging distinct paths."""
            if value is None or pd.isna(value):
                return
            key = (node_name, name)
            if key in known and known[key] != value:
                raise IncompatibilityError(
                    f"Cannot propagate a failure through distinct values of "
                    f"'{name}' from node '{node_name}'."
                )
            known[key] = value

        def collect(measurement: NodeMeasurement) -> None:
            """Collect real inputs and outputs from the failed node's lineage."""
            node = dag.node_by_name[measurement.node]
            for parameter in node.inputs:
                remember(node.name, parameter.name, measurement.inputs[parameter.name])
            for name, value in _get_output_values(node, measurement).items():
                remember(node.name, name, value)
            for feature in dag.context._features(node):
                remember(
                    feature.path[-1], feature.source, measurement.inputs[feature.name]
                )
            for ref in measurement.parent_refs.values():
                if ref.index not in visited:
                    visited.add(ref.index)
                    collect(data.get_evaluation(dag, ref))

        collect(failure)
        imputed: dict[str, dict[str, float]] = {}

        def inputs_for(node: MultiStepNode) -> dict[str, Any]:
            """Assemble one local input using real history and synthetic choices."""
            for parameter in node.inputs:
                if (
                    node.name in dag.ancestors_of(failure.node)
                    and (node.name, parameter.name) not in known
                ):
                    raise IncompatibilityError(
                        f"Failure propagation requires the observed input "
                        f"'{parameter.name}' of predecessor '{node.name}'."
                    )
            result = {
                parameter.name: known.get(
                    (node.name, parameter.name), sampled[parameter.name]
                )
                for parameter in node.inputs
            }
            for feature in dag.context._features(node):
                owner = dag.node_by_name[feature.path[-1]]
                key = (owner.name, feature.source)
                if key in known:
                    result[feature.name] = known[key]
                elif feature.parameter is not None:
                    if owner.name in dag.ancestors_of(failure.node):
                        raise IncompatibilityError(
                            f"Failure propagation requires the observed input "
                            f"'{feature.source}' of predecessor '{owner.name}'."
                        )
                    result[feature.name] = sampled[feature.source]
                else:
                    result[feature.name] = output_for(owner)[feature.source]
            return result

        def output_for(node: MultiStepNode) -> Mapping[str, float]:
            """Impute an unavailable output without creating a measurement."""
            if node.name in imputed:
                return imputed[node.name]
            values = {
                name: known[(node.name, name)]
                for name in node.output_names
                if (node.name, name) in known
            }
            if len(values) == len(node.output_names):
                imputed[node.name] = values
                return values
            if imputation_mode is InfeasibleMeasurementMode.DUMMY:
                dummy = node.infeasible_dummy_value
                if dummy is None:
                    raise IncompatibilityError(
                        f"Node '{node.name}' needs dummy outputs for "
                        "failure propagation."
                    )
                replacements = (
                    dict(dummy)
                    if isinstance(dummy, Mapping)
                    else {node.output_names[0]: dummy}
                )
            elif imputation_mode is InfeasibleMeasurementMode.PREDICTED_MEAN:
                import torch

                successes = [
                    (dict(item.inputs), _get_output_values(node, item))
                    for item in data.measurements
                    if item.node == node.name
                    and _get_feasibility_label(node, item) is True
                ]
                with torch.random.fork_rng():
                    torch.manual_seed(index)
                    prediction = _predicted_mean_rows(
                        dag, node, successes, [inputs_for(node)]
                    )[0]
                replacements = {name: prediction[name] for name in node.output_names}
            else:
                raise IncompatibilityError(
                    f"Failure propagation requires unavailable outputs of node "
                    f"'{node.name}'. Configure propagation_imputation_mode as "
                    "DUMMY or PREDICTED_MEAN."
                )
            imputed[node.name] = {**replacements, **values}
            return imputed[node.name]

        for node in descendants:
            rows[node.name].append(inputs_for(node))

    return {
        node.name: pd.DataFrame(rows[node.name], columns=dag.context.input_names(node))
        for node in configured
        if rows[node.name]
    }
