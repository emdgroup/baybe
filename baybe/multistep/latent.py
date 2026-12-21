"""Internal probabilistic sidecar for hidden states along a multi-step DAG.

The sidecar is a small linear-Gaussian Bayesian network with one latent state per
DAG node. It is fitted from aligned trajectories with missing node outputs masked,
then frozen. The local node models only receive causal posterior-mean states of
their strict ancestors as additional features; the sidecar is never part of a
node-model gradient path.
"""

from __future__ import annotations

import gc
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from attrs import define

from baybe.exceptions import IncompatibilityError

from ._columns import LATENT_STATE_COLUMN

if TYPE_CHECKING:
    from .dag import MultiStepDAG


_LATENT_TRAIN_STEPS = 200
"""Number of Adam steps used to fit the small linear-Gaussian sidecar."""

_LATENT_LEARNING_RATE = 0.05
"""Learning rate of the sidecar optimizer."""

_LATENT_REGULARIZATION = 1e-4
"""Small L2 regularizer keeping the sidecar transition weights stable."""

_LATENT_TRAIN_SEED = 0
"""Seed for reproducible sidecar initialization."""

_LATENT_EPSILON = 1e-8
"""Numerical floor for variances and standard deviations."""

_LATENT_COVARIANCE_JITTER = 1e-6
"""Diagonal jitter added before covariance factorizations."""


@define(frozen=True, slots=False)
class _LatentNodeParameters:
    """Parameters of one node in the linear-Gaussian sidecar."""

    input_columns: tuple[str, ...]
    """Local computational input columns used by the sidecar at this node."""

    parent_names: tuple[str, ...]
    """Direct parent node names whose latent states feed this node's transition."""

    input_mean: Any
    """Per-input-feature mean used for standardization."""

    input_scale: Any
    """Per-input-feature standard deviation used for standardization."""

    output_mean: Any
    """Output mean used for standardization."""

    output_scale: Any
    """Output standard deviation used for standardization."""

    emission_weight: Any
    """Linear emission weights on ``[state, standardized inputs]``."""

    emission_bias: Any
    """Scalar emission bias."""

    emission_std: Any
    """Positive scalar emission standard deviation."""

    transition_weights: tuple[Any, ...]
    """One scalar state-transition weight per direct parent in parent order."""

    transition_input_weight: Any
    """Linear transition weights on the standardized local inputs."""

    transition_bias: Any
    """State bias, also serving as the prior mean of a root state."""

    transition_std: Any
    """Positive scalar state standard deviation."""


def _normalize_inputs(parameters: _LatentNodeParameters, features: Any) -> Any:
    """Standardize local input features for one sidecar node."""
    input_mean = parameters.input_mean.to(dtype=features.dtype, device=features.device)
    input_scale = parameters.input_scale.to(
        dtype=features.dtype, device=features.device
    )
    return (features - input_mean) / input_scale


def _normalize_output(parameters: _LatentNodeParameters, observed: Any) -> Any:
    """Standardize one scalar output for a sidecar node."""
    output_mean = parameters.output_mean.to(
        dtype=observed.dtype, device=observed.device
    )
    output_scale = parameters.output_scale.to(
        dtype=observed.dtype, device=observed.device
    )
    return (observed - output_mean) / output_scale


@define(frozen=True, slots=False)
class _LatentStateModel:
    """Frozen linear-Gaussian sidecar with exact causal Gaussian conditioning."""

    node_names: tuple[str, ...]
    """The DAG node names in topological order."""

    node_parameters: tuple[_LatentNodeParameters, ...]
    """Node parameters in topological order."""

    parent_indices: tuple[tuple[int, ...], ...]
    """Direct parent node indices of every node."""

    ancestor_indices: tuple[tuple[int, ...], ...]
    """Strict ancestor node indices of every node in topological order."""

    output_covariance: Any
    """Prior covariance matrix of the standardized node outputs."""

    state_output_covariance: Any
    """Cross-covariance between stacked latent states and node outputs."""

    conditioning_gains: tuple[Any, ...]
    """Causal conditioning gains from ancestor outputs to each node state."""

    conditional_stds: tuple[Any, ...]
    """Conditional state standard deviations for path sampling."""

    def latent_columns(self, node_name: str) -> tuple[str, ...]:
        """Return the local latent feature columns of a node.

        Root nodes have no causal latent feature because no ancestor observation
        exists before their own execution.

        Args:
            node_name: The DAG node name.

        Returns:
            The latent feature names, or an empty tuple for a root node.
        """
        index = self.node_names.index(node_name)
        return () if not self.parent_indices[index] else (LATENT_STATE_COLUMN,)

    def node_prior_statistics(
        self,
        node_index: int,
        raw_features: Any,
        parent_prior_means: Sequence[Any],
    ) -> tuple[Any, Any, Any]:
        """Compute a node's prior state mean and output prior mean.

        Args:
            node_index: Position of the node in topological order.
            raw_features: Raw local computational input features of the node.
            parent_prior_means: Prior state means of the direct parents in the
                node's declared parent order.

        Returns:
            The prior state mean, the standardized output prior mean, and the
            standardized local features.
        """
        parameters = self.node_parameters[node_index]
        dtype = raw_features.dtype
        device = raw_features.device
        standardized_features = _normalize_inputs(parameters, raw_features)
        input_weight = parameters.transition_input_weight.to(dtype=dtype, device=device)
        bias = parameters.transition_bias.to(dtype=dtype, device=device)
        state_mean = standardized_features @ input_weight + bias
        for position, weight in enumerate(parameters.transition_weights):
            transition_weight = weight.to(dtype=dtype, device=device)
            state_mean = state_mean + parent_prior_means[position] * transition_weight
        weight = parameters.emission_weight.to(dtype=dtype, device=device)
        emission_bias = parameters.emission_bias.to(dtype=dtype, device=device)
        output_mean = (
            state_mean * weight[0] + standardized_features @ weight[1:] + emission_bias
        )
        return state_mean, output_mean, standardized_features

    def normalize_output(self, node_name: str, observed: Any) -> Any:
        """Standardize a sampled output with its fitted sidecar statistics.

        Args:
            node_name: The node that produced the output.
            observed: Output values in experimental representation.

        Returns:
            Standardized output values.
        """
        index = self.node_names.index(node_name)
        return _normalize_output(self.node_parameters[index], observed)

    def make_path_features(
        self,
        node_name: str,
        features: Mapping[str, Any],
        prior_states: Mapping[str, Any],
        standardized_outputs: Mapping[str, Any],
        prior_output_means: Mapping[str, Any],
        reference: Any,
        noise: Any | None,
    ) -> tuple[Any, Any, dict[str, Any]]:
        """Create one node's causal state features for a sampled network path.

        Args:
            node_name: The node whose prior state is being propagated.
            features: Computational-representation inputs already assembled for the
                node, including outputs from its executed ancestors.
            prior_states: Prior state means for previously visited nodes.
            standardized_outputs: Standardized sampled outputs for previously visited
                nodes.
            prior_output_means: Prior standardized output means for previously visited
                nodes.
            reference: Candidate tensor supplying the path and batch dimensions when
                the node has no sidecar input features.
            noise: Standard-normal state noise per path, or ``None`` for root nodes.

        Returns:
            The prior state mean, prior standardized output mean, and any sampled
            latent feature columns for the node.

        Raises:
            IncompatibilityError: If required input, parent, or ancestor values are
                missing, or if a non-root node has no state noise.
        """
        import torch

        node_index = self.node_names.index(node_name)
        parameters = self.node_parameters[node_index]
        missing_features = [
            column for column in parameters.input_columns if column not in features
        ]
        if missing_features:
            raise IncompatibilityError(
                f"The sidecar input features of node '{node_name}' are incomplete: "
                f"{missing_features}."
            )
        raw_features = (
            torch.cat([features[column] for column in parameters.input_columns], dim=-1)
            if parameters.input_columns
            else reference[..., :0]
        )
        missing_parents = [
            name for name in parameters.parent_names if name not in prior_states
        ]
        if missing_parents:
            raise IncompatibilityError(
                f"The prior state of node '{node_name}' is missing parent states: "
                f"{missing_parents}."
            )
        state_prior, output_prior, _ = self.node_prior_statistics(
            node_index,
            raw_features,
            tuple(prior_states[name] for name in parameters.parent_names),
        )
        latent_columns = self.latent_columns(node_name)
        if not latent_columns:
            return state_prior, output_prior, {}
        if noise is None:
            raise IncompatibilityError(
                f"The latent state of node '{node_name}' requires path noise."
            )

        conditional_mean = state_prior
        gain = self.conditioning_gains[node_index].to(
            dtype=state_prior.dtype, device=state_prior.device
        )
        for position, ancestor_index in enumerate(self.ancestor_indices[node_index]):
            ancestor_name = self.node_names[ancestor_index]
            if (
                ancestor_name not in standardized_outputs
                or ancestor_name not in prior_output_means
            ):
                raise IncompatibilityError(
                    f"Latent conditioning of node '{node_name}' requires ancestor "
                    f"output '{ancestor_name}'."
                )
            residual = (
                standardized_outputs[ancestor_name] - prior_output_means[ancestor_name]
            )
            conditional_mean = conditional_mean + residual * gain[position]

        scale = self.conditional_stds[node_index].to(
            dtype=state_prior.dtype, device=state_prior.device
        )
        noise = noise.to(dtype=state_prior.dtype, device=state_prior.device)
        noise = noise.reshape(
            noise.shape[0],
            *([1] * (conditional_mean.dim() - 1)),
        )
        state = conditional_mean + noise * scale
        return (
            state_prior,
            output_prior,
            {LATENT_STATE_COLUMN: state.unsqueeze(-1)},
        )

    def _prior_statistics_from_normalized(
        self, normalized_inputs: Sequence[Any]
    ) -> tuple[list[Any], list[Any]]:
        """Compute prior state and output means from standardized inputs."""
        state_means: list[Any] = []
        output_means: list[Any] = []
        for index, parameters in enumerate(self.node_parameters):
            features = normalized_inputs[index]
            dtype = features.dtype
            device = features.device
            input_weight = parameters.transition_input_weight.to(
                dtype=dtype, device=device
            )
            bias = parameters.transition_bias.to(dtype=dtype, device=device)
            state_mean = features @ input_weight + bias
            for parent_index, weight in zip(
                self.parent_indices[index], parameters.transition_weights
            ):
                transition_weight = weight.to(dtype=dtype, device=device)
                state_mean = state_mean + state_means[parent_index] * transition_weight
            weight = parameters.emission_weight.to(dtype=dtype, device=device)
            emission_bias = parameters.emission_bias.to(dtype=dtype, device=device)
            output_mean = state_mean * weight[0] + features @ weight[1:] + emission_bias
            state_means.append(state_mean)
            output_means.append(output_mean)
        return state_means, output_means

    def prior_state_means(
        self,
        raw_inputs: Sequence[Any],
        raw_outputs: Sequence[Any],
    ) -> tuple[Any, ...]:
        """Compute causal state means before each node output.

        State features of a node are conditioned on observed outputs of its strict
        ancestors only. Missing ancestor outputs are marginalized by omitting them
        from the conditioning subset, and own or descendant outputs are ignored.

        Args:
            raw_inputs: Per-node raw computational input matrices with shape
                ``(num_rows, input_dim)``.
            raw_outputs: Per-node raw scalar output vectors with shape
                ``(num_rows,)``; non-finite entries denote missing observations.

        Returns:
            One causal conditional-mean vector with shape ``(num_rows,)`` per node.
        """
        import torch

        reference = raw_inputs[0]
        dtype = reference.dtype
        device = reference.device
        normalized_inputs = [
            _normalize_inputs(self.node_parameters[index], raw_inputs[index]).to(
                dtype=dtype, device=device
            )
            for index in range(len(self.node_names))
        ]
        state_means, output_means = self._prior_statistics_from_normalized(
            normalized_inputs
        )
        observed: list[Any] = []
        normalized_outputs: list[Any] = []
        for index, parameters in enumerate(self.node_parameters):
            values = raw_outputs[index].to(dtype=dtype, device=device)
            mask = torch.isfinite(values)
            observed.append(mask)
            sanitized = torch.where(mask, values, torch.zeros_like(values))
            normalized_outputs.append(_normalize_output(parameters, sanitized))

        result: list[Any] = []
        for index in range(len(self.node_names)):
            ancestors = self.ancestor_indices[index]
            conditional_mean = state_means[index]
            if not ancestors:
                result.append(conditional_mean)
                continue
            mask_matrix = torch.stack(
                [observed[ancestor] for ancestor in ancestors], dim=1
            )
            rows_by_mask: dict[tuple[bool, ...], list[int]] = {}
            for row_position, row_mask in enumerate(mask_matrix.detach().cpu()):
                key = tuple(bool(value) for value in row_mask)
                rows_by_mask.setdefault(key, []).append(row_position)
            for key, row_positions in rows_by_mask.items():
                observed_positions = [
                    position for position, is_observed in enumerate(key) if is_observed
                ]
                if not observed_positions:
                    continue
                subset = [ancestors[position] for position in observed_positions]
                cross = self.state_output_covariance[index, subset]
                covariance = self.output_covariance[subset][:, subset]
                covariance = covariance + _LATENT_COVARIANCE_JITTER * torch.eye(
                    len(subset), dtype=dtype, device=device
                )
                gain = torch.linalg.solve(covariance, cross)
                row_index = torch.tensor(row_positions, dtype=torch.long, device=device)
                residual = torch.stack(
                    [
                        normalized_outputs[ancestor][row_index]
                        - output_means[ancestor][row_index]
                        for ancestor in subset
                    ],
                    dim=1,
                )
                contribution = residual @ gain
                conditional_mean = conditional_mean.index_copy(
                    0,
                    row_index,
                    conditional_mean[row_index] + contribution,
                )
            result.append(conditional_mean)
        return tuple(result)

    def log_probability(
        self,
        normalized_inputs: Sequence[Any],
        normalized_outputs: Sequence[Any],
        observed_masks: Sequence[Any],
    ) -> Any:
        """Compute the exact marginal log likelihood with masked outputs.

        Args:
            normalized_inputs: Per-node standardized computational input matrices.
            normalized_outputs: Per-node standardized scalar output vectors; values
                under a false observation mask are ignored.
            observed_masks: Per-node Boolean vectors marking finite outputs.

        Returns:
            The scalar sum of log probabilities over all rows and observed nodes.
        """
        import torch

        reference = normalized_inputs[0]
        dtype = reference.dtype
        device = reference.device
        _, means = self._prior_statistics_from_normalized(normalized_inputs)
        n_rows = reference.shape[0]
        if n_rows == 0:
            return reference.new_zeros(())
        mask_matrix = torch.stack(list(observed_masks), dim=1)
        rows_by_mask: dict[tuple[bool, ...], list[int]] = {}
        for row_position, row_mask in enumerate(mask_matrix.detach().cpu()):
            key = tuple(bool(value) for value in row_mask)
            rows_by_mask.setdefault(key, []).append(row_position)

        log_probability = reference.new_zeros(())
        for key, row_positions in rows_by_mask.items():
            observed_nodes = [
                position for position, is_observed in enumerate(key) if is_observed
            ]
            if not observed_nodes:
                continue
            row_index = torch.tensor(row_positions, dtype=torch.long, device=device)
            residuals = torch.stack(
                [
                    normalized_outputs[node_index][row_index]
                    - means[node_index][row_index]
                    for node_index in observed_nodes
                ],
                dim=1,
            )
            covariance = self.output_covariance[observed_nodes][:, observed_nodes]
            covariance = covariance + _LATENT_COVARIANCE_JITTER * torch.eye(
                len(observed_nodes), dtype=dtype, device=device
            )
            log_probability = (
                log_probability
                + torch.distributions.MultivariateNormal(
                    loc=reference.new_zeros(len(observed_nodes)),
                    covariance_matrix=covariance,
                )
                .log_prob(residuals)
                .sum()
            )
        return log_probability


def _positive(raw: Any) -> Any:
    """Convert an unconstrained parameter to a positive value."""
    from torch.nn import functional

    return functional.softplus(raw) + 1e-4


def _standardize(values: Any) -> tuple[Any, Any, Any]:
    """Compute mean, scale, and standardized values for one tensor column block."""
    import torch

    mean = values.mean(dim=0)
    scale = values.std(dim=0, unbiased=False)
    scale = torch.where(scale > _LATENT_EPSILON, scale, torch.ones_like(scale))
    standardized = (values - mean) / scale
    return mean, scale, standardized


def _build_latent_model(
    node_names: tuple[str, ...],
    node_parameters: tuple[_LatentNodeParameters, ...],
    *,
    include_scales: bool,
) -> _LatentStateModel:
    """Build a model and precompute deterministic Gaussian conditioning terms."""
    import torch

    reference = node_parameters[0].emission_weight
    dtype = reference.dtype
    device = reference.device
    n_nodes = len(node_names)
    name_to_index = {name: index for index, name in enumerate(node_names)}
    parent_indices = tuple(
        tuple(name_to_index[parent] for parent in parameters.parent_names)
        for parameters in node_parameters
    )

    blocks: list[list[Any]] = [[None for _ in range(n_nodes)] for _ in range(n_nodes)]
    for index, parameters in enumerate(node_parameters):
        for previous in range(index):
            covariance = torch.zeros((), dtype=dtype, device=device)
            for parent, raw_weight in zip(
                parent_indices[index], parameters.transition_weights
            ):
                transition_weight = raw_weight.to(dtype=dtype, device=device)
                covariance = covariance + transition_weight * blocks[parent][previous]
            blocks[index][previous] = covariance
            blocks[previous][index] = covariance
        covariance = parameters.transition_std.to(dtype=dtype).square()
        for parent, weight in zip(parent_indices[index], parameters.transition_weights):
            for other_parent, raw_other_weight in zip(
                parent_indices[index], parameters.transition_weights
            ):
                transition_weight = weight.to(dtype=dtype, device=device)
                other_weight = raw_other_weight.to(dtype=dtype, device=device)
                covariance = (
                    covariance
                    + transition_weight * blocks[parent][other_parent] * other_weight
                )
        blocks[index][index] = covariance
    state_covariance = torch.stack([torch.stack(row) for row in blocks])

    output_weight = torch.diag(
        torch.stack([parameters.emission_weight[0] for parameters in node_parameters])
    )
    emission_variance = torch.stack(
        [
            parameters.emission_std.to(dtype=dtype).square()
            for parameters in node_parameters
        ]
    )
    output_covariance = output_weight @ state_covariance @ output_weight.T + torch.diag(
        emission_variance
    )
    state_output_covariance = state_covariance @ output_weight.T

    ancestors: list[tuple[int, ...]] = []
    for index in range(n_nodes):
        collected: set[int] = set()
        for parent in parent_indices[index]:
            collected.add(parent)
            collected.update(ancestors[parent])
        ancestors.append(tuple(sorted(collected)))

    gains: list[Any] = []
    conditional_stds: list[Any] = []
    for index in range(n_nodes):
        node_ancestors = list(ancestors[index])
        cross = torch.zeros((0,), dtype=dtype, device=device)
        if node_ancestors:
            cross = state_output_covariance[index, node_ancestors]
            ancestor_covariance = output_covariance[node_ancestors][:, node_ancestors]
            ancestor_covariance = (
                ancestor_covariance
                + _LATENT_COVARIANCE_JITTER
                * torch.eye(len(node_ancestors), dtype=dtype, device=device)
            )
            gain = torch.linalg.solve(ancestor_covariance, cross)
        else:
            gain = torch.zeros((0,), dtype=dtype, device=device)
        gains.append(gain)
        if include_scales:
            conditional_variance = blocks[index][index]
            if node_ancestors:
                conditional_variance = conditional_variance - (gain * cross).sum()
            conditional_stds.append(
                torch.sqrt(
                    (conditional_variance + _LATENT_COVARIANCE_JITTER).clamp_min(
                        _LATENT_EPSILON
                    )
                )
            )
        else:
            conditional_stds.append(None)

    return _LatentStateModel(
        node_names=node_names,
        node_parameters=node_parameters,
        parent_indices=parent_indices,
        ancestor_indices=tuple(ancestors),
        output_covariance=output_covariance,
        state_output_covariance=state_output_covariance,
        conditioning_gains=tuple(gains),
        conditional_stds=tuple(conditional_stds),
    )


def _make_node_parameters(
    raw: Mapping[str, Any],
    node_names: tuple[str, ...],
    parents: Sequence[tuple[str, ...]],
    normalization: Sequence[tuple[tuple[str, ...], Any, Any, Any, Any]],
) -> tuple[_LatentNodeParameters, ...]:
    """Assemble node parameters from trainable raw parameter tensors."""
    result: list[_LatentNodeParameters] = []
    for index, node_name in enumerate(node_names):
        columns, input_mean, input_scale, output_mean, output_scale = normalization[
            index
        ]
        parent_names = tuple(parents[index])
        result.append(
            _LatentNodeParameters(
                input_columns=columns,
                parent_names=parent_names,
                input_mean=input_mean,
                input_scale=input_scale,
                output_mean=output_mean,
                output_scale=output_scale,
                emission_weight=raw[f"emission_weight_{index}"],
                emission_bias=raw[f"emission_bias_{index}"],
                emission_std=_positive(raw[f"emission_std_{index}"]),
                transition_weights=tuple(
                    raw[f"transition_weight_{index}_{parent_name}"]
                    for parent_name in parent_names
                ),
                transition_input_weight=raw[f"transition_input_weight_{index}"],
                transition_bias=raw[f"transition_bias_{index}"],
                transition_std=_positive(raw[f"transition_std_{index}"]),
            )
        )
    return tuple(result)


def _initialize_raw_parameters(
    node_names: tuple[str, ...],
    parents: Sequence[tuple[str, ...]],
    input_dims: Sequence[int],
) -> dict[str, Any]:
    """Create reproducibly initialized trainable sidecar parameters."""
    import torch

    generator = torch.Generator().manual_seed(_LATENT_TRAIN_SEED)

    def normal(shape: tuple[int, ...], std: float = 0.1) -> Any:
        """Draw a small double-precision normal tensor from the local generator."""
        tensor = torch.empty(shape, dtype=torch.double)
        tensor.normal_(mean=0.0, std=std, generator=generator)
        return torch.nn.Parameter(tensor)

    def constant(shape: tuple[int, ...], value: float) -> Any:
        """Create a double-precision trainable constant tensor."""
        return torch.nn.Parameter(torch.full(shape, value, dtype=torch.double))

    raw: dict[str, Any] = {}
    for index in range(len(node_names)):
        n_inputs = input_dims[index]
        raw[f"emission_weight_{index}"] = normal((1 + n_inputs,))
        raw[f"emission_bias_{index}"] = constant((), 0.0)
        raw[f"emission_std_{index}"] = constant((), -0.5)
        raw[f"transition_bias_{index}"] = constant((), 0.0)
        raw[f"transition_input_weight_{index}"] = normal((n_inputs,))
        raw[f"transition_std_{index}"] = constant((), -1.0)
        for parent_name in parents[index]:
            weight = 1.0 + normal((), std=0.05).detach()
            raw[f"transition_weight_{index}_{parent_name}"] = torch.nn.Parameter(weight)
    return raw


def _fit_sidecar(
    node_names: tuple[str, ...],
    parents: Sequence[tuple[str, ...]],
    raw_inputs: Sequence[Any],
    raw_outputs: Sequence[Any],
    input_columns: Sequence[tuple[str, ...]],
) -> _LatentStateModel:
    """Fit the sidecar on aligned trajectories with masked outputs."""
    import torch

    normalization: list[tuple[tuple[str, ...], Any, Any, Any, Any]] = []
    normalized_inputs: list[Any] = []
    normalized_outputs: list[Any] = []
    observed_masks: list[Any] = []
    for index in range(len(node_names)):
        features = raw_inputs[index]
        output = raw_outputs[index]
        mask = torch.isfinite(output)
        feature_source = features[mask] if bool(mask.any()) else features
        if feature_source.shape[0] > 0:
            input_mean, input_scale, _ = _standardize(feature_source)
        else:
            input_mean = features.new_zeros(features.shape[-1])
            input_scale = features.new_ones(features.shape[-1])
        observed_output = output[mask]
        if observed_output.numel() > 0:
            output_mean, output_scale, _ = _standardize(observed_output)
        else:
            output_mean = output.new_zeros(())
            output_scale = output.new_ones(())
        normalization.append(
            (
                input_columns[index],
                input_mean,
                input_scale,
                output_mean,
                output_scale,
            )
        )
        normalized_inputs.append((features - input_mean) / input_scale)
        sanitized = torch.where(mask, output, torch.zeros_like(output))
        normalized_outputs.append((sanitized - output_mean) / output_scale)
        observed_masks.append(mask)

    raw = _initialize_raw_parameters(
        node_names, parents, [value.shape[-1] for value in raw_inputs]
    )
    optimizer = torch.optim.Adam(raw.values(), lr=_LATENT_LEARNING_RATE)
    n_rows = raw_inputs[0].shape[0]
    for _ in range(_LATENT_TRAIN_STEPS):
        optimizer.zero_grad()
        node_parameters = _make_node_parameters(raw, node_names, parents, normalization)
        model = _build_latent_model(node_names, node_parameters, include_scales=False)
        loss = -model.log_probability(
            normalized_inputs, normalized_outputs, tuple(observed_masks)
        ) / max(n_rows, 1)
        loss = loss + _LATENT_REGULARIZATION * sum(
            parameter.square().sum() for parameter in raw.values()
        )
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        frozen = {key: value.detach() for key, value in raw.items()}
        node_parameters = _make_node_parameters(
            frozen, node_names, parents, normalization
        )
        return _build_latent_model(node_names, node_parameters, include_scales=True)


def _latent_columns_for_node(
    dag: MultiStepDAG,
    node_name: str,
) -> tuple[str, ...]:
    """Return the configured latent feature columns for one DAG node.

    Args:
        dag: The DAG defining the latent configuration.
        node_name: The node whose local feature columns are requested.

    Returns:
        The latent feature names, or an empty tuple when latent states are disabled
        or the node is a root without a causal latent input.
    """
    if not dag.use_latent_state:
        return ()
    node = dag.node_by_name[node_name]
    return () if not node.parents else (LATENT_STATE_COLUMN,)


def _validate_latent_frames(
    dag: MultiStepDAG,
    node_frames: Mapping[str, pd.DataFrame],
) -> tuple[str, ...]:
    """Validate aligned trajectories for sidecar fitting."""
    node_names = dag.topological_order
    if set(node_frames) != set(node_names):
        missing = sorted(set(node_names) - set(node_frames))
        unknown = sorted(set(node_frames) - set(node_names))
        detail = []
        if missing:
            detail.append(f"missing nodes {missing}")
        if unknown:
            detail.append(f"unknown nodes {unknown}")
        raise IncompatibilityError(
            "Latent state training requires aligned frames for every DAG node: "
            + ", ".join(detail)
            + "."
        )
    first_frame = node_frames[node_names[0]]
    if first_frame.empty:
        raise IncompatibilityError(
            "Latent state training requires at least one trajectory row."
        )
    observed_any = False
    for name in node_names:
        node = dag.node_by_name[name]
        frame = node_frames[name]
        if len(frame) != len(first_frame) or not frame.index.equals(first_frame.index):
            raise IncompatibilityError(
                "Latent state training requires all node frames to share one aligned "
                "row order."
            )
        input_names = dag.context.input_names(node)
        missing_inputs = set(input_names) - set(frame.columns)
        if missing_inputs:
            raise IncompatibilityError(
                f"Latent state training for node '{name}' is missing input columns "
                f"{sorted(missing_inputs)}."
            )
        output_name = node.output_names[0]
        if output_name not in frame:
            raise IncompatibilityError(
                f"Latent state training for node '{name}' is missing output column "
                f"'{output_name}'."
            )
        try:
            values = pd.to_numeric(frame[output_name], errors="raise").to_numpy(
                dtype=float
            )
        except (TypeError, ValueError) as ex:
            raise IncompatibilityError(
                f"Latent state training requires numeric outputs for node '{name}'."
            ) from ex
        if np.isinf(values).any():
            raise IncompatibilityError(
                f"Latent state training requires finite or missing outputs for node "
                f"'{name}'."
            )
        observed_any = observed_any or bool(np.isfinite(values).any())
    if not observed_any:
        raise IncompatibilityError(
            "Latent state training requires at least one observed node output."
        )
    return node_names


def _prepare_latent_node_frames(
    dag: MultiStepDAG,
    node_frames: Mapping[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], _LatentStateModel]:
    """Fit the sidecar and augment non-root node frames with causal state means.

    Args:
        dag: The latent-enabled DAG.
        node_frames: Aligned training frames in experimental representation.
            Missing node outputs may be marked by NaN and are marginalized during
            sidecar fitting.

    Returns:
        Copies of the frames carrying latent feature columns for every node with
        ancestors, together with the frozen sidecar model.

    Raises:
        IncompatibilityError: If latent states are not configured or the frames are
            not aligned valid trajectories.
    """
    import torch

    from baybe.utils.dataframe import to_tensor

    from .data import _make_local_fit_context

    if not dag.use_latent_state:
        raise IncompatibilityError("Latent states are not enabled for this DAG.")
    node_names = _validate_latent_frames(dag, node_frames)
    parents = tuple(tuple(dag.parents_of(name)) for name in node_names)
    raw_inputs: list[Any] = []
    raw_outputs: list[Any] = []
    input_columns: list[tuple[str, ...]] = []
    for name in node_names:
        node = dag.node_by_name[name]
        frame = node_frames[name]
        input_names = dag.context.input_names(node)
        base_context = _make_local_fit_context(
            dag.context,
            node,
            frame[list(input_names)],
        )
        if base_context.comp_rep_columns:
            raw_input = to_tensor(base_context.transform(frame[list(input_names)])).to(
                torch.double
            )
            if raw_input.ndim != 2:
                raw_input = raw_input.reshape(len(frame), -1)
        else:
            raw_input = torch.zeros((len(frame), 0), dtype=torch.double)
        raw_output = torch.as_tensor(
            pd.to_numeric(frame[node.output_names[0]], errors="coerce").to_numpy(
                dtype=float
            ),
            dtype=torch.double,
        )
        raw_inputs.append(raw_input)
        raw_outputs.append(raw_output)
        input_columns.append(base_context.comp_rep_columns)
    model = _fit_sidecar(
        node_names,
        parents,
        raw_inputs,
        raw_outputs,
        input_columns,
    )
    with torch.no_grad():
        state_means = model.prior_state_means(raw_inputs, raw_outputs)
    augmented: dict[str, pd.DataFrame] = {}
    for index, name in enumerate(node_names):
        frame = node_frames[name].copy()
        latent_columns = model.latent_columns(name)
        if latent_columns:
            frame[latent_columns[0]] = state_means[index].detach().cpu().numpy()
        augmented[name] = frame
    return augmented, model


gc.collect()
