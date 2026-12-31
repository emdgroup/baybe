"""Adapter functionality for making BayBE surrogates BoTorch-ready."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch
from botorch.models.gpytorch import Model
from botorch.posteriors import Posterior
from botorch.posteriors.ensemble import EnsemblePosterior
from botorch.posteriors.torch import TorchPosterior
from botorch.posteriors.transformed import TransformedPosterior
from botorch.sampling.base import MCSampler
from botorch.sampling.get_sampler import GetSampler, get_sampler
from botorch.sampling.index_sampler import IndexSampler
from botorch.sampling.normal import NormalMCSampler
from gpytorch.distributions import MultivariateNormal
from torch import Tensor
from typing_extensions import override

from baybe.exceptions import IncompatibleSurrogateError, ModelNotTrainedError
from baybe.surrogates.base import Surrogate

if TYPE_CHECKING:
    from baybe.surrogates.multi_step import MultiStepSurrogate


class AdapterModel(Model):
    """A BoTorch model that uses a BayBE surrogate model for posterior computation.

    Can be used, for example, as an adapter layer for making a BayBE
    surrogate model usable in conjunction with BoTorch acquisition functions.

    Args:
        surrogate: The internal surrogate model.
    """

    def __init__(self, surrogate: Surrogate):
        super().__init__()
        self._surrogate = surrogate

    @override
    @property
    def num_outputs(self) -> int:
        if (objective := self._surrogate._objective) is None:
            raise RuntimeError(
                "The model needs to be fitted to a specific context first."
            )
        return objective.n_outputs

    @override
    def posterior(
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform: Callable[[Posterior], Posterior] | None = None,
        **kwargs: Any,
    ) -> Posterior:
        if (
            (output_indices is not None)
            or observation_noise
            or (posterior_transform is not None)
        ):
            raise NotImplementedError(
                "The optional model posterior arguments are not yet implemented."
            )
        return self._surrogate._posterior_comp(X)


class MultiStepAdapterModel(Model):
    """Expose a fitted multi-step surrogate through the BoTorch model interface."""

    def __init__(self, surrogate: MultiStepSurrogate):
        super().__init__()
        if surrogate._searchspace is None or surrogate._objective is None:
            raise ModelNotTrainedError(
                "The multi-step surrogate must be trained before a BoTorch model can "
                "be created."
            )
        self._nodes = surrogate.topological_nodes
        self._searchspace = surrogate._searchspace
        objective = surrogate._objective
        self._outputs = objective._modeled_quantity_names
        if missing := set(self._outputs) - {node.output for node in self._nodes}:
            raise IncompatibleSurrogateError(
                f"No multi-step node models the objective quantities {sorted(missing)}."
            )
        for name in {p for node in self._nodes for p in node.parent_outputs} & set(
            self._outputs
        ):
            if objective._model_quantities_to_target_names[name] != [name]:
                raise IncompatibleSurrogateError(
                    f"The pre-transformed objective quantity {name!r} cannot be used "
                    "as a parent input."
                )
        self._models = torch.nn.ModuleList(
            node.surrogate.to_botorch() for node in self._nodes
        )

    @override
    @property
    def num_outputs(self) -> int:
        return len(self._outputs)

    @override
    def posterior(
        self,
        X: Tensor,
        output_indices: list[int] | None = None,
        observation_noise: bool | Tensor = False,
        posterior_transform: Callable[[Posterior], Posterior] | None = None,
        **kwargs: Any,
    ) -> Posterior:
        if (
            output_indices is not None
            or observation_noise is not False
            or posterior_transform
        ):
            raise NotImplementedError("Optional posterior arguments are not supported.")
        if X.shape[-1] != len(self._searchspace.comp_rep_columns):
            raise ValueError("The input dimensions must match the search space.")
        return MultiStepPosterior(X, self)


class MultiStepPosterior(Posterior):
    """A posterior whose samples are propagated through the multi-step model."""

    def __init__(self, X: Tensor, model: MultiStepAdapterModel):
        self.X = X
        self.model = model

    @override
    @property
    def base_sample_shape(self) -> torch.Size:
        return self.X.shape[:-1] + torch.Size([len(self.model._nodes)])

    @override
    @property
    def batch_range(self) -> tuple[int, int]:
        return (0, -2)

    @override
    @property
    def device(self) -> torch.device:
        return self.X.device

    @override
    @property
    def dtype(self) -> torch.dtype:
        return self.X.dtype

    @override
    def _extended_shape(self, sample_shape: torch.Size = torch.Size()) -> torch.Size:
        return sample_shape + self.X.shape[:-1] + torch.Size([self.model.num_outputs])

    @property
    def mean(self) -> Tensor:
        """Estimate the mean with fixed Monte Carlo samples."""
        if self.X.numel() == 0:
            return self.X.new_empty(self._extended_shape())
        sampler = _get_multi_step_sampler(self, torch.Size([512]), seed=0)
        return sampler(self).mean(dim=0)

    @override
    def rsample(self, sample_shape: torch.Size | None = None) -> Tensor:
        sample_shape = sample_shape or torch.Size()
        if sample_shape.numel() == 0 or self.X.numel() == 0:
            return self.X.new_empty(self._extended_shape(sample_shape))
        sampler = _get_multi_step_sampler(self, sample_shape)
        return sampler(self)

    @override
    def rsample_from_base_samples(
        self, sample_shape: torch.Size, base_samples: Tensor
    ) -> Tensor:
        if base_samples.shape != sample_shape + self.base_sample_shape:
            raise ValueError("The base sample shape does not match the posterior.")
        if sample_shape.numel() == 0 or self.X.numel() == 0:
            return self.X.new_empty(self._extended_shape(sample_shape))

        model, X = self.model, self.X
        q = X.shape[-2]
        n_batches = X.shape[:-2].numel()
        values: dict[str, Tensor] = {}
        for index, (node, node_model) in enumerate(zip(model._nodes, model._models)):
            node_space = node.surrogate._searchspace
            indices = (
                [
                    model._searchspace.comp_rep_columns.index(column)
                    for column in node_space.comp_rep_columns
                ]
                if node_space is not None
                else []
            )
            candidates = X.expand(sample_shape + X.shape) if node.parent_outputs else X
            inputs = [candidates[..., indices]] if indices else []
            inputs.extend(values[parent] for parent in node.parent_outputs)
            inputs_tensor = torch.cat(inputs, dim=-1)
            node_posterior = cast(Model, node_model).posterior(
                inputs_tensor.reshape(-1, q, inputs_tensor.shape[-1])
            )
            node_sampler = get_sampler(
                cast(TorchPosterior, node_posterior),
                sample_shape=torch.Size(),
                seed=0,
            )
            bases = base_samples[..., index]
            if node.parent_outputs:
                node_sample_shape = torch.Size()
                bases = bases.reshape(-1, q)
            else:
                node_sample_shape = sample_shape
                bases = bases.reshape(sample_shape + (n_batches, q))
            if isinstance(node_sampler, IndexSampler):
                underlying = node_posterior
                transforms = []
                while isinstance(underlying, TransformedPosterior):
                    transforms.append(underlying._sample_transform)
                    underlying = underlying._posterior
                if not isinstance(underlying, EnsemblePosterior):
                    raise IncompatibleSurrogateError(
                        "Index sampling requires an ensemble posterior."
                    )
                weights = torch.distributions.Categorical(
                    probs=underlying.weights.to(device=bases.device)
                ).probs.cumsum(dim=-1)
                # An ensemble draw selects one member for the entire q-batch.
                uniform = torch.special.ndtr(bases[..., 0]).unsqueeze(-1)
                bases = (
                    (uniform >= weights).sum(dim=-1).clamp_max(weights.shape[-1] - 1)
                )
                if not hasattr(underlying, "batch_shape"):
                    # Older BoTorch versions cannot select indices per batch.
                    if (
                        type(underlying).rsample_from_base_samples
                        is not EnsemblePosterior.rsample_from_base_samples
                    ):
                        raise IncompatibleSurrogateError(
                            "Custom ensemble sampling requires a newer BoTorch version."
                        )
                    batch = torch.arange(
                        underlying.values.shape[0], device=bases.device
                    )
                    samples = underlying.values[batch, bases]
                    for transform in reversed(transforms):
                        samples = transform(samples)
                    values[node.output] = samples.reshape(
                        sample_shape + X.shape[:-1] + (1,)
                    )
                    continue
            elif not isinstance(node_sampler, NormalMCSampler):
                raise IncompatibleSurrogateError(
                    f"Multi-step sampling does not support node {node.output!r} "
                    f"with sampler '{type(node_sampler).__name__}'."
                )
            samples = node_posterior.rsample_from_base_samples(node_sample_shape, bases)
            values[node.output] = samples.reshape(sample_shape + X.shape[:-1] + (1,))

        return torch.cat([values[name] for name in model._outputs], dim=-1)


@GetSampler.register(MultiStepPosterior)
def _get_multi_step_sampler(
    posterior: MultiStepPosterior, sample_shape: torch.Size, *, seed: int | None = None
) -> MCSampler:
    """Use BoTorch's normal sampler for the network's joint base samples."""
    return GetSampler.dispatch(MultivariateNormal)(
        posterior, sample_shape=sample_shape, seed=seed
    )
