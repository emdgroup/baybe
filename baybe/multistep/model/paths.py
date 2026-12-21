"""Deterministic posterior paths through a multi-step network.

A path draws every node posterior once and reuses parent outputs at forks,
so one sample is one coherent network realization.
"""

from __future__ import annotations

import gc
import hashlib
from copy import copy
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from attrs import define, field
from typing_extensions import override

from baybe.exceptions import IncompatibilityError

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from botorch.models.model import Model
    from botorch.models.model import Model as _ModelBase
    from botorch.posteriors.posterior import Posterior
    from botorch.posteriors.posterior import Posterior as _PosteriorBase
    from botorch.sampling.base import MCSampler
    from gpytorch.models import ExactGP
    from torch import Tensor

    from ..dag import MultiStepNode
    from .network import _MultiStepModelBase

else:
    _ModelBase = object
    _PosteriorBase = object


def _snapshot_model(model: MultiStepModel) -> MultiStepModel:
    """Retain the published fit context without copying or evaluating node models."""
    snapshot = copy(model)
    snapshot._modules = model._modules.copy()
    snapshot._node_models = model._node_models.copy()
    snapshot._loop_component_models = model._loop_component_models.copy()
    snapshot._node_surrogates = {
        name: surrogates.copy() for name, surrogates in model._node_surrogates.items()
    }
    snapshot._feasibility_models = model._feasibility_models.copy()
    snapshot._feasibility_feature_names = {
        name: feature_names.copy()
        for name, feature_names in model._feasibility_feature_names.items()
    }
    snapshot._dag_feasibility_model = model._dag_feasibility_model
    snapshot._latent_model = model._latent_model
    return snapshot


@define(frozen=True, slots=False, eq=False)
class _NetworkPosteriorBase(_PosteriorBase):
    """Propagate samples from the local BoTorch posteriors through the DAG.

    Each network base sample contains one seed per node. The corresponding
    local BoTorch sampler owns the actual posterior-specific base samples.
    For DAGs with loop blocks, those seeds instead select fixed pathwise GP
    functions that are reused throughout each block's fixed-point iteration.

    The BoTorch :class:`~botorch.posteriors.posterior.Posterior` base is added by
    :func:`_get_network_posterior_class` so that importing this module does not
    load BoTorch.
    """

    model: MultiStepModel = field(converter=_snapshot_model)
    """The fitted network supplying local models and input bookkeeping."""

    X: Tensor = field()
    """Candidate configurations in computational representation."""

    output_indices: tuple[int, ...] | None = field(default=None)
    """Optional graph-output indices to expose, in the requested order."""

    def __attrs_post_init__(self) -> None:
        """Validate the network context without evaluating any node posterior.

        Raises:
            IncompatibilityError: If candidate values are non-finite.
            ModelNotTrainedError: If any node model is missing.
        """
        import torch

        self.model._validate_fitted()
        if not torch.isfinite(self.X).all():
            raise IncompatibilityError("Network candidates must be finite.")

    @property
    @override
    def base_sample_shape(self) -> torch.Size:
        """The number of independent node-sampler seeds per network path."""
        import torch

        return torch.Size([self.model.num_nodes])

    @property
    @override
    def batch_range(self) -> tuple[int, int]:
        """No candidate batch axes are stored in the network seed tensor."""
        return (0, 0)

    @property
    def batch_shape(self) -> torch.Size:
        """The candidate batch shape, including any supplied fantasy axes."""
        return self.X.shape[:-2]

    @property
    @override
    def device(self) -> torch.device:
        """The device of the candidate configurations."""
        return self.X.device

    @property
    @override
    def dtype(self) -> torch.dtype:
        """The dtype of the candidate configurations."""
        return self.X.dtype

    @property
    def mean(self) -> Tensor:
        """The deterministic Monte-Carlo estimate of the final-output means."""
        return self._moment_samples.mean(dim=0)

    @cached_property
    def _moment_samples(self) -> Tensor:
        """The shared network draws used to estimate posterior moments."""
        import torch

        return self.draw_outcomes(
            torch.Size([self.model.num_network_samples]),
            sampling_seed=self.model.sampling_seed,
        )[0]

    @property
    def variance(self) -> Tensor:
        """The sample variance of the final outputs, or zero for a single draw."""
        return self._moment_samples.var(
            dim=0, unbiased=self._moment_samples.shape[0] > 1
        )

    def _draw_from_base_samples(
        self,
        sample_shape: torch.Size,
        base_samples: Tensor,
        *,
        include_feasibility: bool = False,
        path_batch_size: int | None = None,
        _sampling_cache: _NetworkSamplingCache | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Propagate local samples and optionally compute success weights.

        Args:
            sample_shape: The independent network-sample axes.
            base_samples: Integer node-sampler seeds for each network path.
            include_feasibility: Whether to accumulate local success probabilities.
            path_batch_size: Maximum paths evaluated together, or automatic selection.
            _sampling_cache: Optional acquisition-local random-base cache.

        Returns:
            Complete network outputs and the corresponding success weights.

        Raises:
            IncompatibilityError: If the base samples have incompatible shapes or
                non-finite values, or local node sampling is incompatible.
        """
        import torch

        expected_shape = sample_shape + self.base_sample_shape
        if base_samples.shape != expected_shape or base_samples.dtype != torch.long:
            raise IncompatibilityError(
                "Network base samples must be integer node-sampler seeds with "
                f"shape {tuple(expected_shape)}, got {tuple(base_samples.shape)} "
                f"and dtype {base_samples.dtype}. Use the network's BoTorch sampler."
            )
        if (base_samples < 0).any():
            raise IncompatibilityError(
                "Network node-sampler seeds must be nonnegative."
            )
        n_paths = sample_shape.numel()
        if n_paths < 1:
            raise IncompatibilityError("The network requires at least one sample path.")
        path_seeds = base_samples.reshape(n_paths, self.model.num_nodes)
        if any(node.loop_block is not None for node in self.model.dag.nodes) and not (
            self.model._has_fixed_path_models
        ):
            samples, weights = _propagate_loop_network_paths(
                self.model,
                self.X,
                path_seeds,
                include_feasibility=include_feasibility,
            )
        else:
            samples, weights = _propagate_network_samples(
                self.model,
                self.X,
                path_seeds,
                include_feasibility=include_feasibility,
                path_batch_size=(
                    _automatic_path_batch_size(self.model)
                    if path_batch_size is None
                    else path_batch_size
                ),
                _sampling_cache=_sampling_cache,
            )
        full_shape = (
            sample_shape + self.X.shape[:-1] + torch.Size([self.model.num_outputs])
        )
        samples = samples.reshape(full_shape)
        if self.output_indices is not None:
            samples = samples[..., list(self.output_indices)]
        return (
            samples,
            weights.reshape(sample_shape + self.X.shape[:-1]),
        )

    @override
    def _extended_shape(self, sample_shape: torch.Size | None = None) -> torch.Size:
        import torch

        shape = torch.Size() if sample_shape is None else sample_shape
        n_outputs = (
            self.model.num_outputs
            if self.output_indices is None
            else len(self.output_indices)
        )
        return shape + self.X.shape[:-1] + torch.Size([n_outputs])

    def draw_outcomes(
        self,
        sample_shape: torch.Size,
        *,
        sampling_seed: int | None = None,
        include_feasibility: bool = False,
        path_batch_size: int | None = None,
        _sampling_cache: _NetworkSamplingCache | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Draw complete network paths and optional conditional success weights.

        Args:
            sample_shape: Shape of the independent network draws.
            sampling_seed: Optional seed for the network sampler.
            include_feasibility: Whether to accumulate local success probabilities.
            path_batch_size: Maximum paths evaluated together, or automatic selection.
            _sampling_cache: Optional acquisition-local random-base cache.

        Returns:
            Final-output draws and success weights with matching sample/batch/q axes.
        """
        sampler = _make_network_sampler(self, sample_shape, seed=sampling_seed)
        return self._draw_from_base_samples(
            sample_shape,
            _make_network_base_samples(
                self, sample_shape, sampler.seed, _sampling_cache=_sampling_cache
            ),
            include_feasibility=include_feasibility,
            path_batch_size=path_batch_size,
            _sampling_cache=_sampling_cache,
        )

    @override
    def rsample(self, sample_shape: torch.Size | None = None) -> Tensor:
        import torch

        shape = torch.Size([1]) if sample_shape is None else sample_shape
        return self.draw_outcomes(shape)[0]

    @override
    def rsample_from_base_samples(
        self, sample_shape: torch.Size, base_samples: Tensor
    ) -> Tensor:
        return self._draw_from_base_samples(sample_shape, base_samples)[0]


def _make_network_sampler(
    posterior: _NetworkPosteriorBase,
    sample_shape: torch.Size,
    *,
    seed: int | None = None,
) -> MCSampler:
    """Create a sampler that delegates each local draw to BoTorch.

    Args:
        posterior: The network posterior for sampler dispatch.
        sample_shape: The independent network-sample axes.
        seed: Optional seed for the node-sampler seeds.

    Returns:
        A sampler over complete network paths.
    """
    return _get_network_sampler_class()(sample_shape=sample_shape, seed=seed)


def _make_network_base_samples(
    posterior: Posterior,
    sample_shape: torch.Size,
    seed: int,
    *,
    _sampling_cache: _NetworkSamplingCache | None = None,
) -> Tensor:
    """Draw independent, reproducible seeds for local node samplers."""
    import torch

    shape = sample_shape + posterior.base_sample_shape
    key = (seed, shape)
    if _sampling_cache is not None and key in _sampling_cache.network_seeds:
        return _sampling_cache.network_seeds[key]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    seeds = torch.randint(0, 2**31, shape, generator=generator)
    if _sampling_cache is not None:
        _sampling_cache.network_seeds[key] = seeds
    return seeds


@define(eq=False, slots=False)
class _NetworkSamplingCache:
    """Keep only random bases for the lifetime of one acquisition or sampler."""

    network_seeds: dict[tuple[int, torch.Size], Tensor] = field(factory=dict)
    """Independent node seeds, keyed by their seed and shape."""

    samplers: dict[tuple[Any, ...], MCSampler] = field(factory=dict)
    """Reusable native samplers; never posterior values or candidate tensors."""


def _sampler_posterior_signature(posterior: Posterior) -> tuple[Any, ...] | None:
    """Describe built-in Gaussian sampler inputs without retaining a posterior."""
    import torch
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from botorch.posteriors.posterior_list import PosteriorList
    from botorch.posteriors.transformed import TransformedPosterior
    from gpytorch.distributions import MultitaskMultivariateNormal, MultivariateNormal

    if type(posterior) is TransformedPosterior:
        nested = _sampler_posterior_signature(posterior._posterior)
        return None if nested is None else (type(posterior), nested)
    if type(posterior) is PosteriorList:
        nested = tuple(
            _sampler_posterior_signature(item) for item in posterior.posteriors
        )
        return (
            None if any(item is None for item in nested) else (type(posterior), nested)
        )
    if type(posterior) is not GPyTorchPosterior or type(posterior.distribution) not in (
        MultivariateNormal,
        MultitaskMultivariateNormal,
    ):
        return None
    shape = posterior.base_sample_shape
    start, end = posterior.batch_range
    collapsed = shape[:start] + torch.Size([1] * len(shape[start:end])) + shape[end:]
    return (
        type(posterior),
        collapsed,
        posterior.batch_range,
        posterior.device,
        posterior.dtype,
    )


def _make_node_sampler(
    posterior: Posterior,
    sample_shape: torch.Size,
    seed: int,
) -> MCSampler:
    """Create a native sampler with independent seeds for list components."""
    from botorch.posteriors.posterior_list import PosteriorList
    from botorch.posteriors.torch import TorchPosterior
    from botorch.sampling.get_sampler import get_sampler
    from botorch.sampling.list_sampler import ListSampler

    if type(posterior) is PosteriorList:
        # BoTorch's list sampler reuses one seed for every component, which
        # couples independent outputs. Derive distinct seeds per component.
        return ListSampler(
            *(
                _make_node_sampler(
                    component,
                    sample_shape,
                    seed
                    if index == 0
                    else _derive_seed(seed, "posterior-component", str(index)),
                )
                for index, component in enumerate(posterior.posteriors)
            )
        )
    return get_sampler(cast(TorchPosterior, posterior), sample_shape, seed=seed)


def _get_node_sampler(
    posterior: Posterior,
    sample_shape: torch.Size,
    seed: int,
    *,
    _sampling_cache: _NetworkSamplingCache | None = None,
) -> MCSampler:
    """Reuse compatible Gaussian bases while leaving other samplers unchanged."""
    from botorch.sampling.list_sampler import ListSampler
    from botorch.sampling.normal import IIDNormalSampler, SobolQMCNormalSampler

    signature = (
        _sampler_posterior_signature(posterior) if _sampling_cache is not None else None
    )
    key = (seed, sample_shape, signature)
    if (
        _sampling_cache is not None
        and signature is not None
        and key in _sampling_cache.samplers
    ):
        return _sampling_cache.samplers[key]
    sampler = _make_node_sampler(posterior, sample_shape, seed)

    def reusable(item: MCSampler) -> bool:
        if type(item) is ListSampler:
            return all(reusable(cast("MCSampler", child)) for child in item.samplers)
        return type(item) in (IIDNormalSampler, SobolQMCNormalSampler)

    if _sampling_cache is not None and signature is not None and reusable(sampler):
        _sampling_cache.samplers[key] = sampler
    return sampler


@lru_cache(maxsize=1)
def _get_network_sampler_class() -> type[MCSampler]:
    """Create the BoTorch sampler that coordinates local node samplers."""
    from botorch.sampling.base import MCSampler

    class _NetworkSampler(MCSampler):
        """Retain independent node seeds for reproducible network paths."""

        base_samples: Tensor | None

        @override
        def __init__(self, sample_shape: torch.Size, seed: int | None = None) -> None:
            super().__init__(sample_shape=sample_shape, seed=seed)
            self._sampling_cache = _NetworkSamplingCache()

        def _construct_base_samples(self, posterior: Posterior) -> None:
            """Create a fixed seed for every path and node."""
            shape = self.sample_shape + posterior.base_sample_shape
            if self.base_samples is None or self.base_samples.shape != shape:
                self.register_buffer(
                    "base_samples",
                    _make_network_base_samples(posterior, self.sample_shape, self.seed),
                )

        @override
        def forward(self, posterior: Posterior) -> Tensor:
            self._construct_base_samples(posterior)
            base_samples = self.base_samples
            assert base_samples is not None
            from botorch.posteriors.transformed import TransformedPosterior

            def draw(current: Posterior) -> Tensor:
                if type(current) is TransformedPosterior:
                    return current._sample_transform(draw(current._posterior))
                if type(current) is _get_network_posterior_class():
                    return current._draw_from_base_samples(
                        self.sample_shape,
                        base_samples,
                        _sampling_cache=self._sampling_cache,
                    )[0]
                return current.rsample_from_base_samples(
                    sample_shape=self.sample_shape, base_samples=base_samples
                )

            return draw(posterior)

        @override
        def _update_base_samples(
            self, posterior: Posterior, base_sampler: MCSampler
        ) -> None:
            self._instance_check(base_sampler)
            self._construct_base_samples(posterior)
            assert self.base_samples is not None
            previous = cast("Tensor | None", base_sampler.base_samples)
            if previous is not None:
                if self.base_samples.shape != previous.shape:
                    raise IncompatibilityError(
                        "Cannot reuse network base samples with different shapes."
                    )
                self.base_samples = previous.detach().clone()

    return _NetworkSampler


@lru_cache(maxsize=1)
def _get_network_posterior_class() -> type[_NetworkPosteriorBase]:
    """Create the BoTorch posterior subclass on first use.

    Returns:
        A posterior class combining the network implementation with BoTorch's
        :class:`~botorch.posteriors.posterior.Posterior` interface.
    """
    from botorch.posteriors.posterior import Posterior
    from botorch.sampling.get_sampler import GetSampler

    class _NetworkPosterior(_NetworkPosteriorBase, Posterior):
        """A BoTorch-compatible lazy network posterior."""

    _NetworkPosterior.__qualname__ = "_NetworkPosterior"
    GetSampler.register(_NetworkPosterior)(_make_network_sampler)
    return _NetworkPosterior


def _make_network_posterior(
    model: MultiStepModel,
    X: Tensor,
    *,
    output_indices: tuple[int, ...] | None = None,
) -> _NetworkPosteriorBase:
    """Instantiate the lazy network posterior.

    Args:
        model: The fitted network supplying local models and input bookkeeping.
        X: Candidate configurations in computational representation.
        output_indices: Optional graph-output indices to expose, in order.

    Returns:
        A posterior over complete network paths, optionally restricted to the
        requested graph outputs.
    """
    return _get_network_posterior_class()(model, X, output_indices=output_indices)


def _derive_seed(base_seed: int, node_name: str, purpose: str) -> int:
    """Separate local observations from complete network-path randomness.

    Args:
        base_seed: The model- or policy-level seed.
        node_name: The node whose observations are sampled.
        purpose: The observation sampling domain.

    Returns:
        A stable unsigned 32-bit seed.
    """
    payload = f"{base_seed}:{node_name}:{purpose}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _latent_path_noise(
    path_seeds: Tensor,
    node_name: str,
    reference: Tensor,
) -> Tensor:
    """Draw fixed standard-normal sidecar noise per path and node seed.

    Args:
        path_seeds: One local path seed per network path.
        node_name: The node whose transition noise is drawn.
        reference: Tensor supplying device and dtype for the noise.

    Returns:
        One standard-normal noise value per path.
    """
    import torch

    rows = []
    for seed in path_seeds.tolist():
        generator = torch.Generator().manual_seed(
            _derive_seed(int(seed), node_name, "latent-state")
        )
        rows.append(torch.randn((), generator=generator, dtype=torch.double))
    return torch.stack(rows).to(dtype=reference.dtype, device=reference.device)


def _sample_node_posterior(
    model: Model,
    inputs: Tensor,
    sampling_seed: int,
    *,
    posterior: Posterior | None = None,
    _sampling_cache: _NetworkSamplingCache | None = None,
) -> Tensor:
    """Draw a joint local output using the posterior's native BoTorch sampler.

    Args:
        model: The fitted node model, which may bundle multiple outputs.
        inputs: Node inputs with shape ``(*batch_shape, q, d)``.
        sampling_seed: Seed for the native local sampler.
        posterior: Optional posterior already evaluated at these inputs.
        _sampling_cache: Optional acquisition-local random-base cache.

    Returns:
        Node samples with shape ``(*batch_shape, q, num_outputs)``.

    Raises:
        IncompatibilityError: If no native sampler is available or the resulting
            sample shape is unsupported.
    """
    import torch

    if posterior is None:
        posterior = model.posterior(inputs, observation_noise=False)
    try:
        sampler = _get_node_sampler(
            posterior, torch.Size(), sampling_seed, _sampling_cache=_sampling_cache
        )
        samples = sampler(posterior)
    except NotImplementedError as ex:
        raise IncompatibilityError(
            f"The posterior of node model '{type(model).__name__}' does not "
            "support the native BoTorch sampling required by the network."
        ) from ex

    expected_shape = (*inputs.shape[:-1], model.num_outputs)
    if tuple(samples.shape) != expected_shape:
        raise IncompatibilityError(
            f"Sampling the fitted model of type '{type(model).__name__}' produced "
            f"shape {tuple(samples.shape)}, expected {expected_shape}."
        )
    return samples


def _sample_seeded_posteriors(
    posterior: Posterior,
    samplers: tuple[MCSampler, ...],
    *,
    inputs_include_paths: bool,
) -> Tensor:
    """Combine native per-path base samples into a single posterior draw.

    Args:
        posterior: The node posterior, optionally including a leading path batch.
        samplers: One native sampler with the original seed per path.
        inputs_include_paths: Whether paths occupy the leading posterior batch axis
            rather than a new sample axis.

    Returns:
        Joint node samples with a leading path axis.

    Raises:
        IncompatibilityError: If the posterior uses unsupported native samplers.
    """
    import torch
    from botorch.posteriors.posterior_list import PosteriorList
    from botorch.sampling.list_sampler import ListSampler
    from botorch.sampling.normal import NormalMCSampler

    if isinstance(posterior, PosteriorList) and all(
        isinstance(sampler, ListSampler) for sampler in samplers
    ):
        return posterior._reshape_and_cat(
            tensors=[
                _sample_seeded_posteriors(
                    component,
                    tuple(
                        cast(
                            "MCSampler",
                            cast("ListSampler", sampler).samplers[index],
                        )
                        for sampler in samplers
                    ),
                    inputs_include_paths=inputs_include_paths,
                )
                for index, component in enumerate(posterior.posteriors)
            ]
        )
    if not all(isinstance(sampler, NormalMCSampler) for sampler in samplers):
        raise IncompatibilityError(
            "Batched network paths require native normal base-sample samplers, "
            f"but found posterior '{type(posterior).__name__}'. "
            "Use 'path_batch_size=1' for other posterior types."
        )

    base_samples: list[Tensor] = []
    for sampler in samplers:
        normal_sampler = cast(NormalMCSampler, sampler)
        normal_sampler._construct_base_samples(posterior)
        base = cast("Tensor | None", normal_sampler.base_samples)
        assert base is not None
        base_samples.append(base)
    if inputs_include_paths:
        combined = torch.cat(base_samples, dim=0)
        sample_shape = torch.Size()
    else:
        combined = torch.stack(base_samples)
        sample_shape = torch.Size([len(samplers)])
    return posterior.rsample_from_base_samples(
        sample_shape=sample_shape,
        base_samples=combined.expand(sample_shape + posterior.base_sample_shape),
    )


def _sample_node_posterior_batch(
    model: Model,
    inputs: Tensor,
    seeds: Tensor,
    *,
    inputs_include_paths: bool,
    posterior: Posterior | None = None,
    _sampling_cache: _NetworkSamplingCache | None = None,
) -> Tensor:
    """Evaluate Gaussian node paths together without changing their randomness.

    Args:
        model: The fitted node model.
        inputs: Computational inputs, optionally including a leading path batch.
        seeds: The original native sampler seed of each path.
        inputs_include_paths: Whether inputs include a leading path batch.
        posterior: Optional posterior already evaluated at these inputs.
        _sampling_cache: Optional acquisition-local random-base cache.

    Returns:
        Joint node samples with a leading path axis.

    Raises:
        IncompatibilityError: If sampling is unsupported or returns an invalid shape.
    """
    import torch

    if posterior is None:
        posterior = model.posterior(inputs, observation_noise=False)
    try:
        samplers = tuple(
            _get_node_sampler(
                posterior, torch.Size(), int(seed), _sampling_cache=_sampling_cache
            )
            for seed in seeds
        )
        samples = _sample_seeded_posteriors(
            posterior, samplers, inputs_include_paths=inputs_include_paths
        )
    except NotImplementedError as ex:
        raise IncompatibilityError(
            f"The posterior of node model '{type(model).__name__}' does not "
            "support native base samples for batched network paths."
        ) from ex
    expected_shape = (
        (*inputs.shape[:-1], model.num_outputs)
        if inputs_include_paths
        else (len(seeds), *inputs.shape[:-1], model.num_outputs)
    )
    if tuple(samples.shape) != expected_shape:
        raise IncompatibilityError(
            f"Sampling the fitted model of type '{type(model).__name__}' produced "
            f"shape {tuple(samples.shape)}, expected {expected_shape}."
        )
    return samples


def _validate_path_models(model: MultiStepModel) -> None:
    """Validate the node models that pathwise sampling can represent.

    The paths require one unbatched scalar ExactGP per node output, a Gaussian
    likelihood, and an RBF, Matérn, or nested Scale kernel.

    Args:
        model: The fitted DAG network whose node models are used for paths.

    Raises:
        IncompatibilityError: If a node output uses an unsupported GP, likelihood,
            kernel, or batch shape.
    """
    import torch
    from botorch.models.model_list_gp_regression import ModelListGP
    from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
    from gpytorch.likelihoods import _GaussianLikelihoodBase
    from gpytorch.models import ExactGP

    def is_supported_kernel(kernel: Any) -> bool:
        """Check the finite-feature paths supported by BoTorch."""
        if isinstance(kernel, (RBFKernel, MaternKernel)):
            return True
        return isinstance(kernel, ScaleKernel) and is_supported_kernel(
            kernel.base_kernel
        )

    for node_name in model.dag.topological_order:
        node = model.dag.node_by_name[node_name]
        models_to_validate: tuple[tuple[str, tuple[str, ...], Any], ...]
        loop_block = getattr(node, "loop_block", None)
        if loop_block is None:
            models_to_validate = (
                (node_name, node.output_names, model.get_node_model(node_name)),
            )
        else:
            models_to_validate = tuple(
                (
                    f"{node_name}::{component.name}",
                    component.output_names,
                    model.get_loop_component_model(node_name, component.name),
                )
                for component in loop_block.components
            )
        for model_name, output_names, node_model in models_to_validate:
            components = (
                tuple(node_model.models)
                if isinstance(node_model, ModelListGP)
                else (node_model,)
            )
            if len(components) != len(output_names):
                raise IncompatibilityError(
                    f"Posterior paths for node '{model_name}' require one scalar GP "
                    f"per output; found {len(components)} models for "
                    f"{len(output_names)} outputs."
                )
            for output_name, component in zip(output_names, components, strict=True):
                if not isinstance(component, ExactGP):
                    raise IncompatibilityError(
                        f"Posterior paths require an unbatched scalar ExactGP for node "
                        f"'{model_name}', output '{output_name}'; found "
                        f"'{type(component).__name__}'."
                    )
                batch_shape = cast("torch.Size", component.batch_shape)
                if batch_shape != torch.Size():
                    raise IncompatibilityError(
                        f"Posterior paths require an unbatched scalar ExactGP for node "
                        f"'{model_name}', output '{output_name}'; found batch shape "
                        f"{tuple(batch_shape)}."
                    )
                likelihood = getattr(component, "likelihood", None)
                if not isinstance(likelihood, _GaussianLikelihoodBase):
                    raise IncompatibilityError(
                        f"Posterior paths require a Gaussian likelihood for node "
                        f"'{model_name}', output '{output_name}'; found "
                        f"'{type(likelihood).__name__}'."
                    )
                if not is_supported_kernel(component.covar_module):
                    raise IncompatibilityError(
                        f"Posterior paths support only RBF, Matérn, and nested Scale "
                        f"kernels for node '{model_name}', output '{output_name}'; "
                        f"found '{type(component.covar_module).__name__}'."
                    )


def _draw_node_path(
    component: ExactGP,
    *,
    seed: int,
    prior_sampler: Callable[..., Any] | None = None,
) -> Any:
    """Draw one deterministic posterior path for a single node output.

    Args:
        component: The fitted single-output model of one node output.
        seed: The local seed owning this path's random features.
        prior_sampler: Optional ``draw_kernel_feature_paths``-compatible callable
            selecting the pathwise prior.

    Returns:
        A callable path with a fixed random realization.
    """
    import torch
    from botorch.sampling.pathwise.posterior_samplers import draw_matheron_paths
    from botorch.sampling.pathwise.prior_samplers import (
        TPathwisePriorSampler,
        draw_kernel_feature_paths,
    )

    sampler: TPathwisePriorSampler = cast(
        "TPathwisePriorSampler",
        draw_kernel_feature_paths if prior_sampler is None else prior_sampler,
    )
    reference = next(component.parameters(), None)
    device = torch.device("cpu") if reference is None else reference.device
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    targets = cast("Tensor | None", getattr(component, "train_targets", None))
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if targets is not None and targets.numel() == 0:
            return sampler(component, torch.Size([1]))
        return draw_matheron_paths(
            component,
            sample_shape=torch.Size([1]),
            prior_sampler=sampler,
        )


def _make_path_node_model(
    paths: tuple[Any, ...],
    output_names: tuple[str, ...],
    node_name: str,
    *,
    allow_nonfinite: bool = False,
) -> Model:
    """Wrap fixed output paths as one deterministic node model.

    Args:
        paths: Fixed scalar output functions for the node.
        output_names: Public output names used in validation messages.
        node_name: Name of the node owning these paths.
        allow_nonfinite: Whether a Broyden residual evaluation may inspect numeric
            NaN or infinity values before classifying the trial.

    Returns:
        A deterministic BoTorch model over the fixed output functions.
    """
    import torch
    from botorch.models.deterministic import GenericDeterministicModel

    def evaluate(inputs: Tensor) -> Tensor:
        output_values = []
        for output_name, path in zip(output_names, paths, strict=True):
            path_values = path(inputs)
            expected_shape = inputs.shape[:-1]
            if tuple(path_values.shape) != expected_shape:
                raise IncompatibilityError(
                    f"Posterior path for node '{node_name}', output "
                    f"'{output_name}' returned shape {tuple(path_values.shape)}, "
                    f"expected {expected_shape}."
                )
            if not allow_nonfinite and not torch.isfinite(path_values).all():
                raise IncompatibilityError(
                    f"Posterior path for node '{node_name}', output "
                    f"'{output_name}' returned nonfinite values."
                )
            output_values.append(path_values.unsqueeze(-1))
        return torch.cat(output_values, dim=-1)

    return GenericDeterministicModel(evaluate, num_outputs=len(paths))


def _make_path_snapshot(
    model: MultiStepModel,
    *,
    seed_for: Callable[[str, int], int],
    prior_sampler: Callable[..., Any] | None = None,
    _models_validated: bool = False,
) -> MultiStepModel:
    """Return a snapshot whose node models evaluate fixed posterior paths.

    Args:
        model: The fitted network model.
        seed_for: Maps ``(node_name, output_index)`` to the path's local seed.
        prior_sampler: Optional ``draw_kernel_feature_paths``-compatible callable
            selecting the pathwise prior.
        _models_validated: Whether the fitted models were validated by the caller.

    Returns:
        A model snapshot that propagates the drawn paths deterministically.
    """
    from botorch.models.model_list_gp_regression import ModelListGP

    if not _models_validated:
        _validate_path_models(model)
    snapshot = _snapshot_model(model)
    for node_name in model.dag.topological_order:
        node = model.dag.node_by_name[node_name]
        if node.loop_block is not None:
            output_index = 0
            for component in node.loop_block.components:
                node_model = model.get_loop_component_model(node_name, component.name)
                components = tuple(
                    cast("ExactGP", item)
                    for item in (
                        node_model.models
                        if isinstance(node_model, ModelListGP)
                        else (node_model,)
                    )
                )
                paths = tuple(
                    _draw_node_path(
                        component_model,
                        seed=seed_for(node_name, output_index + local_index),
                        prior_sampler=prior_sampler,
                    )
                    for local_index, component_model in enumerate(components)
                )
                snapshot._loop_component_models[(node_name, component.name)] = (
                    _make_path_node_model(
                        paths,
                        component.output_names,
                        f"{node_name}::{component.name}",
                        allow_nonfinite=True,
                    )
                )
                output_index += len(component.output_names)
            continue

        node_model = model.get_node_model(node_name)
        components = tuple(
            cast("ExactGP", component)
            for component in (
                node_model.models
                if isinstance(node_model, ModelListGP)
                else (node_model,)
            )
        )
        output_names = model.dag.node_by_name[node_name].output_names
        paths = tuple(
            _draw_node_path(
                component,
                seed=seed_for(node_name, output_index),
                prior_sampler=prior_sampler,
            )
            for output_index, component in enumerate(components)
        )
        snapshot._node_models[node_name] = _make_path_node_model(
            paths, output_names, node_name
        )
    snapshot._has_fixed_path_models = True
    return snapshot


def _make_terminal_path_value(
    model: MultiStepModel,
    *,
    seed: int,
) -> Callable[[Tensor], Tensor]:
    """Fix one network path and return its terminal utility function.

    The path is drawn once, so repeated evaluations evaluate the same
    deterministic function of the candidate configuration instead of redrawing
    the node paths.

    Args:
        model: The fitted network model.
        seed: The seed owning this path's random features.

    Returns:
        A function mapping candidates with shape ``(*batch..., q, d)`` to terminal
        utilities with shape ``(*batch..., q)``.
    """
    from ..acquisition.kgfn.gain import compute_terminal_means_from_network_samples

    _validate_sampling_seed(seed)
    snapshot = _make_path_snapshot(
        model,
        seed_for=lambda node_name, output_index: _derive_seed(
            seed, node_name, f"path:{output_index}"
        ),
    )

    def value(X: Tensor) -> Tensor:
        samples = snapshot.draw_network_samples(X, 1, sampling_seed=0)
        values = compute_terminal_means_from_network_samples(model.dag, samples)
        return values.reshape(*X.shape[:-2], X.shape[-2])

    return value


def _validate_sampling_seed(sampling_seed: int) -> None:
    """Reject seeds that cannot drive the deterministic local draws."""
    if (
        not isinstance(sampling_seed, int)
        or isinstance(sampling_seed, bool)
        or sampling_seed < 0
    ):
        raise ValueError(
            f"'sampling_seed' must be a nonnegative integer, got {sampling_seed!r}."
        )


def _automatic_path_batch_size(model: MultiStepModel) -> int:
    """Select batching only for built-in GP posteriors known to support it."""
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms.input import ChainedInputTransform, Normalize
    from botorch.models.transforms.outcome import (
        ChainedOutcomeTransform,
        Log,
        Standardize,
    )

    def supported_input_transform(transform: Any) -> bool:
        if type(transform) is ChainedInputTransform:
            return all(supported_input_transform(item) for item in transform.values())
        return transform is None or type(transform) is Normalize

    def supported_outcome_transform(transform: Any) -> bool:
        if type(transform) is ChainedOutcomeTransform:
            return all(supported_outcome_transform(item) for item in transform.values())
        return transform is None or type(transform) in (Log, Standardize)

    def supported_model(node_model: Model) -> bool:
        if type(node_model) is ModelListGP:
            return all(
                supported_model(cast("Model", component))
                for component in node_model.models
            )
        if type(node_model) is not SingleTaskGP:
            return False
        return (
            supported_input_transform(getattr(node_model, "input_transform", None))
            and supported_outcome_transform(
                getattr(node_model, "outcome_transform", None)
            )
            and all(
                type(component).__module__.startswith(
                    ("gpytorch.", "botorch.", "torch.")
                )
                for part in (
                    node_model.covar_module,
                    node_model.mean_module,
                    node_model.likelihood,
                )
                for component in part.modules()
            )
        )

    if model._has_fixed_path_models or any(
        node.loop_block is not None for node in model.dag.nodes
    ):
        return 1
    return (
        16 if all(supported_model(item) for item in model._node_models.values()) else 1
    )


def _draw_network_paths(
    model: MultiStepModel,
    X: Tensor,
    n_paths: int,
    *,
    sampling_seed: int,
    include_feasibility: bool,
    path_batch_size: int | None = None,
    _sampling_cache: _NetworkSamplingCache | None = None,
) -> tuple[Tensor, Tensor]:
    """Forward-sample complete paths using one seed per local node.

    Args:
        model: The fitted network model.
        X: Validated candidates with shape ``(batch..., q, d)``.
        n_paths: The number of network paths.
        sampling_seed: The base seed for all node draws.
        include_feasibility: Whether to accumulate network success weights.
        path_batch_size: Maximum number of paths evaluated together, or automatic.
        _sampling_cache: Optional acquisition-local random-base cache.

    Returns:
        Output samples with shape ``(n_paths, *batch_shape, q, num_outputs)`` and
        success weights with shape ``(n_paths, *batch_shape, q)``.

    Raises:
        ValueError: If ``n_paths``, ``sampling_seed``, or ``path_batch_size``
            is invalid.
        ModelNotTrainedError: If a node model is missing.
        IncompatibilityError: If node features or fitted model batch shapes are
            incompatible.
    """
    import torch

    if not isinstance(n_paths, int) or isinstance(n_paths, bool) or n_paths < 1:
        raise ValueError(f"'n_paths' must be a positive integer, got {n_paths!r}.")
    _validate_sampling_seed(sampling_seed)
    if path_batch_size is None:
        path_batch_size = _automatic_path_batch_size(model)
    elif (
        not isinstance(path_batch_size, int)
        or isinstance(path_batch_size, bool)
        or path_batch_size < 1
    ):
        raise ValueError(
            f"'path_batch_size' must be a positive integer, got {path_batch_size!r}."
        )
    posterior = _make_network_posterior(model, X)
    sample_shape = torch.Size([n_paths])
    return posterior._draw_from_base_samples(
        sample_shape,
        _make_network_base_samples(
            posterior, sample_shape, sampling_seed, _sampling_cache=_sampling_cache
        ),
        include_feasibility=include_feasibility,
        path_batch_size=path_batch_size,
        _sampling_cache=_sampling_cache,
    )


def _propagate_network_samples(
    model: MultiStepModel,
    X: Tensor,
    base_samples: Tensor,
    *,
    include_feasibility: bool,
    path_batch_size: int = 1,
    _sampling_cache: _NetworkSamplingCache | None = None,
) -> tuple[Tensor, Tensor]:
    """Forward-propagate one complete DAG path per supplied base sample.

    Args:
        model: The fitted network context.
        X: Global candidate configurations in computational representation.
        base_samples: Local sampler seeds with shape ``(n_paths, n_nodes)``.
        include_feasibility: Whether to accumulate conditional success probabilities.
        path_batch_size: Maximum number of paths evaluated together.
        _sampling_cache: Optional acquisition-local random-base cache.

    Returns:
        Final-output draws and success weights with aligned path/batch/q axes.

    Raises:
        IncompatibilityError: If local features or node posteriors are
            incompatible with the requested network paths.
    """
    import torch

    latent = model._latent_model
    full_index = model._full_comp_rep_index
    layouts: dict[
        str,
        tuple[dict[str, str], dict[str, tuple[str, int]], tuple[str, ...]],
    ] = {}
    for node_name in model._node_names:
        node = model.dag.node_by_name[node_name]
        parameter_columns = {
            column: column for column in model.dag._node_own_comp_rep_columns(node)
        }
        output_columns: dict[str, tuple[str, int]] = {}
        for feature in model.dag.context._features(node):
            if feature.parameter is None:
                owner_name = feature.path[-1]
                owner = model.dag.node_by_name[owner_name]
                try:
                    output_index = owner.output_names.index(feature.source)
                except ValueError as ex:
                    raise IncompatibilityError(
                        f"History feature '{feature.name}' refers to undeclared output "
                        f"'{feature.source}' of node '{owner_name}'."
                    ) from ex
                output_columns[feature.name] = (owner_name, output_index)
            else:
                local_parameter = feature.make_parameter()
                parameter_columns.update(
                    zip(
                        local_parameter.comp_rep_columns,
                        feature.parameter.comp_rep_columns,
                    )
                )
        layouts[node_name] = (
            parameter_columns,
            output_columns,
            ()
            if node.loop_block is not None
            else model.get_node_model_columns(node_name),
        )
    paths: list[Tensor] = []
    weights: list[Tensor] = []
    root_posteriors: dict[str, Posterior] = {}
    reuse_root_posteriors = (
        base_samples.shape[0] > path_batch_size > 1
        and _automatic_path_batch_size(model) > 1
    )
    for path_seeds in base_samples.split(path_batch_size):
        n_paths = len(path_seeds)
        path_inputs = X.unsqueeze(0).expand(n_paths, *X.shape)
        samples: dict[str, Tensor] = {}
        standardized_samples: dict[str, Tensor] = {}
        node_prior_states: dict[str, Tensor] = {}
        output_prior_means: dict[str, Tensor] = {}
        success_weights = X.new_ones((n_paths, *X.shape[:-1]))
        for node_index, node_name in enumerate(model._node_names):
            node = model.dag.node_by_name[node_name]
            features: dict[str, Tensor] = {}
            parameter_columns, output_columns, columns = layouts[node_name]
            for column, source in parameter_columns.items():
                try:
                    features[column] = path_inputs[..., full_index[source]].unsqueeze(
                        -1
                    )
                except KeyError as ex:
                    raise IncompatibilityError(
                        f"The computational-representation column '{source}' of node "
                        f"'{node_name}' is missing from the DAG-wide search space."
                    ) from ex
            for column, (owner_name, output_index) in output_columns.items():
                features[column] = samples[owner_name][
                    ..., output_index : output_index + 1
                ].to(X)
            if latent is not None:
                latent_columns = latent.latent_columns(node_name)
                noise = (
                    _latent_path_noise(
                        path_seeds[:, node_index],
                        node_name,
                        X,
                    )
                    if latent_columns
                    else None
                )
                state_prior, output_prior, latent_features = latent.make_path_features(
                    node_name,
                    features,
                    node_prior_states,
                    standardized_samples,
                    output_prior_means,
                    path_inputs,
                    noise,
                )
                node_prior_states[node_name] = state_prior
                output_prior_means[node_name] = output_prior
                features.update(latent_features)
            if node.loop_block is not None:
                samples[node_name] = _solve_loop_block_path(
                    model,
                    node,
                    path_inputs,
                    features,
                    path_seeds[:, node_index],
                )
                continue
            missing = [column for column in columns if column not in features]
            if missing:
                raise IncompatibilityError(
                    f"The node-model features of node '{node_name}' are incomplete: "
                    f"{missing}."
                )
            node_x = torch.cat([features[column] for column in columns], dim=-1)

            if include_feasibility and node.feasibility_conditions:
                probabilities = model._predict_feasibility_tensor(
                    node_name,
                    node_x.reshape(-1, 1, node_x.shape[-1]),
                )
                success_weights = success_weights * probabilities.reshape(
                    success_weights.shape
                )

            node_model = model._node_models[node_name]
            posterior = None
            if reuse_root_posteriors and not output_columns:
                if node_name not in root_posteriors:
                    root_posteriors[node_name] = node_model.posterior(
                        node_x[0], observation_noise=False
                    )
                posterior = root_posteriors[node_name]
            if n_paths == 1:
                samples[node_name] = _sample_node_posterior(
                    node_model,
                    node_x[0],
                    int(path_seeds[0, node_index]),
                    posterior=posterior,
                    _sampling_cache=_sampling_cache,
                ).unsqueeze(0)
            else:
                samples[node_name] = _sample_node_posterior_batch(
                    node_model,
                    node_x if output_columns else node_x[0],
                    path_seeds[:, node_index],
                    inputs_include_paths=bool(output_columns),
                    posterior=posterior,
                    _sampling_cache=_sampling_cache,
                )
            if latent is not None:
                standardized_samples[node_name] = latent.normalize_output(
                    node_name,
                    samples[node_name][..., 0],
                )
        paths.append(
            torch.cat([samples[name] for name in model.dag.final_nodes], dim=-1)
        )
        weights.append(success_weights)

    return torch.cat(paths), torch.cat(weights)


def _propagate_loop_network_paths(
    model: MultiStepModel,
    X: Tensor,
    base_samples: Tensor,
    *,
    include_feasibility: bool,
) -> tuple[Tensor, Tensor]:
    """Draw fixed node functions and solve each loop per network path."""
    import torch

    _validate_path_models(model)
    seeds = base_samples.reshape(-1, model.num_nodes)
    node_indices = {name: index for index, name in enumerate(model._node_names)}
    paths: list[Tensor] = []
    weights: list[Tensor] = []
    for path_seeds in seeds:
        snapshot = _make_path_snapshot(
            model,
            seed_for=lambda name, output_index: _derive_seed(
                int(path_seeds[node_indices[name]]),
                name,
                f"path:{output_index}",
            ),
            _models_validated=True,
        )
        outputs, path_weights = _propagate_network_samples(
            snapshot,
            X,
            path_seeds.unsqueeze(0),
            include_feasibility=include_feasibility,
        )
        paths.append(outputs)
        weights.append(path_weights)
    return torch.cat(paths), torch.cat(weights)


class _BroydenAttemptResult(NamedTuple):
    """Retain the best finite state found by one SciPy Broyden attempt."""

    best_state: Tensor
    best_residual: Tensor
    best_norm: float
    failure_reason: str | None


def _evaluate_loop_block_map(
    model: MultiStepModel,
    node: MultiStepNode,
    boundary_features: dict[str, Tensor],
    states: Tensor,
    candidate_indices: Tensor,
    base_seed: int,
) -> Tensor:
    """Evaluate all loop components on the same batched old state.

    Args:
        model: The fitted network supplying the fixed component paths.
        node: The loop node whose components form the simultaneous map.
        boundary_features: Flattened scalar boundary columns with shape
            ``(n_candidates, 1)``.
        states: Current loop states for ``candidate_indices``, shaped
            ``(n_selected, n_loop_outputs)``.
        candidate_indices: Candidate rows to evaluate together.
        base_seed: The unchanged node seed for this fixed posterior path.

    Returns:
        Mapped loop values with shape ``(n_selected, n_loop_outputs)``.

    Raises:
        IncompatibilityError: If a component feature cannot be resolved or its
            fixed path returns an incompatible result.
    """
    import torch

    loop_block = node.loop_block
    assert loop_block is not None
    selected_boundary = {
        name: values.index_select(0, candidate_indices).unsqueeze(-2)
        for name, values in boundary_features.items()
    }
    output_indices = {
        output_name: index for index, output_name in enumerate(loop_block.output_names)
    }
    mapped_values: dict[str, Tensor] = {}

    for component in loop_block.components:
        features = {
            column: selected_boundary[column]
            for parameter in component.inputs
            for column in parameter.comp_rep_columns
            if column in selected_boundary
        }
        for output_name in component.parent_outputs:
            if output_name in output_indices:
                features[output_name] = states[:, output_indices[output_name]].reshape(
                    -1, 1, 1
                )
            elif output_name in selected_boundary:
                features[output_name] = selected_boundary[output_name]
            else:
                raise IncompatibilityError(
                    f"Loop component '{component.name}' of node '{node.name}' "
                    f"cannot resolve input output '{output_name}'."
                )

        columns = model.get_loop_component_model_columns(node.name, component.name)
        missing = [column for column in columns if column not in features]
        if missing:
            raise IncompatibilityError(
                f"The model features of loop component '{component.name}' in node "
                f"'{node.name}' are incomplete: {missing}."
            )
        component_inputs = torch.cat([features[column] for column in columns], dim=-1)
        component_model = model.get_loop_component_model(node.name, component.name)
        component_samples = _sample_node_posterior(
            component_model,
            component_inputs,
            _derive_seed(
                base_seed,
                f"{node.name}::{component.name}",
                "fixed-point",
            ),
        )
        for output_index, output_name in enumerate(component.output_names):
            mapped_values[output_name] = component_samples.squeeze(-2)[
                :, output_index : output_index + 1
            ]

    return torch.cat([mapped_values[name] for name in loop_block.output_names], dim=-1)


def _run_loop_block_broyden_attempt(
    model: MultiStepModel,
    node: MultiStepNode,
    boundary_features: dict[str, Tensor],
    initial_state: Tensor,
    initial_residual: Tensor,
    candidate_index: int,
    base_seed: int,
    *,
    retry: bool,
) -> _BroydenAttemptResult:
    """Run one candidate through SciPy's bounded Broyden-1 root solver.

    Args:
        model: The fitted network supplying the fixed component paths.
        node: The loop node whose components form the simultaneous map.
        boundary_features: Candidate-aligned boundary columns.
        initial_state: The finite primary or retry state for this candidate.
        initial_residual: The cached finite residual at ``initial_state``.
        candidate_index: Index of the independent candidate row being solved.
        base_seed: The unchanged node seed for this fixed posterior path.
        retry: Whether to enable SciPy's deterministic Armijo line search.

    Returns:
        The lowest-residual finite state evaluated by SciPy and any numerical
        failure encountered during the attempt.
    """
    import warnings

    import numpy as np
    import torch

    # SciPy does not ship type stubs for scipy.optimize.
    from scipy.optimize import root  # type: ignore[import-untyped]  # Missing stubs.

    loop_block = node.loop_block
    assert loop_block is not None
    selected_candidates = torch.tensor(
        [candidate_index], dtype=torch.long, device=initial_state.device
    )
    initial_state_array = initial_state.detach().cpu().numpy().copy()
    initial_residual_array = initial_residual.detach().cpu().numpy().copy()
    best_state = initial_state.detach().clone()
    best_residual = initial_residual.detach().clone()
    best_norm = float(best_residual.abs().amax().cpu())
    last_finite_residual = initial_residual_array.copy()
    failure_reason: str | None = None
    callback_error: OverflowError | ValueError | None = None
    first_evaluation = True
    trial_evaluations = 0
    trial_evaluation_budget = loop_block.max_iterations * (10 if retry else 1)

    def evaluate_residual(state_array: Any) -> Any:
        """Evaluate one SciPy state and retain only finite improving trials."""
        nonlocal best_state, best_residual, best_norm
        nonlocal callback_error, failure_reason, first_evaluation
        nonlocal last_finite_residual
        nonlocal trial_evaluations

        if first_evaluation:
            first_evaluation = False
            return initial_residual_array.copy()

        if trial_evaluations >= trial_evaluation_budget:
            failure_reason = failure_reason or (
                "SciPy Broyden attempt exhausted its residual-evaluation budget"
            )
            return last_finite_residual.copy()
        trial_evaluations += 1

        state_array = np.asarray(state_array)
        if not np.isfinite(state_array).all():
            failure_reason = failure_reason or "solver proposed a non-finite state"
            return last_finite_residual.copy()

        state = torch.as_tensor(
            state_array, dtype=initial_state.dtype, device=initial_state.device
        ).reshape(1, -1)
        try:
            with torch.no_grad():
                mapped_values = _evaluate_loop_block_map(
                    model,
                    node,
                    boundary_features,
                    state,
                    selected_candidates,
                    base_seed,
                )
                residual = (mapped_values - state).squeeze(0)
        except (OverflowError, ValueError) as ex:
            callback_error = ex
            raise

        if not torch.isfinite(residual).all():
            failure_reason = failure_reason or "trial residual is non-finite"
            return last_finite_residual.copy()

        residual_norm = float(residual.abs().amax().cpu())
        if residual_norm < best_norm:
            best_state = state.squeeze(0).detach().clone()
            best_residual = residual.detach().clone()
            best_norm = residual_norm
        last_finite_residual = residual.cpu().numpy().copy()
        return last_finite_residual.copy()

    with warnings.catch_warnings():
        # A singular secant update is an expected solver failure; the finite-residual
        # check below decides whether the attempt can proceed or must be retried.
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
            module=r"scipy\.optimize\._nonlin",
        )
        try:
            root(
                evaluate_residual,
                initial_state_array,
                method="broyden1",
                options={
                    "maxiter": loop_block.max_iterations,
                    "fatol": loop_block.tolerance,
                    "line_search": "armijo" if retry else None,
                    # SciPy's inverse Broyden approximation starts from -1/alpha * I.
                    "jac_options": {"alpha": -1.0},
                },
            )
        except (OverflowError, ValueError) as ex:
            if callback_error is not None:
                if callback_error is ex:
                    raise
                raise callback_error from ex
            if isinstance(ex, OverflowError):
                failure_reason = failure_reason or "SciPy Broyden update overflowed"
            elif "Jacobian inversion yielded zero vector" in str(ex):
                failure_reason = failure_reason or (
                    "SciPy Broyden produced a zero search direction"
                )
            else:
                raise
    return _BroydenAttemptResult(best_state, best_residual, best_norm, failure_reason)


def _attach_loop_block_implicit_gradients(
    model: MultiStepModel,
    node: MultiStepNode,
    boundary_features: dict[str, Tensor],
    states: Tensor,
    base_seed: int,
) -> Tensor:
    """Attach the implicit derivative to SciPy's detached equilibrium roots.

    Args:
        model: The fitted network supplying the fixed component paths.
        node: The loop node whose components form the simultaneous map.
        boundary_features: Candidate-aligned boundary columns.
        states: Selected finite roots with shape ``(n_candidates, n_outputs)``.
        base_seed: The unchanged node seed for this fixed posterior path.

    Returns:
        The selected roots with implicit gradients through candidate boundary inputs.
    """
    import torch

    feature_names = tuple(boundary_features)
    feature_values = tuple(boundary_features.values())
    candidate_indices = torch.arange(len(states), device=states.device)
    output_count = states.shape[-1]

    class _ImplicitLoopRoot(torch.autograd.Function):
        """Return exact roots while solving the residual adjoint in backward."""

        @staticmethod
        @override
        def forward(ctx: Any, roots: Tensor, *features: Tensor) -> Tensor:
            """Save the fixed-path context and return the detached solver roots."""
            ctx.model = model
            ctx.node = node
            ctx.feature_names = feature_names
            ctx.candidate_indices = candidate_indices
            ctx.base_seed = base_seed
            ctx.save_for_backward(roots, *features)
            return roots.clone()

        @staticmethod
        @override
        def backward(ctx: Any, *grad_outputs: Any) -> tuple[Tensor | None, ...]:
            """Apply the implicit function theorem to the selected roots."""
            assert len(grad_outputs) == 1
            output_gradient = grad_outputs[0]
            roots, *saved_features = ctx.saved_tensors
            with torch.enable_grad():
                differentiable_roots = roots.detach().requires_grad_(True)
                differentiable_features = tuple(
                    feature.detach().requires_grad_(feature.is_floating_point())
                    for feature in saved_features
                )
                local_boundary = dict(
                    zip(ctx.feature_names, differentiable_features, strict=True)
                )
                mapped_values = _evaluate_loop_block_map(
                    ctx.model,
                    ctx.node,
                    local_boundary,
                    differentiable_roots,
                    ctx.candidate_indices,
                    ctx.base_seed,
                )
                residual = mapped_values - differentiable_roots
                jacobian_rows = [
                    torch.autograd.grad(
                        residual[:, output_index].sum(),
                        differentiable_roots,
                        retain_graph=True,
                    )[0]
                    for output_index in range(output_count)
                ]
                jacobian = torch.stack(jacobian_rows, dim=1)
                if not torch.isfinite(jacobian).all():
                    raise IncompatibilityError(
                        f"Implicit differentiation for loop node '{node.name}' "
                        "requires a finite residual Jacobian."
                    )
                adjoints, solve_info = torch.linalg.solve_ex(
                    jacobian.transpose(-1, -2),
                    output_gradient.unsqueeze(-1),
                    check_errors=False,
                )
                if (solve_info != 0).any() or not torch.isfinite(adjoints).all():
                    raise IncompatibilityError(
                        f"Implicit differentiation for loop node '{node.name}' "
                        "requires a nonsingular residual Jacobian."
                    )
                differentiable_indices = tuple(
                    index
                    for index, feature in enumerate(differentiable_features)
                    if feature.requires_grad
                )
                differentiable_inputs = tuple(
                    differentiable_features[index] for index in differentiable_indices
                )
                calculated_gradients = (
                    torch.autograd.grad(
                        residual,
                        differentiable_inputs,
                        grad_outputs=-adjoints.squeeze(-1),
                        allow_unused=True,
                    )
                    if differentiable_inputs
                    else ()
                )
                boundary_gradients_by_index = dict(
                    zip(
                        differentiable_indices,
                        calculated_gradients,
                        strict=True,
                    )
                )
                boundary_gradients = tuple(
                    boundary_gradients_by_index.get(index)
                    for index in range(len(saved_features))
                )
            return (None, *boundary_gradients)

    return cast(torch.Tensor, _ImplicitLoopRoot.apply(states, *feature_values))


def _solve_loop_block_broyden(
    model: MultiStepModel,
    node: MultiStepNode,
    path_inputs: Tensor,
    boundary_features: dict[str, Tensor],
    base_seed: int,
) -> Tensor:
    """Solve every candidate with SciPy Broyden-1 and one same-path retry."""
    import torch

    loop_block = node.loop_block
    assert loop_block is not None
    n_candidates = path_inputs.shape[:-1].numel()
    flat_inputs = path_inputs.reshape(n_candidates, path_inputs.shape[-1])
    flat_boundary: dict[str, Tensor] = {}
    for name, values in boundary_features.items():
        flattened = values.reshape(n_candidates, -1)
        if flattened.shape[-1] != 1:
            raise IncompatibilityError(
                f"Loop boundary feature '{name}' must provide one value per "
                f"candidate row, got shape {tuple(values.shape)}."
            )
        flat_boundary[name] = flattened

    output_count = len(loop_block.output_names)
    initial_states = torch.stack(
        [
            flat_inputs.new_full((n_candidates,), loop_block.initial_state[name])
            for name in loop_block.output_names
        ],
        dim=-1,
    )
    candidate_indices = torch.arange(n_candidates, device=path_inputs.device)
    with torch.no_grad():
        initial_residuals = (
            _evaluate_loop_block_map(
                model,
                node,
                flat_boundary,
                initial_states,
                candidate_indices,
                base_seed,
            )
            - initial_states
        )

    finite_initial = torch.isfinite(initial_residuals).all(dim=-1)
    if not finite_initial.all():
        bad_rows = candidate_indices[~finite_initial].tolist()
        raise IncompatibilityError(
            f"Broyden solver for loop node '{node.name}' produced a non-finite "
            f"initial residual for candidate rows {bad_rows}; no finite initial "
            "residual pair is available."
        )

    best_states = [state.detach().clone() for state in initial_states]
    best_residuals = [residual.detach().clone() for residual in initial_residuals]
    best_norms = [float(norm) for norm in initial_residuals.abs().amax(dim=-1).tolist()]
    primary_reasons: dict[int, str] = {}
    retry_reasons: dict[int, str] = {}

    for row in range(n_candidates):
        if best_norms[row] <= loop_block.tolerance:
            continue
        primary = _run_loop_block_broyden_attempt(
            model,
            node,
            flat_boundary,
            best_states[row],
            best_residuals[row],
            row,
            base_seed,
            retry=False,
        )
        best_states[row] = primary.best_state
        best_residuals[row] = primary.best_residual
        best_norms[row] = primary.best_norm
        primary_reasons[row] = primary.failure_reason or (
            f"did not converge within {loop_block.max_iterations} primary updates"
        )

    for row in range(n_candidates):
        if best_norms[row] <= loop_block.tolerance:
            continue
        retry = _run_loop_block_broyden_attempt(
            model,
            node,
            flat_boundary,
            best_states[row],
            best_residuals[row],
            row,
            base_seed,
            retry=True,
        )
        best_states[row] = retry.best_state
        best_residuals[row] = retry.best_residual
        best_norms[row] = retry.best_norm
        retry_reasons[row] = retry.failure_reason or (
            f"did not converge within {loop_block.max_iterations} retry updates"
        )

    unresolved = [
        row for row, norm in enumerate(best_norms) if norm > loop_block.tolerance
    ]
    if unresolved:
        details = "; ".join(
            f"row {row}: primary attempt: {primary_reasons[row]}; retry attempt: "
            f"{retry_reasons[row]}; best finite residual {best_norms[row]:.6g}"
            for row in unresolved
        )
        raise IncompatibilityError(
            f"Broyden solver for loop node '{node.name}' did not converge within "
            f"{loop_block.max_iterations} primary updates and "
            f"{loop_block.max_iterations} retry updates (two bounded attempts "
            f"with SciPy Armijo line search); {details}."
        )

    selected_states = torch.stack(best_states).reshape(
        *path_inputs.shape[:-1], output_count
    )
    flat_states = selected_states.reshape(n_candidates, output_count)
    return _attach_loop_block_implicit_gradients(
        model, node, flat_boundary, flat_states, base_seed
    ).reshape(*path_inputs.shape[:-1], output_count)


def _solve_loop_block_path(
    model: MultiStepModel,
    node: MultiStepNode,
    path_inputs: Tensor,
    boundary_features: dict[str, Tensor],
    path_seeds: Tensor,
) -> Tensor:
    """Solve each supplied posterior function path with bounded Broyden retries."""
    import torch

    loop_block = node.loop_block
    assert loop_block is not None
    if not model._has_fixed_path_models:
        raise IncompatibilityError(
            f"Loop node '{node.name}' requires fixed posterior function paths for "
            "fixed-point evaluation."
        )
    results: list[Tensor] = []
    for path_index, path_inputs_i in enumerate(path_inputs):
        boundary_i = {
            name: values[path_index] for name, values in boundary_features.items()
        }
        results.append(
            _solve_loop_block_broyden(
                model,
                node,
                path_inputs_i,
                boundary_i,
                int(path_seeds[path_index]),
            )
        )

    return torch.stack(results)


if TYPE_CHECKING:
    MultiStepModel = _MultiStepModelBase


gc.collect()  # Collect leftover original slotted classes...
