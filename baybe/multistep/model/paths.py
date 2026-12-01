"""Deterministic posterior paths through a multi-step network.

A path draws every node posterior once and reuses parent outputs at forks,
so one sample is one coherent network realization.
"""

from __future__ import annotations

import hashlib
from copy import copy
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING, Any, cast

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

    from .network import _MultiStepModelBase

else:
    _ModelBase = object
    _PosteriorBase = object


def _snapshot_model(model: MultiStepModel) -> MultiStepModel:
    """Retain the published fit context without copying or evaluating node models."""
    snapshot = copy(model)
    snapshot._modules = model._modules.copy()
    snapshot._node_models = model._node_models.copy()
    snapshot._node_surrogates = {
        name: surrogates.copy() for name, surrogates in model._node_surrogates.items()
    }
    snapshot._feasibility_models = model._feasibility_models.copy()
    snapshot._feasibility_feature_names = {
        name: feature_names.copy()
        for name, feature_names in model._feasibility_feature_names.items()
    }
    return snapshot


@define(frozen=True, slots=False, eq=False)
class _NetworkPosteriorBase(_PosteriorBase):
    """Propagate samples from the local BoTorch posteriors through the DAG.

    Each network base sample contains one seed per node. The corresponding
    local BoTorch sampler owns the actual posterior-specific base samples.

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
    ) -> tuple[Tensor, Tensor]:
        """Propagate local samples and optionally compute success weights.

        Args:
            sample_shape: The independent network-sample axes.
            base_samples: Integer node-sampler seeds for each network path.
            include_feasibility: Whether to accumulate local success probabilities.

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
        samples, weights = _propagate_network_samples(
            self.model,
            self.X,
            base_samples.reshape(n_paths, self.model.num_nodes),
            include_feasibility=include_feasibility,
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
    ) -> tuple[Tensor, Tensor]:
        """Draw complete network paths and optional conditional success weights.

        Args:
            sample_shape: Shape of the independent network draws.
            sampling_seed: Optional seed for the network sampler.
            include_feasibility: Whether to accumulate local success probabilities.

        Returns:
            Final-output draws and success weights with matching sample/batch/q axes.
        """
        sampler = _make_network_sampler(self, sample_shape, seed=sampling_seed)
        return self._draw_from_base_samples(
            sample_shape,
            _make_network_base_samples(self, sample_shape, sampler.seed),
            include_feasibility=include_feasibility,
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
    posterior: Posterior, sample_shape: torch.Size, seed: int
) -> Tensor:
    """Draw independent, reproducible seeds for local node samplers."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(
        0, 2**31, sample_shape + posterior.base_sample_shape, generator=generator
    )


@lru_cache(maxsize=1)
def _get_network_sampler_class() -> type[MCSampler]:
    """Create the BoTorch sampler that coordinates local node samplers."""
    from botorch.sampling.base import MCSampler

    class _NetworkSampler(MCSampler):
        """Retain independent node seeds for reproducible network paths."""

        base_samples: Tensor | None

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
            assert self.base_samples is not None
            return posterior.rsample_from_base_samples(
                sample_shape=self.sample_shape, base_samples=self.base_samples
            )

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


def _sample_node_posterior(model: Model, inputs: Tensor, sampling_seed: int) -> Tensor:
    """Draw a joint local output using the posterior's native BoTorch sampler.

    Args:
        model: The fitted node model, which may bundle multiple outputs.
        inputs: Node inputs with shape ``(*batch_shape, q, d)``.
        sampling_seed: Seed for the native local sampler.

    Returns:
        Node samples with shape ``(*batch_shape, q, num_outputs)``.

    Raises:
        IncompatibilityError: If no native sampler is available or the resulting
            sample shape is unsupported.
    """
    import torch
    from botorch.posteriors.torch import TorchPosterior
    from botorch.sampling.get_sampler import get_sampler

    posterior = model.posterior(inputs, observation_noise=False)
    try:
        sampler = get_sampler(
            cast(TorchPosterior, posterior), torch.Size(), seed=sampling_seed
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
    # Preserve each path's original native sampler seed and its common random
    # numbers across candidate/fantasy batches. A path-dependent posterior has
    # the path axis in its batch; a root posterior uses a new sample axis.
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
) -> Tensor:
    """Evaluate Gaussian node paths together without changing their randomness.

    Args:
        model: The fitted node model.
        inputs: Computational inputs, optionally including a leading path batch.
        seeds: The original native sampler seed of each path.
        inputs_include_paths: Whether inputs include a leading path batch.

    Returns:
        Joint node samples with a leading path axis.

    Raises:
        IncompatibilityError: If sampling is unsupported or returns an invalid shape.
    """
    import torch
    from botorch.posteriors.torch import TorchPosterior
    from botorch.sampling.get_sampler import get_sampler

    posterior = model.posterior(inputs, observation_noise=False)
    try:
        samplers = tuple(
            get_sampler(cast(TorchPosterior, posterior), torch.Size(), seed=int(seed))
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
        node_model = model.get_node_model(node_name)
        components = (
            tuple(node_model.models)
            if isinstance(node_model, ModelListGP)
            else (node_model,)
        )
        if len(components) != len(node.output_names):
            raise IncompatibilityError(
                f"Posterior paths for node '{node_name}' require one scalar GP per "
                f"output; found {len(components)} models for {len(node.output_names)} "
                "outputs."
            )
        for output_name, component in zip(node.output_names, components):
            if not isinstance(component, ExactGP):
                raise IncompatibilityError(
                    f"Posterior paths require an unbatched scalar ExactGP for node "
                    f"'{node_name}', output '{output_name}'; found "
                    f"'{type(component).__name__}'."
                )
            batch_shape = cast("torch.Size", component.batch_shape)
            if batch_shape != torch.Size():
                raise IncompatibilityError(
                    f"Posterior paths require an unbatched scalar ExactGP for node "
                    f"'{node_name}', output '{output_name}'; found batch shape "
                    f"{tuple(batch_shape)}."
                )
            likelihood = getattr(component, "likelihood", None)
            if not isinstance(likelihood, _GaussianLikelihoodBase):
                raise IncompatibilityError(
                    f"Posterior paths require a Gaussian likelihood for node "
                    f"'{node_name}', output '{output_name}'; found "
                    f"'{type(likelihood).__name__}'."
                )
            if not is_supported_kernel(component.covar_module):
                raise IncompatibilityError(
                    f"Posterior paths support only RBF, Matérn, and nested Scale "
                    f"kernels for node '{node_name}', output '{output_name}'; found "
                    f"'{type(component.covar_module).__name__}'."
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
) -> Model:
    """Wrap fixed output paths as one deterministic node model."""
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
            if not torch.isfinite(path_values).all():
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
) -> MultiStepModel:
    """Return a snapshot whose node models evaluate fixed posterior paths.

    Args:
        model: The fitted network model.
        seed_for: Maps ``(node_name, output_index)`` to the path's local seed.
        prior_sampler: Optional ``draw_kernel_feature_paths``-compatible callable
            selecting the pathwise prior.

    Returns:
        A model snapshot that propagates the drawn paths deterministically.
    """
    from botorch.models.model_list_gp_regression import ModelListGP

    _validate_path_models(model)
    snapshot = _snapshot_model(model)
    for node_name in model.dag.topological_order:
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


def _draw_network_paths(
    model: MultiStepModel,
    X: Tensor,
    n_paths: int,
    *,
    sampling_seed: int,
    include_feasibility: bool,
    path_batch_size: int = 1,
) -> tuple[Tensor, Tensor]:
    """Forward-sample the DAG with one native sampler over complete network paths.

    Args:
        model: The fitted network model.
        X: Validated candidates with shape ``(batch..., q, d)``.
        n_paths: The number of network paths.
        sampling_seed: The base seed for all node draws.
        include_feasibility: Whether to accumulate network success weights.
        path_batch_size: Maximum number of paths evaluated together.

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
    if (
        not isinstance(path_batch_size, int)
        or isinstance(path_batch_size, bool)
        or path_batch_size < 1
    ):
        raise ValueError(
            f"'path_batch_size' must be a positive integer, got {path_batch_size!r}."
        )
    posterior = _make_network_posterior(model, X)
    if path_batch_size > 1:
        return _propagate_network_samples(
            posterior.model,
            X,
            _make_network_base_samples(posterior, torch.Size([n_paths]), sampling_seed),
            include_feasibility=include_feasibility,
            path_batch_size=path_batch_size,
        )
    return posterior.draw_outcomes(
        torch.Size([n_paths]),
        sampling_seed=sampling_seed,
        include_feasibility=include_feasibility,
    )


def _propagate_network_samples(
    model: MultiStepModel,
    X: Tensor,
    base_samples: Tensor,
    *,
    include_feasibility: bool,
    path_batch_size: int = 1,
) -> tuple[Tensor, Tensor]:
    """Forward-propagate one complete DAG path per supplied base sample.

    Args:
        model: The fitted network context.
        X: Global candidate configurations in computational representation.
        base_samples: Local sampler seeds with shape ``(n_paths, n_nodes)``.
        include_feasibility: Whether to accumulate conditional success probabilities.
        path_batch_size: Maximum number of paths evaluated together.

    Returns:
        Final-output draws and success weights with aligned path/batch/q axes.

    Raises:
        IncompatibilityError: If local features or node posteriors are
            incompatible with the requested network paths.
    """
    import torch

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
            model.get_node_model_columns(node_name),
        )
    paths: list[Tensor] = []
    weights: list[Tensor] = []
    for path_seeds in base_samples.split(path_batch_size):
        n_paths = len(path_seeds)
        path_inputs = X.unsqueeze(0).expand(n_paths, *X.shape)
        samples: dict[str, Tensor] = {}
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
            if n_paths == 1:
                samples[node_name] = _sample_node_posterior(
                    node_model, node_x[0], int(path_seeds[0, node_index])
                ).unsqueeze(0)
            else:
                # Without sampled history features, all paths share the same
                # inputs. Evaluate that posterior only once per block.
                samples[node_name] = _sample_node_posterior_batch(
                    node_model,
                    node_x if output_columns else node_x[0],
                    path_seeds[:, node_index],
                    inputs_include_paths=bool(output_columns),
                )
        paths.append(
            torch.cat([samples[name] for name in model.dag.final_nodes], dim=-1)
        )
        weights.append(success_weights)

    return torch.cat(paths), torch.cat(weights)


if TYPE_CHECKING:
    MultiStepModel = _MultiStepModelBase
