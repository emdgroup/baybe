"""Model-reference expected improvement for DAG-valued objectives."""

from __future__ import annotations

import gc
import math
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NoReturn, cast

from attrs import Attribute, define, field
from attrs.validators import and_, ge, gt, instance_of, not_
from typing_extensions import override

from baybe.acquisition.base import AcquisitionFunction
from baybe.exceptions import IncompatibilityError
from baybe.objectives.base import Objective
from baybe.parameters.base import DiscreteParameter
from baybe.parameters.numerical import NumericalContinuousParameter
from baybe.searchspace.core import SearchSpace
from baybe.surrogates.base import SurrogateProtocol
from baybe.targets.numerical import NumericalTarget
from baybe.utils.basic import classproperty

from ...layout.configuration import maximize_configuration_value
from ...model import _validate_path_models

if TYPE_CHECKING:
    import pandas as pd
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from torch import Tensor

    from ...dag import MultiStepDAG
    from ...data import _PendingAction
    from ...model import MultiStepModel
    from ...model.paths import _NetworkSamplingCache


_Reference = Literal["max_mean", "mean", "thompson_max", "observed_max"]
_INTEGER_VALIDATOR = and_(instance_of(int), not_(instance_of(bool)))


def _draw_model_reference_seed() -> int:
    """Draw one local seed from Torch's current default random generator."""
    import torch

    return int(torch.randint(0, 2**32, (), dtype=torch.int64).item())


def _move_objective_to(objective: Any, reference: Tensor) -> None:
    """Move one possibly nested objective to a reference tensor's device and dtype."""
    if callable(getattr(objective, "to", None)):
        objective.to(device=reference.device, dtype=reference.dtype)
    for child in getattr(objective, "objectives", ()):
        _move_objective_to(child, reference)


def _transform_final_samples(dag: MultiStepDAG, samples: Tensor) -> Tensor:
    """Apply objective ordering and its complete transformation to raw DAG samples.

    Args:
        dag: The DAG defining graph-output and objective order.
        samples: Raw network outputs with shape ``(samples, batch..., q, outputs)``.

    Returns:
        Scalar final utility samples with shape ``(samples, batch..., q)``.

    Raises:
        IncompatibilityError: If output dimensions, q, or transformed values are
            invalid.
    """
    import torch

    if (
        samples.ndim < 3
        or samples.shape[-2] != 1
        or samples.shape[-1] != len(dag.graph_output_names)
        or not torch.isfinite(samples).all()
    ):
        raise IncompatibilityError(
            "Final network samples must be finite, have q=1, and match the graph "
            "outputs."
        )

    objective_samples = samples.index_select(
        -1,
        torch.tensor(
            dag.objective_output_indices, dtype=torch.long, device=samples.device
        ),
    )
    transformation = dag.objective._full_transformation
    _move_objective_to(transformation, samples)

    utilities = transformation(objective_samples, None).to(samples)
    if utilities.shape != samples.shape[:-1] or not torch.isfinite(utilities).all():
        raise IncompatibilityError(
            "The final objective must produce one finite scalar utility per network "
            "sample."
        )
    return utilities


def _compute_sample_expected_improvement(samples: Tensor, reference: float) -> Tensor:
    """Estimate EI as the sample mean of each sample's positive utility excess.

    Args:
        samples: Scalar utility draws shaped ``(samples, batch..., q=1)``.
        reference: The scalar model-based utility reference.

    Returns:
        One nonnegative expected improvement estimate per candidate batch.

    Raises:
        IncompatibilityError: If shapes or numerical values are invalid.
    """
    import torch

    if (
        samples.ndim < 3
        or samples.shape[0] < 1
        or samples.shape[-1] != 1
        or not math.isfinite(reference)
        or not torch.isfinite(samples).all()
    ):
        raise IncompatibilityError(
            "Sample EI requires finite scalar samples, finite reference, and q=1."
        )
    return (samples - reference).clamp_min(0.0).mean(dim=0).squeeze(-1)


@define(frozen=True, slots=False)
class ModelReferenceExpectedImprovement(AcquisitionFunction):
    """Score a next-node action by sample EI against a global DAG-utility reference.

    Reference maxima use the configured multistart optimizer and are best-found
    values, not certificates of global optimality. Thompson references use finite
    random Fourier-feature Matheron paths and are approximate.
    """

    abbreviation: ClassVar[str] = "MREI"
    """The short name used for polymorphic type resolution."""

    supports_multi_output: ClassVar[bool] = False
    """Whether uns scalarized Pareto outputs are accepted."""

    gain_scale: ClassVar[str] = "linear"
    """The gain is nonnegative expected improvement in utility units."""

    supports_signed_gains: ClassVar[bool] = False
    """Whether finite negative gains are permitted."""

    @override
    @classproperty
    def is_analytic(cls) -> bool:
        """Declare that network Monte Carlo, not an analytic formula, is used."""
        return False

    @override
    @classproperty
    def supports_batching(cls) -> bool:
        """Declare that the campaign accepts one recommendation at a time."""
        return False

    reference: _Reference = field(default="max_mean", validator=instance_of(str))
    """The fixed model-based utility reference definition."""

    n_network_samples: int = field(default=256, validator=[_INTEGER_VALIDATOR, gt(0)])
    """The number of independent network posterior samples for mean and EI."""

    n_reference_points: int = field(default=1024, validator=[_INTEGER_VALIDATOR, gt(0)])
    """The number of uniform global configurations for the ``mean`` reference."""

    n_path_features: int = field(default=2048, validator=[_INTEGER_VALIDATOR, gt(0)])
    """The number of random Fourier features in each Thompson GP path."""

    sampling_seed: int = field(default=0, validator=[_INTEGER_VALIDATOR, ge(0)])
    """The nonnegative base seed separating the reference and EI random streams."""

    @reference.validator
    def _validate_reference(self, _attribute: Attribute, value: str) -> None:
        """Validate the supported model-reference definitions."""
        if value not in ("max_mean", "mean", "thompson_max", "observed_max"):
            raise ValueError(
                "'reference' must be 'max_mean', 'mean', 'thompson_max', or "
                "'observed_max'."
            )

    @override
    @classproperty
    def supports_pending_experiments(cls) -> bool:
        """Declare support for the shared multi-step pending-fantasy branches."""
        return True

    def validate_context(self, dag: MultiStepDAG, data: Any, batch_size: int) -> None:
        """Validate objective, parameter type, and batch size before fitting.

        Args:
            dag: The multi-step DAG.
            data: The real node-measurement store, read only by ``observed_max``.
            batch_size: Requested recommendation count.

        Raises:
            IncompatibilityError: If the objective, parameter space, or batch size
                is unsupported.
        """
        if batch_size != 1:
            raise IncompatibilityError(
                f"{self.__class__.__name__} supports only batch_size=1."
            )
        objective = dag.objective
        if objective.is_multi_output or not all(
            isinstance(target, NumericalTarget) for target in objective.targets
        ):
            raise IncompatibilityError(
                f"{self.__class__.__name__} requires a scalar numerical objective."
            )
        unsupported = sorted(
            parameter.name
            for parameter in dag.parameter_by_name.values()
            if not isinstance(
                parameter, (DiscreteParameter, NumericalContinuousParameter)
            )
        )
        if unsupported:
            raise IncompatibilityError(
                "Model-reference EI supports only discrete and numerical continuous "
                f"parameters; unsupported parameters: {unsupported}."
            )

    def validate_model(self, model: MultiStepModel) -> None:
        """Validate persistent GP-path support for a Thompson reference.

        Other reference modes rely on native network posterior samples and do not
        require this Thompson-specific model support. Validation failures from
        :func:`~baybe.multistep.model._validate_path_models` propagate unchanged.

        Args:
            model: The fitted DAG network model.
        """
        if self.reference == "thompson_max":
            _validate_path_models(model)

    def make_botorch_branches(
        self,
        model: MultiStepModel,
        pending: tuple[_PendingAction, ...],
        *,
        call_seed: int | None = None,
        data: Any = None,
    ) -> tuple[BoAcquisitionFunction, ...]:
        """Build pending-conditioned sample-EI branches using one real reference.

        Args:
            model: The fitted real DAG model.
            pending: Actions already reserved in the campaign.
            call_seed: The local seed for this numeric recommendation. If omitted,
                one seed is drawn from Torch's current random generator.
            data: The real node-measurement store; required by ``observed_max``.

        Returns:
            One BoTorch sample-EI function per pending fantasy branch.

        Raises:
            IncompatibilityError: If the call seed or fitted path models are
                invalid.
        """
        from botorch.acquisition.acquisition import (
            AcquisitionFunction as BoAcquisitionFunction,
        )
        from botorch.utils.transforms import t_batch_mode_transform

        if call_seed is None:
            call_seed = _draw_model_reference_seed()
        if (
            not isinstance(call_seed, int)
            or isinstance(call_seed, bool)
            or call_seed < 0
        ):
            raise IncompatibilityError(
                "The model-reference recommendation seed must be a nonnegative integer."
            )
        if self.reference == "thompson_max":
            _validate_path_models(model)

        reference_value = _compute_model_reference(
            self, model, call_seed=call_seed, data=data
        )
        from ...model import _derive_seed
        from ..base import _PENDING_FANTASIES

        pending_models = model.condition_on_pending(
            pending,
            num_fantasies=_PENDING_FANTASIES,
            sampling_seed=_derive_seed(
                self.sampling_seed + call_seed,
                "model-reference-ei",
                "pending-fantasies",
            ),
        )
        if not pending_models:
            raise IncompatibilityError(
                "Pending conditioning returned no model-reference EI branches."
            )

        branches = []
        n_network_samples = self.n_network_samples

        def make_branch(branch_model: MultiStepModel, ei_seed: int) -> Any:
            """Bind one conditioned model and one independent EI random stream."""
            from ...model.paths import _NetworkSamplingCache

            sampling_cache = _NetworkSamplingCache()

            @define(eq=False, repr=False, slots=False, init=False)
            class _SampleExpectedImprovement(BoAcquisitionFunction):
                """Evaluate network-sample EI against one shared real reference."""

                @override
                @cast(
                    "Callable[[Callable[..., Tensor]], Callable[..., Tensor]]",
                    t_batch_mode_transform(expected_q=1),
                )
                def forward(self, X: Tensor) -> Tensor:
                    samples = _draw_final_utility_samples(
                        branch_model,
                        X,
                        n_samples=n_network_samples,
                        sampling_seed=ei_seed,
                        _sampling_cache=sampling_cache,
                    )
                    return _compute_sample_expected_improvement(
                        samples, reference_value
                    )

            return _SampleExpectedImprovement(model=branch_model)

        for branch_index, branch_model in enumerate(pending_models):
            ei_seed = _derive_seed(
                self.sampling_seed + call_seed,
                "model-reference-ei",
                f"independent-ei-samples-{branch_index}",
            )
            branches.append(make_branch(branch_model, ei_seed))
        return tuple(branches)

    @override
    def to_botorch(
        self,
        surrogate: SurrogateProtocol,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: pd.DataFrame,
        pending_experiments: pd.DataFrame | None = None,
    ) -> NoReturn:
        """Reject using DAG model-reference EI as an ordinary one-model acquisition.

        Args:
            surrogate: The surrogate supplied by the ordinary recommender.
            searchspace: The ordinary search space.
            objective: The ordinary objective.
            measurements: The ordinary measurements.
            pending_experiments: Optional ordinary pending experiments.

        Raises:
            IncompatibilityError: Always; use this policy in a multi-step campaign.
        """
        raise IncompatibilityError(
            f"'{self.__class__.__name__}' is a multi-step acquisition. Use "
            "'MultiStepCampaign.recommend()' instead."
        )


def _derive_acquisition_seed(
    acquisition: ModelReferenceExpectedImprovement,
    call_seed: int,
    purpose: str,
    *,
    node_name: str = "model-reference-ei",
) -> int:
    """Derive a stable, isolated random stream for one acquisition purpose."""
    from ...model import _derive_seed

    return _derive_seed(acquisition.sampling_seed + call_seed, node_name, purpose)


def _draw_final_utility_samples(
    model: MultiStepModel,
    inputs: Tensor,
    *,
    n_samples: int,
    sampling_seed: int,
    _sampling_cache: _NetworkSamplingCache | None = None,
) -> Tensor:
    """Draw native DAG posterior paths and transform each to scalar final utility."""
    import torch

    cache_kwargs: dict[str, Any] = (
        {} if _sampling_cache is None else {"_sampling_cache": _sampling_cache}
    )
    raw_samples = model.draw_network_samples(
        inputs, n_samples, sampling_seed=sampling_seed, **cache_kwargs
    )
    if (
        raw_samples.ndim != inputs.ndim + 1
        or raw_samples.shape[1:-1] != inputs.shape[:-1]
    ):
        raise IncompatibilityError(
            "The network sampler returned shape "
            f"{tuple(raw_samples.shape)} for inputs {tuple(inputs.shape)}."
        )
    utilities = _transform_final_samples(model.dag, raw_samples)
    if not torch.isfinite(utilities).all():
        raise IncompatibilityError("The transformed network utilities are not finite.")
    return utilities


def _uniform_global_configurations(
    dag: MultiStepDAG,
    n_points: int,
    reference: Tensor,
    *,
    seed: int,
) -> Tensor:
    """Sample global configurations uniformly without changing Torch's RNG state.

    Discrete choices and continuous coordinates follow their declared distributions.

    Args:
        dag: The DAG defining the configuration layout.
        n_points: The number of configurations to sample.
        reference: A tensor defining the output dtype and device.
        seed: The local sampling seed.

    Returns:
        Sampled computational representations of shape ``(n_points, 1, d)``.
    """
    import torch

    layout = dag._configuration_space
    configurations = layout.sample(sampling_seed=seed, n_rows=n_points)
    comp_rep = layout.transform(configurations)
    return torch.as_tensor(comp_rep.to_numpy(copy=True)).to(reference).unsqueeze(-2)


def _observed_max_reference(dag: Any, data: Any, reference: Tensor) -> float:
    """Return the best objective-transformed utility among complete real rows.

    The reference is read from real measurements only. It draws no network
    samples and runs no optimizer, so it stays independent of the EI sample
    stream and of the model's random draws.

    Args:
        dag: The DAG defining the objective and its target.
        data: The real node-measurement store.
        reference: A tensor defining the output dtype and device.

    Returns:
        The maximum transformed utility over all complete coherent real rows.

    Raises:
        IncompatibilityError: If the objective is not single-target, no complete
            row exists, or the transformed utilities are not finite.
    """
    import torch

    frame = data.complete_measurement_frame(dag, execution_mode="process")
    target_names = [target.name for target in dag.objective.targets]
    if len(target_names) != 1:
        raise IncompatibilityError(
            "The observed_max reference requires exactly one objective target."
        )
    if frame.empty:
        raise IncompatibilityError(
            "The observed_max reference requires at least one complete real "
            "measurement row; no reference value can be invented."
        )
    raw = torch.as_tensor(frame[[target_names[0]]].to_numpy(copy=True)).to(reference)
    transformation = dag.objective._full_transformation
    _move_objective_to(transformation, reference)
    utilities = transformation(raw.unsqueeze(-1), None).squeeze(-1)
    if not torch.isfinite(utilities).all():
        raise IncompatibilityError(
            "The observed_max reference produced non-finite utilities."
        )
    return float(utilities.max())


def _compute_model_reference(
    acquisition: ModelReferenceExpectedImprovement,
    model: MultiStepModel,
    *,
    call_seed: int,
    data: Any = None,
) -> float:
    """Compute one global reference from the real model before pending fantasies.

    Args:
        acquisition: The model-reference acquisition and its sampling settings.
        model: The fitted real DAG model.
        call_seed: The local seed for this recommendation.
        data: The real node-measurement store; required by ``observed_max``.

    Returns:
        The finite scalar model reference in utility units.

    Raises:
        IncompatibilityError: If the reference or its optimization is invalid.
    """
    import torch

    from ..base import _N_RAW_SAMPLES, _N_RESTARTS, _OPTIMIZER_SEED

    if acquisition.reference == "mean":
        reference = next(model.parameters())
        points = _uniform_global_configurations(
            model.dag,
            acquisition.n_reference_points,
            reference,
            seed=_derive_acquisition_seed(acquisition, call_seed, "mean-points"),
        )
        utilities = _draw_final_utility_samples(
            model,
            points,
            n_samples=acquisition.n_network_samples,
            sampling_seed=_derive_acquisition_seed(
                acquisition, call_seed, "mean-reference-network-samples"
            ),
        )
        value = utilities.mean(dim=0).mean()
    elif acquisition.reference == "max_mean":
        from ...model.paths import _NetworkSamplingCache

        sampling_cache = _NetworkSamplingCache()
        seed = _derive_acquisition_seed(
            acquisition, call_seed, "max-mean-reference-network-samples"
        )

        def mean_score(inputs: Tensor) -> Tensor:
            """Estimate final expected utility with fixed network draws."""
            return (
                _draw_final_utility_samples(
                    model,
                    inputs.unsqueeze(-2),
                    n_samples=acquisition.n_network_samples,
                    sampling_seed=seed,
                    _sampling_cache=sampling_cache,
                )
                .mean(dim=0)
                .squeeze(-1)
            )

        value, _ = maximize_configuration_value(
            model,
            value=mean_score,
            num_restarts=_N_RESTARTS,
            raw_samples=_N_RAW_SAMPLES,
            seed=_OPTIMIZER_SEED,
            part="model-reference",
        )
    elif acquisition.reference == "observed_max":
        if data is None:
            raise IncompatibilityError(
                "The observed_max reference requires the real measurement store."
            )
        return _observed_max_reference(model.dag, data, next(model.parameters()))
    else:
        draw_path = _make_network_thompson_draw(
            acquisition,
            model,
            call_seed=call_seed,
        )
        value, _ = maximize_configuration_value(
            model,
            value=lambda inputs: draw_path(inputs.unsqueeze(-2)).squeeze(-1),
            num_restarts=_N_RESTARTS,
            raw_samples=_N_RAW_SAMPLES,
            seed=_OPTIMIZER_SEED,
            part="model-reference",
        )

    if not torch.isfinite(value):
        raise IncompatibilityError("The global model reference is not finite.")
    return float(value.detach().cpu())


def _make_network_thompson_draw(
    acquisition: ModelReferenceExpectedImprovement,
    model: MultiStepModel,
    *,
    call_seed: int,
) -> Any:
    """Create one persistent, coherent Matheron path through every DAG node."""
    import torch
    from botorch.sampling.pathwise.features import KernelFeatureMap, gen_kernel_features
    from botorch.sampling.pathwise.prior_samplers import draw_kernel_feature_paths
    from botorch.sampling.pathwise.utils import (
        ChainedTransform,
        SineCosineTransform,
        TensorTransform,
    )

    from ...model import _make_path_snapshot

    class RandomPhaseTransform(TensorTransform):
        """Map arbitrary Fourier features to unbiased random-phase RFFs."""

        def __init__(self, phase: Tensor, scale: Tensor) -> None:
            super().__init__()
            self.register_buffer("phase", phase)
            self.register_buffer("scale", scale)

        @override
        def forward(self, values: Tensor, **_kwargs: Any) -> Tensor:
            return self.scale * torch.cos(values + self.phase)

    def make_feature_map(kernel: Any, num_inputs: int, num_outputs: int) -> Any:
        """Use paired features when even and random-phase features when odd."""
        if num_outputs % 2 == 0:
            return gen_kernel_features(kernel, num_inputs, num_outputs)

        paired = gen_kernel_features(kernel, num_inputs, 2 * num_outputs)
        phase = (
            2
            * math.pi
            * torch.rand(num_outputs, device=kernel.device, dtype=kernel.dtype)
        )
        scale = torch.as_tensor(
            math.sqrt(2.0 / num_outputs), device=kernel.device, dtype=kernel.dtype
        )

        def replace_sine_cosine(transform: Any) -> Any:
            if isinstance(transform, ChainedTransform):
                return ChainedTransform(
                    *(replace_sine_cosine(child) for child in transform.transforms)
                )
            if isinstance(transform, SineCosineTransform):
                return RandomPhaseTransform(phase, scale)
            return transform

        return KernelFeatureMap(
            kernel=kernel,
            weight=paired.weight,
            input_transform=paired.input_transform,
            output_transform=replace_sine_cosine(paired.output_transform),
        )

    snapshot = _make_path_snapshot(
        model,
        seed_for=lambda node_name, output_index: _derive_acquisition_seed(
            acquisition,
            call_seed,
            f"thompson-path-{output_index}",
            node_name=node_name,
        ),
        prior_sampler=partial(
            draw_kernel_feature_paths,
            num_features=acquisition.n_path_features,
            map_generator=make_feature_map,
        ),
    )

    def draw(inputs: Tensor) -> Tensor:
        """Evaluate the fixed paths through the snapshot's existing DAG sampler."""
        raw_samples = snapshot.draw_network_samples(inputs, 1, sampling_seed=0)
        return _transform_final_samples(model.dag, raw_samples)[0]

    return draw


__all__ = ["ModelReferenceExpectedImprovement", "MREI"]

MREI = ModelReferenceExpectedImprovement


gc.collect()
