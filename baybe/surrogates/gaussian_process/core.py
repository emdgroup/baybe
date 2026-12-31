"""Gaussian process surrogates."""

from __future__ import annotations

import gc
import importlib
import operator
import os
import warnings
from collections.abc import Iterable
from copy import deepcopy
from functools import partial, reduce
from typing import TYPE_CHECKING, Any, ClassVar, Self

import narwhals.stable.v2 as nw
from attrs import Converter, define, field
from attrs.converters import optional as optional_c
from attrs.converters import pipe
from attrs.validators import deep_iterable, instance_of, is_callable, optional
from typing_extensions import override

from baybe.exceptions import (
    DeprecationError,
    IncompatibleOverrideError,
    IncompatibleSearchSpaceError,
    KernelCompositionWarning,
    ModelNotTrainedError,
    _UnsupportedSearchSpaceAttributeError,
)
from baybe.kernels.base import Kernel
from baybe.kernels.basic import _VanishingKernel
from baybe.objectives.base import Objective
from baybe.parameters.base import Parameter
from baybe.parameters.categorical import TaskParameter
from baybe.parameters.enum import TransferLearningMode
from baybe.searchspace.core import SearchSpace
from baybe.surrogates.base import Surrogate, _MultiStepFitContext
from baybe.surrogates.gaussian_process import _override, _symmetry
from baybe.surrogates.gaussian_process.components.fit_criterion import (
    FitCriterion,
    FitCriterionFactoryProtocol,
)
from baybe.surrogates.gaussian_process.components.generic import (
    GPComponentType,
    PlainGPComponentFactory,
    to_component_factory,
)
from baybe.surrogates.gaussian_process.components.kernel import (
    ICMKernelFactory,
    KernelFactoryProtocol,
)
from baybe.surrogates.gaussian_process.components.likelihood import (
    LikelihoodFactoryProtocol,
)
from baybe.surrogates.gaussian_process.components.mean import MeanFactoryProtocol
from baybe.surrogates.gaussian_process.presets import (
    GaussianProcessPreset,
)
from baybe.surrogates.gaussian_process.presets.baybe import (
    BayBEFitCriterionFactory,
    BayBEKernelFactory,
    BayBELikelihoodFactory,
    BayBEMeanFactory,
)
from baybe.symmetries.base import Symmetry
from baybe.utils.basic import to_tuple
from baybe.utils.boolean import strtobool
from baybe.utils.conversion import to_string
from baybe.utils.dataframe import to_tensor

if TYPE_CHECKING:
    from botorch.models import SingleTaskGP
    from botorch.models.model import Model
    from botorch.models.transforms.input import InputTransform
    from botorch.models.transforms.outcome import OutcomeTransform, Standardize
    from botorch.posteriors import Posterior
    from gpytorch.kernels import Kernel as GPyTorchKernel
    from gpytorch.likelihoods import Likelihood as GPyTorchLikelihood
    from gpytorch.means import Mean as GPyTorchMean
    from narwhals.stable.v2.typing import IntoDataFrame
    from torch import Tensor

    from baybe.parameters.selectors import ParameterSelectorProtocol


@define
class _ModelContext:
    """Model context for :class:`GaussianProcessSurrogate`."""

    searchspace: SearchSpace = field(validator=instance_of(SearchSpace))
    """The search space the model is trained on."""

    objective: Objective = field(validator=instance_of(Objective))
    """The objective for which the model is trained."""

    measurements: nw.DataFrame = field(validator=instance_of(nw.DataFrame))
    """The training data in experimental representation."""

    @property
    def task_idx(self) -> int | None:
        """The computational column index of the task parameter, if available."""
        return self.searchspace.task_idx

    @property
    def is_multitask(self) -> bool:
        """Indicates if model is to be operated in a multi-task context."""
        return self.n_task_dimensions > 0

    @property
    def n_task_dimensions(self) -> int:
        """The number of task dimensions."""
        # TODO: Generalize to multiple task parameters
        return 1 if self.task_idx is not None else 0

    @property
    def n_tasks(self) -> int:
        """The number of tasks."""
        return self.searchspace.n_tasks

    @property
    def parameter_bounds(self) -> Tensor:
        """Get the search space parameter bounds in BoTorch Format."""
        return to_tensor(self.searchspace.scaling_bounds)

    @property
    def numerical_indices(self) -> list[int]:
        """The indices of the regular numerical model inputs."""
        return [
            i
            for i in range(len(self.searchspace.comp_rep_columns))
            if i != self.task_idx
        ]


@define
class _MultiStepGPContext:
    """GP model context for a multi-step node."""

    fit_context: _MultiStepFitContext = field()
    """The node's multi-step fitting context."""

    @property
    def model_context(self) -> _ModelContext | None:
        """The search-space model context, if the node uses parameters."""
        context = self.fit_context
        return (
            _ModelContext(context.searchspace, context.objective, context.measurements)
            if context.searchspace is not None
            else None
        )

    @property
    def n_searchspace_dimensions(self) -> int:
        """The number of search-space input dimensions."""
        searchspace = self.fit_context.searchspace
        return 0 if searchspace is None else len(searchspace.comp_rep_columns)

    @property
    def n_input_dimensions(self) -> int:
        """The total number of model input dimensions."""
        return self.n_searchspace_dimensions + self.n_parent_dimensions

    @property
    def n_parent_dimensions(self) -> int:
        """The number of measured parent input dimensions."""
        return len(self.fit_context.node.parent_outputs)


def _mark_custom_kernel(
    value: Kernel | KernelFactoryProtocol | None, self: GaussianProcessSurrogate
) -> Kernel | KernelFactoryProtocol | None:
    """Mark the surrogate as using a custom kernel (for deprecation purposes)."""
    if value is not None and type(value) is not BayBEKernelFactory:
        self._custom_kernel = True

    return value


@define
class GaussianProcessSurrogate(Surrogate):
    """A Gaussian process surrogate model."""

    # TODO: Enable multi-target support via batching

    # Note [Scaling Workaround]
    # -------------------------
    # For GPs, we deactivate the base class scaling and instead let the botorch
    # model internally handle input/output scaling. The reason is that we need to
    # make `to_botorch` expose the actual botorch GP object, instead of going
    # via the `AdapterModel`, because certain acquisition functions (like qNIPV)
    # require the capability to `fantasize`, which the `AdapterModel` does not support.
    # The base class scaling thus needs to be disabled since otherwise the botorch GP
    # object would be trained on pre-scaled input/output data. This would cause a
    # problem since the resulting `posterior` method of that object is exposed
    # to `optimize_acqf_*`, which is configured to be called on the original scale.
    # Moving the scaling operation into the botorch GP object avoids this conflict.

    supports_kernel_overrides: ClassVar[bool] = True
    # See base class.

    supports_transfer_learning: ClassVar[bool] = True
    # See base class.

    supports_multiple_steps: ClassVar[bool] = True
    # See base class.

    _custom_kernel: bool = field(init=False, default=False, repr=False, eq=False)
    """Legacy flag for custom surrogate kernels affected by task-attachment changes.

    Parameter overrides do not set this flag: default residual construction still
    attaches the default task kernel unless an explicit TL override replaces it.
    This flag does not classify the final composed covariance.
    """

    kernel_factory: KernelFactoryProtocol | None = field(
        alias="kernel_or_factory",
        converter=pipe(  # type: ignore[misc]
            Converter(_mark_custom_kernel, takes_self=True),  # type: ignore[call-overload]
            optional_c(
                partial(to_component_factory, component_type=GPComponentType.KERNEL)
            ),
        ),
        default=None,
        validator=optional(is_callable()),
    )
    """The factory used to create the kernel for the Gaussian process.

    Accepts:
        * :class:`baybe.kernels.base.Kernel`
        * :obj:`.components.kernel.KernelFactoryProtocol`
        * :class:`gpytorch.kernels.Kernel`

    A :attr:`~baybe.parameters.base.Parameter.override_kernel` removes its parameter
    from this kernel and contributes a separate multiplicative factor. For task
    parameters, it is derived from
    :attr:`~baybe.parameters.categorical.TaskParameter.override_transfer_learning_mode`
    and replaces the task factor in the same way. When not all parameters are removed
    by an override, the configured kernel or factory must support excluding the
    overridden parameters; otherwise,
    :class:`~baybe.exceptions.IncompatibleOverrideError` is raised. If all parameters
    are overridden, this kernel or factory is not used. Without overrides, it is used
    unchanged.

    See :ref:`parameter_kernel_overrides` for details and limitations.

    If :attr:`symmetries` are configured, the resulting kernel is additionally made
    invariant under them (see :ref:`invariant_kernels`).
    """

    mean_factory: MeanFactoryProtocol | None = field(
        alias="mean_or_factory",
        default=None,
        converter=optional_c(
            partial(to_component_factory, component_type=GPComponentType.MEAN)  # type: ignore[misc]
        ),
        validator=optional(is_callable()),
    )
    """The factory used to create the mean function for the Gaussian process.

    Accepts:
        * :obj:`.components.mean.MeanFactoryProtocol`
        * :class:`gpytorch.means.Mean`
    """

    likelihood_factory: LikelihoodFactoryProtocol | None = field(
        alias="likelihood_or_factory",
        default=None,
        converter=optional_c(
            partial(to_component_factory, component_type=GPComponentType.LIKELIHOOD)  # type: ignore[misc]
        ),
        validator=optional(is_callable()),
    )
    """The factory used to create the likelihood for the Gaussian process.

    Accepts:
        * :obj:`.components.likelihood.LikelihoodFactoryProtocol`
        * :class:`gpytorch.likelihoods.Likelihood`
    """

    fit_criterion_factory: FitCriterionFactoryProtocol | None = field(
        alias="fit_criterion_or_factory",
        default=None,
        converter=optional_c(
            partial(to_component_factory, component_type=GPComponentType.CRITERION)  # type: ignore[misc]
        ),
        validator=optional(is_callable()),
    )
    """The fitting criterion for Gaussian process hyperparameter optimization.

    Accepts:
        * :class:`.components.fit_criterion.FitCriterion`
        * :obj:`.components.fit_criterion.FitCriterionFactoryProtocol`
    """

    symmetries: tuple[Symmetry, ...] = field(
        factory=tuple,
        converter=to_tuple,
        validator=deep_iterable(member_validator=instance_of(Symmetry)),
        kw_only=True,
    )
    """Symmetries enforced by construction of an invariant kernel.

    In contrast to
    :attr:`~baybe.recommenders.pure.bayesian.base.BayesianRecommender.symmetries`,
    which trigger data augmentation, these symmetries are built into the kernel, so
    that the model predictions are exactly invariant. See :ref:`invariant_kernels` for
    details and limitations.
    """

    # TODO: type should be `SingleTaskGP | RGPEModel | None` but is currently omitted
    #   due to: https://github.com/python-attrs/cattrs/issues/531
    _model = field(init=False, default=None, eq=False)
    """The fitted BoTorch model."""

    @symmetries.validator
    def _validate_symmetries(  # noqa: DOC101, DOC103
        self, _: Any, value: tuple[Symmetry, ...]
    ) -> None:
        """Validate that the symmetries can be enforced via kernel construction."""
        _symmetry.validate_symmetries(value)

    @staticmethod
    def _make_input_transform(
        context: _ModelContext | _MultiStepGPContext,
    ) -> InputTransform:
        """Create the input transform for the Gaussian process."""
        from botorch.models.transforms.input import ChainedInputTransform, Normalize

        model_context: _ModelContext | None
        if isinstance(context, _ModelContext):
            model_context, n_parents = context, 0
        else:
            model_context, n_parents = (
                context.model_context,
                context.n_parent_dimensions,
            )

        if model_context is None:
            return Normalize(n_parents, bounds=None)

        n_searchspace = len(model_context.searchspace.comp_rep_columns)
        if not n_parents:
            return Normalize(
                n_searchspace,
                bounds=model_context.parameter_bounds,
                indices=model_context.numerical_indices,
            )

        n_inputs = n_searchspace + n_parents
        return ChainedInputTransform(
            searchspace=Normalize(
                n_inputs,
                bounds=model_context.parameter_bounds,
                indices=list(range(n_searchspace)),
            ),
            parents=Normalize(
                n_inputs,
                bounds=None,
                indices=list(range(n_searchspace, n_inputs)),
            ),
        )

    @staticmethod
    def _make_outcome_transform(train_y: Tensor) -> Standardize:
        """Create the (unfitted) outcome transform for the Gaussian process."""
        from botorch.models.transforms.outcome import Standardize

        outcome_transform = Standardize(m=train_y.shape[-1])
        outcome_transform(train_y)
        return outcome_transform

    @classmethod
    def from_preset(
        cls,
        preset: GaussianProcessPreset | str,
        kernel_or_factory: KernelFactoryProtocol
        | Kernel
        | GPyTorchKernel
        | None = None,
        mean_or_factory: MeanFactoryProtocol | GPyTorchMean | None = None,
        likelihood_or_factory: LikelihoodFactoryProtocol
        | GPyTorchLikelihood
        | None = None,
        fit_criterion_or_factory: FitCriterion
        | FitCriterionFactoryProtocol
        | None = None,
        *,
        symmetries: Iterable[Symmetry] = (),
    ) -> Self:
        """Create a Gaussian process surrogate from one of the defined presets.

        Unlike the regular constructor, where a ``None`` value for a factory argument
        defers to context-dependent auto-selection at fit time, a ``None`` value here
        falls back to the corresponding default of the chosen preset.

        Args:
            preset: The preset to use.
            kernel_or_factory: The kernel (factory) to use.
            mean_or_factory: The mean (factory) to use.
            likelihood_or_factory: The likelihood (factory) to use.
            fit_criterion_or_factory: The fit criterion (factory) to use.
            symmetries: The symmetries to enforce via kernel construction.

        Returns:
            The Gaussian process surrogate configured according to the preset.
        """
        preset = GaussianProcessPreset(preset)

        module_name = (
            f"baybe.surrogates.gaussian_process.presets.{preset.value.lower()}"
        )
        module = importlib.import_module(module_name)

        kernel = kernel_or_factory or getattr(module, "KERNEL_FACTORY")
        mean = mean_or_factory or getattr(module, "MEAN_FACTORY")
        likelihood = likelihood_or_factory or getattr(module, "LIKELIHOOD_FACTORY")
        fit_criterion = fit_criterion_or_factory or getattr(
            module, "FIT_CRITERION_FACTORY"
        )

        gp = cls(kernel, mean, likelihood, fit_criterion, symmetries=symmetries)
        gp._custom_kernel = False  # preset are first-party features
        return gp

    def posterior_mean_function(
        self,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: IntoDataFrame,
    ) -> GPyTorchMean:
        """Create a GPyTorch mean module representing the surrogate's posterior mean.

        The method can be used to create the mean for a new
        :class:`GaussianProcessSurrogate` in two ways:

        * **Eagerly:** By calling the method and passing the returned module to a GP.
        * **Lazily:** By passing the bound method itself, without eagerly calling it.
            This works because the method signature complies with
            :obj:`~.components.mean.MeanFactoryProtocol`, i.e., the new GP will use it
            as a factory and call it automatically at fit time.

        If the mean-providing GP has not been fitted at call time, its prior mean module
        is returned instead (which coincides with the posterior in this case) and a
        :class:`UserWarning` is emitted.

        Args:
            searchspace: The search space of the *new* GP.
            objective: The objective of the *new* GP.
            measurements: The training data of the *new* GP.

        Returns:
            A mean module ready to be used as the mean of a new
            :class:`GaussianProcessSurrogate`.
        """
        if self._model is None:
            warnings.warn(
                f"'{self.__class__.__name__}' has not been fitted yet. "
                f"Therefore, the prior mean is returned (which coincides with the "
                f"posterior in this case).",
                UserWarning,
            )
            mean_factory = self.mean_factory or BayBEMeanFactory()
            return mean_factory(searchspace, objective, measurements)

        context = _ModelContext(
            searchspace, objective, nw.from_native(measurements, eager_only=True)
        )

        train_y = to_tensor(objective._pre_transform(measurements, allow_extra=True))
        if train_y.ndim == 1:
            train_y = train_y.unsqueeze(-1)

        input_transform = self._make_input_transform(context)
        input_transform.eval()

        outcome_transform = self._make_outcome_transform(train_y)
        outcome_transform.eval()

        return _make_posterior_mean_module(
            self._model, input_transform, outcome_transform
        )

    @override
    def to_botorch(self) -> Model:
        if self._model is None:
            raise ModelNotTrainedError(
                "The surrogate must be trained before a BoTorch model can be created."
            )
        return self._model

    @override
    @staticmethod
    def _make_parameter_scaler_factory(_: Parameter, /) -> type[InputTransform] | None:
        # For GPs, we let botorch handle the scaling. See [Scaling Workaround] above.
        return None

    @override
    @staticmethod
    def _make_target_scaler_factory() -> type[OutcomeTransform] | None:
        # For GPs, we let botorch handle the scaling. See [Scaling Workaround] above.
        return None

    @override
    def _posterior(self, candidates_comp_scaled: Tensor, /) -> Posterior:
        # Model being fit is guaranteed by the call in `posterior`
        assert self._model is not None
        return self._model.posterior(candidates_comp_scaled)

    def _resolve_kernel(self, context: _ModelContext) -> GPyTorchKernel:
        """Resolve the GP kernel, applying parameter-specific overrides.

        The effective kernel is the surrogate kernel restricted to the
        non-overridden dimensions, multiplied by one factor per non-vanishing override.
        If :attr:`symmetries` are configured, the result is finally made invariant
        under them.

        Args:
            context: The model context providing the inputs and override settings.

        Raises:
            ValueError: If the resolved kernels violate the override partition.
            IncompatibleOverrideError: If no kernel factor remains.

        Returns:
            The resolved and partition-validated kernel.
        """
        searchspace = context.searchspace
        overrides = _override.extract_parameter_kernel_overrides(searchspace)

        excluded_names = {
            p.name for p in searchspace.parameters if p.override_kernel is not None
        }
        residual = self._resolve_residual_kernel(context, excluded_names)
        excluded_dimensions = {
            i
            for name in excluded_names
            for i in searchspace.get_comp_rep_parameter_indices(name)
        }
        for name, kernel in overrides:
            expected = set(searchspace.get_comp_rep_parameter_indices(name))
            actual = _override.get_active_dimensions(kernel, searchspace)
            if actual != expected:
                raise ValueError(
                    f"The kernel override for '{name}' has 'active_dims' {actual}, "
                    f"but must use exactly the parameter indices {expected}."
                )

        if residual is not None and excluded_names:
            allowed = (
                set(range(len(searchspace.comp_rep_columns))) - excluded_dimensions
            )
            actual = _override.get_active_dimensions(residual, searchspace)
            if not actual <= allowed:
                raise ValueError(
                    f"The residual kernel's 'active_dims' {actual} must be a subset "
                    f"of the non-overridden indices {allowed}."
                )
        factors = [k for _, k in overrides]
        if residual is not None:
            factors.insert(0, residual)
        if not factors:
            raise IncompatibleOverrideError(
                "The kernel overrides leave no parameter contributing a kernel."
            )
        kernel = reduce(operator.mul, factors)

        if self.symmetries:
            kernel = _symmetry.make_symmetric_kernel(
                kernel,
                self.symmetries,
                searchspace,
                self._make_input_transform(context),
            )
        return kernel

    def _resolve_residual_kernel(
        self, context: _ModelContext, excluded_names: set[str]
    ) -> GPyTorchKernel | None:
        """Resolve the surrogate kernel restricted to the non-excluded dimensions.

        This is intentionally task-agnostic: it only removes ``excluded_names``.
        A task parameter is excluded here only if a transfer-learning override
        already replaced it; otherwise it is preserved by the surrogate kernel.
        """
        searchspace = context.searchspace
        factory = self.kernel_factory or BayBEKernelFactory()
        if not excluded_names:
            kernel = factory(searchspace, context.objective, context.measurements)
            if isinstance(kernel, _VanishingKernel):
                raise IncompatibleOverrideError(
                    f"A '{_VanishingKernel.__name__}' requires at least one "
                    f"non-vanishing kernel override."
                )
            return (
                kernel.to_gpytorch(searchspace)
                if isinstance(kernel, Kernel)
                else kernel
            )

        if all(p.name in excluded_names for p in searchspace.parameters):
            return None

        # Default kernel: build the (task-free) numerical base restricted to the
        # remaining parameters and re-add the default task kernel unless overridden.
        if isinstance(factory, BayBEKernelFactory):
            return self._resolve_default_base(
                context, excluded_names, factory.parameter_selector
            )

        # A fixed kernel is reduced directly by removing the excluded parameters.
        if isinstance(factory, PlainGPComponentFactory):
            spec = _override.reduce_kernel_spec(
                factory.component, excluded_names, searchspace, factory
            )
            return None if spec is None else spec.to_gpytorch(searchspace)

        # Any other callable factory: call it on the reduced space and reduce the
        # returned BayBE kernel. Factories needing full-space information or
        # returning a raw kernel are unsupported.
        reduced_space = searchspace._drop_parameters(excluded_names)
        try:
            returned = factory(reduced_space, context.objective, context.measurements)
        except (
            IncompatibleSearchSpaceError,
            _UnsupportedSearchSpaceAttributeError,
        ) as ex:
            _override.raise_incompatible_override(excluded_names, factory, ex)
        spec = _override.reduce_kernel_spec(
            returned, excluded_names, searchspace, factory
        )
        return None if spec is None else spec.to_gpytorch(searchspace)

    def _resolve_default_base(
        self,
        context: _ModelContext,
        excluded_names: set[str],
        selector: ParameterSelectorProtocol | None,
    ) -> GPyTorchKernel | None:
        """Resolve the default kernel base, excluding the given parameters.

        The numerical base always excludes the task; the default task kernel is
        re-added unless the task is itself overridden (i.e. already excluded).
        """
        # TODO: This method might become obsolete once it can be married with the lazy
        #  searchspace updates. In that case, it should be reworked so it is largely or
        #  fully replaced by a simple factory call.

        from baybe.surrogates.gaussian_process.presets.baybe import (
            _BayBENumericalKernelFactory,
            _BayBETaskKernelFactory,
        )

        searchspace = context.searchspace
        task_param = searchspace._task_parameter

        keep: ParameterSelectorProtocol = lambda parameter: (  # noqa: E731
            parameter.name not in excluded_names
            and parameter is not task_param
            and (selector is None or selector(parameter))
        )
        factors: list[GPyTorchKernel] = []
        if any(keep(p) for p in searchspace.parameters):
            base = _BayBENumericalKernelFactory(parameter_selector=keep)(
                searchspace, context.objective, context.measurements
            )
            factors.append(
                base.to_gpytorch(searchspace) if isinstance(base, Kernel) else base
            )
        if task_param is not None and task_param.name not in excluded_names:
            task = _BayBETaskKernelFactory()(
                searchspace, context.objective, context.measurements
            )
            factors.append(
                task.to_gpytorch(searchspace) if isinstance(task, Kernel) else task
            )

        return reduce(operator.mul, factors) if factors else None

    def _resolve_components(
        self, context: _ModelContext
    ) -> tuple[GPyTorchKernel, GPyTorchMean, GPyTorchLikelihood, FitCriterion]:
        """Resolve factory fields to concrete components.

        Resolves ``None`` fields to BayBE defaults and calls the factories with
        the given context. This handles the standard resolution path. If the task
        parameter's transfer learning mode models no task kernel, the non-kernel
        components are built for the reduced search space without it.

        Args:
            context: The model context providing searchspace, objective, and
                measurements.

        Raises:
            IncompatibleSearchSpaceError: If a non-kernel factory cannot handle the
                reduced search space without the task parameter.

        Returns:
            A tuple of (kernel, mean, likelihood, criterion).
        """
        mean_factory = self.mean_factory or BayBEMeanFactory()
        likelihood_factory = self.likelihood_factory or BayBELikelihoodFactory()
        criterion_factory = self.fit_criterion_factory or BayBEFitCriterionFactory()

        kernel = self._resolve_kernel(context)

        searchspace = context.searchspace
        task_param = searchspace._task_parameter
        if task_param is not None and isinstance(
            task_param.override_kernel, _VanishingKernel
        ):
            searchspace = searchspace._drop_parameters({task_param.name})

        args = (searchspace, context.objective, context.measurements)
        # User-specified factories may access attributes that are blocked on the
        # reduced search space
        try:
            mean = mean_factory(*args)
            likelihood = likelihood_factory(*args)
            criterion = criterion_factory(*args)
        except _UnsupportedSearchSpaceAttributeError as ex:
            raise IncompatibleSearchSpaceError(
                "The mean, likelihood and fit criterion factories must support the "
                "reduced search space without the task parameter when its kernel "
                "vanishes."
            ) from ex
        if self.symmetries:
            # IMPROVE: Non-constant means could be supported by averaging them over the
            #   symmetry transformations, which makes them invariant as well
            _symmetry.validate_mean(mean)

        return kernel, mean, likelihood, criterion

    @override
    def _fit(self, train_x: Tensor, train_y: Tensor) -> None:
        assert self._searchspace is not None  # ensured by base class
        assert self._objective is not None  # ensured by base class
        assert self._measurements is not None  # ensured by base class

        _symmetry.validate_searchspace_context(self.symmetries, self._searchspace)

        context = _ModelContext(self._searchspace, self._objective, self._measurements)
        self._fit_gp(train_x, train_y, context)

    @override
    def _validate_searchspace(self, searchspace: SearchSpace) -> None:
        super()._validate_searchspace(searchspace)
        task_param = searchspace._task_parameter

        # Check for custom kernel + multi-task clash (only relevant when the task
        # parameter has no kernel override, since the override mechanism handles task
        # kernel attachment explicitly).
        has_task_override = (
            task_param is not None and task_param.override_kernel is not None
        )
        if (
            searchspace.task_idx is not None
            and self._custom_kernel
            and not has_task_override
            and not strtobool(os.getenv("BAYBE_DISABLE_CUSTOM_KERNEL_WARNING", "False"))
        ):
            raise DeprecationError(
                f"We noticed that you are using a custom kernel architecture on a "
                f"search space that includes a '{TaskParameter.__name__}'. Please note "
                f"that the kernel logic of '{GaussianProcessSurrogate.__name__}' has "
                f"changed: the task kernel is no longer automatically added and must "
                f"now be explicitly included in your kernel (factory). "
                f"The '{ICMKernelFactory.__name__}' provides a suitable interface "
                f"for this purpose. If you are aware of this breaking change and wish "
                f"to proceed with your current kernel architecture, you can disable "
                f"this error by setting the 'BAYBE_DISABLE_CUSTOM_KERNEL_WARNING' "
                f"environment variable to a truthy value."
            )

    @override
    def _fit_multi_step_model(
        self, train_x: Tensor, train_y: Tensor, context: _MultiStepFitContext
    ) -> None:
        if context.searchspace is not None:
            _symmetry.validate_searchspace_context(self.symmetries, context.searchspace)
        self._fit_gp(train_x, train_y, _MultiStepGPContext(context))

    def _fit_gp(
        self,
        train_x: Tensor,
        train_y: Tensor,
        context: _ModelContext | _MultiStepGPContext,
    ) -> None:
        """Fit a GP using the provided model context."""
        model_context = (
            context.model_context
            if isinstance(context, _MultiStepGPContext)
            else context
        )
        n_inputs = (
            context.n_input_dimensions
            if isinstance(context, _MultiStepGPContext)
            else len(context.searchspace.comp_rep_columns)
        )
        if not n_inputs or train_x.shape[-1] != n_inputs:
            raise ValueError(
                "The prepared GP inputs have an invalid number of columns."
            )

        if isinstance(context, _MultiStepGPContext) and context.n_parent_dimensions:
            import torch

            parents = train_x[..., context.n_searchspace_dimensions :]
            if not torch.isfinite(parents.amax(dim=-2) - parents.amin(dim=-2)).all():
                raise ValueError("The range of parent inputs must be finite.")

        kernel: GPyTorchKernel | None = None
        mean: GPyTorchMean | None = None
        likelihood: GPyTorchLikelihood | None = None
        criterion = FitCriterion.MARGINAL_LOG_LIKELIHOOD
        task_param: TaskParameter | None = None

        if model_context is not None:
            searchspace = model_context.searchspace
            task_param = searchspace._task_parameter
            kernel, mean, likelihood, criterion = self._resolve_components(
                model_context
            )
            if isinstance(context, _MultiStepGPContext) and context.n_parent_dimensions:
                import torch

                from baybe.surrogates.gaussian_process.presets.baybe import (
                    _BayBENumericalKernelFactory,
                )

                kernel = deepcopy(kernel)
                if kernel.active_dims is None:
                    kernel.active_dims = torch.arange(context.n_searchspace_dimensions)
                elif any(
                    i < 0 or i >= context.n_searchspace_dimensions
                    for i in kernel.active_dims.tolist()
                ):
                    raise IncompatibleSearchSpaceError(
                        "The search-space kernel cannot use parent input dimensions."
                    )
                parent_kernel = _BayBENumericalKernelFactory._make_for_parent_inputs(
                    list(
                        range(
                            context.n_searchspace_dimensions, context.n_input_dimensions
                        )
                    )
                )
                if any(
                    p.override_kernel is not None for p in searchspace.parameters
                ) or (
                    self.kernel_factory is not None
                    and type(self.kernel_factory) is not BayBEKernelFactory
                ):
                    warnings.warn(
                        "The configured search-space kernel is multiplied by a "
                        "separate BayBE default kernel for the parent inputs.",
                        KernelCompositionWarning,
                    )
                kernel = kernel * parent_kernel
        else:
            from baybe.surrogates.gaussian_process.presets.baybe import (
                _BayBENumericalKernelFactory,
            )

            kernel = _BayBENumericalKernelFactory._make_for_parent_inputs(
                list(range(n_inputs))
            )

        import botorch

        ### Input/output scaling
        # NOTE: For GPs, we let BoTorch handle scaling (see [Scaling Workaround] above)
        input_transform = self._make_input_transform(context)

        ### Model construction and fitting
        def fit_gp(
            x: Tensor, y: Tensor, /, *, copy_components: bool = False
        ) -> SingleTaskGP:
            model_kwargs: dict[str, Any] = {
                "input_transform": input_transform,
                "mean_module": mean,
                "covar_module": kernel,
                "likelihood": likelihood,
            }
            if copy_components:
                model_kwargs = deepcopy(model_kwargs)
            model_kwargs["outcome_transform"] = self._make_outcome_transform(y)
            model = botorch.models.SingleTaskGP(x, y, **model_kwargs)
            botorch.fit.fit_gpytorch_mll(criterion.to_gpytorch(model.likelihood, model))
            return model

        if (
            model_context is not None
            and task_param is not None
            and task_param.override_transfer_learning_mode is TransferLearningMode.RGPE
        ):
            from baybe.surrogates.gaussian_process._rgpe import RGPEModel

            self._model = RGPEModel.from_searchspace(
                model_context.searchspace,
                train_x,
                train_y,
                partial(fit_gp, copy_components=True),
            )
        else:
            self._model = fit_gp(train_x, train_y)

    @override
    def __str__(self) -> str:
        fields = [
            to_string(
                "Kernel factory", self.kernel_factory or "auto", single_line=True
            ),
            to_string("Mean factory", self.mean_factory or "auto", single_line=True),
            to_string(
                "Likelihood factory",
                self.likelihood_factory or "auto",
                single_line=True,
            ),
            to_string(
                "Fit criterion factory",
                self.fit_criterion_factory or "auto",
                single_line=True,
            ),
            to_string("Symmetries", list(self.symmetries) or "none", single_line=True),
        ]
        return to_string(super().__str__(), *fields)


def _make_posterior_mean_module(
    model: Model,
    input_transform: InputTransform,
    outcome_transform: Standardize,
) -> GPyTorchMean:
    """Make a :class:`~gpytorch.means.Mean` that represents the posterior mean of a GP.

    Computationally, this is achieved by wrapping a deep copy of the provided GP with
    all parameters frozen, so that training a new GP consuming the module cannot alter
    the pretrained one.

    Transformations are applied to automatically align the spaces of the providing and
    consuming model, bridging the gap between their different modeling contexts:

    * **Input un-normalization**:
      When the new GP calls the produced module during training or inference, the inputs
      have already been normalized by the new GP's input transform. For this purpose,
      the inputs are un-normalized before passed to the pretrained GP. Without this
      step, the pretrained GP would receive inputs on the wrong scale and return
      meaningless predictions.

    * Output **un-standardization:**
      The produced mean values are expected in the original GP's output space, i.e.,
      the prior mean of the consuming GP should exactly match the posterior mean of the
      pretrained GP. However, the consuming GP transforms the output values of the
      mean module into its own scale, which would corrupt the result. To cancel out
      this effect, the inverse of this transformation is applied to the pretrained
      module output before passing it to the consuming GP.

    Args:
        model: The fitted GP whose posterior mean is to be extracted.
        input_transform: The new GP's input transform, used to un-normalize inputs.
        outcome_transform: The new GP's outcome transform, used to un-standardize
            outputs.

    Returns:
        A mean module ready for use in a new GP.
    """
    from copy import deepcopy

    import gpytorch

    frozen_model = deepcopy(model)
    for param in frozen_model.parameters():
        param.requires_grad = False
    frozen_model.eval()

    class _PosteriorMean(gpytorch.means.Mean):
        """GPyTorch mean wrapping a frozen GP's posterior."""

        def __init__(self) -> None:
            super().__init__()
            self.gp = frozen_model

        @override
        def forward(self, x: Tensor) -> Tensor:
            """Compute the prior mean in the new GP's standardized output space."""
            from botorch.posteriors import GPyTorchPosterior

            x_raw = input_transform.untransform(x)
            posterior = self.gp.posterior(x_raw)
            # Gaussian, since the GP's outcome transform is affine
            assert isinstance(posterior, GPyTorchPosterior)
            posterior_mean = posterior.mean
            standardized, _ = outcome_transform(posterior_mean)
            return standardized.squeeze(-1)

    return _PosteriorMean()


# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()
