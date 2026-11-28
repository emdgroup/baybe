"""Fitting of the per-node models behind a multi-step network.

This module builds node training frames, feasibility classifiers, and the
local surrogates that the network model composes.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from attrs import define, field
from pandas.api.types import is_numeric_dtype
from typing_extensions import override

from baybe.exceptions import IncompatibilityError, ModelNotTrainedError
from baybe.kernels.base import Kernel
from baybe.recommenders.pure.experimental_feasibility import (
    InfeasibleMeasurementMode,
    _GaussianProcessClassifier,
)
from baybe.searchspace.core import SearchSpace
from baybe.surrogates.base import SurrogateProtocol
from baybe.surrogates.gaussian_process.core import GaussianProcessSurrogate
from baybe.surrogates.gaussian_process.presets.baybe import (
    KERNEL_FACTORY as BAYBE_DEFAULT_KERNEL_FACTORY,
)
from baybe.targets.base import Target
from baybe.targets.numerical import NumericalTarget
from baybe.utils.validation import validate_target_input

from .._columns import (
    EXPERIMENT_GROUP,
    FEASIBILITY_FEATURE_PREFIX,
    FEASIBILITY_LABEL,
    MEASUREMENT_ID,
)
from ..dag import MultiStepDAG, MultiStepNode
from ..data import (
    _is_finite_observation,
    _predicted_mean_rows,
)
from ..layout import (
    _ConfigurationSpace,
    _fit_layout_surrogate,
    _FitInputContext,
    _make_model_context,
    _require_layout_features,
    _validate_layout_surrogate,
)

if TYPE_CHECKING:
    from botorch.models.model import Model
    from botorch.models.model import Model as _ModelBase
    from botorch.posteriors.posterior import Posterior as _PosteriorBase
    from torch import Tensor

    from baybe.objectives.base import Objective

else:
    _ModelBase = object
    _PosteriorBase = object


@define
class _MultiStepGPClassifier(_GaussianProcessClassifier):
    """Fit the node-success classifier with a zero mean and BayBE's default kernel."""

    _is_prior: bool = field(default=False, init=False)

    def initialize_prior(self, context: _FitInputContext, objective: Objective) -> None:
        """Construct the unconditioned classifier without adding observations."""
        import torch
        from botorch.exceptions import InputDataWarning, UserInputWarning
        from botorch.models import SingleTaskVariationalGP
        from gpytorch.likelihoods import BernoulliLikelihood
        from gpytorch.means import ZeroMean

        n_features = len(context.comp_rep_columns)
        if not n_features:
            raise IncompatibilityError(
                "The feasibility classifier requires at least one computational "
                "input feature. Check the node inputs and parent context."
            )
        measurements = pd.DataFrame(
            columns=[*context.parameter_names, FEASIBILITY_LABEL]
        )
        model_context = _make_model_context(context, objective, measurements)
        kernel = BAYBE_DEFAULT_KERNEL_FACTORY(context, objective, measurements)
        if isinstance(kernel, Kernel):
            kernel = kernel.to_gpytorch(context)
        # Inducing locations define the approximation only; no labels are supplied
        # and prior predictions below bypass the variational distribution entirely.
        inducing = torch.zeros((1, n_features), dtype=torch.double)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InputDataWarning)
            warnings.simplefilter("ignore", UserInputWarning)
            model = SingleTaskVariationalGP(
                inducing,
                inducing_points=inducing,
                likelihood=BernoulliLikelihood(),
                covar_module=kernel,
                mean_module=ZeroMean(),
                input_transform=self._make_input_transform(model_context),
            )
        self._searchspace = context
        self._objective = objective
        self._measurements = measurements
        self._input_scaler = self._make_input_scaler(context)
        self._output_scaler = self._make_output_scaler(objective, measurements)
        self._model = model
        self._is_prior = True

    @override
    def fit(
        self,
        searchspace: SearchSpace,
        objective: Objective,
        measurements: pd.DataFrame,
    ) -> None:
        try:
            super().fit(searchspace, objective, measurements)
        except Exception:
            # The base fit caches its context before fitting. A failed fit must
            # neither expose stale predictions nor make a retry look cached.
            self._model = None
            self._measurements_hash = None
            raise

    @override
    def _fit(self, train_x: Tensor, train_y: Tensor) -> None:
        """Fit variational class probabilities and kernel hyperparameters.

        Raises:
            IncompatibilityError: If the classifier input has no features.
        """
        self._model = None
        self._is_prior = False
        if train_x.shape[-1] == 0:
            raise IncompatibilityError(
                "The feasibility classifier requires at least one computational "
                "input feature. Check the node inputs and parent context."
            )

        from botorch.exceptions import InputDataWarning, UserInputWarning
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskVariationalGP
        from gpytorch.likelihoods import BernoulliLikelihood
        from gpytorch.means import ZeroMean
        from gpytorch.mlls import VariationalELBO

        assert self._searchspace is not None
        assert self._objective is not None
        assert self._measurements is not None

        fit_context = self._searchspace
        context = _make_model_context(fit_context, self._objective, self._measurements)
        kernel = BAYBE_DEFAULT_KERNEL_FACTORY(
            context.searchspace, context.objective, context.measurements
        )
        if isinstance(kernel, Kernel):
            kernel = kernel.to_gpytorch(context.searchspace)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InputDataWarning)
            warnings.simplefilter("ignore", UserInputWarning)
            model = SingleTaskVariationalGP(
                train_x,
                train_y,
                likelihood=BernoulliLikelihood(),
                inducing_points=len(train_x),
                covar_module=kernel,
                mean_module=ZeroMean(),
                input_transform=(
                    self._make_input_transform(context)
                    if fit_context.comp_rep_columns
                    else None
                ),
            )
        criterion = VariationalELBO(
            model.likelihood, model.model, num_data=len(train_x)
        )
        fit_gpytorch_mll(criterion)
        self._model = model

    @override
    def posterior_probabilities(self, candidates_comp: Tensor, /) -> Tensor:
        """Return integrated class probabilities from the fitted GP.

        Raises:
            ModelNotTrainedError: If the classifier has not been fitted successfully.
        """
        if self._model is None:
            raise ModelNotTrainedError(
                f"The {self.__class__.__name__} has no successfully fitted "
                "feasibility model."
            )
        if self._is_prior:
            assert self._input_scaler is not None
            model = self._model
            model.eval()
            inputs = self._input_scaler.transform(candidates_comp)
            inputs = model.transform_inputs(inputs)
            return model.likelihood(model.model.forward(inputs)).mean.reshape(-1)
        return super().posterior_probabilities(candidates_comp)


def _conditioned_output_names(node: MultiStepNode) -> tuple[str, ...]:
    """Return the node outputs that a feasibility condition restricts."""
    return tuple(
        output_name
        for output_name in node.output_names
        if any(
            condition.column == output_name for condition in node.feasibility_conditions
        )
    )


def _make_feasibility_searchspace(
    dag: MultiStepDAG,
    node: MultiStepNode,
    inputs: pd.DataFrame,
) -> tuple[_FitInputContext, dict[str, str]]:
    """Create a local feature space and names for numeric-output probabilities."""
    from baybe.multistep.data import _make_local_fit_context
    from baybe.parameters.numerical import NumericalContinuousParameter

    input_names = dag.context.input_names(node)
    base = _make_local_fit_context(
        dag.context,
        node,
        inputs[list(input_names)],
        product_free=dag.product_free,
    )
    conditions_by_output = set(_conditioned_output_names(node))
    feature_names: dict[str, str] = {}
    used_names = (
        {parameter.name for parameter in dag.parameter_by_name.values()}
        | {output for dag_node in dag.nodes for output in dag_node.output_names}
        | {
            condition.column
            for dag_node in dag.nodes
            for condition in dag_node.feasibility_conditions
        }
        | {
            input_name
            for dag_node in dag.nodes
            for input_name in dag.context.input_names(dag_node)
        }
    )
    probability_parameters = []
    for output_index, output_name in enumerate(node.output_names):
        if output_name not in conditions_by_output:
            continue
        candidate = f"{FEASIBILITY_FEATURE_PREFIX}{output_index}"
        while candidate in used_names:
            candidate += "_"
        used_names.add(candidate)
        feature_names[output_name] = candidate
        probability_parameters.append(
            NumericalContinuousParameter(candidate, bounds=(0.0, 1.0))
        )
    parameters = [*base.parameters, *probability_parameters]
    context: _FitInputContext = (
        _ConfigurationSpace.from_parameters(parameters)
        if dag.product_free
        else SearchSpace.from_product(parameters)
    )
    return context, feature_names


def _make_grouped_folds(frame: pd.DataFrame) -> tuple[tuple[list[int], list[int]], ...]:
    """Partition rows deterministically without separating known experiment groups."""
    if frame.empty:
        return ()
    identities = frame[MEASUREMENT_ID].tolist()
    groups = frame[EXPERIMENT_GROUP].tolist()
    members: dict[Any, list[int]] = {}
    for position, (identity, group) in enumerate(zip(identities, groups)):
        try:
            missing_group = bool(pd.isna(group))
        except (TypeError, ValueError):
            missing_group = False
        key = ("measurement", identity) if missing_group else group
        try:
            hash(key)
        except TypeError as ex:
            raise IncompatibilityError(
                f"Cross-fit group identity at row {identity!r} must be hashable."
            ) from ex
        members.setdefault(key, []).append(position)

    if len(members) == 1:
        return (([], list(range(len(frame)))),)
    n_folds = min(5, len(members))
    buckets: list[list[int]] = [[] for _ in range(n_folds)]
    bucket_sizes = [0] * n_folds
    ordered_groups = sorted(
        members.values(), key=lambda positions: (-len(positions), positions[0])
    )
    for positions in ordered_groups:
        bucket_index = min(
            range(n_folds), key=lambda index: (bucket_sizes[index], index)
        )
        buckets[bucket_index].extend(positions)
        bucket_sizes[bucket_index] += len(positions)
    all_positions = set(range(len(frame)))
    return tuple(
        (
            sorted(all_positions - set(test_positions)),
            sorted(test_positions),
        )
        for test_positions in buckets
    )


def _interval_probability(
    node: MultiStepNode,
    output_name: str,
    posterior: Any,
    *,
    posterior_index: int | None = None,
) -> Tensor:
    """Compute one output's posterior mass inside its joint feasibility interval.

    Args:
        node: The node defining the feasibility conditions.
        output_name: The output whose interval mass is computed.
        posterior: The posterior to evaluate.
        posterior_index: The output position in ``posterior``. Defaults to the
            output's position in the node bundle. The product-free out-of-fold path
            fits one independent single-output posterior per output and passes ``0``
            so that the posterior is not indexed with the bundle position.
    """
    conditions = tuple(
        condition
        for condition in node.feasibility_conditions
        if condition.column == output_name
    )
    if not conditions:
        return posterior.mean.new_ones(posterior.mean.shape[:-1] + (1,))

    import torch

    output_index = (
        node.output_names.index(output_name)
        if posterior_index is None
        else posterior_index
    )
    mean = posterior.mean[..., output_index : output_index + 1]
    standard_deviation = (
        posterior.variance[..., output_index : output_index + 1].clamp_min(0.0).sqrt()
    )
    deterministic = standard_deviation == 0.0
    standard_deviation = standard_deviation.clamp_min(
        torch.finfo(standard_deviation.dtype).eps
    )
    lower_bounds = [
        cast(float, condition.threshold)
        for condition in conditions
        if condition.operator == ">=" and condition.threshold is not None
    ]
    upper_bounds = [
        cast(float, condition.threshold)
        for condition in conditions
        if condition.operator == "<=" and condition.threshold is not None
    ]
    lower = max(lower_bounds) if lower_bounds else None
    upper = min(upper_bounds) if upper_bounds else None
    if lower is not None and upper is not None and lower > upper:
        return mean.new_zeros(mean.shape)

    upper_probability = mean.new_ones(mean.shape)
    if upper is not None:
        upper_probability = torch.special.ndtr(
            (mean.new_tensor(upper) - mean) / standard_deviation
        )
    lower_probability = mean.new_zeros(mean.shape)
    if lower is not None:
        lower_probability = torch.special.ndtr(
            (mean.new_tensor(lower) - mean) / standard_deviation
        )
    probability = (upper_probability - lower_probability).clamp(0.0, 1.0)
    deterministic_passes = torch.ones_like(mean, dtype=torch.bool)
    if lower is not None:
        deterministic_passes &= mean >= lower
    if upper is not None:
        deterministic_passes &= mean <= upper
    return torch.where(deterministic, deterministic_passes.to(mean.dtype), probability)


def _output_probability_features(
    node: MultiStepNode,
    output_model: Model,
    inputs_comp: Tensor,
) -> dict[str, Tensor]:
    """Return one differentiable interval-probability feature per constrained output."""
    output_names = tuple(
        name
        for name in node.output_names
        if any(condition.column == name for condition in node.feasibility_conditions)
    )
    if not output_names:
        return {}
    posterior = cast(Any, output_model).posterior(inputs_comp)
    return {name: _interval_probability(node, name, posterior) for name in output_names}


def _make_regression_training_frames(
    dag: MultiStepDAG,
    node: MultiStepNode,
    raw_frame: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Apply one node's failure mode to raw rows without changing their labels."""
    input_names = dag.context.input_names(node)
    mode = node.infeasible_measurement_mode
    records = raw_frame.to_dict(orient="records")

    def is_failure(record: Mapping[str, Any]) -> bool:
        """Recognize a known failure without treating unknown labels as failures."""
        value = record[FEASIBILITY_LABEL]
        return isinstance(value, (bool, np.bool_)) and not bool(value)

    def is_success(record: Mapping[str, Any]) -> bool:
        """Recognize a known success without treating unknown labels as successes."""
        value = record[FEASIBILITY_LABEL]
        return isinstance(value, (bool, np.bool_)) and bool(value)

    selected: list[dict[str, Any]] = []
    if mode is InfeasibleMeasurementMode.OBSERVED:
        selected = [dict(record) for record in records]
    elif mode is InfeasibleMeasurementMode.EXCLUDE:
        selected = [dict(record) for record in records if not is_failure(record)]
    elif mode is InfeasibleMeasurementMode.DUMMY:
        dummy = node.infeasible_dummy_value
        if dummy is None:
            raise IncompatibilityError(
                f"Node '{node.name}' uses "
                f"'{InfeasibleMeasurementMode.DUMMY.name}' without dummy outputs."
            )
        dummy_values = (
            dict(dummy) if isinstance(dummy, Mapping) else {node.output_names[0]: dummy}
        )
        for record in records:
            row = dict(record)
            if is_failure(record):
                row.update(dummy_values)
            selected.append(row)
    else:
        assert mode is InfeasibleMeasurementMode.PREDICTED_MEAN
        selected = [dict(record) for record in records if not is_failure(record)]
        failures = [
            {name: record[name] for name in input_names}
            for record in records
            if is_failure(record)
        ]
        if failures:
            successes = [
                (
                    {name: record[name] for name in input_names},
                    {name: record[name] for name in node.output_names},
                )
                for record in records
                if is_success(record)
            ]
            selected.extend(_predicted_mean_rows(dag, node, successes, failures))

    result = {}
    for output_name in node.output_names:
        frame = pd.DataFrame(
            selected,
            columns=[*input_names, *node.output_names],
        )
        frame = frame.loc[
            frame[output_name].notna(), [*input_names, output_name]
        ].copy()
        result[output_name] = frame
    return result


def validate_network_measurements(
    dag: MultiStepDAG,
    searchspace: SearchSpace | None,
    objective: Objective,
    measurements: pd.DataFrame,
) -> None:
    """Validate a complete multi-step measurement frame.

    The stock ``Campaign`` validates parameter and objective-target columns,
    but it does not know about the intermediate node outputs stored as extra
    columns. This function closes that gap before any node model is fitted.

    Args:
        dag: The DAG defining the expected data contract.
        searchspace: The DAG-wide search space passed by the recommender, or ``None``
            on the product-free path where no search space is materialized.
        objective: The objective assembled from the final nodes.
        measurements: The measurement frame containing complete DAG runs.

    Raises:
        IncompatibilityError: If columns are missing, duplicated, or
            non-finite, or if the search space/objective context does not
            match the DAG.
    """
    if measurements.columns.duplicated().any():
        duplicates = sorted(
            set(measurements.columns[measurements.columns.duplicated()])
        )
        raise IncompatibilityError(
            f"Measurement columns must be unique, but found duplicates: {duplicates}."
        )

    expected_parameters = tuple(dag.parameter_by_name)
    actual_parameters = (
        tuple(parameter.name for parameter in searchspace.parameters)
        if searchspace is not None
        else expected_parameters
    )
    if set(actual_parameters) != set(expected_parameters):
        raise IncompatibilityError(
            f"The search space parameters {sorted(actual_parameters)} do not match "
            f"the DAG parameters {sorted(expected_parameters)}."
        )

    output_names = tuple(output for node in dag.nodes for output in node.output_names)
    missing = [
        name
        for name in (*expected_parameters, *output_names)
        if name not in measurements.columns
    ]
    if missing:
        raise IncompatibilityError(
            f"The measurements are missing required columns: {missing}. Each row "
            f"must describe one completely executed DAG evaluation."
        )

    targets = tuple(
        dag.target_by_output[name]
        if name in dag.target_by_output
        else NumericalTarget(name)
        for name in output_names
    )
    try:
        validate_target_input(measurements, targets)
    except (TypeError, ValueError) as ex:
        raise IncompatibilityError(
            f"Invalid node target values in the measurement frame: {ex}"
        ) from ex

    non_numeric = [
        name for name in output_names if not is_numeric_dtype(measurements[name])
    ]
    if non_numeric:
        raise IncompatibilityError(
            f"Node output columns must be numeric, but columns {non_numeric} are not."
        )

    values = measurements[list(output_names)].to_numpy(dtype=float)
    invalid_outputs = ~np.isfinite(values).all(axis=0)
    if invalid_outputs.any():
        bad = np.asarray(output_names)[invalid_outputs].tolist()
        raise IncompatibilityError(
            f"Node output columns must be finite, but columns {bad} contain "
            f"NaN or infinite values."
        )

    expected_targets = dag.final_target_names
    actual_targets = tuple(target.name for target in objective.targets)
    if set(actual_targets) != set(expected_targets):
        raise IncompatibilityError(
            f"The objective targets {actual_targets} do not match the final node "
            f"targets {expected_targets}. The objective must be the DAG objective."
        )


def _validate_network_fit_context(
    dag: MultiStepDAG,
    searchspace: SearchSpace | None,
    objective: Objective,
) -> SearchSpace | None:
    """Validate and resolve the DAG-owned context of a stock ``fit`` call."""
    if dag.product_free:
        resolved = searchspace
        if resolved is not None:
            expected_parameters = dag.parameter_by_name
            supplied_parameters = {
                parameter.name: parameter for parameter in resolved.parameters
            }
            discrete_parameters = [
                parameter
                for parameter in expected_parameters.values()
                if parameter.is_discrete
            ]
            discrete_names = [parameter.name for parameter in discrete_parameters]
            # The number of possible discrete combinations is known arithmetically
            # from the active levels; no product rows are materialized.
            expected_combinations = (
                math.prod(
                    len(parameter.active_values) for parameter in discrete_parameters
                )
                if discrete_parameters
                else 0
            )
            columns = set(resolved.discrete.exp_rep.columns)
            supplied_rows = (
                list(
                    resolved.discrete.exp_rep[discrete_names].itertuples(
                        index=False, name=None
                    )
                )
                if set(discrete_names) <= columns
                else []
            )
            allowed_levels = {
                parameter.name: set(parameter.active_values)
                for parameter in discrete_parameters
            }
            foreign_level = any(
                value not in allowed_levels[name]
                for row in supplied_rows
                for name, value in zip(discrete_names, row)
            )
            # A complete, duplicate-free table with only active levels and the
            # arithmetically expected row count is necessarily the full product.
            incompatible_discrete = (
                len(supplied_rows) != expected_combinations
                or len(set(supplied_rows)) != len(supplied_rows)
                or foreign_level
            )
            if (
                set(supplied_parameters) != set(expected_parameters)
                or any(
                    supplied_parameters[name] != parameter
                    for name, parameter in expected_parameters.items()
                )
                or resolved.is_constrained
                or incompatible_discrete
            ):
                raise IncompatibilityError(
                    "The supplied search space is incompatible with the multi-step "
                    "DAG. Use the DAG's complete, unconstrained search space."
                )
    else:
        expected = dag.full_searchspace
        resolved = expected if searchspace is None else searchspace
        expected_parameters = {
            parameter.name: parameter for parameter in expected.parameters
        }
        supplied_parameters = {
            parameter.name: parameter for parameter in resolved.parameters
        }
        discrete_names = tuple(
            parameter.name for parameter in expected.discrete.parameters
        )
        expected_discrete = {
            tuple(row)
            for row in expected.discrete.exp_rep[list(discrete_names)].itertuples(
                index=False, name=None
            )
        }
        supplied_discrete = {
            tuple(row)
            for row in resolved.discrete.exp_rep.reindex(
                columns=discrete_names
            ).itertuples(index=False, name=None)
        }
        if (
            set(supplied_parameters) != set(expected_parameters)
            or any(
                supplied_parameters[name] != parameter
                for name, parameter in expected_parameters.items()
            )
            or resolved.is_constrained
            or supplied_discrete != expected_discrete
        ):
            raise IncompatibilityError(
                "The supplied search space is incompatible with the multi-step DAG. "
                "Use the DAG's complete, unconstrained search space."
            )

    expected_targets = tuple(target.name for target in dag.objective.targets)
    supplied_targets = tuple(target.name for target in objective.targets)
    if objective != dag.objective or supplied_targets != expected_targets:
        raise IncompatibilityError(
            "The supplied objective is incompatible with the multi-step DAG. "
            "Use the DAG's objective with its target order."
        )
    return resolved


def _make_node_model(models: tuple[Model, ...]) -> Model:
    """Combine independently fitted output models for one DAG node.

    Args:
        models: The models in the node's declared output order.

    Returns:
        The sole model unchanged, or a BoTorch model-list container.

    Raises:
        IncompatibilityError: If no output models are supplied.
    """
    if not models:
        raise IncompatibilityError("A node model requires at least one output model.")
    if len(models) == 1:
        return models[0]

    from botorch.models import ModelList
    from botorch.models.gpytorch import GPyTorchModel
    from botorch.models.model_list_gp_regression import ModelListGP

    if all(isinstance(model, GPyTorchModel) for model in models):
        return ModelListGP(*(cast(GPyTorchModel, model) for model in models))
    return ModelList(*models)


def _condition_node_model(model: Model, inputs: Tensor, outputs: Tensor) -> Model:
    """Condition a local model, preserving component-native GP transforms.

    Args:
        model: The fitted local model or GP bundle.
        inputs: Raw computational inputs with shape ``(..., q, d)``.
        outputs: Joint observations with shape ``(..., q, m)``.

    Returns:
        A temporary model conditioned on the supplied joint observations.

    Raises:
        IncompatibilityError: If a GP bundle's observation width does not match its
            components.
    """
    from botorch.models.model_list_gp_regression import ModelListGP

    if not isinstance(model, ModelListGP):
        return model.condition_on_observations(X=inputs, Y=outputs)

    if (
        outputs.ndim < 2
        or outputs.shape[-2] != inputs.shape[-2]
        or outputs.shape[-1] != model.num_outputs
    ):
        raise IncompatibilityError(
            "Joint node observations must match the GP bundle's q-axis and output "
            f"width ({inputs.shape[-2]}, {model.num_outputs}); received "
            f"{tuple(outputs.shape)}."
        )

    conditioned_models = tuple(
        cast(Any, component).condition_on_observations(
            X=inputs, Y=outputs[..., output_index : output_index + 1]
        )
        for output_index, component in enumerate(model.models)
    )
    return _make_node_model(conditioned_models)


def _ensure_layout_local_surrogate(
    node: MultiStepNode, surrogate: object, label: str
) -> None:
    """Reject surrogates that are not verified for product-free layouts.

    Args:
        node: The node whose output is fitted.
        surrogate: The configured or retained surrogate instance.
        label: The output label used in the error message.

    Raises:
        IncompatibilityError: If the surrogate is not the built-in Gaussian process
            surrogate. The feasibility classifier is not an output regressor and is
            fitted exclusively through its separate cross-fit path.
    """
    if type(surrogate) is not GaussianProcessSurrogate:
        raise IncompatibilityError(
            f"Node '{node.name}' uses surrogate '{type(surrogate).__name__}' for "
            f"output '{label}', which is not verified to operate as a product-free "
            "output regressor. Use the built-in Gaussian process surrogate."
        )


def _predicted_mean_template_used(node: MultiStepNode, frame: pd.DataFrame) -> bool:
    """Tell whether one frame reaches the auxiliary ``PREDICTED_MEAN`` template.

    ``_predicted_mean_rows`` walks the node outputs in order and stops at the first
    output without a finite successful value. The configured template is used only
    if the first output already has such a value in a frame that also contains a
    failure.

    Args:
        node: The node whose failure mode is checked.
        frame: Raw feasibility rows with the joint label and output columns.

    Returns:
        ``True`` if the auxiliary fit reaches ``_make_local_surrogate`` for this
        frame.
    """
    labels = frame[FEASIBILITY_LABEL]
    successes = labels.eq(True)
    if not labels.eq(False).any() or not successes.any():
        return False
    return any(
        _is_finite_observation(value)
        for value in frame.loc[successes, node.output_names[0]]
    )


def _predicted_mean_auxiliary_used_in_oof(
    node: MultiStepNode, raw_frame: pd.DataFrame
) -> bool:
    """Tell whether a visited out-of-fold training frame reaches the auxiliary fit.

    Args:
        node: The configured node.
        raw_frame: Raw feasibility rows with labels and group identities.

    Returns:
        ``True`` only if at least one fold with known test labels has a training
        frame that reaches the auxiliary template.
    """
    if not any(
        condition.column in node.output_names
        for condition in node.feasibility_conditions
    ):
        return False
    known = raw_frame[FEASIBILITY_LABEL].notna().to_numpy()
    if not known.any():
        return False
    return any(
        any(known[position] for position in test_positions)
        and _predicted_mean_template_used(node, raw_frame.iloc[train_positions])
        for train_positions, test_positions in _make_grouped_folds(raw_frame)
    )


def _make_local_surrogate(
    node: MultiStepNode,
    fit_context: _FitInputContext,
    target: Target,
    measurements: pd.DataFrame,
    label: str,
    template: SurrogateProtocol | None = None,
) -> SurrogateProtocol:
    """Build a local prior, a conditioned prior, or a regular fitted surrogate.

    Args:
        node: The node owning the output model.
        fit_context: The local input context for the surrogate.
        target: The output target and its pre-transformations.
        measurements: The usable local observations for this output.
        label: The output name used in contextual errors.
        template: The configured or previously retained surrogate.

    Returns:
        The independent local surrogate for the current data state.

    Raises:
        IncompatibilityError: If fewer than two observations are available for a
            surrogate without GP-prior support, if the configured GP prior cannot
            be represented, or if the local layout has no input feature.
    """
    objective = target.to_objective()
    surrogate = deepcopy(node.surrogate_model if template is None else template)
    if isinstance(fit_context, _ConfigurationSpace):
        _ensure_layout_local_surrogate(node, surrogate, label)
    if len(measurements) >= 2:
        if fit_context is not None and isinstance(fit_context, _ConfigurationSpace):
            _fit_layout_surrogate(surrogate, fit_context, objective, measurements)
        else:
            surrogate.fit(cast(SearchSpace, fit_context), objective, measurements)
        return surrogate

    if not isinstance(surrogate, GaussianProcessSurrogate):
        raise IncompatibilityError(
            f"Node '{node.name}' uses surrogate '{type(surrogate).__name__}', which "
            f"does not support the required GP prior for output '{label}' with "
            f"{len(measurements)} usable measurement(s)."
        )

    if isinstance(fit_context, _ConfigurationSpace):
        _validate_layout_surrogate(surrogate, fit_context)
        _require_layout_features(fit_context)

    try:
        import botorch
        import torch
        from joblib.hashing import hash as hash_measurements

        from baybe.utils.dataframe import to_tensor

        prior_measurements = measurements.iloc[:0].copy()
        context = _make_model_context(fit_context, objective, prior_measurements)
        kernel, mean, likelihood, _ = surrogate._resolve_components(context)
        train_x, train_y = to_tensor(
            pd.DataFrame(columns=fit_context.comp_rep_columns),
            objective._pre_transform(prior_measurements, allow_extra=True),
        )
        if train_y.ndim == 1:
            train_y = train_y.unsqueeze(-1)
        input_transform = (
            surrogate._make_input_transform(context)
            if fit_context.comp_rep_columns
            else None
        )
        surrogate._model = botorch.models.SingleTaskGP(
            train_x,
            train_y,
            input_transform=input_transform,
            outcome_transform=None,
            mean_module=mean,
            covar_module=kernel,
            likelihood=likelihood,
        )
        surrogate._searchspace = fit_context
        surrogate._objective = objective
        surrogate._measurements = prior_measurements
        surrogate._measurements_hash = hash_measurements(prior_measurements)
        surrogate._input_scaler = surrogate._make_input_scaler(fit_context)
        surrogate._output_scaler = surrogate._make_output_scaler(
            objective, prior_measurements
        )
        if len(measurements) == 1:
            train_x, train_y = to_tensor(
                fit_context.transform(measurements, allow_extra=True),
                objective._pre_transform(measurements, allow_extra=True),
            )
            if train_y.ndim == 1:
                train_y = train_y.unsqueeze(-1)
            # Initialize BoTorch's prediction caches before conditioning, matching
            # the native GP fantasy path without adding a synthetic observation.
            with torch.no_grad():
                surrogate._model.posterior(train_x)
            surrogate._model = surrogate._model.condition_on_observations(
                X=train_x, Y=train_y
            )
            surrogate._measurements = measurements
            surrogate._measurements_hash = hash_measurements(measurements)
    except Exception as ex:
        raise IncompatibilityError(
            f"Could not create the configured GP prior for output '{label}' of node "
            f"'{node.name}' using surrogate '{type(surrogate).__name__}': {ex}"
        ) from ex
    return surrogate
