"""Scoring policies for complete multi-step configurations."""

from __future__ import annotations

import gc
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import pandas as pd
from attrs import define, field

from baybe.acquisition.base import AcquisitionFunction
from baybe.exceptions import IncompatibilityError
from baybe.serialization import SerialMixin, converter

from ._columns import FEASIBILITY_LABEL
from .dag import MultiStepDAG
from .data import MultiStepData

if TYPE_CHECKING:
    from botorch.acquisition.acquisition import (
        AcquisitionFunction as BoAcquisitionFunction,
    )
    from torch import Tensor

    from .layout.configuration import _ConfigurationSpace
    from .model import MultiStepModel


class _ConfigurationScoring(NamedTuple):
    """Return the acquisition and any constraints for configuration optimization."""

    acquisition: BoAcquisitionFunction
    nonlinear_inequality_constraints: (
        list[tuple[Callable[[Tensor], Tensor], bool]] | None
    )


_PreparedConfigurationScoring = Callable[..., _ConfigurationScoring]


def _make_configuration_acquisition(
    model: MultiStepModel,
    references: pd.DataFrame,
    resolved_acquisition: AcquisitionFunction,
    *,
    sampling_seed: int,
    n_mc_samples: int,
    feasibility_scope: Literal["node", "dag"],
    cost: float,
    apply_fwa: bool,
) -> BoAcquisitionFunction:
    """Construct the base acquisition, optionally weighted by FWA.

    Args:
        model: The fitted multi-step network model.
        references: Complete successful process measurements.
        resolved_acquisition: The validated acquisition function.
        sampling_seed: Seed for acquisition Monte Carlo samples.
        n_mc_samples: Number of acquisition Monte Carlo samples.
        feasibility_scope: The classifier scope used by the campaign.
        cost: The configured next-node or remaining-process cost.
        apply_fwa: Whether to weight the acquisition by feasibility.

    Returns:
        The configured BoTorch acquisition.
    """
    from .layout.configuration import make_configuration_acquisition

    options: dict[str, Any] = {}
    if feasibility_scope == "dag":
        options["feasibility_scope"] = "dag"
    options["cost"] = cost
    if not apply_fwa:
        options["_apply_fwa"] = False
    return make_configuration_acquisition(
        model,
        references,
        resolved_acquisition,
        sampling_seed=sampling_seed,
        n_mc_samples=n_mc_samples,
        **options,
    )


def _is_qlogei_acquisition(
    acquisition_function: AcquisitionFunction | str,
) -> bool:
    """Return whether the configured acquisition resolves to qLogEI.

    Args:
        acquisition_function: The configured BayBE acquisition or its public name.

    Returns:
        Whether the acquisition uses qLogEI.
    """
    return (
        acquisition_function == "qLogEI"
        if isinstance(acquisition_function, str)
        else acquisition_function.abbreviation == "qLogEI"
    )


def _require_global_dag_qlogei(
    dag: MultiStepDAG,
    acquisition_function: AcquisitionFunction | str,
    feasibility_scope: Literal["node", "dag"],
) -> None:
    """Require the common qLogEI and global-feasibility prerequisites.

    Args:
        dag: The complete experiment DAG.
        acquisition_function: The configured acquisition function.
        feasibility_scope: The feasibility classifier scope.

    Raises:
        IncompatibilityError: If qLogEI or global DAG feasibility is unavailable.
    """
    if (
        not _is_qlogei_acquisition(acquisition_function)
        or feasibility_scope != "dag"
        or not any(node.feasibility_conditions for node in dag.nodes)
    ):
        raise IncompatibilityError(
            "FCA-0.5/FIA require qLogEI and a global-DAG feasibility model."
        )


@define(frozen=True, slots=False)
class _FWA:
    """Use stock acquisition weighted by full-path feasibility and cost."""


@define(frozen=True, slots=False)
class _FCA05:
    """Constrain the acquisition to configurations with feasibility at least 0.5."""


@define(frozen=True, slots=False)
class FIA:
    """Apply feasibility-integrated acquisition using its configured settings."""

    c: Literal["L/K"] = field()
    """Rule for deriving the feasibility weight from known labels."""

    minimum_scale: float = field()
    """Smallest accepted optimized qLogEI range before failing closed."""

    t: int = field()
    """Exponent applied to the feasibility weight."""

    def __attrs_post_init__(self) -> None:
        """Validate FIA's supported weighting parameters and range threshold.

        Raises:
            TypeError: If ``t`` is not a genuine integer.
            ValueError: If ``t`` is not positive or ``c`` is unsupported.
            IncompatibilityError: If ``minimum_scale`` is invalid.
        """
        class_name = self.__class__.__name__
        if isinstance(self.t, bool) or not isinstance(self.t, int):
            raise TypeError(f"{class_name}.t must be a positive integer.")
        if self.t < 1:
            raise ValueError(f"{class_name}.t must be a positive integer.")
        if self.c != "L/K":
            raise ValueError(f"{class_name}.c must be 'L/K'.")
        if (
            isinstance(self.minimum_scale, bool)
            or not isinstance(self.minimum_scale, (int, float))
            or not np.isfinite(self.minimum_scale)
            or self.minimum_scale < 0.0
        ):
            raise IncompatibilityError(
                f"{class_name}.minimum_scale must be a finite nonnegative number."
            )


def _prepare_configuration_scoring(
    strategy: _FWA | _FCA05 | FIA,
    *,
    data: MultiStepData,
    dag: MultiStepDAG,
    configuration_space: _ConfigurationSpace,
    acquisition_function: AcquisitionFunction | str,
    feasibility_scope: Literal["node", "dag"],
    cost: float,
) -> _PreparedConfigurationScoring:
    """Validate a scoring mode, then return its fitted-model scoring function.

    Args:
        strategy: Campaign-lifetime scoring settings.
        data: The campaign's measured data.
        dag: The campaign's experiment DAG.
        configuration_space: The space of complete configurations.
        acquisition_function: The configured configuration acquisition.
        feasibility_scope: The classifier scope used by the campaign.
        cost: The configured next-node or remaining-process cost.

    Returns:
        A scorer that applies the selected feasibility rule and cost.

    Raises:
        IncompatibilityError: If strategy prerequisites or FIA labels are invalid.
    """
    if isinstance(strategy, _FWA):

        def score_fwa(
            model: MultiStepModel,
            references: pd.DataFrame,
            resolved_acquisition: AcquisitionFunction,
            *,
            sampling_seed: int,
            n_mc_samples: int,
            feasibility_scope: Literal["node", "dag"],
            optimizer_seed: int,
            num_restarts: int,
            raw_samples: int,
        ) -> _ConfigurationScoring:
            """Apply FWA through the shared acquisition and score helper."""
            return _ConfigurationScoring(
                _make_configuration_acquisition(
                    model,
                    references,
                    resolved_acquisition,
                    sampling_seed=sampling_seed,
                    n_mc_samples=n_mc_samples,
                    feasibility_scope=feasibility_scope,
                    cost=cost,
                    apply_fwa=True,
                ),
                None,
            )

        return score_fwa

    _require_global_dag_qlogei(dag, acquisition_function, feasibility_scope)
    if isinstance(strategy, _FCA05):

        def score_fca(
            model: MultiStepModel,
            references: pd.DataFrame,
            resolved_acquisition: AcquisitionFunction,
            *,
            sampling_seed: int,
            n_mc_samples: int,
            feasibility_scope: Literal["node", "dag"],
            optimizer_seed: int,
            num_restarts: int,
            raw_samples: int,
        ) -> _ConfigurationScoring:
            """Apply the FCA threshold and normalize its feasible gain by cost."""
            from .acquisition.base import _resolve_score_scale
            from .layout.configuration import (
                _configuration_success_probability,
                _derive_seed,
                _make_configuration_scoring_acquisition,
            )

            acquisition = _make_configuration_acquisition(
                model,
                references,
                resolved_acquisition,
                sampling_seed=sampling_seed,
                n_mc_samples=n_mc_samples,
                feasibility_scope=feasibility_scope,
                cost=cost,
                apply_fwa=False,
            )
            acquisition = _make_configuration_scoring_acquisition(
                model,
                acquisition,
                _resolve_score_scale(resolved_acquisition),
                cost=cost,
                n_mc_samples=n_mc_samples,
                sampling_seed=sampling_seed,
                feasibility_scope=feasibility_scope,
                apply_feasibility=False,
            )

            def feasibility_constraint(point: Tensor, /) -> Tensor:
                candidates = point.unsqueeze(-2)
                if point.ndim == 1:
                    candidates = candidates.unsqueeze(0)
                probability = _configuration_success_probability(
                    model,
                    candidates,
                    feasibility_scope=feasibility_scope,
                    n_mc_samples=n_mc_samples,
                    sampling_seed=_derive_seed(sampling_seed, "global-feasibility"),
                )
                return (
                    probability.squeeze(0) - 0.5
                    if point.ndim == 1
                    else probability - 0.5
                )

            return _ConfigurationScoring(acquisition, [(feasibility_constraint, True)])

        return score_fca

    assert isinstance(strategy, FIA)
    labels = data.dag_feasibility_training_data(dag)[FEASIBILITY_LABEL]
    known_labels = [label for label in labels if not pd.isna(label)]
    if any(not isinstance(label, (bool, np.bool_)) for label in known_labels):
        raise IncompatibilityError(
            "FIA requires native binary global-DAG feasibility labels."
        )
    n_known = len(known_labels)
    if n_known == 0:
        raise IncompatibilityError(
            "FIA requires at least one known native feasibility label (K > 0)."
        )
    c = sum(not bool(label) for label in known_labels) / n_known
    feasibility_weight = c**strategy.t

    def score_fia(
        model: MultiStepModel,
        references: pd.DataFrame,
        resolved_acquisition: AcquisitionFunction,
        *,
        sampling_seed: int,
        n_mc_samples: int,
        feasibility_scope: Literal["node", "dag"],
        optimizer_seed: int,
        num_restarts: int,
        raw_samples: int,
    ) -> _ConfigurationScoring:
        """Build FIA's normalized blend from optimized qLogEI bounds."""
        import torch

        from .acquisition.base import _score_actions
        from .layout.configuration import (
            _configuration_success_probability,
            _derive_seed,
            make_comp_rep_acquisition,
            maximize_configuration_value,
        )

        acquisition = _make_configuration_acquisition(
            model,
            references,
            resolved_acquisition,
            sampling_seed=sampling_seed,
            n_mc_samples=n_mc_samples,
            feasibility_scope=feasibility_scope,
            cost=cost,
            apply_fwa=False,
        )

        def objective_value(rows: Tensor) -> Tensor:
            scores = acquisition(rows.unsqueeze(-2))
            if scores.shape != rows.shape[:-1] or not torch.isfinite(scores).all():
                raise IncompatibilityError(
                    "FIA qLogEI scores must be finite singleton values."
                )
            return scores

        maximum_score, _ = maximize_configuration_value(
            model,
            value=objective_value,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            seed=_derive_seed(optimizer_seed, "fia-max"),
            part="FIA qLogEI maximum",
        )
        negated_minimum, _ = maximize_configuration_value(
            model,
            value=lambda rows: -objective_value(rows),
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            seed=_derive_seed(optimizer_seed, "fia-min"),
            part="FIA qLogEI minimum",
        )
        minimum_score = (-negated_minimum).detach()
        maximum_score = maximum_score.detach()
        score_range = maximum_score - minimum_score
        if not torch.isfinite(score_range) or score_range <= strategy.minimum_scale:
            raise IncompatibilityError("FIA qLogEI range is degenerate.")

        def fia_value(candidates: Tensor) -> Tensor:
            objective_scores = objective_value(candidates)
            feasibility_probability = _configuration_success_probability(
                model,
                candidates.unsqueeze(-2),
                feasibility_scope=feasibility_scope,
                n_mc_samples=n_mc_samples,
                sampling_seed=_derive_seed(sampling_seed, "global-feasibility"),
            )
            if feasibility_probability.shape != objective_scores.shape:
                raise IncompatibilityError(
                    "FIA qLogEI and execution-path success scores must have the "
                    "same candidate shape."
                )
            alpha = ((objective_scores - minimum_score) / score_range).clamp(0.0, 1.0)
            objective_weight = 1.0 - feasibility_weight
            score = (
                objective_weight * alpha + feasibility_weight * feasibility_probability
            )
            if not torch.isfinite(score).all():
                raise IncompatibilityError("FIA produced a non-finite score.")
            return _score_actions(
                score,
                torch.ones_like(score),
                cost,
                scale="linear",
            )

        return _ConfigurationScoring(make_comp_rep_acquisition(model, fia_value), None)

    return score_fia


@define(frozen=True, slots=False)
class MultiStepCampaignConfig(SerialMixin):
    """Hold immutable, campaign-lifetime complete-configuration settings."""

    configuration_acquisition_function: AcquisitionFunction | str = field(
        default="qLogEI"
    )
    """Acquisition used by full-configuration recommendations."""

    configuration_feasibility_scope: Literal["node", "dag"] = field(default="node")
    """Feasibility model used by full-configuration recommendations."""

    configuration_recommendation: _FWA | _FCA05 | FIA = field(factory=_FWA)
    """Policy used by singular complete-configuration recommendations."""

    n_mc_samples: int = field(default=512)
    """Number of Monte Carlo samples used by configuration acquisitions."""

    num_restarts: int = field(default=20)
    """Number of optimizer restarts used by configuration recommendations."""

    raw_samples: int = field(default=1024)
    """Number of raw optimizer candidates used by configuration recommendations."""

    def __attrs_post_init__(self) -> None:
        """Validate the immutable full-configuration recommendation settings.

        Raises:
            TypeError: If an acquisition, policy, or count has an unsupported type.
            ValueError: If the scope or a count is invalid.
        """
        if not isinstance(self.configuration_recommendation, (_FWA, _FCA05, FIA)):
            raise TypeError(
                "Campaign configuration must contain a configuration scoring policy."
            )
        if not isinstance(
            self.configuration_acquisition_function, (AcquisitionFunction, str)
        ):
            raise TypeError(
                "Configuration acquisition must be a BayBE acquisition or name."
            )
        if self.configuration_feasibility_scope not in ("node", "dag"):
            raise ValueError(
                "Configuration feasibility scope must be either 'node' or 'dag'."
            )
        for name, value in (
            ("n_mc_samples", self.n_mc_samples),
            ("num_restarts", self.num_restarts),
            ("raw_samples", self.raw_samples),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be at least 1.")
        if self.raw_samples < self.num_restarts:
            raise ValueError("raw_samples must be at least num_restarts.")
        if isinstance(self.configuration_recommendation, (_FCA05, FIA)) and (
            not _is_qlogei_acquisition(self.configuration_acquisition_function)
            or self.configuration_feasibility_scope != "dag"
        ):
            raise ValueError(
                "FCA-0.5/FIA require qLogEI and global-DAG feasibility settings."
            )


def _unstructure_multistep_campaign_config(
    value: MultiStepCampaignConfig,
) -> dict[str, Any]:
    """Serialize full-configuration settings while omitting unchanged defaults.

    Args:
        value: The campaign configuration to serialize.

    Returns:
        The serialized strategy configuration.

    Raises:
        NotImplementedError: If a custom policy or acquisition has no serializer.
    """
    strategy = value.configuration_recommendation
    if type(strategy) is _FWA:
        strategy_data: dict[str, Any] = {"type": "FWA"}
    elif type(strategy) is _FCA05:
        strategy_data = {"type": "FCA05"}
    elif type(strategy) is FIA:
        strategy_data = {
            "type": "FIA",
            "c": strategy.c,
            "minimum_scale": strategy.minimum_scale,
            "t": strategy.t,
        }
    else:
        raise NotImplementedError(
            "Serializing custom configuration recommendation strategies is not "
            "supported."
        )
    result: dict[str, Any] = {"configuration_recommendation": strategy_data}
    defaults = MultiStepCampaignConfig()
    for name in (
        "configuration_acquisition_function",
        "configuration_feasibility_scope",
        "n_mc_samples",
        "num_restarts",
        "raw_samples",
    ):
        setting = getattr(value, name)
        if setting == getattr(defaults, name):
            continue
        if name == "configuration_acquisition_function" and not isinstance(
            setting, str
        ):
            setting = converter.unstructure(setting, unstructure_as=AcquisitionFunction)
        result[name] = setting
    return result


def _structure_multistep_campaign_config(
    value: Any, _: type[MultiStepCampaignConfig]
) -> MultiStepCampaignConfig:
    """Restore one campaign configuration without mutating its input mapping.

    Args:
        value: The serialized campaign configuration.

    Returns:
        The reconstructed campaign configuration.

    Raises:
        ValueError: If the serialized strategy configuration is malformed.
        IncompatibilityError: If FIA range settings are invalid.
        TypeError: If the serialized type is invalid.
    """
    if not isinstance(value, Mapping):
        raise ValueError("The serialized multi-step campaign configuration is invalid.")
    if value.get("type") not in (None, "MultiStepCampaignConfig"):
        raise TypeError("The serialized type does not match MultiStepCampaignConfig.")
    value = {key: setting for key, setting in value.items() if key != "type"}
    setting_names = {
        "configuration_acquisition_function",
        "configuration_feasibility_scope",
        "n_mc_samples",
        "num_restarts",
        "raw_samples",
    }
    if (
        "configuration_recommendation" not in value
        or set(value) - {"configuration_recommendation"} - setting_names
    ):
        raise ValueError("The serialized multi-step campaign configuration is invalid.")
    strategy_data = value["configuration_recommendation"]
    if not isinstance(strategy_data, Mapping):
        raise ValueError(
            "The serialized configuration recommendation policy is invalid."
        )

    strategy_type = strategy_data.get("type")
    if strategy_type == "FWA" and set(strategy_data) == {"type"}:
        strategy: _FWA | _FCA05 | FIA = _FWA()
    elif strategy_type == "FCA05" and set(strategy_data) == {"type"}:
        strategy = _FCA05()
    elif strategy_type == "FIA" and set(strategy_data) == {
        "type",
        "c",
        "minimum_scale",
        "t",
    }:
        strategy = FIA(
            c=strategy_data["c"],
            minimum_scale=strategy_data["minimum_scale"],
            t=strategy_data["t"],
        )
    elif strategy_type == "FIA" and set(strategy_data) == {
        "type",
        "c",
        "normalization",
        "reference_seed",
        "t",
    }:
        normalization = strategy_data["normalization"]
        if (
            not isinstance(normalization, Mapping)
            or "minimum_scale" not in normalization
        ):
            raise ValueError(
                "The serialized configuration recommendation policy is invalid."
            )
        strategy = FIA(
            c=strategy_data["c"],
            minimum_scale=normalization["minimum_scale"],
            t=strategy_data["t"],
        )
    elif strategy_type == "FIA1" and set(strategy_data) == {
        "type",
        "normalization",
        "reference_seed",
    }:
        normalization = strategy_data["normalization"]
        if (
            not isinstance(normalization, Mapping)
            or "minimum_scale" not in normalization
        ):
            raise ValueError(
                "The serialized configuration recommendation policy is invalid."
            )
        strategy = FIA(
            c="L/K",
            minimum_scale=normalization["minimum_scale"],
            t=1,
        )
    else:
        raise ValueError(
            "The serialized configuration recommendation policy is invalid."
        )
    acquisition = value.get("configuration_acquisition_function", "qLogEI")
    if not isinstance(acquisition, str):
        acquisition = converter.structure(deepcopy(acquisition), AcquisitionFunction)

    # Older FCA/FIA snapshots required DAG scope at recommendation time.
    feasibility_scope = value.get(
        "configuration_feasibility_scope",
        "dag" if isinstance(strategy, (_FCA05, FIA)) else "node",
    )
    return MultiStepCampaignConfig(
        configuration_acquisition_function=acquisition,
        configuration_feasibility_scope=feasibility_scope,
        configuration_recommendation=strategy,
        n_mc_samples=value.get("n_mc_samples", 512),
        num_restarts=value.get("num_restarts", 20),
        raw_samples=value.get("raw_samples", 1024),
    )


converter.register_unstructure_hook(
    MultiStepCampaignConfig, _unstructure_multistep_campaign_config
)
converter.register_structure_hook(
    MultiStepCampaignConfig, _structure_multistep_campaign_config
)


gc.collect()  # Collect leftover original slotted classes...
