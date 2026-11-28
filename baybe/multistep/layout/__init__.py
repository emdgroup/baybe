"""Factorized configuration layout and Gaussian-process fitting on that layout."""

from .configuration import _ConfigurationSpace as _ConfigurationSpace
from .configuration import _DiscreteParameterView as _DiscreteParameterView
from .configuration import configuration_from_comp_rep as configuration_from_comp_rep
from .configuration import (
    make_comp_rep_acquisition as make_comp_rep_acquisition,
)
from .configuration import (
    make_configuration_acquisition as make_configuration_acquisition,
)
from .configuration import maximize_configuration_value as maximize_configuration_value
from .configuration import optimize_configuration as optimize_configuration
from .configuration import (
    optimize_configuration_comp_rep as optimize_configuration_comp_rep,
)
from .configuration import (
    validate_configuration_optimization_api as validate_configuration_optimization_api,
)
from .fit import _fit_layout_surrogate as _fit_layout_surrogate
from .fit import _FitInputContext as _FitInputContext
from .fit import _make_model_context as _make_model_context
from .fit import _require_layout_features as _require_layout_features
from .fit import _validate_layout_surrogate as _validate_layout_surrogate

__all__ = [
    "_ConfigurationSpace",
    "_DiscreteParameterView",
    "_FitInputContext",
    "_fit_layout_surrogate",
    "_make_model_context",
    "_require_layout_features",
    "_validate_layout_surrogate",
    "configuration_from_comp_rep",
    "make_comp_rep_acquisition",
    "make_configuration_acquisition",
    "maximize_configuration_value",
    "optimize_configuration",
    "optimize_configuration_comp_rep",
    "validate_configuration_optimization_api",
]
