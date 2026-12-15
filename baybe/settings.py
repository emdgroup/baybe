"""BayBE settings."""

from __future__ import annotations

import gc
import importlib
import os
import tempfile
import typing
import warnings
from copy import deepcopy
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn, TypeVar, cast

import narwhals.stable.v2 as nw
import numpy as np
from attrs import Attribute, Converter, Factory, define, field, fields
from attrs.converters import optional as optional_c
from attrs.setters import validate
from attrs.validators import in_, instance_of
from attrs.validators import optional as optional_v
from narwhals.typing import EagerAllowed  # not available in narwhals.stable.v2.typing
from typing_extensions import override

from baybe._optional.info import FPSAMPLE_INSTALLED
from baybe.exceptions import DeprecationError, NotAllowedError, OptionalImportError
from baybe.utils.basic import UNSPECIFIED, UnspecifiedType, classproperty
from baybe.utils.boolean import AutoBool, strtobool, to_bool
from baybe.utils.random import _RandomState

if TYPE_CHECKING:
    import torch

    _TSeed = TypeVar("_TSeed", int, None)

_RANDOM_SEED_ATTRIBUTE_NAME = "random_seed"

# The temporary assignment to `None` is needed because the object is already referenced
# in the `Settings` class body
active_settings: Settings = None  # type: ignore[assignment]
"""The active settings instance controlling execution behavior."""

_MISSING_PACKAGE_ERROR_MESSAGE = (
    "The setting 'use_{package_name}' cannot be set to 'True' because '{package_name}' "
    "is not installed. Either install '{package_name}' or set 'use_{package_name}' "
    "to 'False'/'Auto'."
)


def _validate_whitelist_env_vars(vars: dict[str, str], /) -> None:
    """Validate the values of non-settings environment variables."""
    if (value := vars.pop("BAYBE_TEST_ENV", None)) is not None:
        if value not in {"CORETEST", "FULLTEST", "GPUTEST"}:
            raise ValueError(
                f"Allowed values for 'BAYBE_TEST_ENV' are "
                f"'CORETEST', 'FULLTEST', and 'GPUTEST'. Given: '{value}'"
            )
    for var in list(vars):
        if var.startswith("BAYBE_BENCHMARKING_"):
            vars.pop(var)

    if (value := vars.pop("BAYBE_DISABLE_CUSTOM_KERNEL_WARNING", None)) is not None:
        try:
            strtobool(value)
        except ValueError as ex:
            raise ValueError(
                f"Invalid value for 'BAYBE_DISABLE_CUSTOM_KERNEL_WARNING'. "
                f"Expected a truthy value to disable the error, but got '{value}'."
            ) from ex

    if vars:
        raise RuntimeError(f"Unknown 'BAYBE_*' environment variables: {set(vars)}")


class _SlottedContextDecorator:
    """Like :class:`contextlib.ContextDecorator` but with `__slots__`.

    The code has been copied from the Python standard library.
    """

    __slots__ = ()

    def _recreate_cm(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc_info: object) -> bool | None:
        return None

    def __call__(self, func):
        @wraps(func)
        def inner(*args, **kwds):
            with self._recreate_cm():
                return func(*args, **kwds)

        return inner


def _make_default_factory(fld: Attribute, /) -> Any:
    """Make the default factory for the given attribute."""
    # TODO: https://github.com/python-attrs/attrs/issues/1540
    name = fld.alias or fld.name

    def get_default_value(self: Settings) -> Any:
        """Dynamically retrieve the default value for the field.

        Depending on the control flags, the value is retrieved either from the
        field specification itself, from the corresponding environment variable,
        or from the active settings object.
        """
        if self._restore_defaults:
            default = fld.default
        else:
            # Here, the active settings value is used as default, to
            # enable updating settings one attribute at a time (the fallback to
            # the default happens when the active settings object is itself
            # being created)
            default = getattr(active_settings, fld.name, fld.default)

        if self._restore_environment:
            # If enabled, the environment values take precedence for the default
            env_name = f"BAYBE_{name.upper()}"
            value = os.getenv(env_name, default)
            if fld.type == "bool":
                value = to_bool(value)
            return value

        return default

    return Factory(get_default_value, takes_self=True)


def adjust_defaults(cls: type[Settings], fields: list[Attribute]) -> list[Attribute]:
    """Replace default values with the appropriate source, controlled via flags."""
    results = []
    for fld in fields:
        if fld.name in (*cls._non_settings_names, _RANDOM_SEED_ATTRIBUTE_NAME):
            results.append(fld)
            continue

        # We use a factory here because the environment variables should be looked up
        # at instantiation time, not at class definition time
        results.append(fld.evolve(default=_make_default_factory(fld)))

    return results


def _use_polars_for_constraints_deprecation_msg() -> str:
    """Create the deprecation message for the polars constraint setting."""
    name = fields(Settings)._use_polars_for_constraints.alias
    backend = fields(Settings)._default_dataframe_backend.alias
    assert name is not None
    return (
        f"The setting '{name}' is deprecated and has no effect. Discrete constraints "
        f"are now always evaluated on the active dataframe backend. Use '{backend}' "
        f"to choose the backend."
    )


def _convert_use_polars_for_constraints(value: Any, /) -> UnspecifiedType:
    """Convert the deprecated polars constraint setting, warning on explicit use."""
    if value is not UNSPECIFIED:
        AutoBool.from_unstructured(value)
        warnings.warn(_use_polars_for_constraints_deprecation_msg(), DeprecationWarning)
    return UNSPECIFIED


def _on_set_random_seed(instance: Settings, __: Attribute, value: _TSeed) -> _TSeed:
    """Activate the random seed when changing the attribute of the active settings."""
    if id(instance) == Settings._active_settings_id and value is not None:
        _RandomState.from_seed(value, activate=True)  # pyrefly: ignore[bad-argument-type]  # https://github.com/facebook/pyrefly/issues/3783

    return value


def _convert_cache_directory(
    value: str | Path | None, field: Attribute, /
) -> Path | None:
    """Attrs converter for the cache directory setting."""
    if value is None or value == "":
        return None
    try:
        return Path(value)
    except Exception as ex:
        raise type(ex)(
            f"Cannot set '{field.alias}' to '{value}'. "
            f"Expected 'None' or a path-like object."
        ) from ex


def _get_default_dataframe_backend() -> nw.Implementation:
    """Get the default dataframe backend."""
    eager_impls = [
        a for a in typing.get_args(EagerAllowed) if isinstance(a, nw.Implementation)
    ]
    preferred = [nw.Implementation.PANDAS, nw.Implementation.POLARS]
    ranking = preferred + [b for b in eager_impls if b not in preferred]
    for backend in ranking:
        try:
            importlib.import_module(backend.value)
            return backend
        except ImportError:
            continue
    raise ModuleNotFoundError(
        "None of the supported dataframe backends is installed. Please install any "
        "backend supported by narwhals: https://narwhals-dev.github.io/narwhals/"
    )


@define(kw_only=True, field_transformer=adjust_defaults)
class Settings(_SlottedContextDecorator):
    """BayBE settings."""

    ### Internal
    _active_settings_id: ClassVar[int]
    """The id of the active settings instance.

    Useful to identify if an action is performed on the active or a local instance."""

    _previous_settings: Settings | None = field(default=None, init=False)
    """The previously active settings (used for context management)."""

    _previous_random_state: _RandomState | None = field(default=None, init=False)
    """The previous random state (used for context management)."""

    ### Control flags
    _restore_defaults: bool = field(default=False, validator=instance_of(bool))
    """Controls if settings shall be restored to their default values."""

    _restore_environment: bool = field(default=False, validator=instance_of(bool))
    """Controls if environment variables shall be used to initialize settings."""

    ### Settings attributes
    cache_campaign_recommendations: bool = field(
        default=True, validator=instance_of(bool)
    )
    """Controls if :class:`~baybe.campaign.Campaign` objects cache their latest set of
    recommendations."""

    cache_directory: Path | None = field(
        default=Path(tempfile.gettempdir()) / ".baybe_cache",
        converter=Converter(_convert_cache_directory, takes_field=True),  # type: ignore[misc]
    )
    """The directory used for persistent caching on disk. Set to ``""`` or ``None`` to disable caching."""  # noqa: E501

    _default_dataframe_backend: nw.Implementation | None = field(
        alias="default_dataframe_backend",
        default=None,
        converter=optional_c(nw.Implementation.from_backend),  # type: ignore[misc]
        validator=optional_v(in_(typing.get_args(EagerAllowed))),
    )
    """Controls which backend is used when constructing dataframes from scratch. Set to ``None`` to apply automatic selection."""  # noqa: E501

    parallelize_simulation_runs: bool = field(default=True, validator=instance_of(bool))
    """Controls if simulation runs with `xyzpy <https://xyzpy.readthedocs.io/>`_ are executed in parallel."""  # noqa: E501

    preprocess_dataframes: bool = field(default=True, validator=instance_of(bool))
    """Controls if incoming user dataframes are preprocessed (i.e., dtype-converted and validated) before use."""  # noqa: E501

    random_seed: int | None = field(
        default=None,
        validator=optional_v(instance_of(int)),
        on_setattr=[validate, _on_set_random_seed],
    )
    """The used random seed."""

    _use_fpsample: AutoBool = field(
        alias="use_fpsample",
        default=AutoBool.AUTO,
        converter=AutoBool.from_unstructured,  # type: ignore[misc]
    )
    """Controls if `fpsample <https://github.com/leonardodalinky/fpsample>`_ acceleration is to be used, if available."""  # noqa: E501

    _use_polars_for_constraints: UnspecifiedType = field(
        alias="use_polars_for_constraints",
        default=UNSPECIFIED,
        converter=_convert_use_polars_for_constraints,
    )
    """Deprecated! Discrete constraints are evaluated on the active backend."""

    use_single_precision_dataframes: bool = field(
        default=False, validator=instance_of(bool)
    )
    """Controls the floating point precision used for dataframe columns."""

    use_single_precision_numpy: bool = field(default=False, validator=instance_of(bool))
    """Controls the floating point precision used for `numpy <https://numpy.org/>`_ arrays."""  # noqa: E501

    use_single_precision_torch: bool = field(default=False, validator=instance_of(bool))
    """Controls the floating point precision used for `torch <https://pytorch.org/>`_ tensors."""  # noqa: E501

    def __attrs_pre_init__(self) -> None:
        # >>>>> Deprecation
        flds = fields(Settings)
        if (value := os.environ.pop("BAYBE_DEACTIVATE_POLARS", None)) is not None:
            to_bool(value)
            backend = flds._default_dataframe_backend.alias
            assert backend is not None
            warnings.warn(
                "The environment variable 'BAYBE_DEACTIVATE_POLARS' is deprecated "
                "and ignored. Discrete constraints are now evaluated on the active "
                "dataframe backend. Use "
                f"'BAYBE_{backend.upper()}' to choose "
                "the default backend.",
                DeprecationWarning,
            )
        pairs: list[tuple[str, Attribute]] = [
            ("BAYBE_NUMPY_USE_SINGLE_PRECISION", flds.use_single_precision_numpy),
            ("BAYBE_TORCH_USE_SINGLE_PRECISION", flds.use_single_precision_torch),
            ("BAYBE_PARALLEL_SIMULATION_RUNS", flds.parallelize_simulation_runs),
            ("BAYBE_CACHE_DIR", flds.cache_directory),
        ]
        for env_var, fld in pairs:
            # TODO: https://github.com/python-attrs/attrs/issues/1540
            name = fld.alias or fld.name

            if (value := os.environ.pop(env_var, None)) is not None:
                warnings.warn(
                    f"The environment variable '{env_var}' has "
                    f"been deprecated and support will be dropped in a future version. "
                    f"Please use 'BAYBE_{name.upper()}' instead. "
                    f"For now, we've automatically handled the translation for you.",
                    DeprecationWarning,
                )
                if env_var.endswith("SIMULATION_RUNS"):
                    value = "true" if to_bool(value) else "false"
                os.environ[f"BAYBE_{name.upper()}"] = value
        # <<<<< Deprecation

        known_env_vars = {
            f"BAYBE_{attr.alias.upper()}" for attr in self._settings_attributes
        }
        _validate_whitelist_env_vars(
            {
                k: v
                for k, v in os.environ.items()
                if k.startswith("BAYBE_") and k not in known_env_vars
            }
        )

    @override
    def __enter__(self) -> Settings:
        self.activate()
        return self

    @override
    def __exit__(self, *args) -> None:
        self.restore_previous()

    @_default_dataframe_backend.validator
    def _validate_default_dataframe_backend(self, _: Attribute, value: Any) -> None:
        if value is None:
            return
        module_name = value if isinstance(value, str) else value.value
        try:
            importlib.import_module(module_name)
        except ImportError as ex:
            raise OptionalImportError(
                f"The '{fields(Settings)._default_dataframe_backend.alias}' cannot "
                f"be set to '{module_name}' because the latter is not installed."
            ) from ex

    @_use_fpsample.validator
    def _validate_use_fpsample(self, _, value: AutoBool) -> None:
        if value is AutoBool.TRUE and not FPSAMPLE_INSTALLED:
            raise OptionalImportError(
                _MISSING_PACKAGE_ERROR_MESSAGE.format(package_name="fpsample")
            )

    @property
    def default_dataframe_backend(self) -> EagerAllowed:
        """The dataframe backend used for constructing dataframes from scratch."""
        if self._default_dataframe_backend is None:
            return cast(EagerAllowed, _get_default_dataframe_backend())
        return cast(EagerAllowed, self._default_dataframe_backend)

    @default_dataframe_backend.setter
    def default_dataframe_backend(self, value: nw.Implementation | None, /) -> None:
        self._default_dataframe_backend = value

    @property
    def use_polars_for_constraints(self) -> NoReturn:
        """Raise an error because this setting no longer controls the backend."""
        raise DeprecationError(_use_polars_for_constraints_deprecation_msg())

    @use_polars_for_constraints.setter
    def use_polars_for_constraints(self, value: AutoBool | bool, /) -> None:
        # Note: uses attrs converter
        self._use_polars_for_constraints = value  # type: ignore[assignment]

    @property
    def use_fpsample(self) -> bool:
        """Indicates if ``fpsample`` is enabled (i.e., installed and set to be used)."""  # noqa: E501
        return self._use_fpsample.evaluate(lambda: FPSAMPLE_INSTALLED)

    @use_fpsample.setter
    def use_fpsample(self, value: AutoBool | bool, /) -> None:
        # Note: uses attrs converter
        self._use_fpsample = value  # type: ignore[assignment]

    @property
    def DTypeFloatNumpy(self) -> type[np.floating]:
        """The floating point precision used for ``numpy`` arrays."""
        return np.float32 if self.use_single_precision_numpy else np.float64

    @property
    def DTypeFloatDataFrame(self) -> type[nw.dtypes.NumericType]:
        """The floating point dtype used for dataframe columns."""
        return nw.Float32 if self.use_single_precision_dataframes else nw.Float64

    @property
    def DTypeFloatTorch(self) -> torch.dtype:
        """The floating point precision used for ``torch`` tensors."""
        import torch

        return torch.float32 if self.use_single_precision_torch else torch.float64

    @classproperty
    def _non_settings_names(cls) -> frozenset[str]:
        """The names of attributes that do not represent user-facing settings."""  # noqa: D401
        # IMPROVE: This approach is not type-safe but the set is needed already at
        #   class definition time, which means we cannot use `attrs.fields` or similar.
        #   Perhaps `typing.Annotated` can be used, if there's an elegant way to
        #   resolve the stringified types coming from `__future__.annotations`?
        return frozenset(
            {
                "_previous_settings",
                "_previous_random_state",
                "_restore_defaults",
                "_restore_environment",
            }
        )

    @classproperty
    def _settings_attributes(cls) -> tuple[Attribute, ...]:
        """The attributes representing the available user-facing settings."""  # noqa: D401
        return tuple(
            fld
            for fld in fields(Settings)
            if fld.name not in Settings._non_settings_names
        )

    def activate(self) -> Settings:
        """Activate the settings globally."""
        if id(self) == Settings._active_settings_id:
            raise NotAllowedError(
                f"Calling '{self.activate.__name__}' on the active settings "
                f"object is not allowed since it is already active."
            )

        # Store the previous state only if it's actually required for settings
        # restoration later on (see `restore_previous` method)
        if self.random_seed is not None:
            self._previous_random_state = _RandomState()

        self._previous_settings = deepcopy(active_settings)
        self.overwrite(active_settings)

        return self

    def restore_previous(self) -> None:
        """Restore the previous settings."""
        if id(self) == Settings._active_settings_id:
            raise NotAllowedError(
                f"Calling '{self.restore_previous.__name__}' on the active settings "
                f"object is not supported."
            )

        if self._previous_settings is None:
            raise RuntimeError(
                "The settings have not yet been activated, "
                "so there are no previous settings to restore."
            )

        # When restoring, we do not want to re-sync the random state back to
        # the seed value of the previous setting, since the random state has
        # potentially progressed in the meantime ...
        self._previous_settings.overwrite(active_settings, keep_random_state=True)

        # ... Instead, we restore the random state from setting activation time, but
        # only when randomness control was actually part of the settings configurations
        # and the state was altered in the first place.
        if self.random_seed is not None:
            assert self._previous_random_state is not None
            self._previous_random_state.activate()
            self._previous_random_state = None

        # Clear backup attribute
        self._previous_settings = None

    def overwrite(self, target: Settings, keep_random_state: bool = False) -> None:
        """Overwrite the settings of another :class:`Settings` object."""
        state = _RandomState() if keep_random_state else None

        for fld in self._settings_attributes:
            setattr(target, fld.name, getattr(self, fld.name))

        if state is not None:
            state.activate()


# Since there is critical code hardcoded against the attribute name, we
# ensure that the attribute exists as a sanity check (in case of future name edits)
assert _RANDOM_SEED_ATTRIBUTE_NAME in (fld.name for fld in fields(Settings))

# Collect leftover original slotted classes processed by `attrs.define`
gc.collect()


active_settings = Settings(restore_environment=True)
"""The current active settings."""

# Set the global settings id for later reference
Settings._active_settings_id = id(active_settings)

# Special handling of the random seed:
# The automatic adoption of seed values from the environment or the active settings
# object as default value for new settings objects is skipped in the class logic to
# enable proper progression of random states. However, we still want that a given
# environmental seed populates the active settings object (and *only* that object) upon
# session start, so we manually set it here.
if (
    _seed := os.environ.get(f"BAYBE_{_RANDOM_SEED_ATTRIBUTE_NAME.upper()}", None)
) is not None:
    active_settings.random_seed = int(_seed)
