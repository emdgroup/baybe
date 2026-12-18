"""Converter and hooks."""

from __future__ import annotations

import base64
import contextlib
from datetime import datetime, timedelta
from typing import (
    TYPE_CHECKING,
    Any,
    NoReturn,
    TypeVar,
    cast,
    get_args,
    get_type_hints,
)

import attrs
import cattrs
import narwhals.stable.v2 as nw
import pandas as pd
from cattrs.gen import make_dict_structure_fn
from cattrs.strategies import configure_union_passthrough
from narwhals.stable.v2.typing import IntoDataFrame

from baybe.serialization.utils import (
    _structure_nw_dataframe,
    _unstructure_nw_dataframe,
    deserialize_dataframe,
    serialize_dataframe,
)
from baybe.utils._types import _NarwhalsFrame
from baybe.utils.basic import find_subclass, refers_to
from baybe.utils.boolean import (
    AutoBool,
    is_abstract,
    structure_autobool,
    unstructure_autobool,
)

if TYPE_CHECKING:
    from cattrs.dispatch import UnstructureHook

_T = TypeVar("_T")

_TYPE_FIELD = "type"
"""Key used to identify the type in dict-based deserialization."""

_CONSTRUCTOR_FIELD = "constructor"
"""Key used to identify the constructor in dict-based deserialization."""

converter = cattrs.Converter(unstruct_collection_overrides={set: list}, use_alias=True)
"""The default converter for (de-)serializing BayBE-related objects."""


def _unstructure_nw_frame(frame: _NarwhalsFrame, /) -> str:
    """Unstructure a Narwhals frame (blocking lazy frames)."""
    if isinstance(frame, nw.LazyFrame):
        raise ValueError(
            "Serializing a Narwhals LazyFrame is not supported. Collect it explicitly "
            "before serializing."
        )
    return converter.unstructure(frame, unstructure_as=nw.DataFrame)


def _add_type_to_dict(dct: dict[str, Any], type_: str, /) -> dict[str, Any]:
    """Safely add type information to an existing dictionary."""
    if _TYPE_FIELD in dct:
        raise ValueError(
            f"Cannot add type information to the dictionary since it already contains "
            f"a '{_TYPE_FIELD}' field."
        )
    dct = {_TYPE_FIELD: type_, **dct}
    return dct


def add_type(hook: UnstructureHook) -> UnstructureHook:
    """Wrap a given hook to add type information to the unstructured object."""

    def wrapper(obj: Any, /) -> dict[str, Any]:
        """Unstructure an object and add its type information."""
        dct = hook(obj)
        return _add_type_to_dict(dct, obj.__class__.__name__)

    return wrapper


def unstructure_with_type(x: Any, /) -> dict[str, Any]:
    """Unstructure an object and add its type information."""
    return add_type(converter.get_unstructure_hook(x.__class__))(x)


def make_base_unstructure_hook(base: type[_T]):
    """Create a hook for unstructuring subclasses using annotations of their base class.

    For generic base classes, the created hook preserves the generic type parameters
    when unstructuring fields. For example, if a field is annotated as a parameterized
    generic (e.g., ``BaseClass[Type]``), the field value will be unstructured using
    that parameterized type rather than just the runtime concrete subclass.
    """
    if not is_abstract(base):
        raise ValueError(
            f"Registering base class hooks is intended for abstract classes "
            f"only. Given: '{base.__name__}' (which is not abstract).",
        )

    def unstructure_base(obj: Any) -> dict[str, Any]:
        # We can encounter three cases:
        # 1. Both classes are non-generic --> use plain hook
        # 2. Both classes are generic --> use the parameterized type for unstructuring
        # 3. Base class is generic but subclass is not
        #    --> use plain hook (i.e. same as 1) since subclass accepts no parameter

        # Extract the plain hook
        hook = converter.get_unstructure_hook(obj.__class__)

        if type_args := get_args(base):
            # Here, we are in case 2 or 3. Let's attempt to use the parametrized type:
            # * If successful --> case 2
            # * If unsuccessful --> case 3 and we fall back to the plain hook
            try:
                hook = converter.get_unstructure_hook(obj.__class__[type_args])
            except TypeError:
                pass

        dct = hook(obj)
        return _add_type_to_dict(dct, obj.__class__.__name__)

    return unstructure_base


def make_base_structure_hook(base: type[_T]):
    """Create a hook for structuring subclasses using annotations of their base class.

    Reads the ``type`` information from the given input to retrieve the correct
    subclass and then calls the existing structure hook of the that class.

    For generic base classes, this hook preserves the generic type parameters when
    dispatching to concrete subclasses. For example, if structuring with
    ``BaseClass[Type]``, the concrete subclass will be called as ``ConcreteClass[Type]``
    rather than just the plain ``ConcreteClass``.
    """
    if not is_abstract(base):
        raise ValueError(
            f"Registering base class hooks is intended for abstract classes "
            f"only. Given: '{base.__name__}' (which is not abstract).",
        )

    def structure_base(val: dict[str, Any] | str, cls: type[_T]) -> _T:
        # Extract the type information from the given input and find
        # the corresponding class in the hierarchy
        if isinstance(val, str):
            type_ = val
        else:
            val = val.copy()
            type_ = val.pop(_TYPE_FIELD)
        subclass = find_subclass(base, type_)

        # Preserve generic type parameters from the abstract base class:
        # If cls is a parameterized generic (e.g., BaseClass[Kernel]),
        # apply the same parameters to subclass (e.g., SubClass[Kernel])
        if type_args := get_args(cls):
            try:
                subclass = cast(Any, subclass)[type_args]
            except TypeError:
                # Subclass is not a generic class --> use it as is
                pass

        # Call the structure hook of the concrete class
        fn = converter.get_structure_hook(subclass)
        return fn({} if isinstance(val, str) else val, subclass)

    return structure_base


def _make_block_mismatching_type_hook(cls: type[_T]):
    """Create a hook that blocks structuring when the ``type`` field mismatches.

    If the input dict contains a ``type`` field, it is consumed and validated against
    the target class, raising a :class:`TypeError` on mismatch. If absent, structuring
    proceeds normally.
    """
    if is_abstract(cls):
        raise ValueError(
            f"This hook factory is intended for non-abstract classes only. "
            f"Given: '{cls.__name__}' (which is abstract).",
        )

    inner = make_dict_structure_fn(cls, converter)

    def structure_concrete(val: dict[str, Any], _cls: type[_T]) -> _T:
        if type_ := val.pop(_TYPE_FIELD, None):
            if not refers_to(_cls, type_):
                raise TypeError(
                    f"The type field '{type_}' does not match the target class "
                    f"'{_cls.__name__}'."
                )
        return inner(val, _cls)

    return structure_concrete


def _expand_non_baybe_path(cls: type) -> str:
    """Expand the class path for non-BayBE classes to include the module."""
    if cls.__module__.startswith("baybe."):
        return cls.__name__
    else:
        return f"{cls.__module__}.{cls.__name__}"


def block_serialization_hook(obj: Any) -> NoReturn:  # noqa: DOC101, DOC103
    """Prevent serialization of the passed object.

    Raises:
        NotImplementedError: Always.
    """
    name = _expand_non_baybe_path(obj.__class__)
    raise NotImplementedError(f"Serializing objects of type '{name}' is not supported.")


def block_deserialization_hook(_: Any, cls: type) -> NoReturn:  # noqa: DOC101, DOC103
    """Prevent deserialization into a specific type.

    Raises:
        NotImplementedError: Always.
    """
    name = _expand_non_baybe_path(cls)
    raise NotImplementedError(f"Deserialization into '{name}' is not supported.")


def select_constructor_hook(specs: dict, cls: type[_T]) -> _T:
    """Use the constructor specified in the 'constructor' field for deserialization."""
    # If a constructor is specified, use it
    if constructor_name := specs.pop(_CONSTRUCTOR_FIELD, None):
        # Drop potentially existing type field
        # (The type is already fully determined in this execution branch)
        specs = specs.copy()
        specs.pop(_TYPE_FIELD, None)

        # Extract the constructor callable
        constructor = getattr(cls, constructor_name)

        # If given a non-attrs class, simply call the constructor
        if not attrs.has(cls):
            return constructor(**specs)

        # Extract the constructor parameter types and deserialize the arguments
        type_hints = get_type_hints(constructor)
        for key in specs:
            annotation = type_hints[key]

            # For some types (e.g. unions), there might not be a registered structure
            # hook. In this case, the constructor will accept the raw value, so we
            # simply pass it through.
            with contextlib.suppress(cattrs.StructureHandlerNotFoundError):
                specs[key] = converter.structure(specs[key], annotation)

        # Call the constructor with the deserialized arguments
        return constructor(**specs)

    # Otherwise, structure using the regular mechanism
    return make_dict_structure_fn(cls, converter)(specs, cls)


# Register custom (un-)structure hooks
configure_union_passthrough(bool | int | float | str, converter)
converter.register_unstructure_hook_factory(
    lambda cls: is_abstract(cls) and cls.__module__.startswith("baybe."),
    make_base_unstructure_hook,
)
converter.register_structure_hook_factory(
    lambda cls: is_abstract(cls) and cls.__module__.startswith("baybe."),
    make_base_structure_hook,
)
converter.register_structure_hook_factory(
    lambda cls: (
        attrs.has(cls) and not is_abstract(cls) and cls.__module__.startswith("baybe.")
    ),
    _make_block_mismatching_type_hook,
)
converter.register_unstructure_hook(nw.DataFrame, _unstructure_nw_dataframe)
converter.register_structure_hook(
    nw.DataFrame, lambda obj, _: _structure_nw_dataframe(obj)
)
converter.register_structure_hook(
    IntoDataFrame, lambda obj, _: deserialize_dataframe(obj)
)
converter.register_unstructure_hook(IntoDataFrame, serialize_dataframe)
converter.register_unstructure_hook(_NarwhalsFrame, _unstructure_nw_frame)
converter.register_structure_hook(
    _NarwhalsFrame, lambda obj, _: _structure_nw_dataframe(obj)
)
converter.register_unstructure_hook(datetime, lambda x: x.isoformat())
converter.register_structure_hook(datetime, lambda x, _: datetime.fromisoformat(x))
converter.register_unstructure_hook(timedelta, lambda x: f"{x.total_seconds()}s")
converter.register_structure_hook(
    timedelta, lambda x, _: timedelta(seconds=float(x.removesuffix("s")))
)
converter.register_unstructure_hook(AutoBool, unstructure_autobool)
converter.register_structure_hook(AutoBool, structure_autobool)


# >>>>>>>>>> Deprecation
_PARQUET_MAGIC = b"PAR1"


def _unstructure_pandas_dataframe(df: pd.DataFrame, /) -> str:
    """Serialize a pandas DataFrame to a base64-encoded pickle string."""
    import pickle

    return base64.b64encode(pickle.dumps(df)).decode("utf-8")


def _structure_pandas_dataframe(obj: str | dict, /) -> pd.DataFrame:
    """Legacy dataframe deserialization for pickle/base64 encoding."""
    if isinstance(obj, dict):
        return select_constructor_hook(obj.copy(), pd.DataFrame)

    raw = base64.b64decode(obj.encode("utf-8"))
    if raw[:4] == _PARQUET_MAGIC:
        return _structure_nw_dataframe(obj).to_pandas()

    import pickle

    return pickle.loads(raw)


converter.register_unstructure_hook(pd.DataFrame, _unstructure_pandas_dataframe)
converter.register_structure_hook(
    pd.DataFrame, lambda obj, _: _structure_pandas_dataframe(obj)
)
# <<<<<<<<<< Deprecation
