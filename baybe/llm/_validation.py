"""Validation helpers for LLM-related arguments."""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from baybe.llm.exceptions import LLMSensitiveArgumentWarning

if TYPE_CHECKING:
    from attrs import Attribute


RESERVED_LITELLM_KEYS = frozenset({"model", "messages", "stream"})
"""LiteLLM arguments controlled by BayBE that must not be overridden by users."""

_SENSITIVE_KEY_PATTERNS = frozenset(
    {
        "key",
        "apikey",
        "secret",
        "token",
        "password",
        "credential",
        "credentials",
        "auth",
        "authorization",
        "bearer",
        "private",
        "cert",
    }
)
"""Patterns that indicate a key name may refer to sensitive information."""

_TOKEN_PATTERN = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
"""Extract alphanumeric word runs, treating punctuation as separators."""


def _tokenize_key(key: str, /) -> list[str]:
    """Split a mapping key into lowercase tokens.

    Args:
        key: The key to split.

    Returns:
        The lowercase tokens of the key.
    """
    return [token.lower() for token in _TOKEN_PATTERN.findall(key)]


def find_secret_like_keys(args: Mapping[str, Any], /) -> tuple[str, ...]:
    """Find keys whose names suggest that their values may be sensitive.

    Keys are split into lowercase tokens at non-alphanumeric and camelCase boundaries.
    Credential-like names such as ``api_key``, ``apiKey``, ``x-api-key``,
    ``OPENAI_API_TOKEN``, and ``vertex_credentials`` are detected, while plural
    token-counting arguments such as ``max_tokens`` and words such as ``monkey`` are
    not.

    Args:
        args: The argument mapping to inspect.

    Returns:
        The sorted names of the keys that contain a sensitive pattern.
    """
    return tuple(
        sorted(
            key
            for key in args
            if _SENSITIVE_KEY_PATTERNS.intersection(_tokenize_key(key))
        )
    )


def check_reserved_keys(args: Mapping[str, Any], name: str, /) -> None:
    """Reject LiteLLM arguments that BayBE controls itself.

    Args:
        args: The LiteLLM arguments to check.
        name: The name of the argument mapping, used in the error message.

    Raises:
        ValueError: If at least one reserved key is present.
    """
    if conflicts := RESERVED_LITELLM_KEYS & set(args):
        raise ValueError(
            f"'{name}' must not contain keys that are controlled by "
            f"BayBE itself: {sorted(conflicts)}."
        )


def validate_litellm_args(  # noqa: DOC101, DOC103
    _: Any, attribute: Attribute, value: Any
) -> None:
    """Validate LiteLLM arguments and warn about potentially sensitive keys."""
    check_reserved_keys(value, attribute.alias or attribute.name)
    warn_about_sensitive_litellm_args(value)


def warn_about_sensitive_litellm_args(args: Mapping[str, Any], /) -> None:
    """Warn when LiteLLM arguments contain keys that may hold sensitive values.

    Only the key names are included in the message, never the values.

    Args:
        args: The LiteLLM arguments to inspect.
    """
    if secret_keys := find_secret_like_keys(args):
        warnings.warn(
            f"The LiteLLM arguments contain keys that look like credentials "
            f"({list(secret_keys)}). Their values may be stored in plain text when "
            f"the arguments are serialized. Omit these keys and configure credentials "
            f"via the provider's environment variables instead.",
            LLMSensitiveArgumentWarning,
            stacklevel=2,
        )
