"""Extraction of structured payloads from language model responses."""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

import cattrs
from cattrs.strategies import configure_union_passthrough

from baybe.llm.exceptions import LLMMalformedResponseError

_T = TypeVar("_T")

_CONVERTER = cattrs.Converter()
"""Convert with required fields enforced, additional keys ignored, and primitive types
validated strictly, except that integers are accepted for floats."""

configure_union_passthrough(int | float | str | None, _CONVERTER)


# TODO: Could be shared with `baybe.surrogates.validation`
@_CONVERTER.register_structure_hook
def _strict_int_structure_hook(obj: Any, _: type[int]) -> int:
    if isinstance(obj, int) and not isinstance(obj, bool):  # Exclude bools
        return obj
    raise ValueError(
        f"Value '{obj}' (type: {type(obj).__name__}) is not a valid integer. "
        "Only actual 'int' instances are accepted."
    )


@_CONVERTER.register_structure_hook
def _float_structure_hook(obj: Any, _: type[float]) -> float:
    # LLMs often omit the decimal point for integral values. Accept ints to avoid
    # unnecessary recovery queries; bool is excluded because it subclasses int.
    if isinstance(obj, float):
        return obj
    if isinstance(obj, int) and not isinstance(obj, bool):
        return float(obj)
    raise ValueError(
        f"Value '{obj}' (type: {type(obj).__name__}) is not a valid float. "
        "Only actual 'float' or 'int' instances are accepted."
    )


@_CONVERTER.register_structure_hook
def _strict_bool_structure_hook(obj: Any, _: type[bool]) -> bool:
    if isinstance(obj, bool):
        return obj
    raise ValueError(
        f"Value '{obj}' (type: {type(obj).__name__}) is not a valid boolean. "
        "Only actual 'bool' instances (True, False) are accepted."
    )


def extract_payload(response: str, schema: type[_T], /) -> _T:
    """Structure the last schema-compatible JSON object in a response.

    Keys that are not part of ``schema`` are ignored, so additional metadata does not
    invalidate an otherwise usable payload.

    Args:
        response: The raw response text.
        schema: The type describing the expected payload.

    Returns:
        The structured payload.

    Raises:
        LLMMalformedResponseError: If the response contains no JSON object or none
            of them matches the schema.
    """
    decoder = json.JSONDecoder()
    candidates: list[Any] = []
    end = 0
    for match in re.finditer(r"\{", response):
        if match.start() < end:
            continue
        try:
            candidate, end = decoder.raw_decode(response, match.start())
        except json.JSONDecodeError:
            continue
        candidates.append(candidate)

    if not candidates:
        raise LLMMalformedResponseError("The response contains no JSON object.")

    # NOTE: Surrounding text may contain further JSON objects (e.g. metadata or
    #   echoed inputs), so the last object matching the schema is taken. If none
    #   matches, the last object is the most likely intended answer and its problems
    #   are reported.
    errors: list[cattrs.BaseValidationError] = []
    for candidate in reversed(candidates):
        try:
            return _CONVERTER.structure(candidate, schema)
        except cattrs.BaseValidationError as ex:
            errors.append(ex)

    # NOTE: cattrs raises a nested exception group with an uninformative message.
    #   Flattening it yields located problems that tell the model what to fix.
    problems = cattrs.transform_error(errors[0])
    raise LLMMalformedResponseError(
        f"The response does not match the expected format: {'; '.join(problems)}",
        problems=problems,
    ) from errors[0]
