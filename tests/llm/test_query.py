"""Tests for the shared LLM querying and recovery utilities."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
from pytest import param

from baybe._optional.info import LLM_INSTALLED
from baybe.llm.exceptions import (
    LLMAuthenticationError,
    LLMCallError,
    LLMMalformedResponseError,
    LLMRecoveryFailedError,
    LLMTruncatedResponseError,
)
from baybe.llm.query import query_model, query_model_with_recovery
from tests.llm._mock import PATCH_TARGET, mock_response

if not LLM_INSTALLED:
    pytest.skip("LLM dependencies not installed.", allow_module_level=True)


from litellm import BadRequestError

from baybe._optional.llm import AuthenticationError

_AUTH_ERROR = AuthenticationError(
    message="bad key", llm_provider="test", model="test/model"
)
_BAD_REQUEST = BadRequestError(
    message="Invalid argument", llm_provider="test", model="test/model"
)
_USABLE = "usable"
_UNUSABLE = "unusable"


@pytest.mark.parametrize(
    ("exception", "expected_error", "match"),
    [
        param(
            _AUTH_ERROR,
            LLMAuthenticationError,
            "Authentication with the language model provider failed",
            id="auth",
        ),
        param(
            _BAD_REQUEST,
            LLMCallError,
            "The call to the language model failed.*Invalid argument",
            id="bad_request",
        ),
        param(
            ConnectionError("timeout"),
            LLMCallError,
            "The call to the language model failed.*timeout",
            id="provider",
        ),
        param(
            TypeError("bad type"),
            ValueError,
            "Invalid argument to the language model call",
            id="local_type",
        ),
        param(
            ValueError("bad value"),
            ValueError,
            "Invalid argument to the language model call",
            id="local_value",
        ),
    ],
)
def test_query_errors(exception, expected_error, match):
    """Query failures are wrapped with the documented type and preserve the cause."""
    with patch(PATCH_TARGET, side_effect=exception) as mock:
        with pytest.raises(expected_error, match=match) as exc_info:
            query_model("Prompt.", model="test/model")
    assert mock.call_count == 1
    assert exc_info.value.__cause__ is exception


@pytest.mark.parametrize(
    ("response", "cause_type"),
    [
        param(SimpleNamespace(), AttributeError, id="missing_choices"),
        param(SimpleNamespace(choices=[]), IndexError, id="empty_choices"),
    ],
)
def test_malformed_response_structure(response, cause_type):
    """A response without usable choices is reported as malformed."""
    with patch(PATCH_TARGET, return_value=response):
        with pytest.raises(
            LLMMalformedResponseError, match="unexpected response structure"
        ) as exc_info:
            query_model("Prompt.", model="test/model")
    assert isinstance(exc_info.value.__cause__, cause_type)


@pytest.mark.parametrize(
    "content",
    [
        param('{"recommendations": [{"explanation": "cut"', id="incomplete"),
        param('{"recommendations": []}\n{"recommendations": [{"expl', id="after_draft"),
    ],
)
def test_truncated_response_is_reported(content):
    """A response cut off by the output limit raises a dedicated error."""
    with patch(PATCH_TARGET, return_value=mock_response(content, "length")):
        with pytest.raises(LLMTruncatedResponseError, match="truncated") as exc_info:
            query_model("Prompt.", model="test/model")
    assert "shorter response" in exc_info.value.recovery_instruction


def test_truncated_response_is_recovered_once():
    """Truncation is retried with an instruction to return a shorter response."""
    with patch(
        PATCH_TARGET,
        side_effect=[
            mock_response(_UNUSABLE, "length"),
            mock_response(_USABLE, "stop"),
        ],
    ):
        make_recovery_prompt = Mock(return_value="recovery")
        result = query_model_with_recovery(
            "prompt",
            query=partial(query_model, model="test/model"),
            parse=_parse,
            make_recovery_prompt=make_recovery_prompt,
        )
    assert result == "parsed"
    error, content = make_recovery_prompt.call_args.args
    assert isinstance(error, LLMTruncatedResponseError)
    assert content is None
    assert "shorter response" in error.recovery_instruction


@pytest.mark.parametrize("reserved_key", ["model", "messages", "stream"])
def test_reserved_litellm_args_rejected(reserved_key):
    """Reserved LiteLLM arguments are rejected before any provider call."""
    with patch(PATCH_TARGET) as mock:
        with pytest.raises(ValueError, match="controlled by BayBE"):
            query_model(
                "Prompt.",
                model="test/model",
                litellm_args={reserved_key: True},
            )
    mock.assert_not_called()


def _parse(content: str) -> str:
    """Accept the usable marker and reject everything else."""
    if content == _USABLE:
        return "parsed"
    raise LLMMalformedResponseError(f"Unusable content: {content!r}.")


def _make_loop(outcomes):
    """Return a runner and its mocks for the recovery loop."""
    query = Mock(side_effect=list(outcomes))
    make_recovery_prompt = Mock(return_value="recovery")
    run = partial(
        query_model_with_recovery,
        "prompt",
        query=query,
        parse=_parse,
        make_recovery_prompt=make_recovery_prompt,
    )
    return run, query, make_recovery_prompt


def test_usable_response_is_returned():
    """A usable first response is returned without a recovery attempt."""
    run, query, make_recovery_prompt = _make_loop([_USABLE])
    assert run() == "parsed"
    query.assert_called_once_with("prompt")
    make_recovery_prompt.assert_not_called()


@pytest.mark.parametrize(
    ("outcomes", "initial_error_type", "previous_content"),
    [
        param(
            (_UNUSABLE, _USABLE),
            LLMMalformedResponseError,
            _UNUSABLE,
            id="parse_error",
        ),
        param(
            (LLMMalformedResponseError("No content."), _USABLE),
            LLMMalformedResponseError,
            None,
            id="query_error",
        ),
    ],
)
def test_unusable_response_is_retried(outcomes, initial_error_type, previous_content):
    """An unusable response triggers exactly one corrective query."""
    run, query, make_recovery_prompt = _make_loop(outcomes)
    assert run() == "parsed"
    assert query.call_args_list == [call("prompt"), call("recovery")]
    error, content = make_recovery_prompt.call_args.args
    assert isinstance(error, initial_error_type)
    assert content == previous_content


def test_unusable_response_twice_is_wrapped():
    """Two unusable responses raise a wrapped error caused by the second one."""
    run, query, make_recovery_prompt = _make_loop([_UNUSABLE, _UNUSABLE])
    with pytest.raises(
        LLMRecoveryFailedError, match="even after a recovery attempt"
    ) as exc_info:
        run()
    assert query.call_count == 2
    assert make_recovery_prompt.call_args.args[1] == _UNUSABLE
    assert isinstance(exc_info.value.__cause__, LLMMalformedResponseError)
    assert "Initial problem" in str(exc_info.value)
    assert "Remaining problem after recovery" in str(exc_info.value)


def test_call_error_before_recovery_is_not_retried():
    """A call error on the first query is propagated without a retry."""
    run, query, make_recovery_prompt = _make_loop([LLMCallError("timeout")])
    with pytest.raises(LLMCallError):
        run()
    query.assert_called_once_with("prompt")
    make_recovery_prompt.assert_not_called()


@pytest.mark.parametrize(
    ("outcomes", "expected_error"),
    [
        param(
            (_UNUSABLE, LLMAuthenticationError("bad key")),
            LLMAuthenticationError,
            id="authentication",
        ),
        param((_UNUSABLE, LLMCallError("timeout")), LLMCallError, id="call"),
    ],
)
def test_call_error_during_recovery_propagates(outcomes, expected_error):
    """A call error during the corrective query is propagated."""
    run, query, make_recovery_prompt = _make_loop(outcomes)
    with pytest.raises(expected_error):
        run()
    assert query.call_count == 2
    assert make_recovery_prompt.call_args.args[1] == _UNUSABLE
