"""Shared functionality for interacting with language models."""

from baybe.llm.extraction import extract_payload
from baybe.llm.query import query_model, query_model_with_recovery

__all__ = [
    "extract_payload",
    "query_model",
    "query_model_with_recovery",
]
