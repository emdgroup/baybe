"""Shared mock helpers for LLM recommender tests."""

import json
from types import SimpleNamespace

from baybe._optional.info import CHEM_INSTALLED
from baybe.objectives import SingleTargetObjective
from baybe.parameters import (
    CategoricalParameter,
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)
from baybe.searchspace import SearchSpace
from baybe.settings import Settings
from baybe.targets import NumericalTarget

if CHEM_INSTALLED:
    from baybe.parameters import SubstanceParameter

PATCH_TARGET = "baybe._optional.llm.completion"
"""Patch target for mocking the LiteLLM ``completion`` function."""

MEASUREMENT_EXCLUSION_MESSAGE = (
    "Do not recommend the previously measured configurations again."
)
"""Instruction added when measured rows are dropped from exclusion filters."""


def mock_response(content, finish_reason="stop"):
    """Build a fake LiteLLM response object from raw text content.

    Needs to use a SimpleNamespace to mimic the structure of a real LiteLLM response.
    ``finish_reason`` defaults to ``"stop"``; pass ``"length"`` to mimic truncation.
    """
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ]
    )


def to_response_json(recommendations):
    """Wrap recommendation dicts into the JSON response object expected from the LLM."""
    return json.dumps({"recommendations": list(recommendations)})


@Settings(default_dataframe_backend="pandas")
def make_valid_json(searchspace, batch_size):
    """Sample eligible candidates and return them as the expected JSON string."""
    params = searchspace.parameters
    discrete_params = [p for p in params if p.is_discrete]
    continuous_params = [p for p in params if not p.is_discrete]

    def continuous_entry(i):
        """Distinct interior points of the continuous bounds."""
        fraction = (i + 1) / (batch_size + 1)
        return {
            cp.name: cp.bounds.lower + fraction * (cp.bounds.upper - cp.bounds.lower)
            for cp in continuous_params
        }

    recommendations = []
    if discrete_params:
        candidates = searchspace.discrete.get_candidates()
        for i, (_, row) in enumerate(candidates.head(batch_size).iterrows()):
            entry = {p.name: row[p.name] for p in discrete_params}
            entry.update(continuous_entry(i))
            recommendations.append(
                {"explanation": "Mock recommendation.", "parameters": entry}
            )
    else:
        for i in range(batch_size):
            recommendations.append(
                {
                    "explanation": "Mock recommendation.",
                    "parameters": continuous_entry(i),
                }
            )

    return to_response_json(recommendations)


@Settings(default_dataframe_backend="pandas")
def make_recommendation(searchspace, **overrides):
    """Build a valid recommendation dict with optional parameter overrides.

    Overrides replace or add parameter values, e.g. ``Num="abc"`` to inject an
    invalid value or ``Unknown="x"`` to add an extra parameter.
    """
    params = {}
    discrete_params = [p for p in searchspace.parameters if p.is_discrete]
    continuous_params = [p for p in searchspace.parameters if not p.is_discrete]
    if discrete_params:
        row = searchspace.discrete.get_candidates().iloc[0]
        params.update({p.name: row[p.name] for p in discrete_params})
    for cp in continuous_params:
        params[cp.name] = sum(cp.bounds.to_tuple()) / 2
    params.update(overrides)
    return {"explanation": "test", "parameters": params}


def make_response_json(searchspace, **overrides):
    """Build a JSON response string with one recommendation.

    Overrides are forwarded to :func:`make_recommendation`.
    """
    return to_response_json([make_recommendation(searchspace, **overrides)])


def make_discrete_searchspace():
    """A discrete search space with categorical, numerical, and substance params."""
    params: list = [
        CategoricalParameter("Cat", ("A", "B", "C")),
        NumericalDiscreteParameter("Num", (1.0, 2.0, 3.0)),
    ]
    if CHEM_INSTALLED:
        params.append(
            SubstanceParameter(
                "Solvent",
                data={"Water": "O", "Ethanol": "CCO", "Methanol": "CO"},
                encoding="MORDRED",
            )
        )
    return SearchSpace.from_product(params)


def make_continuous_searchspace():
    """A search space with a single continuous parameter."""
    return SearchSpace.from_product(
        [NumericalContinuousParameter("Cont", bounds=(0.0, 10.0))]
    )


def make_hybrid_searchspace():
    """A search space with both discrete and continuous parameters."""
    return SearchSpace.from_product(
        [
            CategoricalParameter("Cat", ("A", "B", "C")),
            NumericalContinuousParameter("Cont", bounds=(0.0, 10.0)),
        ]
    )


def make_objective():
    """An objective with metadata to avoid the missing-metadata warning."""
    return SingleTargetObjective(
        target=NumericalTarget(name="yield"),
        metadata={"description": "Maximize the reaction yield."},
    )
