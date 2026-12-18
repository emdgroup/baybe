"""Prompt construction for the LLM recommender."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, TypedDict

import narwhals.stable.v2 as nw
from attrs import evolve
from narwhals.stable.v2.dependencies import is_into_dataframe

from baybe.constraints._dataframe import _DataFrameConstraint
from baybe.constraints.base import DiscreteConstraint
from baybe.llm._rendering import render_template, to_json_lines, to_prompt_dict
from baybe.llm.exceptions import LLMResponseError
from baybe.recommenders.pure.llm._schema import _response_format
from baybe.searchspace import SearchSpace
from baybe.searchspace.candidates import NullCandidates, ProductCandidates
from baybe.settings import active_settings
from baybe.transformations.base import Transformation
from baybe.utils.basic import get_subclasses
from baybe.utils.dataframe import _df_with_backend, _filter_by_dataframe

if TYPE_CHECKING:
    from collections.abc import Mapping

    from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

    from baybe.objectives.base import Objective
    from baybe.utils.dataframe import Filter

# The number of configurations taken from the search space as examples
_N_EXAMPLE_CONFIGURATIONS = 3

_PROMPT_TEMPLATE = """\
You are an expert experimental design assistant. Your task is to recommend new \
experimental conditions based on the following information. Objects are given in \
JSON format, one object per line.

BATCH REQUIREMENTS:
Provide exactly {{ batch_size }} distinct recommendations, no more and no fewer.
{% if batch_size > 1 %}
Choose the recommendations jointly as a diversified batch, rather than \
independently selecting each experiment. Avoid redundant experiments while \
respecting all constraints.
{% endif %}

EXPERIMENT DESCRIPTION:
{{ experiment_description }}

{% if objective is not none %}
OPTIMIZATION OBJECTIVE:
Each target is optimized by maximizing its transformed value (or minimizing it if \
"minimize" is true). "constructor_info", if present, shows how the target was defined. \
Binary targets are optimized by obtaining their "success_value" as often as possible.
{{ objective }}
{% if transformations is not none %}

TRANSFORMATIONS:
The transformations used by the targets are defined as follows.
{{ transformations }}
{% endif %}

{% endif %}
PARAMETERS:
{{ parameters }}
{% if constraints is not none %}

CONSTRAINTS:
All recommendations must satisfy the following constraints.
{{ constraints }}
{% endif %}
{% if row_filters is not none %}

ROW-BASED CANDIDATE FILTERS:
The candidate configurations are additionally restricted by the following \
row-based filters, which all apply jointly. A filter in include mode allows only \
configurations that match at least one listed row; a filter in exclude mode \
forbids all configurations that match any listed row. A configuration matches a \
row if it agrees with the row in all listed columns (numerical columns with a \
tolerance match within the given absolute deviation). Parameters not listed in \
a filter are not restricted by it.
{{ row_filters }}
{% endif %}

EXAMPLE CONFIGURATIONS:
The following configurations are examples from the search space. Use them only \
as formatting examples for the parameter values; do not let them bias your \
recommendations.
{{ example_configurations }}
{% if measurements is not none %}

PREVIOUS MEASUREMENTS:
{% if measured_excluded %}
Do not recommend the previously measured configurations again.
{% endif %}
{{ measurements }}
{% endif %}
{%- if pending_experiments is not none %}

PENDING EXPERIMENTS:
The following experiments have already been proposed and are awaiting results.
Take them into account when generating your recommendations.
{{ pending_experiments }}
{% endif %}
{%- if recovery_instruction is not none %}

Your previous recommendation could not be used and needs to be corrected.

WHAT WENT WRONG:
{{ recovery_instruction }}
{% if original_response is not none %}

ORIGINAL RESPONSE:
{{ original_response }}
{% endif %}

Provide a corrected set of exactly {{ batch_size }} distinct experimental conditions \
that addresses the problem described above and improves the optimization objective.
{% else %}

Recommend exactly {{ batch_size }} distinct new experimental conditions that are \
likely to improve the optimization objective.
{% endif %}
For each recommendation, provide:
1. A brief explanation of why you chose these values
2. The values for each parameter

Format your response as a single JSON object with the following structure \
(no backticks):
{{ response_format }}
"""


class _PromptContext(TypedDict):
    """Typed render context for the prompt."""

    batch_size: int
    constraints: str | None
    example_configurations: str
    experiment_description: str
    measured_excluded: bool
    measurements: str | None
    objective: str | None
    original_response: str | None
    parameters: str
    pending_experiments: str | None
    recovery_instruction: str | None
    response_format: str
    row_filters: str | None
    transformations: str | None


def _describe_transformations(objective_json: str, /) -> str | None:
    """Describe the transformations used in an objective via their docstrings.

    Args:
        objective_json: The objective as rendered in the prompt.

    Returns:
        One description per used transformation type, or ``None`` if the objective
        uses no transformations.
    """
    # Matching the quoted type name avoids partial matches, e.g. of
    # "AffineTransformation" within "TwoSidedAffineTransformation"
    used = [
        t
        for t in get_subclasses(Transformation)
        if f'"type": "{t.__name__}"' in objective_json
    ]
    if not used:
        return None
    return "\n\n".join(f"{t.__name__}: {inspect.getdoc(t)}" for t in used)


def _render_row_filter(
    frame: nw.DataFrame,
    /,
    *,
    include: bool,
    tolerances: Mapping[str, float] | None = None,
) -> str:
    """Render a dataframe-based candidate filter as a readable text block.

    Args:
        frame: The rows defining the filter.
        include: If ``True``, matching rows are included. If ``False``, they are
            excluded.
        tolerances: Optional absolute matching tolerances per column.

    Returns:
        The rendered filter block.
    """
    lines = [
        f"Mode: {'include' if include else 'exclude'}",
        f"Columns: {', '.join(frame.columns)}",
    ]
    if tolerances:
        ordered = [name for name in frame.columns if name in tolerances]
        if ordered:
            lines.append(
                "Tolerances (absolute, per column): "
                + ", ".join(f"{name}={tolerances[name]}" for name in ordered)
            )
    lines.append("Rows:")
    lines.append(
        "<no rows>" if frame.is_empty() else frame.to_pandas().to_string(index=False)
    )
    return "\n".join(lines)


# NOTE: Expressions wrapping Python callables can have non-deterministic reprs
#   containing memory addresses. Such expressions are replaced by a fixed note so
#   that prompts never contain addresses.
_OPAQUE_EXPRESSION_MARKERS = (
    "<function",
    "<lambda",
    " at 0x",
    "map_batches(",
)


def _expression_to_prompt_dict(expression: nw.Expr, /) -> dict[str, Any]:
    """Describe a filter expression for the prompt.

    Args:
        expression: The filter expression to describe.

    Returns:
        A JSON-serializable description of the expression.
    """
    text = str(expression)
    if any(marker in text for marker in _OPAQUE_EXPRESSION_MARKERS):
        return {
            "type": "Expression",
            "include": True,
            "note": (
                "This filter cannot be displayed. Some configurations that "
                "satisfy all listed constraints may still be unavailable."
            ),
        }
    return {"type": "Expression", "include": True, "expression": text}


def _drop_measured_rows(filter_: Filter, measured: nw.DataFrame, /) -> Filter:
    """Drop the measured configurations from a filter that excludes all of them.

    Args:
        filter_: The filter to reduce.
        measured: The measured configurations, restricted to the parameter columns.

    Returns:
        The filter without the measured rows, or the given filter object itself if
        it is not an exact full-configuration exclusion covering all measured
        configurations.
    """
    if (
        not isinstance(filter_, _DataFrameConstraint)
        or not filter_.exclude
        or any(filter_.tolerances.values())
        or set(filter_.dataframe.columns) != set(measured.columns)
    ):
        return filter_
    frame = filter_.dataframe
    measured = _df_with_backend(measured, nw.get_native_namespace(frame))
    # NOTE: The prompt replaces the dropped rows by a sentence excluding all measured
    #   configurations. If any of them is not excluded by this filter, the sentence
    #   would forbid allowed configurations, so the filter is kept unchanged.
    # IMPROVE: Marking excluded measurements individually (e.g. via an extra column
    #   in the measurements table) would allow dropping the overlapping rows even if
    #   not all measured configurations are excluded by the filter.
    if not _filter_by_dataframe(measured, frame, exclude=True).is_empty():
        return filter_
    return evolve(
        filter_, dataframe=_filter_by_dataframe(frame, measured, exclude=True)
    )


def _describe_candidate_filters(
    filters: tuple[Filter, ...], /
) -> tuple[list[dict[str, Any]], list[str]]:
    """Split candidate filters into constraint entries and row-based blocks.

    Args:
        filters: The filters stored on the discrete candidate set.

    Returns:
        The JSON-serializable constraint entries and the rendered row-filter
        blocks.

    Raises:
        NotImplementedError: If a filter type is not supported.
    """
    constraint_dicts: list[dict[str, Any]] = []
    row_filter_blocks: list[str] = []
    for filter_ in filters:
        if isinstance(filter_, _DataFrameConstraint):
            if filter_.exclude and filter_.dataframe.is_empty():
                continue
            row_filter_blocks.append(
                _render_row_filter(
                    filter_.dataframe,
                    include=not filter_.exclude,
                    tolerances=filter_.tolerances,
                )
            )
        elif is_into_dataframe(filter_):
            row_filter_blocks.append(
                _render_row_filter(
                    # TODO[typing]: https://github.com/narwhals-dev/narwhals/issues/4064
                    # pyrefly: ignore[no-matching-overload]
                    nw.from_native(filter_, eager_only=True),
                    include=True,
                )
            )
        elif isinstance(filter_, nw.Expr):
            constraint_dicts.append(_expression_to_prompt_dict(filter_))
        elif isinstance(filter_, DiscreteConstraint):
            constraint_dicts.append(to_prompt_dict(filter_))
        else:
            raise NotImplementedError(
                f"Prompt construction does not support candidate filters of type "
                f"'{type(filter_).__name__}'."
            )
    return constraint_dicts, row_filter_blocks


def _sample_example_configurations(searchspace: SearchSpace, /) -> IntoDataFrame:
    """Select configurations from the search space to serve as examples in the prompt.

    The discrete part consists of the first currently selectable candidates and the
    continuous part is sampled uniformly from the continuous subspace.

    Args:
        searchspace: The search space to select from.

    Returns:
        Up to :data:`_N_EXAMPLE_CONFIGURATIONS` configurations.
    """
    # IMPROVE: Examples are always the first candidates. Lazy random sampling is not
    #   available directly: `iter_subsets` only works for subset-structured spaces
    #   and samples groups, while row-level sampling would require counting and
    #   filtering the full candidate space instead of early-stopping `.head(n)`.
    n = _N_EXAMPLE_CONFIGURATIONS
    if searchspace.discrete.is_empty:
        return searchspace.continuous.sample_uniform(n)

    discrete = nw.maybe_reset_index(
        searchspace.discrete._get_candidates_nw().head(n).collect()
    )
    if searchspace.continuous.is_empty:
        return discrete.to_native()

    continuous = nw.from_native(
        searchspace.continuous.sample_uniform(len(discrete)), eager_only=True
    )
    # The discrete candidates may use a different backend than the configured one,
    # and narwhals does not convert between backends during concatenation
    backend = active_settings.default_dataframe_backend
    return nw.concat(
        [_df_with_backend(part, backend) for part in (discrete, continuous)],
        how="horizontal",
    ).to_native()


def make_prompt(
    batch_size: int,
    searchspace: SearchSpace,
    objective: Objective | None = None,
    measurements: IntoDataFrameT | None = None,
    pending_experiments: IntoDataFrameT | None = None,
    *,
    experiment_description: str,
    recovery: tuple[LLMResponseError, str | None] | None = None,
) -> str:
    """Construct the prompt for the language model.

    The recommendation-context arguments follow the canonical order used by
    :meth:`baybe.recommenders.base.RecommenderProtocol.recommend`; the LLM-specific
    ``experiment_description`` is keyword-only.

    The objective, parameters and constraints are included in their serialized form,
    and the transformations used by the objective are described via their docstrings.
    Dataframe-based candidate filters are rendered as row tables, and expression
    filters as best-effort descriptions. Measured configurations are omitted from
    exclusion filters covering all of them, and the prompt instead instructs the
    model not to recommend them again. Measurements and pending experiments are
    restricted to their parameter and target columns. In addition, a few
    configurations taken from the search space are included as examples (see
    :func:`_sample_example_configurations`).

    When ``recovery`` is provided, the prompt is rendered in *recovery* mode: it
    carries the exact same context as the original query and appends a correction
    section asking the model to fix its previous response. Because each model call is
    stateless, carrying the full context here is what lets the recovery attempt reason
    as well as the original one.

    Args:
        batch_size: The number of recommendations to generate.
        searchspace: The search space to generate recommendations for.
        objective: Optional objective to include in the prompt. Set
            :attr:`baybe.objectives.base.Objective.metadata` to provide the
            language model with a description of what to optimize and per-target
            context such as units and descriptions.
        measurements: Optional measurements to include in the prompt.
        pending_experiments: Optional pending experiments to include in the prompt.
        experiment_description: Textual description of the experiment.
        recovery: Optional ``(error, original_response)`` tuple to render a recovery
            prompt. The ``error`` provides the
            ``LLMResponseError.recovery_instruction``, and
            ``original_response`` is the previous, rejected response to be corrected
            (may be ``None`` if the model returned no content).

    Returns:
        The constructed prompt.

    Raises:
        NotImplementedError: If the prompt cannot be constructed due to an
            unsupported candidate set or filter type.
    """
    error, original_response = recovery if recovery is not None else (None, None)

    measurements_pd = (
        None
        if measurements is None
        else nw.from_native(measurements, eager_only=True).to_pandas()
    )
    pending_experiments_pd = (
        None
        if pending_experiments is None
        else nw.from_native(pending_experiments, eager_only=True).to_pandas()
    )

    parameter_names = [p.name for p in searchspace.parameters]
    target_names = [t.name for t in objective.targets] if objective is not None else []

    # Extract candidate filters and constraints
    candidates = searchspace.discrete.candidates
    filters: tuple[Filter, ...]
    if isinstance(candidates, NullCandidates):
        filters = ()
    elif isinstance(candidates, ProductCandidates):
        filters = candidates.filters
    else:
        raise NotImplementedError(
            f"No prompt can be constructed for the given candidate set of type "
            f"'{type(candidates).__name__}'. Only '{NullCandidates.__name__}' "
            f"and '{ProductCandidates.__name__}' are supported."
        )
    # IMPROVE: Pending experiments excluded via candidate filters are equally listed
    #   twice and could be handled analogously with a corresponding sentence.
    measured_excluded = False
    if measurements_pd is not None and not measurements_pd.empty:
        measured = nw.from_native(measurements_pd[parameter_names], eager_only=True)
        reduced = tuple(_drop_measured_rows(f, measured) for f in filters)
        # Unchanged filters are returned as the same object, so any new object means
        # that measured rows were dropped and must be excluded by the prompt instead
        measured_excluded = any(r is not f for r, f in zip(reduced, filters))
        filters = reduced
    constraint_dicts, row_filter_blocks = _describe_candidate_filters(filters)
    constraint_dicts.extend(
        to_prompt_dict(c)
        for c in (
            *searchspace.discrete.batch_constraints,
            *searchspace.continuous.constraints,
        )
    )

    objective_json = (
        to_json_lines([to_prompt_dict(objective)]) if objective is not None else None
    )
    # IMPROVE: The prompt size is not limited. Row-based filters, measurements and
    #   pending experiments are rendered in full and grow with the campaign, which can
    #   exceed the context window of the model. Limiting the number of rendered rows or
    #   characters, with a warning when approaching or reaching the limit, would keep
    #   the prompt within reasonable bounds.
    context: _PromptContext = {
        "experiment_description": experiment_description,
        "measured_excluded": measured_excluded,
        "objective": objective_json,
        "transformations": (
            _describe_transformations(objective_json)
            if objective_json is not None
            else None
        ),
        "parameters": to_json_lines(to_prompt_dict(p) for p in searchspace.parameters),
        "constraints": to_json_lines(constraint_dicts) if constraint_dicts else None,
        "row_filters": ("\n\n".join(row_filter_blocks) if row_filter_blocks else None),
        "example_configurations": nw.from_native(
            _sample_example_configurations(searchspace), eager_only=True
        )
        .to_pandas()
        .to_string(index=False),
        # NOTE: Measurements and pending experiments are the only information about
        #   earlier experiments in the prompt. Configurations removed via candidate
        #   filters are shown in the row-based filter section when possible;
        #   constraints the prompt cannot express are only caught by search space
        #   validation of the response, which reports them to the model for the
        #   recovery attempt.
        "measurements": (
            measurements_pd[parameter_names + target_names].to_string(index=False)
            if measurements_pd is not None and not measurements_pd.empty
            else None
        ),
        "pending_experiments": (
            pending_experiments_pd[parameter_names].to_string(index=False)
            if pending_experiments_pd is not None and not pending_experiments_pd.empty
            else None
        ),
        "batch_size": batch_size,
        "response_format": _response_format(batch_size),
        "recovery_instruction": (
            error.recovery_instruction if error is not None else None
        ),
        "original_response": original_response,
    }
    return render_template(_PROMPT_TEMPLATE, context)
