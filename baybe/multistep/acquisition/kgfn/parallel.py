"""Process execution for independent KGFN searches."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from baybe.exceptions import IncompatibilityError

if TYPE_CHECKING:
    from ...model import MultiStepModel

from .config import WorkerCount

_Result = TypeVar("_Result")


def _resolve_worker_count(
    model: MultiStepModel,
    *,
    configured_workers: WorkerCount,
    n_searches: int,
) -> int:
    """Resolve the configured concurrency for independent searches.

    Args:
        model: The fitted network model to inspect.
        configured_workers: A positive worker count or ``"auto"``.
        n_searches: The number of independent searches to execute.

    Returns:
        The effective worker count, capped at the number of searches. Automatic
        execution is serial for non-CPU models; an explicit process count is rejected.

    Raises:
        IncompatibilityError: If explicit process execution is requested for a
            non-CPU model.
        ValueError: If a worker count or search count is invalid.
    """
    if n_searches < 0:
        raise ValueError(f"'n_searches' must be non-negative, got {n_searches!r}.")
    if configured_workers != "auto" and (
        not isinstance(configured_workers, int)
        or isinstance(configured_workers, bool)
        or configured_workers < 1
    ):
        raise ValueError(
            "'n_workers' must be 'auto' or a positive integer, "
            f"got {configured_workers!r}."
        )
    if n_searches <= 1 or configured_workers == 1:
        return 1

    is_cpu_model = all(
        parameter.device.type == "cpu" for parameter in model.parameters()
    )
    if configured_workers == "auto":
        if not is_cpu_model:
            return 1

        from joblib import cpu_count

        return min(cpu_count(), n_searches)

    if not is_cpu_model:
        raise IncompatibilityError(
            "Process-parallel KGFN searches currently support CPU models only; "
            "use 'n_workers=1' for models on non-CPU devices such as CUDA or MPS."
        )
    return min(configured_workers, n_searches)


def _map_independent_searches(
    function: Callable[..., _Result],
    arguments: Sequence[tuple[Any, ...]],
    *,
    n_workers: int,
) -> list[_Result]:
    """Map independent searches in order, using isolated processes when requested.

    Args:
        function: The worker function to apply to each argument tuple.
        arguments: Ordered worker arguments. The returned values retain this order.
        n_workers: Number of worker processes, or 1 for serial execution.

    Returns:
        Results in the same order as ``arguments``.

    Raises:
        ValueError: If ``n_workers`` is not a positive integer.

    The process count is capped at the search count and queued work is bounded.
    Worker exceptions and serialization errors propagate without a serial fallback.
    """
    if not isinstance(n_workers, int) or isinstance(n_workers, bool) or n_workers < 1:
        raise ValueError(f"'n_workers' must be a positive integer, got {n_workers!r}.")
    if n_workers == 1 or len(arguments) < 2:
        return [function(*argument) for argument in arguments]

    from joblib import Parallel, delayed, parallel_config

    n_jobs = min(n_workers, len(arguments))
    with parallel_config(backend="loky", n_jobs=n_jobs, inner_max_num_threads=1):
        return Parallel(batch_size=1, pre_dispatch="2*n_jobs")(
            delayed(function)(*argument) for argument in arguments
        )
