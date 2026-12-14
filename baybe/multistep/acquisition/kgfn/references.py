"""Paper-conform global search-set construction for the direct pKGFN policy.

The search set ``A`` follows Section 5.4 of Buathong et al. It combines the
global posterior-mean maximizer ``x*_n``, Thompson-sampling maximizers, and local
points around ``x*_n``. The baseline ``ν*_n`` is the global posterior-mean
maximum, never a maximum over ``A``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from baybe.exceptions import IncompatibilityError
from baybe.parameters.base import DiscreteParameter
from baybe.parameters.numerical import NumericalContinuousParameter

from ...layout.configuration import (
    _derive_seed,
    configuration_from_comp_rep,
    maximize_configuration_value,
)
from ...model import _make_terminal_path_value
from .gain import _terminal_means_from_model
from .parallel import _map_independent_searches, _resolve_worker_count

if TYPE_CHECKING:
    from torch import Tensor

    from ...model import MultiStepModel
    from .direct import TerminalSearchProfile


def _make_paper_search_set(
    model: MultiStepModel,
    profile: TerminalSearchProfile,
) -> tuple[Tensor, Tensor]:
    """Return ``(A, ν*_n)`` following Section 5.4 of the paper.

    ``A`` has shape ``(1 + num_ts + num_local, 1, d)`` and follows
    ``[x*_n, TS maximizers, local points]``. The order is mathematically
    irrelevant because the gain takes a maximum over ``A``; ``x*_n`` first is
    chosen for readability. ``ν*_n`` is the global maximum of the sampled
    posterior terminal mean, not a maximum over ``A``.
    """
    import torch

    _resolve_worker_count(
        model,
        configured_workers=profile.n_workers,
        n_searches=profile.num_ts,
    )
    space = model.dag._configuration_space
    baseline, best_point = _terminal_mean_max(model, profile, part="baseline")
    points = torch.cat(
        [
            best_point,
            _ts_maximizers(model, profile),
            _local_points(model, profile, best_point),
        ],
        dim=0,
    )
    expected = (
        1 + profile.num_ts + profile.num_local,
        1,
        len(space.comp_rep_columns),
    )
    if points.shape != expected or not torch.isfinite(points).all():
        raise IncompatibilityError(
            f"The paper search set has shape {tuple(points.shape)} or contains "
            f"non-finite values; expected {expected}."
        )
    return points, baseline


def _terminal_mean_max(
    model: MultiStepModel,
    profile: TerminalSearchProfile,
    *,
    part: str,
) -> tuple[Tensor, Tensor]:
    """Return ``(value, point)`` for the global maximum of the sampled mean."""
    from ...model.paths import _NetworkSamplingCache

    seed = _derive_seed(profile.sampling_seed, part)
    sampling_cache = _NetworkSamplingCache()
    return maximize_configuration_value(
        model,
        value=lambda points: _terminal_means_from_model(
            model,
            points.unsqueeze(-2),
            num_network_samples=profile.reference_num_samples,
            sampling_seed=seed,
            network_sample_batch_size=profile.network_sample_batch_size,
            _sampling_cache=sampling_cache,
        ),
        num_restarts=profile.reference_num_restarts,
        raw_samples=profile.reference_raw_samples,
        seed=seed,
        part=part,
    )


def _ts_maximizers(
    model: MultiStepModel,
    profile: TerminalSearchProfile,
) -> Tensor:
    """Return ``(num_ts, 1, d)`` Thompson-sampling maximizers.

    Each maximizer optimizes one fresh, coherent posterior path: a deterministic
    function of the candidate configuration, not a per-candidate marginal sample.
    The path is drawn once per maximizer and reused for every optimizer query.
    Independent paths may run in separate processes as configured by the profile.
    """
    import torch

    n_workers = _resolve_worker_count(
        model,
        configured_workers=profile.n_workers,
        n_searches=profile.num_ts,
    )
    dimension = len(model.dag._configuration_space.comp_rep_columns)
    num_restarts = max(1, profile.ts_num_restarts_per_dim * dimension)
    raw_samples = max(1, profile.ts_raw_samples_per_dim * dimension)
    arguments = tuple(
        (model, profile, index, num_restarts, raw_samples)
        for index in range(profile.num_ts)
    )
    points = _map_independent_searches(
        _maximize_ts_path,
        arguments,
        n_workers=n_workers,
    )
    return torch.cat(points, dim=0)


def _maximize_ts_path(
    model: MultiStepModel,
    profile: TerminalSearchProfile,
    index: int,
    num_restarts: int,
    raw_samples: int,
) -> Tensor:
    """Maximize one independently seeded Thompson path.

    Args:
        model: The fitted network model.
        profile: The deterministic search profile.
        index: The original Thompson-path index used to derive its seed.
        num_restarts: Number of optimizer restarts.
        raw_samples: Number of optimizer initial samples.

    Returns:
        The maximizing point with shape ``(1, 1, d)``.
    """
    part = f"ts:{index}"
    seed = _derive_seed(profile.sampling_seed, part)
    draw = _make_terminal_path_value(model, seed=seed)

    def value(candidates: Tensor) -> Tensor:
        return draw(candidates.unsqueeze(-2)).squeeze(-1)

    _, point = maximize_configuration_value(
        model,
        value=value,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
        seed=seed,
        part=part,
    )
    return point


def _local_points(
    model: MultiStepModel,
    profile: TerminalSearchProfile,
    best_point: Tensor,
) -> Tensor:
    """Return ``(num_local, 1, d)`` points around ``x*_n``."""
    import torch

    space = model.dag._configuration_space
    observed = configuration_from_comp_rep(space, best_point.reshape(-1))
    continuous = space._continuous_parameters
    continuous_index = {
        parameter.name: index for index, parameter in enumerate(continuous)
    }
    bounds = space.bounds
    max_range = float(
        np.max(np.asarray(bounds.loc["max"] - bounds.loc["min"], dtype=float))
    )
    if not np.isfinite(max_range) or max_range <= 0:
        raise IncompatibilityError(
            "The DAG parameter ranges must have a positive finite width."
        )

    rng = np.random.Generator(
        np.random.PCG64(_derive_seed(profile.sampling_seed, "local"))
    )
    dimension = len(continuous)
    if dimension:
        directions = rng.normal(size=(profile.num_local, dimension))
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        while True:
            zero_rows = np.flatnonzero(norms[:, 0] == 0)
            if zero_rows.size == 0:
                break
            directions[zero_rows] = rng.normal(size=(len(zero_rows), dimension))
            norms = np.linalg.norm(directions, axis=1, keepdims=True)
        directions = directions / norms
        radii = rng.uniform(size=profile.num_local)[:, None] ** (1 / dimension)
        steps = profile.radius * max_range * directions * radii
    else:
        steps = np.empty((profile.num_local, 0))

    rows: list[dict[str, Any]] = []
    for local_index in range(profile.num_local):
        row: dict[str, Any] = {}
        for parameter in space.parameters:
            if isinstance(parameter, NumericalContinuousParameter):
                lower, upper = parameter.bounds.to_tuple()
                base = float(np.asarray(observed.loc[0, parameter.name], dtype=float))
                offset = steps[local_index, continuous_index[parameter.name]]
                row[parameter.name] = float(np.clip(base + offset, lower, upper))
            elif isinstance(parameter, DiscreteParameter):
                levels = parameter.active_values
                row[parameter.name] = levels[int(rng.integers(len(levels)))]
            else:
                raise IncompatibilityError(
                    f"Cannot sample local search points for parameter "
                    f"'{parameter.name}' of type '{type(parameter).__name__}'."
                )
        rows.append(row)

    comp_rep = space.transform(pd.DataFrame(rows, columns=space.parameter_names))
    reference = next(model.parameters())
    points = torch.as_tensor(
        comp_rep.to_numpy(dtype=float, copy=True),
        dtype=reference.dtype,
        device=reference.device,
    ).unsqueeze(-2)
    expected = (profile.num_local, 1, len(space.comp_rep_columns))
    if points.shape != expected or not torch.isfinite(points).all():
        raise IncompatibilityError(
            f"Local search points have shape {tuple(points.shape)} or contain "
            f"non-finite values; expected {expected}."
        )
    return points
