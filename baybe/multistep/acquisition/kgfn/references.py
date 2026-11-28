"""Paper-conform global search-set construction for the direct pKGFN policy.

The search set ``A`` follows Section 5.4 of Buathong et al. It combines the
global posterior-mean maximizer ``x*_n``, Thompson-sampling maximizers, and local
points around ``x*_n``. The baseline ``ν*_n`` is the global posterior-mean
maximum, never a maximum over ``A``.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from baybe.exceptions import IncompatibilityError
from baybe.parameters.categorical import CategoricalParameter
from baybe.parameters.enum import CategoricalEncoding
from baybe.parameters.numerical import (
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
)

from ...model import _make_terminal_path_value
from .gain import _terminal_means_from_model

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from ...layout import _ConfigurationSpace
    from ...model import MultiStepModel
    from .direct import TerminalSearchProfile


def _derive_seed(base_seed: int, *parts: str) -> int:
    """Derive a stable nonnegative PCG64 seed from explicit components."""
    payload = ":".join((str(base_seed), *parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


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

    if not model.dag.product_free:
        raise IncompatibilityError(
            "The direct pKGFN policy requires a product-free DAG."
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
    seed = _derive_seed(profile.sampling_seed, part)
    return _maximize_value(
        model,
        value=lambda points: _terminal_means_from_model(
            model,
            points.unsqueeze(-2),
            num_network_samples=profile.reference_num_samples,
            sampling_seed=seed,
        ),
        num_restarts=profile.reference_num_restarts,
        raw_samples=profile.reference_raw_samples,
        seed=seed,
        part=part,
    )


def _maximize_value(
    model: MultiStepModel,
    *,
    value: Callable[[Tensor], Tensor],
    num_restarts: int,
    raw_samples: int,
    seed: int,
    part: str,
) -> tuple[Tensor, Tensor]:
    """Globally maximize one terminal value function over the DAG layout."""
    import torch

    from baybe.multistep.layout.configuration import (
        make_comp_rep_acquisition,
        optimize_configuration_comp_rep,
    )

    point = optimize_configuration_comp_rep(
        model,
        make_comp_rep_acquisition(model, value),
        sampling_seed=_derive_seed(seed, "optimizer"),
        num_restarts=num_restarts,
        raw_samples=raw_samples,
    )
    space = model.dag._configuration_space
    expected_shape = (1, len(space.comp_rep_columns))
    if point.shape != expected_shape:
        raise IncompatibilityError(
            f"The '{part}' optimizer returned point shape {tuple(point.shape)}; "
            f"expected {expected_shape}."
        )

    try:
        configuration = _configuration_from_comp_rep(space, point[0])
        projected = torch.as_tensor(
            space.transform(configuration).to_numpy(dtype=float, copy=True),
            dtype=point.dtype,
            device=point.device,
        )
    except (IncompatibilityError, TypeError, ValueError) as ex:
        raise IncompatibilityError(
            f"The '{part}' optimizer returned an invalid point: {ex}"
        ) from ex
    if projected.shape != expected_shape or not torch.isfinite(projected).all():
        raise IncompatibilityError(
            f"The '{part}' optimizer returned an invalid projected point with "
            f"shape {tuple(projected.shape)}."
        )

    point_value = value(projected)
    if point_value.numel() != 1 or not torch.isfinite(point_value).all():
        raise IncompatibilityError(
            f"The '{part}' optimizer returned a non-finite terminal value."
        )
    return point_value.reshape(()), projected.unsqueeze(-2)


def _ts_maximizers(
    model: MultiStepModel,
    profile: TerminalSearchProfile,
) -> Tensor:
    """Return ``(num_ts, 1, d)`` Thompson-sampling maximizers.

    Each maximizer optimizes one fresh, coherent posterior path: a deterministic
    function of the candidate configuration, not a per-candidate marginal sample.
    The path is drawn once per maximizer and reused for every optimizer query.
    """
    import torch

    dimension = len(model.dag._configuration_space.comp_rep_columns)
    num_restarts = max(1, profile.ts_num_restarts_per_dim * dimension)
    raw_samples = max(1, profile.ts_raw_samples_per_dim * dimension)
    points = []
    for index in range(profile.num_ts):
        part = f"ts:{index}"
        seed = _derive_seed(profile.sampling_seed, part)
        draw = _make_terminal_path_value(model, seed=seed)

        def value(
            candidates: Tensor, *, draw: Callable[[Tensor], Tensor] = draw
        ) -> Tensor:
            return draw(candidates.unsqueeze(-2)).squeeze(-1)

        _, point = _maximize_value(
            model,
            value=value,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            seed=seed,
            part=part,
        )
        points.append(point)
    return torch.cat(points, dim=0)


def _local_points(
    model: MultiStepModel,
    profile: TerminalSearchProfile,
    best_point: Tensor,
) -> Tensor:
    """Return ``(num_local, 1, d)`` points around ``x*_n``."""
    import torch

    space = model.dag._configuration_space
    observed = _configuration_from_comp_rep(space, best_point.reshape(-1))
    continuous = space._continuous_parameters
    continuous_index = {
        parameter.name: index for index, parameter in enumerate(continuous)
    }
    bounds = space.bounds
    max_range = float((bounds.loc["max"] - bounds.loc["min"]).max())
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
                base = float(observed.loc[0, parameter.name])
                offset = steps[local_index, continuous_index[parameter.name]]
                row[parameter.name] = float(np.clip(base + offset, lower, upper))
            else:
                levels = parameter.active_values
                row[parameter.name] = levels[int(rng.integers(len(levels)))]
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


def _configuration_from_comp_rep(
    space: _ConfigurationSpace, point: Tensor
) -> pd.DataFrame:
    """Decode one comp-rep row into experimental parameter values.

    Discrete parameters are projected onto their active levels: a numerical
    discrete value becomes the nearest active value, and a categorical becomes
    the active value with the strongest comp-rep component (or nearest index
    for integer encoding). This keeps the decoded configuration on the
    experiment manifold even when the global optimizer relaxes an inactive
    level.
    """
    values = point.detach().reshape(-1).cpu().tolist()
    if len(values) != len(space.comp_rep_columns):
        raise IncompatibilityError(
            f"Cannot decode {len(values)} comp-rep values into "
            f"{len(space.comp_rep_columns)} columns."
        )
    if not all(np.isfinite(value) for value in values):
        raise IncompatibilityError("Cannot decode a non-finite comp-rep row.")
    mapping = dict(zip(space.comp_rep_columns, values, strict=True))
    row: dict[str, Any] = {}
    for parameter in space.parameters:
        if isinstance(parameter, NumericalContinuousParameter):
            row[parameter.name] = float(mapping[parameter.name])
        elif isinstance(parameter, NumericalDiscreteParameter):
            requested = float(mapping[parameter.name])
            row[parameter.name] = float(
                min(
                    parameter.active_values,
                    key=lambda value: abs(value - requested),
                )
            )
        elif isinstance(parameter, CategoricalParameter):
            values = parameter.values
            active_indices = [
                index
                for index, value in enumerate(values)
                if value in parameter.active_values
            ]
            if parameter.encoding is CategoricalEncoding.OHE:
                block = [mapping[column] for column in parameter.comp_rep_columns]
                index = max(active_indices, key=lambda candidate: block[candidate])
            else:
                requested = float(mapping[parameter.comp_rep_columns[0]])
                index = min(
                    active_indices,
                    key=lambda candidate: abs(candidate - requested),
                )
            row[parameter.name] = values[index]
        else:
            raise IncompatibilityError(
                f"Cannot decode parameter '{parameter.name}' of type "
                f"'{type(parameter).__name__}' from the comp-rep row."
            )
    return pd.DataFrame([row], columns=space.parameter_names)
