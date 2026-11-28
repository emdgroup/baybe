"""Numerical configuration of the direct pKGFN policy.

``TerminalSearchProfile`` owns every budget, radius, and seed of the finite
reference search and the local action search. The policy in
:mod:`baybe.multistep.acquisition.kgfn.direct` consumes it unchanged.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

from attrs import Attribute, define, field
from attrs.validators import and_, ge, gt, instance_of, not_

from baybe.serialization import SerialMixin
from baybe.utils.validation import finite_float

_INTEGER_VALIDATOR: Callable[[Any, Attribute, int], None] = and_(
    instance_of(int),
    not_(instance_of(bool), msg="Expected an integer, not a Boolean."),
)
"""The attrs validator shared by the integer profile fields."""


@define(frozen=True, slots=False)
class TerminalSearchProfile(SerialMixin):
    """Immutable numerical settings of the local direct action search.

    The defaults are the released search profile. They are numerical optimizer
    settings, not an additional action or success threshold.
    """

    num_network_samples: int = field(default=64, validator=[_INTEGER_VALIDATOR, gt(0)])
    """The number of complete network-path samples per terminal evaluation."""

    reference_num_samples: int = field(
        default=512, validator=[_INTEGER_VALIDATOR, gt(0)]
    )
    """The number of network paths estimating ``x*_n`` and ``ν*_n``."""

    reference_num_restarts: int = field(
        default=20, validator=[_INTEGER_VALIDATOR, gt(0)]
    )
    """The number of restarts maximizing ``x*_n`` and ``ν*_n``."""

    reference_raw_samples: int = field(
        default=1024, validator=[_INTEGER_VALIDATOR, gt(0)]
    )
    """The number of raw starts for the ``x*_n``/``ν*_n`` optimizers."""

    num_ts: int = field(default=10, validator=[_INTEGER_VALIDATOR, gt(0)])
    """The number of Thompson-sampling maximizers included in the search set."""

    ts_num_restarts_per_dim: int = field(
        default=10, validator=[_INTEGER_VALIDATOR, gt(0)]
    )
    """The Thompson-sampling restarts per search-space dimension."""

    ts_raw_samples_per_dim: int = field(
        default=100, validator=[_INTEGER_VALIDATOR, gt(0)]
    )
    """The Thompson-sampling raw starts per search-space dimension."""

    num_local: int = field(default=10, validator=[_INTEGER_VALIDATOR, gt(0)])
    """The number of local points drawn around the current best design."""

    radius: float = field(
        default=0.1, converter=float, validator=[finite_float, gt(0.0)]
    )
    """The local radius as a fraction of the widest parameter range."""

    sampling_seed: int = field(default=0, validator=[_INTEGER_VALIDATOR, ge(0)])
    """The base seed for references, network paths, and fantasy observations."""

    raw_samples: int = field(default=64, validator=[_INTEGER_VALIDATOR, gt(0)])
    """The number of parameter-wise raw starts per local action search."""

    num_restarts: int = field(default=10, validator=[_INTEGER_VALIDATOR, gt(0)])
    """The number of admissible raw starts that are optimized."""

    tolerance: float = field(
        default=1e-9, converter=float, validator=[finite_float, gt(0.0)]
    )
    """The convergence tolerance of the local action search."""

    def __attrs_post_init__(self) -> None:
        """Reject profiles whose raw sample count cannot seed the restarts."""
        if self.raw_samples < self.num_restarts:
            raise ValueError(
                "raw_samples must be greater than or equal to num_restarts."
            )
        if self.reference_raw_samples < self.reference_num_restarts:
            raise ValueError(
                "reference_raw_samples must be greater than or equal to "
                "reference_num_restarts."
            )


# Collect leftover original slotted classes processed by ``attrs.define``.
gc.collect()
