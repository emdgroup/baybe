"""Symmetry enforcement via kernel construction for Gaussian process surrogates."""

from baybe.surrogates.gaussian_process._symmetry.kernel import make_symmetric_kernel
from baybe.surrogates.gaussian_process._symmetry.validation import (
    MAX_PERMUTATION_GROUP_SIZE,
    validate_mean,
    validate_searchspace_context,
    validate_symmetries,
)

__all__ = [
    "MAX_PERMUTATION_GROUP_SIZE",
    "make_symmetric_kernel",
    "validate_mean",
    "validate_searchspace_context",
    "validate_symmetries",
]
