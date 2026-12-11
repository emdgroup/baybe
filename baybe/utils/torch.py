"""Torch utilities shipped as separate module for lazy-loading."""

from typing import Any

import numpy as np
import torch

torch_to_numpy_dtype_mapping: dict[torch.dtype, np.dtype[Any]] = {
    torch.float32: np.dtype("float32"),
    torch.float64: np.dtype("float64"),
}
"""Mapping from Torch to NumPy dtypes."""


def index_in_tensor(needle: torch.Tensor, haystack: torch.Tensor) -> list[int]:
    """Find the position of each row of one tensor within another tensor.

    Args:
        needle: A ``(n, d)`` tensor whose rows are to be located.
        haystack: A ``(m, d)`` tensor to search in.

    Raises:
        ValueError: If any row of ``needle`` has no exact match in ``haystack``.

    Returns:
        The row indices into ``haystack`` for each row of ``needle``. If a row
        matches multiple rows in ``haystack``, the first match is returned.

    Example:
        >>> import torch
        >>> from baybe.utils.torch import index_in_tensor
        >>> needle = torch.tensor([[2.0], [1.0]])
        >>> haystack = torch.tensor([[1.0], [2.0], [3.0], [2.0]])
        >>> index_in_tensor(needle, haystack)
        [1, 0]
    """
    match_mask = torch.cdist(needle, haystack, p=0).eq(0)
    if not match_mask.any(dim=1).all():
        raise ValueError(
            "Could not find all rows of the search tensor in the target tensor."
        )
    return match_mask.int().argmax(dim=1).tolist()
