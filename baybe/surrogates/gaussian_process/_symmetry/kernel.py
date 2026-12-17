"""Symmetry-invariant kernel construction for Gaussian process surrogates."""

from __future__ import annotations

import itertools
from collections.abc import Collection, Iterable, Sequence
from copy import deepcopy
from typing import TYPE_CHECKING

import narwhals.stable.v2 as nw

from baybe.constraints.conditions import SubSelectionCondition, ThresholdCondition
from baybe.exceptions import IncompatibleSearchSpaceError
from baybe.parameters.base import DiscreteParameter
from baybe.settings import active_settings
from baybe.surrogates.gaussian_process._override import iter_gpytorch_kernel_tree
from baybe.symmetries.base import Symmetry
from baybe.symmetries.dependency import DependencySymmetry
from baybe.symmetries.mirror import MirrorSymmetry
from baybe.symmetries.permutation import PermutationSymmetry
from baybe.utils.dataframe import to_tensor

if TYPE_CHECKING:
    from botorch.models.transforms.input import InputTransform
    from gpytorch.kernels import Kernel as GPyTorchKernel
    from torch import Tensor
    from torch.nn import Module

    from baybe.searchspace import SearchSpace

_PER_DIMENSION_PARAMETERS = ("raw_lengthscale", "raw_period_length")
"""Names of GPyTorch kernel parameters holding one entry per input dimension."""


def make_symmetric_kernel(
    kernel: GPyTorchKernel,
    symmetries: Collection[Symmetry],
    searchspace: SearchSpace,
    input_transform: InputTransform,
) -> GPyTorchKernel:
    """Make a kernel invariant under the given symmetries.

    The kernel is wrapped in three stages:

    1. Dependencies: Inputs are only correlated if they share the same pattern of
       active and inactive dependencies, in which case the affected parameters of the
       inactive dependencies are fixed to a constant, so that the kernel no longer
       depends on their actual values. Since the kernels acting on affected parameters
       must be stationary, this is equivalent to dropping these parameters.
    2. Permutations: The hyperparameters of permuted positions are shared and the
       kernel is summed over all permutations of its second input.
    3. Mirrors: The kernel is summed over all reflections of both inputs.

    Args:
        kernel: The kernel to be made invariant. It is not modified.
        symmetries: The symmetries to enforce, validated against the search space.
        searchspace: The search space the kernel operates on.
        input_transform: The transform normalizing the kernel inputs.

    Returns:
        The symmetric kernel.
    """
    from baybe.surrogates.gaussian_process.components._gpytorch import (
        DependencyGatedKernel,
        MirrorInvariantKernel,
        PermutationInvariantKernel,
    )

    dependencies = [s for s in symmetries if isinstance(s, DependencySymmetry)]
    permutations = [s for s in symmetries if isinstance(s, PermutationSymmetry)]
    mirrors = [s for s in symmetries if isinstance(s, MirrorSymmetry)]
    n_columns = len(searchspace.comp_rep_columns)
    _validate_stationarity(kernel, dependencies, searchspace, n_columns)
    slots = [_get_permutation_slots(s, searchspace) for s in permutations]
    index_maps = [_make_permutation_index_maps(s, n_columns) for s in slots]

    # Tying modifies the kernel, which may be a user-provided object
    kernel = deepcopy(kernel)
    _tie_permuted_hyperparameters(kernel, slots, n_columns)
    for symmetry, symmetry_slots in zip(permutations, slots):
        _validate_permutation_invariance(kernel, symmetry_slots, n_columns, symmetry)

    if dependencies:
        gates = [
            _make_dependency_gate(s, searchspace, input_transform) for s in dependencies
        ]
        kernel = DependencyGatedKernel(kernel, *zip(*gates))
    for maps in index_maps:
        kernel = PermutationInvariantKernel(kernel, maps)
    for mirror in mirrors:
        column, center = _get_mirror_column_and_center(
            mirror, searchspace, input_transform
        )
        kernel = MirrorInvariantKernel(kernel, column, center)
    return kernel


def _validate_stationarity(
    kernel: GPyTorchKernel,
    dependencies: Sequence[DependencySymmetry],
    searchspace: SearchSpace,
    n_columns: int,
) -> None:
    """Validate that the kernels acting on affected parameters are stationary.

    Only then, fixing the affected parameters of inactive dependencies is equivalent to
    dropping them. Stationarity is determined via GPyTorch's ``is_stationary``, which
    defaults to whether a kernel has a lengthscale.

    Args:
        kernel: The kernel to validate.
        dependencies: The dependency symmetries.
        searchspace: The search space the kernel operates on.
        n_columns: The total number of computational columns.

    Raises:
        ValueError: If a nonstationary kernel acts on an affected parameter.
    """
    from gpytorch.kernels import Kernel as GPyTorchKernel

    affected = {
        column
        for d in dependencies
        for name in d.affected_parameter_names
        for column in searchspace.get_comp_rep_parameter_indices(name)
    }
    for k, columns in iter_gpytorch_kernel_tree(kernel, n_columns):
        is_leaf = not any(
            isinstance(m, GPyTorchKernel) for m in k.modules() if m is not k
        )
        if is_leaf and affected & set(columns) and not k.is_stationary:
            raise ValueError(
                f"Dependency symmetries enforced via kernel construction require "
                f"stationary kernels on the affected parameters, since only then the "
                f"values of inactive parameters are ignored. However, a kernel of type "
                f"'{type(k).__name__}' acts on affected parameters."
            )


def _get_permutation_slots(
    symmetry: PermutationSymmetry, searchspace: SearchSpace, /
) -> list[list[tuple[int, ...]]]:
    """Get the computational columns of each slot of each group of a permutation.

    Example:
        For the groups ``[["s1", "s2"], ["f1", "f2"]]``, where ``s1`` and ``s2`` are
        one-hot encoded with three columns each, the result is
        ``[[(0, 1, 2), (3, 4, 5)], [(6,), (7,)]]``.

    Args:
        symmetry: The permutation symmetry.
        searchspace: The search space containing the permuted parameters.

    Returns:
        The column indices, indexed by group and slot.

    Raises:
        RuntimeError: If the permuted parameters differ in their computational
            representations or scaling bounds.
    """
    slots = [
        [tuple(searchspace.get_comp_rep_parameter_indices(n)) for n in group]
        for group in symmetry.permutation_groups
    ]
    # Equivalent parameters have identical representations and normalization bounds
    bounds = nw.from_native(searchspace.scaling_bounds, eager_only=True).to_numpy()
    if not all(
        len(columns) == len(group[0])
        and (bounds[:, list(columns)] == bounds[:, list(group[0])]).all()
        for group in slots
        for columns in group
    ):
        raise RuntimeError(
            f"The permuted parameters of {symmetry} have inconsistent computational "
            f"representations or scaling bounds, which should have been prevented by "
            f"validating their equivalence."
        )
    return slots


def _make_permutation_index_maps(
    slots: Sequence[Sequence[tuple[int, ...]]],
    n_columns: int,
    permutations: Iterable[Sequence[int]] | None = None,
    /,
) -> list[list[int]]:
    """Make one column index map per permutation of the slots.

    Example:
        Two single-column slots among three columns yield the identity and the swap,
        i.e. column 0 reads column 1 and vice versa, while column 2 stays in place:

        >>> _make_permutation_index_maps([[(0,), (1,)]], 3)
        [[0, 1, 2], [1, 0, 2]]

        Slots spanning several columns (e.g. one-hot encodings) are swapped as a whole:

        >>> _make_permutation_index_maps([[(0, 1), (2, 3)]], 4)
        [[0, 1, 2, 3], [2, 3, 0, 1]]

    Args:
        slots: The column indices, indexed by group and slot.
        n_columns: The total number of computational columns.
        permutations: The slot permutations to map, each giving the source slot of
            every slot. Defaults to all permutations.

    Returns:
        For each permutation, the input column used for each column.
    """
    if permutations is None:
        permutations = itertools.permutations(range(len(slots[0])))
    maps = []
    for permutation in permutations:
        index_map = list(range(n_columns))
        for group in slots:
            for slot, source in enumerate(permutation):
                for target_column, source_column in zip(group[slot], group[source]):
                    index_map[target_column] = source_column
        maps.append(index_map)
    return maps


def _share_parameters(source: Module, target: Module, /) -> None:
    """Let a module use the parameters of a structurally identical module.

    Afterward, both modules hold the very same parameter objects, so that their values
    are identical at all times, including during model fitting. Modules that differ
    in structure (submodule types or parameter shapes) are left unchanged.

    Example:
        If two slots are each modeled by an ``RBFKernel``, the kernel of the second
        slot afterward uses the ``raw_lengthscale`` tensor of the kernel of the first
        slot, so that fitting updates both together.

    Args:
        source: The module whose parameters are shared.
        target: The module adopting the parameters of the source module.
    """
    if {n: type(m) for n, m in source.named_modules()} != {
        n: type(m) for n, m in target.named_modules()
    } or {n: p.shape for n, p in source.named_parameters()} != {
        n: p.shape for n, p in target.named_parameters()
    }:
        return
    for name, parameter in list(source.named_parameters()):
        path, _, attribute = name.rpartition(".")
        setattr(target.get_submodule(path), attribute, parameter)


def _tie_permuted_hyperparameters(
    kernel: GPyTorchKernel,
    slots: Sequence[Sequence[Sequence[tuple[int, ...]]]],
    n_columns: int,
) -> None:
    """Share the hyperparameters of permuted positions within a kernel (in place).

    Two mechanisms are applied, depending on how kernels cover the permuted slots:
    kernels acting on a single slot are shared across slots
    (see :func:`_share_slot_kernels`), and kernels acting on several slots jointly
    tie their per-dimension parameters (see :func:`_tie_joint_dimensions`).

    Example:
        For the default ARD Matérn kernel over ``x1``, ``x2`` and ``z`` with ``x1`` and
        ``x2`` permuted, the lengthscales become ``[l, l, l_z]`` with a single learned
        ``l``. For equivalent kernel overrides of ``x1`` and ``x2``, the kernel of
        ``x2`` uses the parameters of the kernel of ``x1``.

    Args:
        kernel: The kernel to modify.
        slots: For each permutation symmetry, the column indices by group and slot.
        n_columns: The total number of computational columns.
    """
    kernels = list(iter_gpytorch_kernel_tree(kernel, n_columns))
    groups = [group for symmetry_slots in slots for group in symmetry_slots]
    _share_slot_kernels(kernels, groups)
    _tie_joint_dimensions(kernels, groups)


def _share_slot_kernels(
    kernels: Sequence[tuple[GPyTorchKernel, tuple[int, ...]]],
    groups: Sequence[Sequence[tuple[int, ...]]],
    /,
) -> None:
    """Let the kernels of each slot use the parameters of the first slot's kernels.

    Example:
        If ``x1`` and ``x2`` are permuted and each is modeled by its own
        ``RBFKernel``, the kernel of ``x2`` afterward uses the ``raw_lengthscale``
        tensor of the kernel of ``x1``.

    Args:
        kernels: The kernels of the tree together with the columns they act on.
        groups: The column indices of each slot, for each permutation group.
    """
    for group in groups:
        # The kernels acting exactly on the columns of each slot
        per_slot = [[k for k, c in kernels if c == columns] for columns in group]
        sources, *others = per_slot
        for targets in others:
            # Kernels can only be paired if each slot has the same number of them
            if len(targets) != len(sources):
                continue
            for source, target in zip(sources, targets):
                _share_parameters(source, target)


def _tie_joint_dimensions(
    kernels: Sequence[tuple[GPyTorchKernel, tuple[int, ...]]],
    groups: Sequence[Sequence[tuple[int, ...]]],
    /,
) -> None:
    """Tie the per-dimension parameters of kernels acting on several slots.

    Example:
        For the slots ``s1 = (0, 1)``, ``s2 = (2, 3)``, ``f1 = (4,)`` and
        ``f2 = (5,)`` of the groups ``[s1, s2]`` and ``[f1, f2]``, an ARD kernel on
        the columns ``(0, ..., 6)`` gets the keys
        ``{0,2} {1,3} {0,2} {1,3} {4,5} {4,5} {6}`` and thus the index
        ``[0, 1, 0, 1, 2, 2, 3]``, i.e. its lengthscales become
        ``[a, b, a, b, c, c, d]`` with four learned values.

    Args:
        kernels: The kernels of the tree together with the columns they act on.
        groups: The column indices of each slot, for each permutation group.
    """
    from torch.nn.utils import parametrize

    from baybe.surrogates.gaussian_process.components._gpytorch import TiedEntries

    # Each column is mapped to the set of columns it is exchanged with
    exchanged = {
        column: frozenset(position)
        for group in groups
        for position in zip(*group)
        for column in position
    }
    for module, columns in kernels:
        # Columns with the same key must share their per-dimension parameters
        keys = [exchanged.get(c, frozenset({c})) for c in columns]
        has_tied_columns = len(set(keys)) < len(keys)
        covers_all_partners = all(k <= set(columns) for k in keys)
        if not (has_tied_columns and covers_all_partners):
            continue
        # Number the distinct keys in order of first appearance
        distinct_keys = list(dict.fromkeys(keys))
        index = [distinct_keys.index(k) for k in keys]
        for name in _PER_DIMENSION_PARAMETERS:
            parameter = module._parameters.get(name)
            if parameter is None or parameter.shape[-1] != len(columns):
                continue
            constraint = module._constraints.get(f"{name}_constraint")
            parametrize.register_parametrization(module, name, TiedEntries(index))
            # GPyTorch looks up constraints by parameter name, which the
            # parametrization changes to "parametrizations.<name>.original"
            getattr(module.parametrizations, name)._constraints = (
                {} if constraint is None else {"original_constraint": constraint}
            )


def _validate_permutation_invariance(
    kernel: GPyTorchKernel,
    slots: Sequence[Sequence[tuple[int, ...]]],
    n_columns: int,
    symmetry: PermutationSymmetry,
) -> None:
    """Validate that a kernel is invariant under jointly permuting both inputs.

    The check is performed numerically on a copy of the kernel with randomized
    hyperparameters, so that it holds regardless of the values found during fitting.
    Only swaps of neighboring slots are checked, since every permutation can be
    composed of such swaps.

    Args:
        kernel: The kernel to validate.
        slots: The column indices, indexed by group and slot.
        n_columns: The total number of computational columns.
        symmetry: The permutation symmetry (for error messages).

    Raises:
        ValueError: If the kernel is not invariant.
    """
    import torch

    # Permutations swapping two neighboring slots, e.g. [1, 0, 2] and [0, 2, 1]
    n_slots = len(slots[0])
    swaps = []
    for i in range(n_slots - 1):
        swap = list(range(n_slots))
        swap[i], swap[i + 1] = swap[i + 1], swap[i]
        swaps.append(swap)
    index_maps = _make_permutation_index_maps(slots, n_columns, swaps)

    probe = deepcopy(kernel)
    generator = torch.Generator().manual_seed(0)
    parameters = list(probe.parameters())
    dtype = parameters[0].dtype if parameters else active_settings.DTypeFloatTorch
    with torch.no_grad():
        for parameter in parameters:
            parameter.copy_(
                0.5 + torch.rand(parameter.shape, generator=generator, dtype=dtype)
            )
        x1 = torch.rand(6, n_columns, generator=generator, dtype=dtype)
        x2 = torch.rand(5, n_columns, generator=generator, dtype=dtype)
        reference = probe(x1, x2).to_dense()
        for index_map in index_maps:
            if not torch.allclose(
                probe(x1[:, index_map], x2[:, index_map]).to_dense(),
                reference,
                rtol=1e-5,
                atol=1e-6,
            ):
                raise ValueError(
                    f"The kernel cannot be made invariant under {symmetry}, since the "
                    f"hyperparameters of the permuted parameters cannot be shared. "
                    f"This is the case if the permuted parameters are modeled by "
                    f"kernels of different structure or by a kernel that does not "
                    f"treat them alike. Assign equivalent 'override_kernel's to the "
                    f"permuted parameters or use a kernel (factory) treating them "
                    f"alike."
                )


def _normalize(
    values: float | nw.DataFrame,
    columns: Sequence[int],
    n_columns: int,
    input_transform: InputTransform,
) -> Tensor:
    """Normalize values of the given computational columns like the model inputs.

    The values are embedded into an otherwise empty full-width input, so that the
    input transform of the model can be reused, and the given columns are extracted
    afterward.

    Example:
        With scaling bounds ``[0, 10]`` for column 2, the raw value ``3`` of that column
        becomes ``0.3``.

    Args:
        values: The values, with one entry per given column (per row).
        columns: The computational columns the values belong to.
        n_columns: The total number of computational columns.
        input_transform: The transform normalizing the model inputs.

    Returns:
        The normalized values, with one column per given column.
    """
    import torch

    rows = to_tensor(values).reshape(-1, len(columns))
    full = torch.zeros(len(rows), n_columns, dtype=rows.dtype)
    full[:, list(columns)] = rows
    return input_transform.transform(full)[:, list(columns)]


def _get_mirror_column_and_center(
    symmetry: MirrorSymmetry, searchspace: SearchSpace, input_transform: InputTransform
) -> tuple[int, float]:
    """Get the normalized computational column and mirror point of a mirror symmetry.

    Example:
        For ``MirrorSymmetry("m", mirror_point=3)`` with ``m`` bounded to ``(0, 10)``,
        the result is the column of ``m`` and the normalized mirror point ``0.3``.

    Args:
        symmetry: The mirror symmetry.
        searchspace: The search space containing the mirrored parameter.
        input_transform: The transform normalizing the kernel inputs.

    Returns:
        The column index and the normalized mirror point.
    """
    (column,) = searchspace.get_comp_rep_parameter_indices(symmetry.parameter_names[0])
    n_columns = len(searchspace.comp_rep_columns)
    center = _normalize(symmetry.mirror_point, [column], n_columns, input_transform)
    return column, float(center.item())


def _make_dependency_gate(
    symmetry: DependencySymmetry,
    searchspace: SearchSpace,
    input_transform: InputTransform,
) -> tuple[list[int], Module]:
    """Make the gate determining the activity of a dependency from model inputs.

    Example:
        For a one-hot encoded causing parameter ``switch`` with values
        ``("off1", "off2", "on")`` and the condition ``switch == "on"``, the result
        contains the columns of the affected parameters and a selection gate with the
        normalized encoding of ``"on"``. For a numerical causing parameter ``f`` and the
        condition ``f > 0.5``, it contains a threshold gate comparing the normalized
        value of ``f`` with the normalized threshold.

    Args:
        symmetry: The dependency symmetry.
        searchspace: The search space containing the causing parameter.
        input_transform: The transform normalizing the kernel inputs.

    Raises:
        ValueError: If a threshold condition is applied to a non-numerical parameter.
        IncompatibleSearchSpaceError: If an active and an inactive value of the causing
            parameter share the same computational representation.
        TypeError: If the condition type is not supported.

    Returns:
        The columns of the affected parameters and the activity gate.
    """
    from baybe.surrogates.gaussian_process.components._gpytorch import (
        SelectionGate,
        ThresholdGate,
    )

    name = symmetry.parameter_names[0]  # The causing parameter comes first
    (parameter,) = searchspace.get_parameters_by_name((name,))
    assert isinstance(parameter, DiscreteParameter)  # ensured by symmetry validation
    columns = list(searchspace.get_comp_rep_parameter_indices(name))
    n_columns = len(searchspace.comp_rep_columns)
    affected_columns = [
        i
        for n in symmetry.affected_parameter_names
        for i in searchspace.get_comp_rep_parameter_indices(n)
    ]

    match condition := symmetry.condition:
        case ThresholdCondition():
            # The single column of a numerical parameter holds its value, so the
            # threshold can be normalized like the model inputs
            if not parameter.is_numerical:
                raise ValueError(
                    f"The threshold condition of a '{symmetry.__class__.__name__}' "
                    f"requires a numerical causing parameter, but '{name}' is not."
                )
            threshold = _normalize(
                condition.threshold, columns, n_columns, input_transform
            )
            # Normalization is affine, so the tolerance maps to a difference of values
            shifted = _normalize(
                condition.threshold + (condition.tolerance or 0.0),
                columns,
                n_columns,
                input_transform,
            )
            gate = ThresholdGate(
                columns[0],
                condition.operator,
                threshold.item(),
                (shifted - threshold).item(),
            )
            return affected_columns, gate

        case SubSelectionCondition():
            representation = nw.from_native(
                parameter.transform(), eager_only=True
            ).select(
                [searchspace.comp_rep_columns[i] for i in columns],
            )
            encodings = _normalize(representation, columns, n_columns, input_transform)
            values = nw.new_series(
                name,
                parameter.values,
                backend=active_settings.default_dataframe_backend,
            )
            activities = to_tensor(condition.evaluate(values.to_native())).bool()
            identical = (encodings[:, None] == encodings[None]).all(-1)
            if (identical & (activities[:, None] != activities[None])).any():
                raise IncompatibleSearchSpaceError(
                    f"The causing parameter '{name}' of a "
                    f"'{symmetry.__class__.__name__}' has active and inactive values "
                    f"with identical computational representations, so that the "
                    f"activity of the dependency cannot be determined by the model."
                )
            return affected_columns, SelectionGate(columns, encodings[activities])

        case _:
            raise TypeError(
                f"Conditions of type '{type(condition).__name__}' are not supported by "
                f"dependency symmetries enforced via kernel construction."
            )
