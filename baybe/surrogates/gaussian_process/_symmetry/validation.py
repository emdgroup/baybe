"""Validation of symmetries enforced via kernel construction."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Collection
from typing import TYPE_CHECKING

from baybe.exceptions import IncompatibleSearchSpaceError
from baybe.parameters.enum import _ParameterKind
from baybe.symmetries.base import Symmetry
from baybe.symmetries.dependency import DependencySymmetry
from baybe.symmetries.mirror import MirrorSymmetry
from baybe.symmetries.permutation import PermutationSymmetry

if TYPE_CHECKING:
    from gpytorch.means import Mean as GPyTorchMean

    from baybe.searchspace import SearchSpace

MAX_PERMUTATION_GROUP_SIZE = 5
"""The maximum number of positions in a permutation group (cost grows factorially)."""

_SUPPORTED_SYMMETRIES = (PermutationSymmetry, MirrorSymmetry, DependencySymmetry)
"""The symmetry types that can be enforced via kernel construction."""


def validate_symmetries(symmetries: Collection[Symmetry], /) -> None:
    """Validate that symmetries can be jointly enforced via kernel construction.

    Args:
        symmetries: The symmetries to validate.

    Raises:
        ValueError: If a symmetry type is not supported.
        ValueError: If a parameter is permuted or mirrored by several symmetries.
        ValueError: If a mirrored parameter causes a dependency.
        ValueError: If a causing parameter is affected by another dependency.
        ValueError: If the dependencies are not closed under a permutation.
        ValueError: If a permutation group exceeds the maximum supported size.
    """
    if unsupported := sorted(
        {
            s.__class__.__name__
            for s in symmetries
            if not isinstance(s, _SUPPORTED_SYMMETRIES)
        }
    ):
        raise ValueError(
            f"Enforcing symmetries via kernel construction is only supported for "
            f"{[c.__name__ for c in _SUPPORTED_SYMMETRIES]}, but the following "
            f"symmetry types were given: {unsupported}."
        )

    # The kernel is wrapped in a dependency gate, a sum over permutations and a sum
    # over reflections (in this order). Each wrapper yields a valid kernel, but the
    # invariances only combine if the roles of the involved parameters are compatible:
    #
    # | Combination                          | Allowed | Kind                       |
    # |--------------------------------------|---------|----------------------------|
    # | Parameter permuted/mirrored by       | No      | Implementation limitation  |
    # | several symmetries                   |         |                            |
    # | Mirrored causing parameter           | No      | Fundamental, unless the    |
    # |                                      |         | condition is symmetric     |
    # | Causing parameter affected by        | No      | Implementation limitation  |
    # | another dependency (chain)           |         |                            |
    # | Permuted/mirrored affected parameter | Yes     | -                          |
    # | Parameter in several dependencies    | Yes     | -                          |
    # | Dependencies not closed under a      | No      | Fundamental                |
    # | permutation                          |         |                            |
    # | Permutation group > 5 positions      | No      | Implementation limitation  |
    #
    # The reasons are explained in the "Invariant Kernels" section of the user guide on
    # symmetries. The closedness rule requires that renaming the parameters of a
    # dependency according to any permutation yields another existing dependency with
    # an identical condition.
    # This enables slot-based mixtures: Permuting the groups
    # [["Solvent_1", "Solvent_2"], ["Fraction_1", "Fraction_2"]] together with the
    # dependencies "Fraction_i > 0 -> Solvent_i" for all slots i is valid, since
    # permuting the slots merely renumbers the dependencies.
    permutations = [s for s in symmetries if isinstance(s, PermutationSymmetry)]
    mirrors = [s for s in symmetries if isinstance(s, MirrorSymmetry)]
    dependencies = [s for s in symmetries if isinstance(s, DependencySymmetry)]

    # The causing parameter of a dependency comes first in its parameter names
    causing = {d.parameter_names[0] for d in dependencies}
    affected = {n for d in dependencies for n in d.affected_parameter_names}
    transformed = Counter(
        n for s in (*permutations, *mirrors) for n in s.parameter_names
    )

    if duplicates := sorted(n for n, c in transformed.items() if c > 1):
        raise ValueError(
            f"When enforcing symmetries via kernel construction, each parameter can be "
            f"permuted or mirrored by at most one symmetry. However, the following "
            f"parameters are transformed by several symmetries: {duplicates}."
        )
    if mirrored_causing := sorted(causing & {m.parameter_names[0] for m in mirrors}):
        raise ValueError(
            f"When enforcing symmetries via kernel construction, the causing parameter "
            f"of a '{DependencySymmetry.__name__}' cannot be mirrored. However, the "
            f"following causing parameters are mirrored: {mirrored_causing}."
        )
    if chained := sorted(causing & affected):
        raise ValueError(
            f"When enforcing symmetries via kernel construction, the causing parameter "
            f"of a '{DependencySymmetry.__name__}' cannot be affected by another "
            f"dependency. However, the following causing parameters are affected: "
            f"{chained}."
        )

    signatures = [
        (d.parameter_names[0], d.affected_parameter_names, d.condition)
        for d in dependencies
    ]
    for p in permutations:
        if (n := len(p.permutation_groups[0])) > MAX_PERMUTATION_GROUP_SIZE:
            raise ValueError(
                f"Enforcing a '{p.__class__.__name__}' via kernel construction "
                f"requires summing over all permutations of a group, which is "
                f"supported for at most {MAX_PERMUTATION_GROUP_SIZE} positions, but a "
                f"group with {n} positions was given. Consider using data augmentation "
                f"instead, which is a different modeling approach whose number of "
                f"training points grows by the same factorial factor."
            )
        for permutation in itertools.permutations(range(n)):
            rename = {
                group[slot]: group[source]
                for group in p.permutation_groups
                for slot, source in enumerate(permutation)
            }
            for name, affected_names, condition in signatures:
                image = (
                    rename.get(name, name),
                    tuple(sorted(rename.get(a, a) for a in affected_names)),
                    condition,
                )
                if image not in signatures:
                    raise ValueError(
                        f"When enforcing symmetries via kernel construction, the "
                        f"dependencies must be closed under each permutation, i.e. "
                        f"permuting the parameters of a dependency must yield another "
                        f"dependency with an identical condition. However, the "
                        f"dependency of {affected_names} on '{name}' is mapped to a "
                        f"dependency of {image[1]} on '{image[0]}', which does not "
                        f"exist."
                    )


def validate_searchspace_context(
    symmetries: Collection[Symmetry], searchspace: SearchSpace, /
) -> None:
    """Validate that symmetries can be enforced via kernel construction in a space.

    Args:
        symmetries: The symmetries to validate.
        searchspace: The search space the kernel operates on.

    Raises:
        IncompatibleSearchSpaceError: If a symmetry involves a parameter that is not a
            regular parameter, e.g. a task parameter.
    """
    for s in symmetries:
        s.validate_searchspace_context(searchspace)
        if irregular := [
            p.name
            for p in searchspace.get_parameters_by_name(s.parameter_names)
            if p._kind is not _ParameterKind.REGULAR
        ]:
            raise IncompatibleSearchSpaceError(
                f"Symmetries enforced via kernel construction can only involve regular "
                f"parameters, but the '{s.__class__.__name__}' involves the special "
                f"parameters {irregular}, whose kernels have a dedicated purpose."
            )


def validate_mean(mean: GPyTorchMean, /) -> None:
    """Validate that a mean function is compatible with symmetric kernels.

    The posterior of a Gaussian process is only invariant if its prior mean is
    invariant, which is guaranteed for constant means and task-wise constant means.

    Args:
        mean: The mean function to validate.

    Raises:
        ValueError: If the mean function is not (task-wise) constant.
    """
    from gpytorch.means import ConstantMean, ZeroMean

    from baybe.surrogates.gaussian_process.components._gpytorch import (
        HadamardConstantMean,
    )

    means = (
        mean.multitask_mean.base_means if type(mean) is HadamardConstantMean else [mean]
    )
    if not all(type(m) in (ConstantMean, ZeroMean) for m in means):
        raise ValueError(
            f"Symmetries enforced via kernel construction require a constant mean "
            f"function, since otherwise the model predictions are not invariant. "
            f"However, a mean function of type '{type(mean).__name__}' was given."
        )
