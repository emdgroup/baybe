"""Custom GPyTorch components."""

from collections.abc import Sequence
from functools import reduce

import torch
from botorch.models.multitask import _compute_multitask_mean
from botorch.models.utils.gpytorch_modules import MIN_INFERRED_NOISE_LEVEL
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import Kernel
from gpytorch.likelihoods.hadamard_gaussian_likelihood import HadamardGaussianLikelihood
from gpytorch.means import MultitaskMean
from gpytorch.means.multitask_mean import Mean
from gpytorch.priors import LogNormalPrior
from linear_operator.operators import LinearOperator
from torch import Tensor
from torch.nn import Module
from typing_extensions import override


class HadamardConstantMean(Mean):
    """A GPyTorch mean function implementing BoTorch's multitask mean logic.

    While GPyTorch already provides a :class:`~gpytorch.means.MultitaskMean` class, it
    computes mean values for all (input, task)-pairs (where input means all parameters
    except the task parameter), i.e. it intrinsically applies a Cartesian expansion.
    However, for the regular transfer learning setting, we only need the means for the
    pairs that are actually observed/requested. BoTorch subselects the relevant means
    from the GPyTorch output in `MultiTaskGP.forward`, i.e. it uses a class-based
    approach to define its special logic for the multitask case. In contrast, BayBE uses
    a composition approach, which is more flexible but requires that the logic is
    injected via a self-contained `Mean` object, which is what this class provides.

    Note:
        Analogous to GPyTorch's
        https://github.com/cornellius-gp/gpytorch/blob/main/gpytorch/likelihoods/hadamard_gaussian_likelihood.py
        but where the logic is applied to the mean function, i.e. we learn a different
        (constant) mean for each task.
    """

    def __init__(self, mean_module: Module, num_tasks: int, task_feature: int):
        super().__init__()
        self.multitask_mean = MultitaskMean(mean_module, num_tasks=num_tasks)
        self.task_feature = task_feature

    @override
    def forward(self, x: Tensor) -> Tensor:
        # Adapted from https://github.com/meta-pytorch/botorch/blob/e0f4f5b941b5949a4a1171bf8d4ee9f74f146f3a/botorch/models/multitask.py#L397

        # Convert task feature to positive index
        task_feature = self.task_feature % x.shape[-1]

        # Split input into task and non-task components
        x_before = x[..., :task_feature]
        task_idcs = x[..., task_feature : task_feature + 1]
        x_after = x[..., task_feature + 1 :]

        return _compute_multitask_mean(
            self.multitask_mean, x_before, task_idcs, x_after
        )


def make_botorch_multitask_likelihood(
    num_tasks: int, task_feature: int
) -> HadamardGaussianLikelihood:
    """Adapted from :class:`botorch.models.multitask.MultiTaskGP`."""
    noise_prior = LogNormalPrior(loc=-4.0, scale=1.0)
    return HadamardGaussianLikelihood(
        num_tasks=num_tasks,
        batch_shape=torch.Size(),
        noise_prior=noise_prior,
        noise_constraint=GreaterThan(
            MIN_INFERRED_NOISE_LEVEL,
            transform=None,
            initial_value=noise_prior.mode,
        ),
        task_feature_index=task_feature,
    )


class PermutationInvariantKernel(Kernel):
    """A kernel summing a base kernel over permutations of its second input.

    The base kernel must be invariant under jointly permuting both of its inputs
    (e.g. through shared lengthscales of permuted dimensions). Under this requirement,
    the result equals the sum over permutations of both inputs (up to a constant
    factor) and is thus a valid invariant kernel, while requiring a factor of n! fewer
    evaluations. Otherwise, the result is generally not even symmetric. BayBE ensures
    the requirement by tying the hyperparameters of permuted parameters and verifies it
    when constructing the kernel.

    Args:
        base_kernel: The kernel to be symmetrized.
        index_maps: For each permutation, the input column used for each column.
    """

    def __init__(self, base_kernel: Kernel, index_maps: Sequence[Sequence[int]]):
        super().__init__()
        self.base_kernel = base_kernel
        # For each permutation, the input column used for each column
        self.index_maps: Tensor
        self.register_buffer("index_maps", torch.tensor(index_maps))

    @override
    def forward(
        self,
        x1: Tensor,
        x2: Tensor,
        diag: bool = False,
        last_dim_is_batch: bool = False,
        **params,
    ) -> Tensor | LinearOperator:
        return reduce(
            lambda s, t: s + t,
            (
                self.base_kernel(x1, x2[..., idx], diag, last_dim_is_batch, **params)
                for idx in self.index_maps
            ),
        )


class MirrorInvariantKernel(Kernel):
    """A kernel summing a base kernel over reflections of both of its inputs.

    Args:
        base_kernel: The kernel to be symmetrized.
        column: The input column to be reflected.
        center: The mirror point in the input space of the kernel.
    """

    def __init__(self, base_kernel: Kernel, column: int, center: float):
        super().__init__()
        self.base_kernel = base_kernel
        self.column = column
        self.center = center

    def _reflect(self, x: Tensor) -> Tensor:
        """Reflect the mirrored column of the input at the center.

        Example:
            With center ``0.3``, the value ``0.1`` of the mirrored column becomes
            ``0.5``, while all other columns are unchanged.

        Args:
            x: The input.

        Returns:
            A copy of the input with the mirrored column reflected.
        """
        reflected = x.clone()
        reflected[..., self.column] = 2 * self.center - x[..., self.column]
        return reflected

    @override
    def forward(
        self,
        x1: Tensor,
        x2: Tensor,
        diag: bool = False,
        last_dim_is_batch: bool = False,
        **params,
    ) -> Tensor | LinearOperator:
        return reduce(
            lambda s, t: s + t,
            (
                self.base_kernel(a, b, diag, last_dim_is_batch, **params)
                for a in (x1, self._reflect(x1))
                for b in (x2, self._reflect(x2))
            ),
        )


class DependencyGatedKernel(Kernel):
    """A kernel ignoring the affected parameters of inactive dependencies.

    Each input is assigned an activity pattern, i.e. the combination of active and
    inactive dependencies (``2 ** D`` possible patterns). The kernel combines:

    1. Fixing: The affected columns of inactive dependencies are set to
       :attr:`fill_value`, so that the kernel no longer depends on their actual
       values.
    2. Masking: Only inputs with equal patterns are correlated, all other pairs are
       zero.

    Since each input is fixed according to its own pattern, a single evaluation of
    the base kernel suffices for all patterns.

    Example:
        For a dependency ``f > 0 -> s`` and the inputs ``a = (1, 0.3)``,
        ``b = (0, 0.7)`` and ``c = (0, 0.2)``, the inputs ``b`` and ``c`` both become
        ``(0, 0)``, so their different values of ``s`` are ignored and
        ``k(b, c) = k(b, b)``. Input ``a`` has a different pattern than ``b`` and
        ``c`` and is thus uncorrelated with both.

    Fixing the columns makes the kernel independent of the values of inactive
    parameters. For stationary base kernels, which only depend on differences of
    their inputs, this is equivalent to dropping these columns. For nonstationary
    base kernels, the constant :attr:`fill_value` still enters the kernel value and
    can thus affect the correlation between inputs of the same pattern.

    The activity of a dependency is determined by matching the input columns of its
    causing parameter against known encodings.

    Note:
        Shapes and indices use the following symbols: ``n`` and ``m`` are the numbers
        of inputs in ``x1`` and ``x2``, ``c`` is the number of input columns, ``D`` is
        the number of dependencies (indexed by ``d``), and ``v`` is the number of known
        values of a causing parameter.

    Args:
        base_kernel: The kernel to be gated.
        affected_columns: The input columns of the affected parameters of each
            dependency.
        causing_columns: The input columns of the causing parameter of each
            dependency.
        encodings: The known encodings of each causing parameter, one per row.
        activities: Whether each known encoding makes its dependency active.

    Raises:
        ValueError: If the number of entries differs between the dependency inputs.
        ValueError: If the encodings of a dependency do not match its causing columns
            and activities in shape.
    """

    atol: float = 1e-6
    """The absolute tolerance for matching encodings."""

    fill_value: float = 0.0
    """The constant replacing the affected columns of inactive dependencies."""

    def __init__(
        self,
        base_kernel: Kernel,
        affected_columns: Sequence[Sequence[int]],
        causing_columns: Sequence[Sequence[int]],
        encodings: Sequence[Tensor],
        activities: Sequence[Tensor],
    ):
        lengths = {
            len(affected_columns),
            len(causing_columns),
            len(encodings),
            len(activities),
        }
        if len(lengths) != 1:
            raise ValueError(
                f"All dependency inputs of a '{self.__class__.__name__}' must contain "
                f"one entry per dependency, but got {len(affected_columns)} affected "
                f"column sets, {len(causing_columns)} causing column sets, "
                f"{len(encodings)} encoding sets and {len(activities)} activity sets."
            )
        for d, (columns, encoding, activity) in enumerate(
            zip(causing_columns, encodings, activities)
        ):
            if encoding.shape != (len(activity), len(columns)):
                raise ValueError(
                    f"The encodings of dependency {d} of a "
                    f"'{self.__class__.__name__}' must have one row per activity and "
                    f"one column per causing column, i.e. shape "
                    f"{(len(activity), len(columns))}, but have shape "
                    f"{tuple(encoding.shape)}."
                )

        super().__init__()
        self.base_kernel = base_kernel
        self.affected_columns = [list(c) for c in affected_columns]
        self.causing_columns = [list(c) for c in causing_columns]
        for d, (encoding, activity) in enumerate(zip(encodings, activities)):
            self.register_buffer(f"encodings_{d}", encoding)
            self.register_buffer(f"activities_{d}", activity)

    def _get_patterns(self, x: Tensor) -> Tensor:
        """Get the activity pattern index of each input.

        The pattern of an input is a bit vector stored as an integer: bit ``d`` is
        ``1`` if dependency ``d`` is active for the input and ``0`` otherwise. With
        ``D`` dependencies, the integers ``0`` to ``2 ** D - 1`` thus enumerate all
        combinations of active and inactive dependencies. The patterns are used in
        :meth:`forward` to only correlate inputs with identical patterns.

        Example:
            With two dependencies of which only the second one is active for an
            input, the pattern index of that input is ``0b10``.

            With three dependencies of which the first and the third are active, the
            pattern is built by setting one bit per active dependency:

            * Start: ``0b000`` (0)
            * Dependency 0 active: ``|= 1 << 0`` sets bit 0, giving ``0b001`` (1)
            * Dependency 1 inactive: ``|= 0 << 1`` changes nothing: ``0b001`` (1)
            * Dependency 2 active: ``|= 1 << 2`` sets bit 2, giving ``0b101`` (5)

        Args:
            x: The inputs, of shape ``(..., n, c)``.

        Returns:
            The pattern index of each input, of shape ``(..., n)``.

        Raises:
            ValueError: If an input contains an unknown encoding of a causing
                parameter.
        """
        patterns = torch.zeros(x.shape[:-1], dtype=torch.long, device=x.device)
        # IMPROVE: The activity is recovered by matching the encoded causing columns,
        #   since kernels only see numerical inputs. Passing the activity pattern as an
        #   additional model input would make the matching obsolete.
        for d, columns in enumerate(self.causing_columns):
            encodings = getattr(self, f"encodings_{d}").to(x)
            # Compare each input with each of the v known values on the causing
            # columns, giving shape (..., n, v)
            matches = torch.isclose(
                x[..., None, columns], encodings, rtol=0.0, atol=self.atol
            ).all(-1)
            if not matches.any(-1).all():
                raise ValueError(
                    "The input contains a value of a causing parameter of a dependency "
                    "symmetry that does not match any of the parameter's values."
                )
            active = (matches & getattr(self, f"activities_{d}")).any(-1)
            # Set bit d if dependency d is active (``1 << d`` has only bit d set)
            patterns |= active.long() << d
        return patterns

    def _fix_inactive(self, x: Tensor, patterns: Tensor) -> Tensor:
        """Fix the affected columns of the inactive dependencies of each input.

        Example:
            For an input with pattern ``0b01`` (dependency 0 active, dependency 1
            inactive), the affected columns of dependency 1 are set to
            :attr:`fill_value`, while those of dependency 0 keep their values.

            For pattern ``0b101`` (5), bit ``d`` is read by shifting it to the last
            position and masking out all other bits:

            * ``d = 0``: ``0b101 >> 0 = 0b101``, ``& 1`` gives ``1`` (active)
            * ``d = 1``: ``0b101 >> 1 = 0b010``, ``& 1`` gives ``0`` (inactive,
              affected columns fixed)
            * ``d = 2``: ``0b101 >> 2 = 0b001``, ``& 1`` gives ``1`` (active)

        Args:
            x: The inputs, of shape ``(..., n, c)``.
            patterns: The activity pattern of each input, of shape ``(..., n)``.

        Returns:
            A copy of the inputs with the affected columns of the inactive
            dependencies of each input replaced.
        """
        x = x.clone()
        for d, columns in enumerate(self.affected_columns):
            # Read bit d: shift it to the last position, then mask out all other bits
            active = ((patterns >> d) & 1).bool()
            # Keep the values of inputs where dependency d is active, fix the others
            x[..., columns] = torch.where(
                active[..., None], x[..., columns], self.fill_value
            )
        return x

    @override
    def forward(
        self,
        x1: Tensor,
        x2: Tensor,
        diag: bool = False,
        last_dim_is_batch: bool = False,
        **params,
    ) -> Tensor | LinearOperator:
        p1, p2 = self._get_patterns(x1), self._get_patterns(x2)

        # Inputs with equal patterns get the same columns fixed, so a single kernel
        # evaluation compares all of them correctly. Pairs with different patterns
        # are compared on differently fixed inputs, but are zeroed out below.
        k = self.base_kernel(
            self._fix_inactive(x1, p1),
            self._fix_inactive(x2, p2),
            diag,
            last_dim_is_batch,
            **params,
        )

        # Keep only pairs of inputs with equal patterns, i.e. inputs with different
        # patterns are uncorrelated. Shapes: (..., n, 1) == (..., 1, m) -> (..., n, m)
        if diag:
            return k * (p1 == p2)
        return k.to_dense() * (p1[..., :, None] == p2[..., None, :])


class TiedEntries(Module):
    """A parametrization letting several entries of a parameter share one value.

    It is a :mod:`torch.nn.utils.parametrize` parametrization that can be registered
    on an existing tensor parameter of a GPyTorch module (e.g. the ``raw_lengthscale``
    of a kernel) via :func:`torch.nn.utils.parametrize.register_parametrization`.
    Afterward, the module stores and optimizes only a reduced tensor, which is
    expanded to the original shape on every access. Entries mapped to the same reduced
    entry thus always hold identical values, including during model fitting.

    BayBE uses it to share the lengthscales of permuted parameters within a joint ARD
    kernel, which is required for :class:`PermutationInvariantKernel` to yield a valid
    kernel. More generally, it can tie any per-dimension parameter whose entries should
    be learned jointly.

    Example:
        With ``index=[0, 0, 1]``, the reduced tensor ``[a, b]`` is expanded to
        ``[a, a, b]``, i.e. the first two entries are tied.

    Note:
        Registering a parametrization renames the parameter to
        ``parametrizations.<name>.original``, so that GPyTorch no longer finds
        constraints registered under the original name. They must thus be registered
        again on the parametrization.

    Args:
        index: For each entry of the expanded tensor, the entry of the reduced tensor
            holding its value.
    """

    def __init__(self, index: Sequence[int]):
        super().__init__()
        # For each entry of the expanded tensor, the entry of the reduced tensor
        self.index: Tensor
        self.register_buffer("index", torch.tensor(index))

    @override
    def forward(self, reduced: Tensor, /) -> Tensor:
        return reduced[..., self.index]

    def right_inverse(self, expanded: Tensor, /) -> Tensor:
        """Project an expanded tensor onto tied values by averaging the tied entries.

        Torch calls this method whenever a tensor of the expanded shape is written to
        the parametrized parameter, i.e. once when the parametrization is registered
        (to initialize the reduced tensor from the current parameter values) and
        afterward on every assignment (e.g. when BoTorch samples initial values from
        the hyperparameter priors before retrying a failed fit).

        Since tied entries can only hold one common value, differing values are
        replaced by their mean, which is the closest representable tensor in the
        least-squares sense and treats all tied entries alike. If the tied entries are
        equal (e.g. for BayBE's default initialization), nothing is lost. Otherwise,
        only the starting point of the model fitting is affected, since the common
        value is learned during fitting.

        Example:
            With ``index=[0, 0, 1]``, the expanded tensor ``[1.0, 3.0, 5.0]`` is
            reduced to ``[2.0, 5.0]``, which expands to ``[2.0, 2.0, 5.0]``.

        Args:
            expanded: The tensor of the expanded shape.

        Returns:
            The reduced tensor.
        """
        return torch.stack(
            [
                expanded[..., self.index == j].mean(-1)
                for j in range(int(self.index.max()) + 1)
            ],
            -1,
        )
