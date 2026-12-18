"""Tests for symmetry-invariant Gaussian process kernels."""

import gpytorch
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import pytest
import torch
from botorch.optim.utils import get_parameters_and_bounds
from pytest import param

from baybe.constraints import SubSelectionCondition, ThresholdCondition
from baybe.exceptions import IncompatibleSearchSpaceError
from baybe.kernels import RBFKernel
from baybe.parameters import (
    CategoricalParameter,
    CustomDiscreteParameter,
    NumericalContinuousParameter,
    NumericalDiscreteParameter,
    TaskParameter,
)
from baybe.searchspace import SearchSpace
from baybe.surrogates import GaussianProcessSurrogate
from baybe.surrogates.gaussian_process._override import iter_gpytorch_kernel_tree
from baybe.surrogates.gaussian_process._symmetry import make_symmetric_kernel
from baybe.surrogates.gaussian_process._symmetry.kernel import _make_dependency_gate
from baybe.surrogates.gaussian_process.components._gpytorch import (
    DependencyGatedKernel,
    PermutationInvariantKernel,
    SelectionGate,
    ThresholdGate,
)
from baybe.surrogates.gaussian_process.core import _ModelContext
from baybe.symmetries import DependencySymmetry, MirrorSymmetry, PermutationSymmetry
from baybe.targets import NumericalTarget
from baybe.utils.dataframe import create_fake_input, to_tensor

_PARAMETERS = {
    p.name: p
    for p in [
        NumericalDiscreteParameter("x1", (0, 1, 2, 3)),
        NumericalDiscreteParameter("x2", (0, 1, 2, 3)),
        NumericalDiscreteParameter("o1", (0, 1, 2, 3), override_kernel=RBFKernel()),
        NumericalDiscreteParameter("o2", (0, 1, 2, 3), override_kernel=RBFKernel()),
        CategoricalParameter("s1", ("a", "b", "c")),
        CategoricalParameter("s2", ("a", "b", "c")),
        NumericalDiscreteParameter("f1", (0, 50, 100)),
        NumericalDiscreteParameter("f2", (0, 50, 100)),
        NumericalContinuousParameter("m", (0, 1)),
        CategoricalParameter("c", ("off1", "off2", "on")),
        NumericalDiscreteParameter("y", (0, 5, 10)),
        NumericalContinuousParameter("yc", (0, 10)),
        NumericalContinuousParameter("z", (0, 1)),
        TaskParameter("task", ("A", "B")),
        CustomDiscreteParameter(
            "custom",
            pd.DataFrame(
                {"custom": list("ABC"), "a": [0.0, 0.0, 1.0], "b": [0.0, 1.0, 1.0]}
            ),
            decorrelate=0.5,  # drops column "b", so that "A" and "B" become identical
        ),
    ]
}

_PERMUTATION = PermutationSymmetry([["x1", "x2"]])
_MIRROR = MirrorSymmetry("m", mirror_point=0.3)
_DEPENDENCY = DependencySymmetry(
    "c", SubSelectionCondition(["on"]), ["y", "yc"], n_discretization_points=3
)

_MIXTURE = [
    PermutationSymmetry([["s1", "s2"], ["f1", "f2"]]),
    DependencySymmetry("f1", ThresholdCondition(0.0, ">"), ["s1"]),
    DependencySymmetry("f2", ThresholdCondition(0.0, ">"), ["s2"]),
]

_CASES = [
    param(["x1", "x2", "z"], [_PERMUTATION], id="perm_joint_kernel"),
    param(
        ["s1", "s2", "f1", "f2", "z"],
        [PermutationSymmetry([["s1", "s2"], ["f1", "f2"]])],
        id="perm_lockstep_onehot",
    ),
    param(
        ["o1", "o2", "z"], [PermutationSymmetry([["o1", "o2"]])], id="perm_overrides"
    ),
    param(["m", "z"], [_MIRROR], id="mirror"),
    param(["c", "y", "yc", "z"], [_DEPENDENCY], id="dependency"),
    param(
        ["x1", "x2", "m", "c", "y", "yc", "z"],
        [_PERMUTATION, _MIRROR, _DEPENDENCY],
        id="combined",
    ),
    param(["s1", "s2", "f1", "f2", "z"], _MIXTURE, id="mixture"),
]


def _make_kernels(searchspace, symmetries):
    """Make the symmetric kernel, its unsymmetrized counterpart and the transform."""
    context = _ModelContext(
        searchspace, NumericalTarget("t").to_objective(), nw.from_native(pd.DataFrame())
    )
    gp = GaussianProcessSurrogate()
    transform = gp._make_input_transform(context)
    kernel = make_symmetric_kernel(
        gp._resolve_kernel(context), symmetries, searchspace, transform
    )
    return kernel, gp._resolve_kernel(context), transform


def _randomize(kernel):
    """Assign random hyperparameters, preserving shared ones."""
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in kernel.parameters():
            p.copy_(0.5 + torch.rand(p.shape, generator=generator, dtype=p.dtype))
    return kernel


def _make_candidates(searchspace, symmetries, n_rows):
    """Make random candidates together with their symmetry-equivalent counterparts.

    The counterparts are created via data augmentation, which keeps the index of the
    original row, so that all rows sharing an index are equivalent.
    """
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            p.name: rng.choice(p.values, n_rows)
            if p.is_discrete
            else rng.uniform(*p.bounds.to_tuple(), n_rows)
            for p in searchspace.parameters
        }
    )
    for symmetry in symmetries:
        df = symmetry.augment_measurements(df, searchspace)
    return df


def _make_inputs(searchspace, symmetries, transform, n_rows):
    """Make normalized kernel inputs and the equivalence groups they belong to."""
    df = _make_candidates(searchspace, symmetries, n_rows)
    comp = torch.tensor(searchspace.transform(df).to_numpy(), dtype=torch.float64)
    return df.index.to_numpy(), transform.transform(comp)


def _is_invariant(K, groups):
    """Check if the kernel rows of all equivalent inputs are identical."""
    return all(
        torch.allclose(K[..., groups == g, :], K[..., [np.argmax(groups == g)], :])
        for g in np.unique(groups)
    )


@pytest.mark.parametrize(("parameter_names", "symmetries"), _CASES)
def test_symmetric_kernel_properties(parameter_names, symmetries):
    """Symmetric kernels are valid and invariant, unlike unsymmetrized kernels."""
    searchspace = SearchSpace.from_product([_PARAMETERS[n] for n in parameter_names])
    kernel, base, transform = _make_kernels(searchspace, symmetries)
    kernel, base = _randomize(kernel), _randomize(base)
    groups, x = _make_inputs(searchspace, symmetries, transform, n_rows=4)
    _, reference = _make_inputs(searchspace, [], transform, n_rows=3)

    # Batched inputs to also cover batch shapes
    x, reference = torch.stack([x, x]), torch.stack([reference, reference.flip(0)])
    with torch.no_grad():
        K = kernel(x, x).to_dense()
        assert _is_invariant(kernel(x, reference).to_dense(), groups)
        assert not _is_invariant(base(x, reference).to_dense(), groups)
        assert torch.allclose(K, K.transpose(-1, -2))
        assert torch.linalg.eigvalsh(K).min() >= -1e-8 * K.abs().max()
        assert torch.allclose(kernel(x, x, diag=True), K.diagonal(dim1=-2, dim2=-1))


@pytest.mark.parametrize(
    ("parameter_names", "symmetry", "index"),
    [
        param(["x1", "x2"], _PERMUTATION, [0, 0], id="numerical"),
        param(
            ["s1", "s2", "f1", "f2"],
            PermutationSymmetry([["s1", "s2"], ["f1", "f2"]]),
            # Columns: f1, f2, s1_a, s1_b, s1_c, s2_a, s2_b, s2_c
            [0, 0, 1, 2, 3, 1, 2, 3],
            id="lockstep_onehot",
        ),
    ],
)
def test_tied_hyperparameters(parameter_names, symmetry, index):
    """Lengthscales of exchanged columns are tied and keep their bounds."""
    searchspace = SearchSpace.from_product([_PARAMETERS[n] for n in parameter_names])
    kernel, _, _ = _make_kernels(searchspace, [symmetry])
    tying = kernel.base_kernel.parametrizations.raw_lengthscale[0]
    assert tying.index.tolist() == index
    _, bounds = get_parameters_and_bounds(kernel)
    assert bounds["base_kernel.parametrizations.raw_lengthscale.original"][0] > 0


def test_symmetric_kernel_structure():
    """Symmetries wrap the resolved kernel, keeping overrides and sharing parameters."""
    parameters = [
        NumericalDiscreteParameter("o1", (0, 1, 2), override_kernel=RBFKernel()),
        NumericalDiscreteParameter("o2", (0, 1, 2), override_kernel=RBFKernel()),
        NumericalContinuousParameter("x", (0, 1)),
        CategoricalParameter("s", ("on", "off")),
        NumericalDiscreteParameter("y", (0, 1, 2)),
    ]
    symmetries = [
        PermutationSymmetry([["o1", "o2"]]),
        DependencySymmetry("s", SubSelectionCondition(["on"]), ["y"]),
    ]
    searchspace = SearchSpace.from_product(parameters)
    context = _ModelContext(
        searchspace, NumericalTarget("t").to_objective(), nw.from_native(pd.DataFrame())
    )
    kernel = GaussianProcessSurrogate(symmetries=symmetries)._resolve_kernel(context)

    assert isinstance(kernel, PermutationInvariantKernel)
    assert isinstance(gated := kernel.base_kernel, DependencyGatedKernel)
    assert gated.affected_columns == [
        list(searchspace.get_comp_rep_parameter_indices("y"))
    ]
    n_columns = len(searchspace.comp_rep_columns)
    o1, o2 = (
        k
        for k, _ in iter_gpytorch_kernel_tree(gated.base_kernel, n_columns)
        if isinstance(k, gpytorch.kernels.RBFKernel)
    )
    assert o1.raw_lengthscale is o2.raw_lengthscale


@pytest.mark.parametrize(
    ("causing", "condition", "error", "match"),
    [
        param(
            "custom",
            SubSelectionCondition(["A"]),
            IncompatibleSearchSpaceError,
            "identical computational representations",
            id="ambiguous_encoding",
        ),
    ],
)
def test_dependency_activity_must_be_identifiable(causing, condition, error, match):
    """The activity of a dependency must be determinable from the model inputs."""
    searchspace = SearchSpace.from_product([_PARAMETERS[n] for n in [causing, "y"]])
    symmetry = DependencySymmetry(causing, condition, ["y"])
    x = torch.full((2, len(searchspace.comp_rep_columns)), 0.5, dtype=torch.float64)
    with pytest.raises(error, match=match):
        kernel, _, _ = _make_kernels(searchspace, [symmetry])
        kernel(x, x).to_dense()


# Selection gate for the condition "f is 1", where f is encoded as 0 or 1
_SELECTION_GATE = SelectionGate([0], torch.tensor([[1.0]]))


@pytest.mark.parametrize(
    ("make", "match"),
    [
        param(
            lambda: DependencyGatedKernel(
                gpytorch.kernels.RBFKernel(), [[1], [2]], [_SELECTION_GATE]
            ),
            "one gate per dependency",
            id="lengths",
        ),
        param(
            lambda: SelectionGate([0, 1], torch.tensor([[1.0]])),
            "one column per causing column",
            id="columns",
        ),
    ],
)
def test_dependency_gated_kernel_inputs(make, match):
    """Inconsistent dependency inputs are rejected at construction."""
    with pytest.raises(ValueError, match=match):
        make()


@pytest.mark.parametrize(
    "gate",
    [
        param(_SELECTION_GATE, id="selection"),  # condition "f is 1"
        param(ThresholdGate(0, ">", 0.5, 0.0), id="threshold"),  # condition "f > 0.5"
    ],
)
def test_dependency_gated_kernel_matrix(gate):
    """Inputs with different activity patterns are uncorrelated."""
    # Dependency "f active -> s matters", where f is 0 (inactive) or 1 (active)
    kernel = DependencyGatedKernel(
        gpytorch.kernels.RBFKernel(), affected_columns=[[1]], gates=[gate]
    )

    # Columns (f, s)
    a = [1.0, 0.3]  # active
    b = [0.0, 0.7]  # inactive
    c = [0.0, 0.2]  # inactive, differs from b only in the ignored s
    d = [1.0, 0.6]  # active
    K = kernel(torch.tensor([a, b, c, d])).to_dense().detach()

    active = torch.tensor([True, False, False, True])
    same_pattern = active[:, None] == active[None, :]
    assert (K[~same_pattern] == 0).all()  # different patterns: uncorrelated
    assert (K[same_pattern] > 0).all()  # equal patterns: correlated
    assert torch.equal(K[1], K[2])  # b and c are indistinguishable


@pytest.mark.parametrize(
    "condition",
    [
        param(ThresholdCondition(25, ">="), id="boundary"),
        param(ThresholdCondition(25, "==", tolerance=2), id="tolerance"),
    ],
)
def test_threshold_gate_matches_condition(condition):
    """Threshold gates agree with the condition on raw values, on and off the grid."""
    searchspace = SearchSpace.from_product(
        [
            NumericalDiscreteParameter("f", (0, 25, 50)),
            NumericalDiscreteParameter("y", (0, 1)),
        ]
    )
    symmetry = DependencySymmetry("f", condition, ["y"])
    context = _ModelContext(
        searchspace, NumericalTarget("t").to_objective(), nw.from_native(pd.DataFrame())
    )
    transform = GaussianProcessSurrogate()._make_input_transform(context)
    _, gate = _make_dependency_gate(symmetry, searchspace, transform)

    # Values on and off the grid, incl. the threshold and the tolerance band
    f = pd.Series([0.0, 20, 24, 25, 26, 28, 50])
    x = transform(to_tensor(searchspace.transform(pd.DataFrame({"f": f, "y": 0}))))
    assert gate(x).tolist() == condition.evaluate(f).tolist()


@pytest.mark.parametrize(
    ("parameter_names", "symmetries"),
    [
        *(
            c
            for c in _CASES
            if c.id in ("perm_lockstep_onehot", "mirror", "dependency", "mixture")
        ),
        param(
            ["o1", "o2", "m", "c", "y", "task", "z"],
            [
                PermutationSymmetry([["o1", "o2"]]),
                _MIRROR,
                DependencySymmetry("c", SubSelectionCondition(["on"]), ["y"]),
            ],
            id="combined_multitask",
        ),
    ],
)
def test_posterior_invariance(monkeypatch, parameter_names, symmetries):
    """Posteriors of a Gaussian process with symmetries are invariant under them."""
    # Invariance holds for any hyperparameters, so their optimization can be skipped
    monkeypatch.setattr("botorch.fit.fit_gpytorch_mll", lambda mll: None)
    searchspace = SearchSpace.from_product([_PARAMETERS[n] for n in parameter_names])
    target = NumericalTarget("t")
    measurements = create_fake_input(searchspace.parameters, [target], n_rows=6)
    surrogate = GaussianProcessSurrogate(symmetries=symmetries)
    surrogate.fit(searchspace, target.to_objective(), measurements)

    candidates = _make_candidates(searchspace, symmetries, n_rows=3)
    stats = surrogate.posterior_stats(candidates)
    spread = stats.groupby(candidates.index.to_numpy()).agg(np.ptp)
    assert (spread.to_numpy() < 1e-6).all()
