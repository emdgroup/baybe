"""Hypothesis strategies for surrogates."""

import hypothesis.strategies as st

from baybe.surrogates.gaussian_process._symmetry import MAX_PERMUTATION_GROUP_SIZE
from baybe.surrogates.gaussian_process.components.fit_criterion import FitCriterion
from baybe.surrogates.gaussian_process.components.likelihood import (
    LazyGaussianLikelihoodFactory,
)
from baybe.surrogates.gaussian_process.components.mean import LazyConstantMeanFactory
from baybe.surrogates.gaussian_process.core import GaussianProcessSurrogate
from baybe.surrogates.gaussian_process.presets.baybe import (
    BayBEFitCriterionFactory,
    BayBELikelihoodFactory,
    BayBEMeanFactory,
)
from baybe.surrogates.gaussian_process.presets.chen import (
    ChenLikelihoodFactory,
    ChenMeanFactory,
)
from baybe.surrogates.gaussian_process.presets.edbo import (
    EDBOLikelihoodFactory,
    EDBOMeanFactory,
)
from baybe.surrogates.gaussian_process.presets.edbo_smoothed import (
    SmoothedEDBOMeanFactory,
)
from baybe.surrogates.linear import BayesianLinearSurrogate
from baybe.surrogates.multi_step import MultiStepNode, MultiStepSurrogate
from baybe.surrogates.ngboost import NGBoostSurrogate
from baybe.surrogates.random_forest import RandomForestSurrogate
from baybe.symmetries import DependencySymmetry, MirrorSymmetry, PermutationSymmetry
from baybe.symmetries.base import Symmetry
from tests.hypothesis_strategies.basic import finite_floats
from tests.hypothesis_strategies.conditions import (
    sub_selection_conditions,
    threshold_conditions,
)
from tests.hypothesis_strategies.kernels import kernels
from tests.hypothesis_strategies.parameters import parameter_names

_MEAN_FACTORIES = [
    LazyConstantMeanFactory,
    BayBEMeanFactory,
    ChenMeanFactory,
    EDBOMeanFactory,
    SmoothedEDBOMeanFactory,
]

_LIKELIHOOD_FACTORIES = [
    LazyGaussianLikelihoodFactory,
    BayBELikelihoodFactory,
    ChenLikelihoodFactory,
    EDBOLikelihoodFactory,
]


@st.composite
def gaussian_process_symmetries(draw: st.DrawFn) -> list[Symmetry]:
    """Generate symmetries that can jointly be enforced via kernel construction.

    At most one symmetry of each type is drawn, each on its own parameters, so that no
    parameter is controlled by several symmetries.
    """
    group_size = draw(st.integers(2, MAX_PERMUTATION_GROUP_SIZE))
    n_groups = draw(st.integers(1, 2))
    n_affected = draw(st.integers(1, 2))
    n_perm = group_size * n_groups
    names = draw(st.lists(st.text(min_size=1), unique=True, min_size=n_perm + 4))
    mirror_name, causing_name, *affected_names = names[n_perm : n_perm + 2 + n_affected]

    candidates: list[Symmetry] = [
        PermutationSymmetry(
            [names[i : i + group_size] for i in range(0, n_perm, group_size)]
        ),
        MirrorSymmetry(mirror_name, mirror_point=draw(finite_floats())),
        DependencySymmetry(
            causing_name,
            draw(st.one_of(threshold_conditions(), sub_selection_conditions())),
            affected_names,
        ),
    ]
    return [s for s in candidates if draw(st.booleans())]


def gaussian_process_surrogates():
    """A strategy generating GP surrogate instances with varying factory configurations.

    Each factory field is independently either ``None`` (defer to the BayBE default at
    fit time) or an explicit serializable value, covering all partial configurations.
    """
    return st.builds(
        GaussianProcessSurrogate,
        kernel_or_factory=st.one_of(st.none(), kernels()),
        mean_or_factory=st.one_of(
            st.none(),
            st.sampled_from([cls() for cls in _MEAN_FACTORIES]),
        ),
        likelihood_or_factory=st.one_of(
            st.none(),
            st.sampled_from([cls() for cls in _LIKELIHOOD_FACTORIES]),
        ),
        fit_criterion_or_factory=st.one_of(
            st.none(),
            st.sampled_from(FitCriterion),
            st.builds(BayBEFitCriterionFactory),
        ),
        symmetries=gaussian_process_symmetries(),
    )


def multi_step_node_surrogates():
    """Generate surrogates that support multi-step nodes."""
    return st.one_of(
        st.builds(GaussianProcessSurrogate),
        st.builds(
            RandomForestSurrogate,
            model_params=st.fixed_dictionaries(
                {
                    "n_estimators": st.integers(1, 100),
                    "max_depth": st.integers(1, 20),
                }
            ),
        ),
        st.builds(
            NGBoostSurrogate,
            model_params=st.fixed_dictionaries(
                {
                    "n_estimators": st.integers(1, 100),
                    "learning_rate": st.floats(0.01, 1.0),
                }
            ),
        ),
        st.builds(BayesianLinearSurrogate),
    )


def multi_step_nodes(
    *,
    output: str | None = None,
    parameters: tuple[str, ...] = (),
    parent_outputs: tuple[str, ...] = (),
):
    """Generate serializable multi-step node configurations."""

    @st.composite
    def strategy(draw: st.DrawFn) -> MultiStepNode:
        if output is None:
            output_name, parameter, parent_output = draw(
                st.lists(parameter_names, min_size=3, max_size=3, unique=True)
            )
            node_parameters, node_parents = (parameter,), (parent_output,)
        else:
            output_name, node_parameters, node_parents = (
                output,
                parameters,
                parent_outputs,
            )
        return MultiStepNode(
            output_name,
            draw(multi_step_node_surrogates()),
            parameters=node_parameters,
            parent_outputs=node_parents,
        )

    return strategy()


@st.composite
def multi_step_surrogates(draw: st.DrawFn) -> MultiStepSurrogate:
    """Generate directed acyclic graphs with two to five nodes."""
    parameter, *outputs = draw(
        st.lists(parameter_names, min_size=3, max_size=6, unique=True)
    )
    nodes = []
    for index, output in enumerate(outputs):
        parents = (
            draw(st.lists(st.sampled_from(outputs[:index]), unique=True))
            if index
            else []
        )
        parameters = (parameter,) if not parents or draw(st.booleans()) else ()
        nodes.append(
            draw(
                multi_step_nodes(
                    output=output, parameters=parameters, parent_outputs=tuple(parents)
                )
            )
        )
    return MultiStepSurrogate(draw(st.permutations(nodes)))
