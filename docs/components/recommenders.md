# Recommenders

## General Information

Recommenders are an essential part of BayBE that effectively explore the search space
and provide recommendations for the next experiment or batch of experiments.
Available recommenders can be partitioned into the following subclasses.

## Pure Recommenders

Pure recommenders simply take on the task to recommend measurements. They each contain
the inner logic to do so via different algorithms and approaches.
While some pure recommenders are versatile and work across different types of search
spaces, other are specifically designed for discrete or continuous spaces. The
compatibility is indicated via the corresponding `compatibility` class variable.

### Bayesian Recommenders

The Bayesian recommenders in BayBE are built on the foundation of the
[`BayesianRecommender`](baybe.recommenders.pure.bayesian.base.BayesianRecommender)
class, offering an array of possibilities with internal surrogate models and support
for various acquisition functions.

* The **[`BotorchRecommender`](baybe.recommenders.pure.bayesian.botorch.core.BotorchRecommender)**
  is a powerful recommender based on BoTorch's optimization engine that can be applied
  to all kinds of search spaces. In continuous spaces, its `sequential_continuous` flag
  allows to choose between greedy sequential optimization and batch optimization as the
  underlying point generation mode. In discrete/hybrid spaces, sequential greedy
  selection is the only available mode and is thus activated automatically.
  
  Note that the recommender performs a brute-force search when applied to hybrid search
  spaces, as it does gradient-based optimization in the continuous part of the space
  while exhaustively evaluating configurations of the discrete subspace. You can customize this
  behavior to only sample a certain percentage of the discrete subspace via the
  {attr}`~baybe.recommenders.pure.bayesian.botorch.core.BotorchRecommender.sampling_percentage`
  argument and to choose different sampling algorithms via the
  {attr}`~baybe.recommenders.pure.bayesian.botorch.core.BotorchRecommender.hybrid_sampler`
  argument.

  The gradient-based optimization part can also further be controlled by the
  {attr}`~baybe.recommenders.pure.bayesian.botorch.core.BotorchRecommender.n_restarts` and
  {attr}`~baybe.recommenders.pure.bayesian.botorch.core.BotorchRecommender.n_raw_samples`
  arguments. For details, please refer
  to [BotorchRecommender](baybe.recommenders.pure.bayesian.botorch.core.BotorchRecommender).
 
* The **[`NaiveHybridSpaceRecommender`](baybe.recommenders.naive.NaiveHybridSpaceRecommender)**
  can be applied to all search spaces, but is intended to be used in hybrid spaces.
  This recommender combines individual recommenders for the continuous and the discrete
  subspaces. It independently optimizes each subspace and consolidates the best results
  to generate a candidate for the original hybrid space. 

(recommender_data_augmentation)=
#### Data Augmentation

In certain situations like [mixture modeling](/examples/Mixtures/slot_based),
symmetries are present. Data augmentation is a model-agnostic way of enabling the
surrogate model to learn such symmetries effectively, which might result in a better
performance, similar as e.g. for image classification models. BayBE automatically
performs data augmentation when symmetries are assigned to the
{attr}`~baybe.recommenders.pure.bayesian.base.BayesianRecommender.symmetries`
attribute of the recommender. This means you can add a data point in any acceptable
representation and BayBE will train the model on this point plus augmented points that
can be generated from it. To see the effect in practice, refer to
[this example](/examples/Symmetries/permutation).

### Clustering Recommenders

BayBE offers a set of recommenders leveraging techniques to facilitate point selection
via clustering:
* **[`PAMClusteringRecommender`](baybe.recommenders.pure.nonpredictive.clustering.PAMClusteringRecommender):**
  This recommender utilizes partitioning around medoids.
* **[`KMeansClusteringRecommender`](baybe.recommenders.pure.nonpredictive.clustering.KMeansClusteringRecommender):**
  This recommender implements k-means clustering.
* **[`GaussianMixtureClusteringRecommender`](baybe.recommenders.pure.nonpredictive.clustering.GaussianMixtureClusteringRecommender):**
  This recommender leverages Gaussian Mixture Models for clustering.

### Sampling Recommenders

BayBE provides two recommenders that recommend by sampling form the search space:
* **[`RandomRecommender`](baybe.recommenders.pure.nonpredictive.sampling.RandomRecommender):**
  This recommender offers random recommendations for all types of search spaces.
  It is extensively used in backtesting examples, providing a valuable comparison.
  For detailed usage examples, refer to the list
  [here](./../../examples/Backtesting/Backtesting).
* **[`FPSRecommender`](baybe.recommenders.pure.nonpredictive.sampling.FPSRecommender):**
  This recommender is only applicable for discrete search spaces, and recommends points
  based on farthest point sampling. A practical application showcasing the usage of
  this recommender can be found
  [here](./../../examples/Custom_Surrogates/surrogate_params).

(llm_recommender)=
### LLM Recommender

The {class}`~baybe.recommenders.pure.llm.llm.LLMRecommender` asks a large language
model (LLM) for recommendations, adding knowledge a surrogate model cannot encode.
It is not Bayesian: no surrogate model, no uncertainty estimate.

The recommender is available via the ``llm`` extra and sends requests through
[LiteLLM](https://docs.litellm.ai). The
{attr}`~baybe.recommenders.pure.llm.llm.LLMRecommender.model` is a provider-prefixed
identifier (see the [provider list](https://docs.litellm.ai/docs/providers)).
Credentials are best provided via the environment variables LiteLLM expects (e.g.
``OPENAI_API_KEY``). Additional arguments such as ``temperature`` go into the
{attr}`~baybe.recommenders.pure.llm.llm.LLMRecommender.litellm_args`. The keys
``model``, ``messages`` and ``stream`` are rejected.

```{admonition} LiteLLM Arguments Are Serialized
:class: warning
Every entry in
{attr}`~baybe.recommenders.pure.llm.llm.LLMRecommender.litellm_args` is included in
the serialized recommender and can be read back in plain text from the resulting JSON
or dictionary. In particular, **do not put API keys, tokens, passwords, or other
credentials in `litellm_args`** — provide them through the provider's environment
variables instead. Key names that look credential-like trigger an
{class}`~baybe.llm.exceptions.LLMSensitiveArgumentWarning`, but this is only a
best-effort warning; it does not remove or mask the values.
```

```python
from baybe.recommenders import LLMRecommender

recommender = LLMRecommender(
    model="openai/gpt-4o-mini",
    experiment_description="Suzuki coupling of an aryl bromide in a batch reactor.",
    litellm_args={"temperature": 0.2},
)
```

Use the {attr}`~baybe.recommenders.pure.llm.llm.LLMRecommender.experiment_description`
and the {ref}`metadata <parameter_metadata>` of parameters, targets and the objective
to guide the model.

```{admonition} Data Privacy
:class: warning
Recommendation requests send the experiment description, the optimization problem
and the available measurements to the configured provider. Check that this complies
with your data-handling policies.
```

If a response cannot be turned into valid recommendations, one recovery attempt is
made with a corrective prompt; if that fails too,
{class}`~baybe.llm.exceptions.LLMRecoveryFailedError` is raised. Call errors are not
retried: {class}`~baybe.llm.exceptions.LLMAuthenticationError` if the provider rejects
authentication, {class}`~baybe.llm.exceptions.LLMCallError` otherwise.

```{admonition} Limitations
:class: warning
The LLM prompt can only describe discrete search spaces that are Cartesian products
with constraint-based filters, such as those created by
{meth}`~baybe.searchspace.core.SearchSpace.from_product`. Explicit candidate tables
(created by {meth}`~baybe.searchspace.discrete.SubspaceDiscrete.from_dataframe` or
{meth}`~baybe.searchspace.discrete.SubspaceDiscrete.from_simplex`) and spaces filtered
with Narwhals expressions or dataframe filters are not supported and raise an
{class}`~baybe.exceptions.IncompatibilityError`. Components whose behavior is defined
by arbitrary Python callables cannot be described either. Constraints on continuous
parameters cannot be validated.
```

## Meta Recommenders

In analogy to meta studies, meta recommenders are wrappers that operate on a sequence
of pure recommenders and determine when to switch between them according to different
logics. BayBE offers three distinct kinds of meta recommenders.

* The
  [`TwoPhaseMetaRecommender`](baybe.recommenders.meta.sequential.TwoPhaseMetaRecommender)
  employs two distinct recommenders and switches between them at a certain specified
  point, controlled by the `switch_after` attribute. This is useful e.g. if you want a
  different recommender for the initial recommendation when there is no data yet
  available. This simple example would recommend randomly for the first batch and switch
  to a Bayesian recommender as soon as measurements have been ingested:
```python
from baybe.recommenders import (
    BotorchRecommender,
    TwoPhaseMetaRecommender,
    RandomRecommender,
)

recommender = TwoPhaseMetaRecommender(
    initial_recommender=RandomRecommender(), recommender=BotorchRecommender()
)
```

  For a cold start with the LLM, use
  {meth}`~baybe.recommenders.meta.sequential.TwoPhaseMetaRecommender.with_llm_initial_recommender`:
  the LLM proposes the first experiments, and the meta recommender switches to
  ``recommender`` (default:
  {class}`~baybe.recommenders.pure.bayesian.botorch.core.BotorchRecommender`) once
  {attr}`~baybe.recommenders.meta.sequential.TwoPhaseMetaRecommender.switch_after`
  measurements are available.

```python
from baybe.recommenders import TwoPhaseMetaRecommender

recommender = TwoPhaseMetaRecommender.with_llm_initial_recommender(
    model="openai/gpt-4o-mini",
    experiment_description="Suzuki coupling of an aryl bromide in a batch reactor.",
    switch_after=10,
)
```

* The **[`SequentialMetaRecommender`](baybe.recommenders.meta.sequential.SequentialMetaRecommender)**
  introduces a simple yet versatile approach by utilizing a predefined list of
  recommenders. By specifying the desired behavior using the `mode` attribute, it is
  possible to flexibly determine the meta recommender's response when it exhausts the 
  available recommenders. The possible choices are to either raise an error, re-use the
  last recommender or re-start at the beginning of the sequence.

  To alternate between the LLM and another recommender whenever new measurements
  arrive, use
  {meth}`~baybe.recommenders.meta.sequential.SequentialMetaRecommender.with_alternating_llm_recommender`:

```python
from baybe.recommenders import SequentialMetaRecommender

recommender = SequentialMetaRecommender.with_alternating_llm_recommender(
    model="openai/gpt-4o-mini",
    experiment_description="Suzuki coupling of an aryl bromide in a batch reactor.",
)
```

* Similar to the `SequentialMetaRecommender`, the
  **[`StreamingSequentialMetaRecommender`](baybe.recommenders.meta.sequential.StreamingSequentialMetaRecommender)**
  enables the utilization of *arbitrary* iterables to select recommender.

  ```{warning}
  Due to the arbitrary nature of iterables that can be used, (de-)serializability cannot
  be guaranteed. As a consequence, using a `StreamingSequentialMetaRecommender` results
  in an error if you attempt to serialize the corresponding object or higher-level
  objects containing it.
  ```
