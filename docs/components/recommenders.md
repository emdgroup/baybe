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

### TFPR Recommender

The **[`TFPRRecommender`](baybe.recommenders.pure.tfpr.TFPRRecommender)** is a fast
alternative to hypervolume-based Bayesian optimization of a
{class}`~baybe.objectives.pareto.ParetoObjective` in **discrete** search spaces.
Instead of optimizing an acquisition function, it ranks the entire candidate set with
Top-Fraction Pareto Ranking (TFPR), based on the posterior means and standard
deviations of its surrogate model. This makes it particularly suitable when many
targets or a large measured Pareto front make hypervolume-based acquisition expensive.

TFPR's dominance and fitness approach builds on Pareto-optimal embedded modeling
(POEM) {cite:p}`Brereton2020`. Its top-fraction cutoff is a later heuristic and is not
part of the published POEM method.

TFPR compares target values through pairwise dominance rather than combining
differently scaled values into a single weighted sum. The ranking is configured via:
* {attr}`~baybe.recommenders.pure.tfpr.TFPRRecommender.optimism_lambda`: A multiple of
  the posterior standard deviation that is added in each target's favorable direction,
  one standard deviation by default. This corresponds to an
  {class}`~baybe.acquisition.acqfs.UpperConfidenceBound` with `beta` equal to the
  squared multiplier.
* {attr}`~baybe.recommenders.pure.tfpr.TFPRRecommender.top_fraction`: The fraction of
  per-target top candidates considered in the ranking. When omitted, it is determined
  from the number of candidates: up to 5000 candidates, all are compared, and beyond
  that the top 5000 candidates per target or the top 20 %, whichever is more.
* {attr}`~baybe.recommenders.pure.tfpr.TFPRRecommender.dominance_threshold`: The share
  of the targets a candidate must secure in a pairwise comparison to dominate the other
  candidate, where won targets count fully and tied targets count half. The default of
  `0.5` corresponds to a majority. Higher values make dominance stricter, with values
  close to `1` requiring a candidate to win (nearly) all targets.

```python
from baybe.recommenders import FPSRecommender, TFPRRecommender, TwoPhaseMetaRecommender

recommender = TwoPhaseMetaRecommender(
    initial_recommender=FPSRecommender(),
    recommender=TFPRRecommender(),
)
```

```{admonition} Balancing Exploitation and Exploration
:class: tip
One idea is to cycle through differently configured recommenders using a
{class}`~baybe.recommenders.meta.sequential.SequentialMetaRecommender` with
`mode="cyclic"`, for example alternating between `TFPRRecommender`s with
`optimism_lambda=0` and `optimism_lambda=1` and occasionally inserting a
{class}`~baybe.recommenders.pure.nonpredictive.sampling.RandomRecommender`.
```

```{admonition} Limitations
:class: important
* Only {class}`~baybe.objectives.pareto.ParetoObjective`s whose targets have no
  transformations are supported.
* The search space must be discrete and must not contain subset-generating constraints.
* Pending experiments cannot be passed to the recommender directly. When used via a
  {class}`~baybe.campaign.Campaign`, they are excluded from the candidate set instead
  (see [asynchronous workflows](PENDING_EXPERIMENTS)).
* Pairwise comparisons are limited by
  {attr}`~baybe.recommenders.pure.tfpr.TFPRRecommender.top_fraction` but their cost
  remains quadratic in the retained per-target sets, so extremely large candidate sets
  can require a smaller explicit fraction.
```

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

* The **[`SequentialMetaRecommender`](baybe.recommenders.meta.sequential.SequentialMetaRecommender)**
  introduces a simple yet versatile approach by utilizing a predefined list of
  recommenders. By specifying the desired behavior using the `mode` attribute, it is
  possible to flexibly determine the meta recommender's response when it exhausts the 
  available recommenders. The possible choices are to either raise an error, re-use the
  last recommender or re-start at the beginning of the sequence.

* Similar to the `SequentialMetaRecommender`, the
  **[`StreamingSequentialMetaRecommender`](baybe.recommenders.meta.sequential.StreamingSequentialMetaRecommender)**
  enables the utilization of *arbitrary* iterables to select recommender.

  ```{warning}
  Due to the arbitrary nature of iterables that can be used, (de-)serializability cannot
  be guaranteed. As a consequence, using a `StreamingSequentialMetaRecommender` results
  in an error if you attempt to serialize the corresponding object or higher-level
  objects containing it.
  ```