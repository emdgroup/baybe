# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Breaking Changes
- `CustomDiscreteParameter.data` now contains labels in a column named after the
  parameter instead of a pandas index
- `look_up_targets`, `add_fake_measurements`, `add_parameter_noise` and
  `add_noise_to_perturb_degenerate_rows` now return new dataframes instead of modifying
  their inputs in place
- Discrete constraints now enforce stricter dtype validation, rejecting non-numeric
  dtypes in numerical constraints and mismatched dtypes in repetition and permutation
  constraints instead of silently coercing or inconsistently comparing values
- `SubspaceDiscrete.from_product` no longer accepts `constraints=None`; omit the
  argument or pass an empty sequence instead
- `SubspaceDiscrete.from_simplex` no longer accepts `None` for `product_parameters` or
  `constraints`; omit the argument or pass an empty sequence instead
- For pandas users: series/dataframe indices are no longer used as information carriers
  anywhere. In particular, recommendation dataframes no longer reflect discrete subspace
  locations via their index. Similarly, `_recommend_discrete` and kin now return a
  dataframe-based subselection instead of a `pd.Index`.
- `Objective.handle_missing_values` is now private (`_handle_missing_values`)
- All optional arguments of `SubspaceDiscrete.from_simplex` after `simplex_parameters` 
  are now keyword-only
- `Campaign.measurements` no longer contains `FitNr` or `BatchNr` metadata columns
- `validate_parameter_names`, `validate_cardinality_constraints_are_nonoverlapping`
  and `validate_cardinality_constraint_parameter_bounds` are no longer available
  as public utilities
- `is_constrained` property removed from `SubspaceDiscrete`, `SubspaceContinuous`,
  and `SearchSpace`
- `SubspaceDiscrete.get_candidates` now returns only the experimental representation
  instead of a tuple of experimental and computational representations
- `SearchSpace`/`SubspaceDiscrete` generation methods no longer accept `empty_encoding`
- Optional/secondary fields of discrete parameter classes are now keyword-only
- `df_apply_permutation_augmentation` has a different interface and now expects
  permutation groups instead of column groups
- `ParameterSelectorProtocol.__call__` now declares its input as positional-only
- `SequentialMetaRecommender.recommenders` is now a `tuple` instead of a `list`
- `Condition` objects are now immutable
- `SubSelectionCondition` rejects selection entries of different types
- Discrete subset counts and iteration now include only non-empty subsets
- `SequentialMetaRecommender.recommenders` is now a `tuple` instead of a `list`, making
  the attribute immutable. Serialization is unaffected
- The default `SigmoidTransformation` is now increasing (`slope=0.25`), whereas the
  former default (`steepness=1`) was decreasing. Code or configurations relying on
  the default must now explicitly set `slope=-0.25` to preserve the old behavior
- `get_parameters_by_name` of search spaces and subspaces now raises an error for
  names that do not belong to them instead of silently skipping them
- Parameter and target names can no longer be empty, contain control or surrogate
  characters (such as the NUL character, tabs or newlines), be `*`, or both start with
  `^` and end with `$`, because dataframe backends cannot handle such column labels
  consistently

### Fixed
- Targets without any measurements in multi-target settings now cause a clear
  `IncompleteMeasurementsError` instead of an obscure error during surrogate fitting
- `DiscreteDependenciesConstraint` now rejects causing parameters that are among their
  own affected parameters
- Serialization of nested pure recommenders no longer silently drops
  subclass-specific settings when the enclosing field is annotated with an abstract
  recommender base. This also affected campaign serialization for configurations
  containing a `NaiveHybridSpaceRecommender` with non-default nested recommenders.
- `DiscretePermutationInvarianceConstraint` no longer erroneously removes points where
  values of invariant points are degenerate
- Multi-output surrogate compatibility check in `Surrogate.fit` now correctly uses the
  number of required models instead of the number of transform outputs
- `SigmoidTransformation` no longer produces NaN gradients for inputs far from its
  center, which caused `OptimizationGradientError` during recommendation
- `ThresholdCondition` with the `!=` operator no longer fails when Polars is used for
  constraint filtering
- `SigmoidTransformation` now uses `slope` instead of `steepness`, where `slope`
  denotes the actual slope of the curve at its center. This fixes the inverted sign
  convention so that positive slopes produce increasing transformations.
- `SigmoidTransformation.from_anchors` now raises an error for anchor points sharing
  an x- or a y-coordinate instead of silently creating an invalid transformation
- `get_parameters_by_name` now rejects a single string instead of matching parameter
  names by substring
- Transformations now preserve NaN inputs
- `identify_non_dominated_configurations` no longer unconditionally reports
  configurations with missing target values as non-dominated, and its result no longer
  depends on the number of passed configurations

### Added
- Support for multiple dataframe backends through narwhals
- `Settings.use_single_precision_dataframes` to control float precision of dataframes
- Direct (de-)serialization support for pure recommenders via `SerialMixin`
- `symmetries` attribute to `GaussianProcessSurrogate` (also accepted by
  `GaussianProcessSurrogate.from_preset`) for enforcing symmetries via invariant
  kernels, making the model predictions exactly invariant
- `TransferLearningMode.RGPE`, a rank-weighted Gaussian process ensemble for transfer
  learning, selectable via `override_transfer_learning_mode="RGPE"` on a `TaskParameter`
- `TransferLearningMode.NAIVE`, which pools all tasks into a single-task model
- `simplex_coefficients` keyword argument to `SubspaceDiscrete.from_simplex` for
  weighted simplex sum constraints
- `CandidatesProtocol` as an interface for candidates generation
- `NullCandidates`, `TableCandidates` and `ProductCandidates` classes implementing
  `CandidatesProtocol`
- `DiscreteParameter.is_finite` property
- `SubspaceDiscrete.batch_constraints` field for storing batch-level constraints
- `SubspaceDiscrete.iter_subsets` for lazy iteration over filtered candidate subspaces
  in ordered, shuffled, or with-replacement mode
- `SubspaceDiscrete.count_candidates` method
- `iter_indices` utility for ordered, shuffled, and with-replacement index iteration
- `SubspaceDiscrete.from_dataframe` now accepts `batch_constraints`
- `validate_parameter_input` now accepts an `allow_empty` flag to permit zero-row input
- `Settings.default_dataframe_backend` attribute for convenient dataframe backend choice
- `Symmetry` concept for expressing symmetries of the optimization problem, including
  `PermutationSymmetry`, `MirrorSymmetry`, `DependencySymmetry` classes, which trigger
  automatic data augmentation when assigned to the `symmetries` attribute of a
  `BayesianRecommender`
- `Parameter.is_equivalent` method for structural parameter comparison
- `posterior_mean_function` method to `GaussianProcessSurrogate`
- `exclude` keyword-only flag available on all discrete filtering constraints,
  inverting the specification to keep the complement
- `DiscreteSelectionConstraint` as the condition-based filtering constraint
  (inclusion-by-default; replaces `DiscreteExcludeConstraint`)
- `TaskParameter.override_transfer_learning_mode` (and the corresponding
  `TransferLearningMode` enum) for selecting the kernel that models the task
  correlations in transfer learning, taking precedence over the task kernel of the
  configured kernel factory
- `DiscreteRepetitionLimitConstraint` for controlling value repetition across parameters
  via `n_max_repetitions` (replaces `DiscreteNoLabelDuplicatesConstraint` and
  `DiscreteLinkedParametersConstraint`)
- `DiscreteLinearConstraint` for (optionally weighted) sum constraints on discrete
  parameters, supporting `coefficients` and mirroring `ContinuousLinearConstraint`'s
  `operator`/`rhs`/`coefficients` interface (replaces `DiscreteSumConstraint`)
- `replace_batch`/`drop_batch` methods to `Campaign` for replacing/dropping an entire
  batch of measurements
- `Campaign.n_batches` property indicating the number of recorded measurement batches
- `Filter` type (including constraints, narwhals expressions, and dataframe semi-joins)
  for specifying filtering criteria in discrete candidate contexts
- `filter` method to `SubspaceDiscrete` and `CandidatesProtocol`
- Discrete Cartesian product spaces can now be filtered using arbitrary `Filter`
  objects in addition to constraint-based filtering
- `Campaign.toggle_discrete_candidates` now supports the new `Filter` mechanism,
  provided via positional filter arguments
- Parameter-specific kernel overrides for conveniently composing Gaussian process
  kernels on individual parameter dimensions
- `LLMRecommender` for LLM-based experimental design via LiteLLM,
  available through the optional `llm` dependency group
- `TwoPhaseMetaRecommender.with_llm_initial_recommender` and
  `SequentialMetaRecommender.with_alternating_llm_recommender` convenience constructors
  built on top of `LLMRecommender`: the former warm-starts a campaign with the LLM and
  then switches to another recommender, the latter alternates between the two
- Public `baybe.llm` utilities for direct LLM interaction via LiteLLM:
  `query_model`, `query_model_with_recovery`, `extract_payload`, and a consolidated
  LLM exception and warning hierarchy
- `DataFrameBackendError` exception class
- `InvalidRowsError` exception class for reporting invalid dataframe rows
- Keyword-only `handle_missing_targets` argument to
  `Objective.identify_non_dominated_configurations` and
  `Campaign.identify_non_dominated_configurations` for choosing how configurations with
  missing target values are treated. With the new default `"optimistic"`, such
  configurations are judged by their available values, where ties do not count as
  domination, whereas `"pessimistic"` always considers them dominated

### Changed
- The full factorial of an empty continuous subspace now contains one empty configuration
- `df_drop_string_columns` now checks column dtypes instead of individual values
- Errors for incomplete measurements now report zero-based row positions instead of
  pandas index labels
- Polars 2 is now a required dependency
- Product candidate spaces and simplex expansions are constructed with Polars while
  returning dataframes in the backend configured by the user
- Row-wise constraints are now applied before other constraints. Order is preserved
  within each group, except during incremental Cartesian-product construction, which may
  commute row-wise constraints.
- Dependency and permutation constraints now select the lexicographically smallest
  available row in each group of equivalent configurations, rather than the first row
- `SubspaceDiscrete` has been refactored from the ground up: it now holds a `candidates`
  attribute of type `CandidatesProtocol` instead of raw `parameters` and `exp_rep`
  attributes, and `parameters` is now a read-only property delegating to it. The
  associated constructor calls and all related legacy attributes have been deprecated. 
- Internal `Campaign` state model simplified: recommended experiments and excluded
  discrete candidates are now stored as dataframes instead of metadata flags
- `SubspaceContinuous` now offers a simpler interface for passing constraints,
  no longer requiring users to manually group constraints according to their type
- Parameter and constraint validation has been streamlined, using `validate_parameters`
  and `validate_constraints` as the only remaining public entry points
- `SubspaceDiscrete.from_product` and `SubspaceDiscrete.from_simplex` now split
  their `constraints` argument into filtering constraints (applied during construction)
  and batch constraints (stored in `batch_constraints`)
- Internal search space and recommender logic simplified by reducing indirection and
  argument passing between methods
- The `encoding` attribute has been removed from `DiscreteParameter` base class and
  now only exists on concrete subclasses that actually use it
- Passing a series to `DiscreteParameter.transform` whose name does not match the
  parameter name now raises a `ValueError`
- `BOTORCH` GP preset now includes `BetaPrior(2.5, 1.5)` for the task covariance
  kernel in multi-task scenarios, matching BoTorch's `MultiTaskGP` defaults introduced
  in version `0.18.0`
- The `BOTORCH` GP preset now requires BoTorch `>= 0.18.0` and raises an
  `IncompatibilityError` if an older version is installed
- `ContinuousLinearConstraint` and `SubspaceDiscrete.from_simplex`
   now forbid 0 as coefficients
- `SubspaceDiscrete.from_simplex` no longer requires non-negative parameter values
- Bumped cattrs to `>=26.1.0`
- The factory fields of `GaussianProcessSurrogate` (`kernel_factory`,
  `mean_factory`, `likelihood_factory`, `fit_criterion_factory`) now default to
  `None`, meaning "auto-select based on context at fit time". Accessing a field
  before fitting may return `None` instead of a concrete factory.
- Discrete filtering constraints now uniformly define what is **kept** in the search
  space; set `exclude=True` to invert and keep the complement instead
- Renamed `exclusion_constraints` example to `selection_constraints`
- `DiscreteProductConstraint` now uses `operator`/`rhs`/`tolerance` instead of
  `condition`
- `deserialize_dataframe` now routes dictionary-based input via
  `narwhals.DataFrame` constructors (e.g. `from_dict`, `from_dicts`) and dispatches
  to the active dataframe backend instead of always returning pandas dataframes
- Discrete numerical recommendations are now matched against all search space candidates
  within the specified tolerance instead of just the nearest candidate
- Discrete subsets are now represented as filtered `SubspaceDiscrete` objects instead of
  Boolean masks over a materialized candidate dataframe, enabling more efficient and
  flexible subset handling
- Parameter validation now provides a dataframe of all invalid rows via the raised
  exception instead of reporting only the first invalid row
- `get_parameters_by_name` of search spaces and subspaces now returns the parameters
  in the order of the given names instead of the order of the search space

### Fixed
- Campaign measurements no longer share dataframe storage with caller-provided data when
  adding or replacing measurements, preventing subsequent edits from changing stored
  measurements
- `SubspaceContinuous` rejects unsupported continuous constraint types instead of
  silently ignoring them
- `CategoricalParameter` now rejects domains mixing strings and Booleans during
  construction instead of failing later during candidate generation
- Serialization of nested pure recommenders no longer silently drops
  subclass-specific settings when the enclosing field is annotated with an abstract
  recommender base. This also affected campaign serialization for configurations
  containing a `NaiveHybridSpaceRecommender` with non-default nested recommenders.
- `DiscreteDependenciesConstraint` now rejects overlapping and chained dependencies,
  which previously produced order-dependent filtering results: each affected parameter
  may appear in only one group and must differ from the causing `parameters`
- `DiscretePermutationInvarianceConstraint` no longer erroneously removes points where
  values of invariant points are degenerate
- `DiscretePermutationInvarianceConstraint` no longer erroneously treats rows with the
  same values but different counts, e.g. `(x, x, y)` and `(x, y, y)`, as permutations
  of each other
- `DiscretePermutationInvarianceConstraint` now permutes the causing parameters of
  its `dependencies` in lockstep with the invariant parameters
- `DiscretePermutationInvarianceConstraint` now rejects `dependencies` whose structure
  has no well-defined permutation: either each invariant parameter needs its own
  dependency, all affecting the same number of parameters, or a single dependency must
  affect all invariant parameters
- Multi-output surrogate compatibility check in `Surrogate.fit` now correctly uses the
  number of required models instead of the number of transform outputs
- `SigmoidTransformation` no longer produces NaN gradients for inputs far from its
  center, which caused `OptimizationGradientError` during recommendation
- `ThresholdCondition` with the `!=` operator no longer fails when Polars is used for
  constraint filtering
- `ThresholdCondition` now rejects Boolean data instead of treating it as numerical
- `SubSelectionCondition` now supports Boolean selection entries for both pandas and
  Polars backends; previously, they were coerced to floats, which broke Polars filtering
- `SubSelectionCondition` now raises a descriptive error when applied to data of an
  incompatible dtype, instead of behaving differently depending on the dataframe backend
- Pending experiments containing extra columns or duplicate column names are now
  rejected before recommendation
- Subset sampling without replacement no longer relies on a duplicate-rejection mechanism
  that could raise `InfeasibilityError` for larger numbers of requested configurations
- Deserialization with constructor selection now correctly respects converter settings
- Missing validators and converters were added to several parameter fields
- `validate_parameter_input` no longer uses row-by-row iteration, fixing a significant
  performance problem for large candidate sets
- `PowerTransformation` with non-integer exponents no longer raises a `TypeError` when
  applied to 0-d tensors, which broke its codomain computation
- `PowerTransformation` now computes correct codomains for negative exponents on
  intervals containing zero and clamps intervals to non-negative values for non-integer
  exponents
- `PowerTransformation` no longer truncates non-integer exponents during
  deserialization
- Type hints for exponents of `PowerTransformation`, `NumericalTarget.power` and
  `NumericalTarget.match_power` now accept floats

### Removed
- Support for Python 3.10
- Optional `polars` dependency group
- `eval_during_creation` / `eval_during_modeling` constraint class variables
- `filter_df` utility (replaced with new `Filter` concept)
- `fuzzy_row_match` utility
- `SearchSpaceMatchWarning` exception class
- `SubspaceDiscrete.subset_masks` and `SubspaceDiscrete.sample_subset_masks`
  (use `SubspaceDiscrete.iter_subsets` instead)
- `DiscreteBatchConstraint.subset_masks`
- `SearchSpace.subsets` and `SearchSpace.sample_subsets` (combined subset iteration
  is temporarily private pending a public API that yields search spaces)
- `parameter_cartesian_prod_pandas` and `parameter_cartesian_prod_polars`
  (product construction is now narwhals-based)
- `DiscreteFilteringConstraint.get_valid`, `get_invalid`, and `get_invalid_polars`
  (use the constraint as a dataframe filter instead)
- `DiscreteFilteringConstraint.has_polars_implementation`
- `Condition.to_polars` (conditions now evaluate through the backend-agnostic interface)
- `build_constrained_product` and `parameter_cartesian_prod_pandas_constrained`
- `DiscreteDependenciesConstraint.permutation_invariant` attribute, which was only
  intended for internal use

### Deprecations
- Passing labels via the pandas index to `CustomDiscreteParameter` is deprecated; use
  a column named after the parameter instead
- Search spaces are now instantiated lazily, meaning that normal JSON or dictionary
  construction can validate the input without separate validation functionality.
  Accordingly, `Campaign.validate_config`, `Campaign.from_config`,
  `validate_searchspace_from_config`, and `validate_simplex_subspace_from_config` are
  deprecated.
- `Settings.use_polars_for_constraints` and its corresponding
  `BAYBE_USE_POLARS_FOR_CONSTRAINTS` environment variable. Discrete constraints now use
  the active dataframe backend. Use `Settings.default_dataframe_backend` to choose the
  default backend.
- `Campaign.toggle_discrete_candidates` calls passing filter criteria via the
  `constraints` argument (use positional `Filter` arguments instead)
- `DiscreteParameter.comp_df` property (use `transform()` instead)
- `CustomEncoding` enum class
- `Campaign.n_fits_done` and `Campaign.n_batches_done` attributes
- `Campaign.update_measurements` (use `Campaign.replace_batch` instead)
- `SubspaceDiscrete(parameters, exp_rep)` constructor call style
  (use `SubspaceDiscrete.from_dataframe(parameters, exp_rep)` or
  `SubspaceDiscrete(candidates=TableCandidates(parameters, exp_rep))` instead)
- `SubspaceDiscrete` no longer accepts a `comp_rep` argument
- `SearchSpace.constraints` and `SubspaceDiscrete.constraints`.
  For discrete spaces, the concept of space-filtering constraints is only meaningful
  when working with filtered candidate set representations. In this specific case, they
  can still be accessed via `ProductCandidates.filters`. Discrete batch constraints can
  be retrieved via `SubspaceDiscrete.batch_constraints`. For continuous constraints,
  use `SubspaceContinuous.constraints`.
- `SubspaceDiscrete.constraints_batch` property (use `batch_constraints` instead)
- `SubspaceDiscrete.exp_rep` attribute (use `get_candidates()` instead)
- `SubspaceDiscrete.comp_rep` attribute (use `transform(get_candidates())` instead)
- `DiscreteExcludeConstraint` in favor of
  `DiscreteSelectionConstraint(..., exclude=True)`
- `DiscreteNoLabelDuplicatesConstraint` in favor of
  `DiscreteRepetitionLimitConstraint(..., n_max_repetitions=1)`
- `DiscreteLinkedParametersConstraint` in favor of
  `DiscreteRepetitionLimitConstraint(..., n_max_repetitions=len(parameters)-1,
  exclude=True)`
- `DiscreteSumConstraint` in favor of `DiscreteLinearConstraint`
- `DiscreteProductConstraint(condition=ThresholdCondition(...))` in favor of
  `DiscreteProductConstraint(operator=..., rhs=...)`
- (De)serialization of dataframes hardcoded against the pandas backend. New
  serialization calls internally route via narwhals/parquet and produce
  different serialization strings.
- `deserialize_dataframe` dictionary input specifying a pandas-only constructor
  (e.g. `from_records`) in favor of `narwhals.DataFrame`'s constructors
  (e.g. `from_dict`, `from_dicts`)
- `SigmoidTransformation.steepness` in favor of `SigmoidTransformation.slope`
- Passing a second positional argument to `SigmoidTransformation` (interpreted as
  the legacy `steepness`) in favor of the keyword argument `slope`

## [0.15.2] - 2026-11-13
### Fixed
- `BotorchRecommender` recommendation for discrete and hybrid search spaces no longer
  fails with `KeyError` when candidate dataframes have a named index
- With `allow_recommending_pending_experiments=False`, campaign-based recommendation no
  longer returns pending experiments or drops valid candidates in discrete search spaces
  when the search space was created from a dataframe with a custom index or when the
  same pending experiment was provided more than once

## [0.15.1] - 2026-11-11
### Added
- Support for Python 3.15

### Fixed
- Analytic desirability posterior means for minimized targets with affine or identity
  transformations now include the minimization offset, matching sampled objectives
- `SHAPInsight` now uses marginal posteriors, avoiding unnecessary covariance
  computation and supporting independent surrogates with multiple rows

## [0.15.0] - 2026-06-11
### Breaking Changes
- `GaussianProcessSurrogate` no longer automatically adds a task kernel in multi-task
  scenarios. Custom kernel architectures must now explicitly include the task kernel,
  e.g. via `ICMKernelFactory`.
- `parameter_cartesian_prod_pandas` and `parameter_cartesian_prod_polars` moved
  from `baybe.searchspace.discrete` to `baybe.searchspace.utils`
- `ContinuousLinearConstraint.to_botorch` now returns a collection of constraint tuples
  instead of a single tuple (needed for interpoint constraints)
- `Kernel.to_gpytorch` now takes a `SearchSpace` instead of explicit `ard_num_dims`,
  `batch_shape` and `active_dims` arguments, as kernels now automatically adjust this
  configuration to the given search space
- `KernelFactory` now obeys the more general `GPComponentFactoryProtocol`

### Added
- Support for Python 3.14
- Support for pandas 3
- `Settings` class for unified and streamlined settings management
- Settings options to (de-)activate recommendation caching / dataframe preprocessing
- Settings option for random seed control
- Gaussian process component factories
- Support for GPyTorch objects (kernels, means, likelihood) as Gaussian process
  components, enabling full low-level customization
- Configurable fitting criterion for Gaussian process hyperparameter optimization
- Factories for all Gaussian process components
- `BOTORCH`, `CHEN`, `EDBO`, `EDBO_SMOOTHED` and `HVARFNER` presets for
  `GaussianProcessSurrogate`
- `DiscreteBatchConstraint` for ensuring all recommendations in a batch share
  the same value for a specified discrete parameter
- Interpoint constraints for continuous search spaces
- `identify_non_dominated_configurations` method to `Campaign` and `Objective`
  for determining the Pareto front
- `TypeSelector` and `NameSelector` classes for parameter selection in kernel factories
- `parameter_names` attribute to basic kernels for controlling the considered parameters
- `ParameterKind` flag enum for classifying parameters by their role and automatic
  parameter kind validation in kernel factories
- `IndexKernel` and `PositiveIndexKernel` classes
- Addition and multiplication operators for kernel objects, enabling kernel
  composition via `+` (sum) and `*` (product), as well as `constant * kernel`
  for creating a `ScaleKernel` with a fixed output scale
- Transfer learning benchmarks for shifted and inverted Hartmann functions
- Coding convention instructions for agentic developers (`AGENTS.md`, `CLAUDE.md`)
- `has_polars_implementation` property on `DiscreteConstraint`
- `allow_missing` flag on `DiscreteConstraint.get_invalid` and `get_valid`
- `zizmor` pre-commit hook for static analysis of GitHub Actions workflows

### Changed
- The `BAYBE` GP preset now dispatches between the `CHEN` preset (when a
  `SubstanceParameter` is present) and custom dimension-scaled Gamma priors (otherwise)
- Default transfer learning kernel changed from `IndexKernel` to `PositiveIndexKernel`,
  enforcing positive task correlations
- Discrete search space construction now applies constraints incrementally during
  Cartesian product building, significantly reducing memory usage and construction
  time for constrained spaces
- "User Guide" section has been split into "Components" and "Concepts"
- The `Campaign.allow_*` flag mechanism is now based on `AutoBool` logic, providing
  well-defined Boolean values at query time while exposing the `AUTO` option to the user
- Polars path in discrete search space construction now builds the Cartesian product
  only for parameters involved in Polars-capable constraints, merging the rest
  incrementally via pandas
- Minimum required pandas version increased to `2.1.0`

### Fixed
- Broken cache validation for certain `Campaign.recommend` cases
- `ContinuousCardinalityConstraint` now works in hybrid search spaces
- `SHAPInsight` breaking with `numpy>=2.4` due to no longer accepted implicit array to 
  scalar conversion
- Using `np.isclose` for assessing equality of `Interval` bounds instead of hard
  equality check
- Typo in `_FixedNumericalContinuousParameter` where `is_numeric` was used
  instead of `is_numerical`

### Removed
- `parallel_runs` argument from `simulate_scenarios`, since parallelization
  can now be conveniently controlled via the new `Settings` mechanism
- `make_gp_from_preset` utility function, since the same functionality is offered by
  `GaussianProcessSurrogate.from_preset` 

### Deprecations
- `BotorchRecommender.max_n_subspaces` has been renamed to `max_n_subsets`
- `set_random_seed` and `temporary_seed` utility functions
- Using a custom kernel with `GaussianProcessSurrogate` in a multi-task context now
  raises a `DeprecationError` to alert users about the changed kernel logic. This can
  be suppressed by setting the `BAYBE_DISABLE_CUSTOM_KERNEL_WARNING` environment
  variable to a truthy value
- The environment variables
  `BAYBE_NUMPY_USE_SINGLE_PRECISION`/`BAYBE_TORCH_USE_SINGLE_PRECISION` have been
  replaced with the variables
  `BAYBE_USE_SINGLE_PRECISION_NUMPY`/`BAYBE_USE_SINGLE_PRECISION_TORCH` linked to the
  corresponding `use_single_precision_numpy`/`use_single_precision_torch` attributes of
  the new `Settings` class
- The environment variable `BAYBE_DEACTIVATE_POLARS` has been replaced with
  `BAYBE_USE_POLARS_FOR_CONSTRAINTS` linked to the `use_polars_for_constraints`
  attribute of the new `Settings` class
- The environment variable `BAYBE_PARALLEL_SIMULATION_RUNS` has been replaced with
  `BAYBE_PARALLELIZE_SIMULATION_RUNS` linked to the `parallelize_simulation_runs`
  attribute of the new `Settings` class

### Expired Deprecations (from 0.11.*)
- `register_custom_architecture` decorator
- `BayesianRecommender.surrogate_model` attribute
- `ContinuousLinearEqualityConstraint`/`ContinuousLinearInequalityConstraint` classes

## [0.14.3] - 2026-02-10
### Fixed
- Deserialization of `NumericalTarget` objects using the optional `constructor` field
- Broken cache validation for certain `Campaign.recommend` cases

## [0.14.2] - 2026-01-14
### Added
- `NumericalTarget.match_*` constructors now accept a `mismatch_instead` argument. If 
  set to `True`, targets seek to avoid the given `match_value` instead of matching it
- `NumericalTarget.match_*` constructors now accept a `match_mode` argument. While `"="`
  corresponds to traditional set point matching, values `">="` and `"<="` indicate that 
  the entire associated interval is a valid match, resulting in identical transformed
  target values as for the `match_value` itself
- `NumericalTarget.normalized_ramp` and `NumericalTarget.normalized_sigmoid`
  constructors now accept a `minimize` argument for controlling the optimization
  direction of the target
- `NumericalTarget.constructor_info` property, which returns what constructor and
  arguments were used to create the object
- `NumericalTarget.from_constructor_info` convenience constructor for creating a
  target from existing constructor details
- Transfer learning regression benchmarks infrastructure for evaluating TL model
  performance on regression tasks (direct arylation and aryl halide)
- Scalar addition and subtraction for `Interval` objects
- Methods `hshift` and `vshift` to `Transformation` for conveniently performing
  horizontal / vertical shifts
- `Objective.to_botorch_posterior_transform` for use of affine transformations with
  analytical acquisition functions
- `DesirabilityObjective.normalized_weights` property 
- Possibility to set `n_mc_iterations` to `None` in `simulate_scenarios`, which
  increments the simulation random seed per initial data set without having to execute
  the full Cartesian product of all (seed, data)-configurations
- `Campaign.posterior` and `Surrogate.posterior` now accept a `joint` argument 

### Changed
- Creating one-element composite transformations now returns the contained
  transformation directly
- Dataframe-to-tensor conversion now yields contiguous tensors, improving
  reproducibility of downstream operations

### Fixed
- Random seed not entering simulation when explicitly passed to `simulate_scenarios`
- `DesirabilityObjective` now properly interplays with analytical acquisition functions
- `farthest_point_sampling` now correctly handles predefined `initialization` indices
- `SearchSpace.from_dataframe` now validates that dataframes contain only
  `active_values`, raising `IncompatibilityError` otherwise
- False-negative surrogate cache hits when using multi-model surrogates
- `IndependentGaussianSurrogate` models now properly refuse batch recommendation
  regardless of their context (e.g. when used within a `CompositeSurrogate`)
- `CompositeSurrogate` models are now fit on the correct input when using
  pre-transformations in the objective
- `IndependentGaussianSurrogate` models now correctly reject batch posterior evaluations
  by throwing an `IncompatibleSurrogateError`. This means that `.posterior` calls that
  worked previously may now require an explicit `joint=False` argument.

### Removed
- `AffinePosteriorTransformation` class (since BoTorch provides equivalent functionality)
- `InvalidSurrogateModelError` exception because there already exists a more appropriate
  `IncompatibleSurrogateError` exception
 
## [0.14.1] - 2025-10-01
### Added
- `to_json` and `from_json` methods now also natively support (de)serialization to/from
  files and file-like objects

### Changed
- Instead of requiring already read string representations of json files, `.from_json`
  now also supports file paths as argument and will read the file itself
- `from_json` now strictly expects the source as a positional argument
- `to_json` now accepts `kwargs` and passes them to `json.dumps`

### Fixed
- Crash in `simulate_experiment` when calculating cumulative best values for
  `batch_size>1`
- `Campaign.allow_*` flags now properly take into account recommendation caching
- The campaign recommendation cache is now properly invalidated during context changes

## [0.14.0] - 2025-09-10
### Added
- `transformations` subpackage 
- New `NumericalTarget` interface, including advanced machinery for defining and
  manipulating target transformations based on the new `Transformation` class hierarchy
- `match_bell` and `match_triangular` convenience constructors to `NumericalTarget`
  for reproducing the legacy `MATCH` modes
- `normalized_ramp` convenience constructor to `NumericalTarget` for reproducing the
  legacy behavior when imposing bounds on `MIN`/`MAX` targets
- `normalized_sigmoid`, `match_absolute`, `match_quadratic` and `match_power`
  convenience constructors to `NumericalTarget` enabling additional matching/normalizing
  behaviors 
- Full support for accessing posterior information of `NumericalTarget`, i.e. now
  including settings considered `MATCH` mode in the legacy interface, as well as targets
  used in `DesirabilityObjective`
- `as_pre_transformation` flag to `DesirabilityObjective` for controlling whether the 
  desirability transformation is applied before or after model fitting
- `supports_partial_measurements` property to `Objective`
- `is_normalized` property to `NumericalTarget`
- `negate`, `normalize`, `abs`, `clamp`, `log`, `exp` and `power` methods to
  `NumericalTarget` for easy creation of transformed targets from existing ones
- Addition and multiplication dunder methods (for scalar values) to `NumericalTarget`
- `get_image` method to `NumericalTarget` for computing the images of transformed
  target value ranges
- Support for non-normalized targets in `DesirabilityObjective`
- `Objective.to_botorch` method for converting objectives to BoTorch
- `qEHVI` and `qLogEHVI` acquisition functions (in addition to their noisy variants)
- Tests for migrating to new `NumericalTarget` interface
- API diagram in user guide
- `Metadata` and `MeasurableMetadata` classes providing optional information for BayBE
  objects
- `Objective` now has a `metadata` attribute as well as a `description` property
- `Target` and `Parameter` now have a `metadata` attribute as well as `description` and
  `unit` properties
- `FPSRecommender` now optionally uses the fpsample library (if installed) with fallback
  to internal implementation. The use of `fpsample` can be deactivated by setting the
  environment variable `BAYBE_USE_FPSAMPLE`
- `farthest_point_sampling` now also supports a collection of integers for 
  `initialization`, using them for pre-selecting points 
- Benchmarks can now run in different modes, store detailed machine information, and
  local usage got new file naming and execution options

### Changed
- The behavior of `NumericalTarget` is no longer defined via a `mode` (i.e. `MIN`,
  `MAX`, `MATCH` in legacy interface) but controlled using a minimization flag and
  corresponding target transformations. This allows for more flexible target
  definitions, makes invalid target configurations unrepresentable, and is in line with
  the definition of mathematical optimization problems. Also, it avoids the need to
  explicitly specify an irrelevant optimization direction in the context of active
  learning.
- By default, `DesirabilityObjective` now fits separate models for each target, rather
  than modeling only the scalarized desirability value (see new
  `DesirabilityObjective.as_pre_transformation` flag). As a result, posterior
  evaluations now return information for each target individually, instead of just for
  the desirability value.
- Objective transformations (both tensor and dataframe based) now always use the Torch
  computation route, avoiding the need for duplicated transformation logic
- Specifying bounds for `Interval` is now optional
- `unstructure_base` and `get_base_structure_hook` (de-)serialization utilities
  have been replaced with `unstructure_with_type` and `make_base_structure_hook`

### Fixed
- It is no longer possible to use identical names between parameters and targets
- Random seed context is correctly set within benchmarks
- Measurement input validation now respects typical tolerances associated with floating
  point representation inaccuracy
- Exotic serialization issues with constraints and conditions arising from missing
  converters for floats
- `MetaRecommender`'s no longer expose their private attributes via the constructor

### Removed
- Telemetry
- Option to specify reference values for `add_fake_measurements`
- `convert_bounds` utility (since now equivalent to `Interval.create`)
- `geom_mean` utility 

### Deprecations
- Creating `NumericalTarget`s using a `mode` argument
- `TargetMode` and `TargetTransformation` enums
- `linear_transform`, `triangular_transform` and `bell_transform` functions

### Expired Deprecations (from 0.10.*)
- `SequentialGreedyRecommender` class
- `SubspaceContinuous.samples_random` method
- `SubspaceContinuous.samples_full_factorial` method
- `data` argument to `transform` method of search space classes
- Automatically setting `allow_extra=True` in `transform` methods of search space
  classes when left unspecified

## [0.13.2] - 2025-07-09
### Changed
- Lockfiles are now generated using `uv lock` and consumed using `uv sync`

### Fixed
- The Python version specifier now also allows patch versions of Python 3.13

## [0.13.1] - 2025-06-06
### Added
- Support for Python 3.13
- `random_tie_break` flag to `farthest_point_sampling` to toggle between 
  random or deterministic sampling for equidistant cases
- `random_tie_break` and `initialization` attributes to `FPSRecommender` to
  control sampling in `farthest_point_sampling`
- Flag for toggling parallel computation in `simulate_scenarios`
- Additional transfer learning and synthetic benchmarks
- Utility `normalize_input_dtypes` for ensuring all input dataframe columns have the
  expected dtypes
- `CompositeSurrogate` now has a `_posterior_comp` method similar to `Surrogate`
- `SHAPInsight.explain_target` method for computing explanations for only a specific 
  target

### Changed
- `CategoricalParameter` and `TaskParameter` now also allow Boolean entries as 
  `values` and `active_values`
- `SubspaceDiscrete.from_dataframe` now handles purely Boolean columns differently, 
  inferring a `CategoricalParameter` with `INT` encoding for them
- `SHAPInsight.explain` now returns a tuple of explanations that contains one 
  explanation for each surrogate model used by the (possibly multi-output) objective
- `SHAPInsight.plot` now has the optional `target_index` argument, enabling users to 
  select for which target they want to plot the shap assessment (default is the first 
  target)
- `add_measurements`, `update_measurements`, `fuzzy_row_match` and some `.recommend` 
  calls now operate on dtype-normalized copies of the input if it contained unexpected
  dtypes for a parameter or target
- `scikit-learn` and `scipy` are now lazy-loaded
- Validity of optional `model_params` attribute of `RandomForestSurrogate`, 
  `NGBoostSurrogate` and `BayesianLinearSurrogate` is now checked via a hardcoded 
  `TypedDict` instead of dynamically retrieved specifications, required for 
  lazy-loading related packages
- `CustomONNXSurrogate.onnx_str` is no longer validated before being used

### Fixed
- Using `PosteriorStandardDeviation` with `MIN` targets no longer results in 
  minimization of the acquisition function
- Added missing garbage collection call to `pareto.py`, potentially solving 
  serialization issues in certain cases
- `catch_constant_targets` decorator is now properly typed
- Incorrect normalization of explanation shapes for `SHAPInsight`

### Removed
- `SHAPInsight.uses_shap_explainer`

## [0.13.0] - 2025-04-16
### Added
- `extras` group for installing all dependencies required for optional features
- Support for NumPy 2.0+
- `ParetoObjective` class for Pareto optimization of multiple targets and corresponding
  `qNoisyExpectedHypervolumeImprovement` / `qLogNoisyExpectedHypervolumeImprovement` /
  `qLogNParEGO` acquisition functions
- Composite surrogates now drop rows containing NaNs (separately for each target), 
  effectively enabling partial measurements
- `SubstanceParameter`, `CustomDiscreteParameter` and `CategoricalParameter` now also 
  support restricting the search space via `active_values`, while `values` continue to 
  identify allowed measurement inputs
- `Campaign.posterior_stats` and `Surrogate.posterior_stats` as convenience methods for
  providing statistical measures about the target predictions of a given set of
  candidates
- `acquisition_values` and `joint_acquisition_value` convenience methods to
  `Campaign` and `BayesianRecommender` for computing acquisition values
- `Campaign.get_acquisition_function` and `BayesianRecommender.get_acquisition_function`
  convenience methods for retrieving the underlying acquisition function
- `AcquisitionFunction.evaluate` convenience method for computing acquisition values
  from candidates in experimental representation
- `qPSTD` acquisition function
- `BCUT2D` encoding for `SubstanceParameter`
- `SHAPInsight` now supports the `waterfall` plot type
- Cardinality constraints sections to the user guide
- `ContinuousCardinalityConstraint` is now compatible with `BotorchRecommender`
- Attribute `max_n_subspaces` to `BotorchRecommender`, allowing to control
  optimization behavior in the presence of cardinality constraints
- `Surrogate.replicate` method for making single-target surrogate models multi-target
  compatible
- `CompositeSurrogate` class for composing multi-target surrogates from single-target
  surrogates
- `is_multi_output` attribute to `Objective`
- `supports_multi_output` attribute/property to `Surrogate`/`AcquisitionFunction`
- `n_outputs` property to `Objective`
- Attribute `relative_threshold` and method `get_absolute_thresholds` to 
  `ContinuousCardinalityConstraint` for handling inactivity ranges
- Utilities `inactive_parameter_combinations` and`n_inactive_parameter_combinations` 
  to both `ContinuousCardinalityConstraint`and `SubspaceContinuous` for iterating
  over cardinality-constrained parameter sets
- Utilities `activate_parameter` and `is_cardinality_fulfilled` for enforcing and
  validating cardinality constraints
- Utility `is_inactive` for determining if parameters are inactive
- A `MinimumCardinalityViolatedWarning` is triggered when minimum cardinality
  constraints are violated
- Stored benchmarking results now include the Python environment and version

### Changed
- Targets are now allowed to contain NaN, deferring potential failure to attempted 
  recommendation instead of data ingestion
- For label-like parameters, `SubspaceDiscrete` now only includes parameter values 
  that are in `active_values`
- The default value for `sequential_continuous` in `BotorchRecommender` has been 
  changed to `True`
- `SHAPInsight` now allows explanation input that has additional columns compared to 
  the background data (will be ignored)
- Acquisition function indicator `is_mc` has been removed in favor of new indicators 
  `supports_batching` and `supports_pending_experiments`
- `fuzzy_row_match` now uses vectorized operations, resulting in a speedup of matching 
  measurements to the search space between 4x and 40x
- Model scaling now uses the parameter bounds instead of the search space bounds
- `benchmarks` module now accepts a list of domains to be executed
- Construction of BoTorch acquisition functions has been redesigned from ground up
- `ngboost` is now an optional dependency
- `setuptools-scm` is now an optional dependency, used for improved version inference
- `create_example_plots`, `to_string` and `indent` have been relocated within utils

### Fixed
- Incorrect optimization direction with `PSTD` with a single minimization target
- Provide version fallback in case scm fails to infer version during installation

### Removed
- `fuzzy_row_match` will no longer warn about entries not matching to the search space 
- `funcy` dependency
- `scikit-learn-extra` dependency by integrating relevant code parts into `baybe`

### Expired Deprecations (from 0.9.*)
- `baybe.objective` namespace 
- `acquisition_function_cls` constructor parameter for `BayesianRecommender`
- `VarUCB` and `qVarUCB` acquisition functions

## [0.12.2] - 2025-01-31
### Changed
- More robust settings for the GP fitting
- The `beta` parameter of `UCB` and `qUCB` can now also take negative values

## [0.12.1] - 2025-01-29
### Changed
- Default of `allow_recommending_already_recommended` is changed back to `False`
  to avoid exploitation cycles ([#468](https://github.com/emdgroup/baybe/issues/468))

## [0.12.0] - 2025-01-28
### Breaking Changes 
- Lookup callables for simulation are now expected to accept/return dataframes with
  the corresponding parameter/target column labels

### Added
- SHAP explanations via the new `SHAPInsight` class
- Optional `insights` dependency group
- Insights user guide
- Example for a traditional mixture
- `allow_missing` and `allow_extra` keyword arguments to `Objective.transform`
- `add_noise_to_perturb_degenerate_rows` utility
- `benchmarks` subpackage for defining and running performance tests
– `Campaign.toggle_discrete_candidates` to dynamically in-/exclude discrete candidates
- `filter_df` utility for filtering dataframe content
- `arrays_to_dataframes` decorator to create lookups from array-based callables
- `DiscreteConstraint.get_valid` to conveniently access valid candidates
- Functionality for persisting benchmarking results on S3 from a manual pipeline run
- `remain_switched` option to `TwoPhaseMetaRecommender`
- `is_stateful` class variable to `MetaRecommender`
- `get_non_meta_recommender` method to `MetaRecommender`

### Changed
- `SubstanceParameter` encodings are now computed exclusively with the
  `scikit-fingerprints` package, granting access to all fingerprints available therein
- Example for slot-based mixtures has been revised and grouped together with the new 
  traditional mixture example
- Memory caching is now non-verbose
- `CustomDiscreteParameter` does not allow duplicated rows in `data` anymore
- De-/activating Polars via `BAYBE_DEACTIVATE_POLARS` now requires passing values
  compatible with `strtobool`
- All arguments to `MetaRecommender.select_recommender` are now optional
- `MetaRecommender`s can now be composed of other `MetaRecommender`s
- For performance reasons, search space manipulation using `polars` is no longer
  guaranteed to produce the same row order as the corresponding `pandas` operations
- `allow_repeated_recommendations` has been renamed to 
  `allow_recommending_already_recommended` and is now `True` by default

### Fixed
- Rare bug arising from degenerate `SubstanceParameter.comp_df` rows that caused
  wrong number of recommendations being returned
- `ContinuousConstraint`s can now be used in single point precision
- Search spaces are now stateless, preventing unintended side effects that could lead to
  incorrect candidate sets when reused in different optimization contexts
- `qNIPV` not working with single `MIN` targets
- Passing a `TargetTransformation` without passing `bounds` when creating a 
  `NumericalTarget` now raises an error
- Crash when using `ContinuousCardinalityConstraint` caused by an unintended interplay
  between constraints and dropped parameters yielding empty parameter sets
- Minimizing a single `NumericalTarget` with specified bounds/transformation via
  `SingleTargetObjective` no longer erroneously maximizes it
- `allow_*` flags are now context-aware, i.e. setting them in a context where they are
  irrelevant now raises an error instead of passing silently

### Removed
- `botorch_function_wrapper` utility for creating lookup callables

### Deprecations
- Passing a dataframe via the `data` argument to `Objective.transform` is no longer
  possible. The dataframe must now be passed as positional argument.
- The new `allow_extra` flag is automatically set to `True` in `Objective.transform`
  when left unspecified
- `get_transform_parameters` has been replaced with `get_transform_objects`
- Passing a dataframe via the `data` argument to `Target.transform` is no longer
  possible. The data must now be passed as a series as first positional argument.
- `SubstanceEncoding` value `MORGAN_FP`. As a replacement, `ECFP` with 1024 bits and
  radius of 4 can be used.
- `SubstanceEncoding` value `RDKIT`. As a replacement, `RDKIT2DDESCRIPTORS` can be used.
- The `metadata` attribute of `SubspaceDiscrete` no longer exists. Metadata is now
  exclusively handled by the `Campaign` class.
- `get_current_recommender` and `get_next_recommender` of `MetaRecommender` have become
  obsolete and calling them is no longer possible
- Passing `allow_*` flags to recommenders is no longer supported since the necessary
  metadata required for the flags is no longer available at that level. The
  functionality has been taken over by `Campaign`.

## [0.11.4] - 2025-01-27
### Changed
- Polars lazy streaming has been deactivated due to instabilities

### Fixed
- Improvement-based Monte Carlo acquisition functions now use the correct
  reference value for single-target minimization

## [0.11.3] - 2024-11-06
### Fixed
- `protobuf` dependency issue, version pin was removed

## [0.11.2] - 2024-10-11
### Added
- `n_restarts` and `n_raw_samples` keywords to configure continuous optimization
  behavior for `BotorchRecommender`
- User guide for utilities
- `mypy` rule expecting explicit `override` markers for method overrides

### Changed
- Utility `add_fake_results` renamed to `add_fake_measurements`
- Utilities `add_fake_measurements` and `add_parameter_noise` now also return the
  dataframe they modified in-place

### Fixed
- Leftover attrs-decorated classes are garbage collected before the subclass tree is
  traversed, avoiding sporadic serialization problems

## [0.11.1] - 2024-10-01
### Added
- Continuous linear constraints have been consolidated in the new
  `ContinuousLinearConstraint` class

### Changed
- `get_surrogate` now also returns the model for transformed single targets or
  desirability objectives

### Fixed
- Unsafe name-based matching of columns in `get_comp_rep_parameter_indices`

### Deprecations
- `ContinuousLinearEqualityConstraint` and `ContinuousLinearInequalityConstraint`
  replaced by `ContinuousLinearConstraint` with the corresponding `operator` keyword

## [0.11.0] - 2024-09-09
### Breaking Changes
- The public methods of `Surrogate` models now operate on dataframes in experimental
  representation instead of tensors in computational representation
- `Surrogate.posterior` models now returns a `Posterior` object
- `param_bounds_comp` of `SearchSpace`, `SubspaceDiscrete` and `SubspaceContinuous` has
  been replaced with `comp_rep_bounds`, which returns a dataframe

### Added
- `py.typed` file to enable the use of type checkers on the user side
- `IndependentGaussianSurrogate` base class for surrogate models providing independent 
  Gaussian posteriors for all candidates (cannot be used for batch prediction)
- `comp_rep_columns` property for `Parameter`, `SearchSpace`, `SubspaceDiscrete`
  and `SubspaceContinuous` classes
- New mechanisms for surrogate input/output scaling configurable per class
- `SurrogateProtocol` as an interface for user-defined surrogate architectures
- Support for binary targets via `BinaryTarget` class
- Support for bandit optimization via `BetaBernoulliMultiArmedBanditSurrogate` class
- Bandit optimization example
- `qThompsonSampling` acquisition function
- `BetaPrior` class
- `recommend` now accepts the `pending_experiments` argument, informing the algorithm
  about points that were already selected for evaluation
- Pure recommenders now have the `allow_recommending_pending_experiments` flag,
  controlling whether pending experiments are excluded from candidates in purely
  discrete search spaces
- `get_surrogate` and `posterior` methods to `Campaign`
- `tenacity` test dependency
- Multi-version documentation

### Changed
- The transition from experimental to computational representation no longer happens
  in the recommender but in the surrogate
- Fallback models created by `catch_constant_targets` are stored outside the surrogate
- `to_tensor` now also handles `numpy` arrays
- `MIN` mode of `NumericalTarget` is now implemented via the acquisition function
  instead of negating the computational representation
- Search spaces now store their parameters in alphabetical order by name
- Improvement-based acquisition functions now consider the maximum posterior mean
  instead of the maximum noisy measurement as reference value
- Iteration tests now attempt up to 5 repeated executions if they fail due to numerical
  reasons

### Fixed
- `CategoricalParameter` and `TaskParameter` no longer incorrectly coerce a single
  string input to categories/tasks
- `farthest_point_sampling` no longer depends on the provided point order
- Batch predictions for `RandomForestSurrogate`
- Surrogates providing only marginal posterior information can no longer be used for
  batch recommendation
- `SearchSpace.from_dataframe` now creates a proper empty discrete subspace without
  index when called with continuous parameters only
- Metadata updates are now only triggered when a discrete subspace is present
- Unintended reordering of discrete search space parts for recommendations obtained
  with `BotorchRecommender`

### Removed
- `register_custom_architecture` decorator
- `Scalar` and `DefaultScaler` classes

### Deprecations
- The role of `register_custom_architecture` has been taken over by
  `baybe.surrogates.base.SurrogateProtocol`
- `BayesianRecommender.surrogate_model` has been replaced with `get_surrogate`

## [0.10.0] - 2024-08-02
### Breaking Changes
- Providing an explicit `batch_size` is now mandatory when asking for recommendations
- `RecommenderProtocol.recommend` now accepts an optional `Objective` 
- `RecommenderProtocol.recommend` now expects training data to be provided as a single
  dataframe in experimental representation instead of two separate dataframes in
  computational representation
- `Parameter.is_numeric` has been replaced with `Parameter.is_numerical`
- `DiscreteParameter.transform_rep_exp2comp` has been replaced with
  `DiscreteParameter.transform` 
- `filter_attributes` has been replaced with `match_attributes`

### Added
- `Surrogate` base class now exposes a `to_botorch` method
- `SubspaceDiscrete.to_searchspace` and `SubspaceContinuous.to_searchspace`
  convenience constructor
- Validators for `Campaign` attributes
- `_optional` subpackage for managing optional dependencies
- New acquisition functions for active learning: `qNIPV` (negative integrated posterior
  variance) and `PSTD` (posterior standard deviation)
- Acquisition function: `qKG` (knowledge gradient)
- Abstract `ContinuousNonlinearConstraint` class
- Abstract `CardinalityConstraint` class and
  `DiscreteCardinalityConstraint`/`ContinuousCardinalityConstraint` subclasses
- Uniform sampling mechanism for continuous spaces with cardinality constraints
- `register_hooks` utility enabling user-defined augmentation of arbitrary callables
- `transform` methods of `SearchSpace`, `SubspaceDiscrete` and `SubspaceContinuous`
  now take additional `allow_missing` and `allow_extra` keyword arguments
- More details to the transfer learning user guide
- Activated doctests
- `SubspaceDiscrete.from_parameter`, `SubspaceContinuous.from_parameter`,
  `SubspaceContinuous.from_product` and `SearchSpace.from_parameter`
   convenience constructors
- `DiscreteParameter.to_subspace`, `ContinuousParameter.to_subspace` and
  `Parameter.to_searchspace` convenience constructors
- Utilities for permutation and dependency data augmentation
- Validation and translation tests for kernels
- `BasicKernel` and `CompositeKernel` base classes
- Activated `pre-commit.ci` with auto-update
- User guide for active learning
- Polars expressions for `DiscreteSumConstraint`, `DiscreteProductConstraint`, 
  `DiscreteExcludeConstraint`, `DiscreteLinkedParametersConstraint` and 
  `DiscreteNoLabelDuplicatesConstraint`
- Discrete search space Cartesian product can be created lazily via Polars
- Examples demonstrating the `register_hooks` utility: basic registration mechanism,
  monitoring the probability of improvement, and automatic campaign stopping
- Documentation building now uses a lockfile to fix the exact environment

### Changed
- Passing an `Objective` to `Campaign` is now optional
- `GaussianProcessSurrogate` models are no longer wrapped when cast to BoTorch
- Restrict upper versions of main dependencies, motivated by major `numpy` release
- Sampling methods in `qNIPV` and `BotorchRecommender` are now specified via 
  `DiscreteSamplingMethod` enum
- `Interval` class now supports degenerate intervals containing only one element
- `add_fake_results` now directly processes `Target` objects instead of a `Campaign`
- `path` argument in plotting utility is now optional and defaults to `Path(".")`
- `UnusedObjectWarning` by non-predictive recommenders is now ignored during simulations
- The default kernel factory now avoids strong jumps by linearly interpolating between
  two fixed low and high dimensional prior regimes
- The previous default kernel factory has been renamed to `EDBOKernelFactory` and now
  fully reflects the original logic
- The default acquisition function has been changed from `qEI` to `qLogEI` for improved
  numerical stability

### Removed
- Support for Python 3.9 removed due to new [BoTorch requirements](https://github.com/pytorch/botorch/pull/2293) 
  and guidelines from [Scientific Python](https://scientific-python.org/specs/spec-0000/)
- Linter `typos` for spellchecking

### Fixed
- `sequential` flag of `SequentialGreedyRecommender` is now set to `True`
- Serialization bug related to class layout of `SKLearnClusteringRecommender`
- `MetaRecommender`s no longer trigger warnings about non-empty objectives or
  measurements when calling a `NonPredictiveRecommender`
- Bug introduced in 0.9.0 (PR #221, commit 3078f3), where arguments to `to_gpytorch` 
  are not passed on to the GPyTorch kernels
- Positive-valued kernel attributes are now correctly handled by validators
  and hypothesis strategies
- As a temporary workaround to compensate for missing `IndexKernel` priors, 
 `fit_gpytorch_mll_torch` is used instead of `fit_gpytorch_mll` when a `TaskParameter`
  is present, which acts as regularization via early stopping during model fitting

### Deprecations
- `SequentialGreedyRecommender` class replaced with `BotorchRecommender`
- `SubspaceContinuous.samples_random` has been replaced with
  `SubspaceContinuous.sample_uniform`
- `SubspaceContinuous.samples_full_factorial` has been replaced with
  `SubspaceContinuous.sample_from_full_factorial`
- Passing a dataframe via the `data` argument to the `transform` methods of
  `SearchSpace`, `SubspaceDiscrete` and `SubspaceContinuous` is no longer possible.
  The dataframe must now be passed as positional argument.
- The new `allow_extra` flag is automatically set to `True` in `transform` methods
  of search space classes when left unspecified

### Expired Deprecations (from 0.7.*)
- `Interval.is_finite` property
- Specifying target configs without type information 
- Specifying parameters/constraints at the top level of a campaign configs
- Passing `numerical_measurements_must_be_within_tolerance` to `Campaign`
- `batch_quantity` argument 
- Passing `allow_repeated_recommendations` or `allow_recommending_already_measured` 
  to `MetaRecommender` (or former `Strategy`)
- `*Strategy` classes and `baybe.strategies` subpackage
- Specifying `MetaRecommender` (or former `Strategy`) configs without type information 

## [0.9.1] - 2024-06-04
### Changed
- Discrete searchspace memory estimate is now natively represented in bytes 

### Fixed
- Non-GP surrogates not working with `deepcopy` and the simulation package due to
  slotted base class
- Datatype inconsistencies for various parameters' `values` and `comp_df` and 
  `SubSelectionCondition`'s `selection` related to floating point precision

## [0.9.0] - 2024-05-21
### Added
- Class hierarchy for objectives
- `AdditiveKernel`, `LinearKernel`, `MaternKernel`, `PeriodicKernel`, 
  `PiecewisePolynomialKernel`, `PolynomialKernel`, `ProductKernel`, `RBFKernel`, 
  `RFFKernel`, `RQKernel`, `ScaleKernel` classes
- `KernelFactory` protocol enabling context-dependent construction of kernels
- Preset mechanism for `GaussianProcessSurrogate`
- `hypothesis` strategies and roundtrip test for kernels, constraints, objectives,
  priors and acquisition functions
- New acquisition functions: `qSR`, `qNEI`, `LogEI`, `qLogEI`, `qLogNEI`
- `GammaPrior`, `HalfCauchyPrior`, `NormalPrior`, `HalfNormalPrior`, `LogNormalPrior`
  and `SmoothedBoxPrior` classes
- Possibility to deserialize classes from optional class name abbreviations
- Basic deserialization tests using different class type specifiers
- Serialization user guide
- Environment variables user guide
- Utility for estimating memory requirements of discrete product search space
- `mypy` for search space and objectives

### Changed
- Reorganized acquisition.py into `acquisition` subpackage
- Reorganized simulation.py into `simulation` subpackage
- Reorganized gaussian_process.py into `gaussian_process` subpackage
- Acquisition functions are now their own objects
- `acquisition_function_cls` constructor parameter renamed to `acquisition_function`
- User guide now explains the new objective classes
- Telemetry deactivation warning is only shown to developers
- `torch`, `gpytorch` and `botorch` are lazy-loaded for improved startup time
- If an exception is encountered during simulation, incomplete results are returned 
  with a warning instead of passing through the uncaught exception
- Environment variables `BAYBE_NUMPY_USE_SINGLE_PRECISION` and
  `BAYBE_TORCH_USE_SINGLE_PRECISION` to enforce single point precision usage

### Removed
- `model_params` attribute from `Surrogate` base class, `GaussianProcessSurrogate` and
  `CustomONNXSurrogate`
- Dependency on `requests` package
  
### Fixed
- `n_task_params` now evaluates to 1 if `task_idx == 0`
- Simulation no longer fails in `ignore` mode when lookup dataframe contains duplicate
  parameter configurations
- Simulation no longer fails for targets in `MATCH` mode
- `closest_element` now works for array-like input of all kinds
- Structuring concrete subclasses no longer requires providing an explicit `type` field
- `_target(s)` attributes of `Objectives` are now (de-)serialized without leading
  underscore to support user-friendly serialization strings
- Telemetry does not execute any code if it was disabled
- Running simulations no longer alters the states of the global random number generators

### Deprecations
- The former `baybe.objective.Objective` class has been replaced with
  `SingleTargetObjective` and `DesirabilityObjective`
- `acquisition_function_cls` constructor parameter for `BayesianRecommender`
- `VarUCB` and `qVarUCB` acquisition functions

### Expired Deprecations (from 0.6.*)
- `BayBE` class
- `baybe.surrogate` module
- `baybe.targets.Objective` class
- `baybe.strategies.Strategy` class

## [0.8.2] - 2024-03-27
### Added
- Simulation user guide
- Example for transfer learning backtesting utility
- `pyupgrade` pre-commit hook
- Better human readable `__str__` representation of objective and targets
- Alternative dataframe deserialization from `pd.DataFrame` constructors

### Changed
- More detailed and sophisticated search space user guide
- Support for Python 3.12
- Upgraded syntax to Python 3.9
- Bumped `onnx` version to fix vulnerability
- Increased threshold for low-dimensional GP priors
- Replaced `fit_gpytorch_mll_torch` with `fit_gpytorch_mll`
- Use `tox-uv` in pipelines

### Fixed
- `telemetry` dependency is no longer a group (enables Poetry installation)

## [0.8.1] - 2024-03-11
### Added
- Better human readable `__str__` representation of campaign
- README now contains an example on substance encoding results
- Transfer learning user guide
- `from_simplex` constructor now also takes and applies optional constraints

### Changed
- Full lookup backtesting example now tests different substance encodings
- Replaced unmaintained `mordred` dependency by `mordredcommunity`
- `SearchSpace`s now use `ndarray` instead of `Tensor`

### Fixed
- `from_simplex` now efficiently validated in `Campaign.validate_config`

## [0.8.0] - 2024-02-29
### Changed
- BoTorch dependency bumped to `>=0.9.3`

### Removed
- Workaround for BoTorch hybrid recommender data type
- Support for Python 3.8

## [0.7.4] - 2024-02-28
### Added
- Subpackages for the available recommender types
- Multi-style plotting capabilities for generated example plots
- JSON file for plotting themes
- Smoke testing in relevant tox environments
- `ContinuousParameter` base class
- New environment variable `BAYBE_CACHE_DIR` that can customize the disk cache directory
  or turn off disk caching entirely
- Options to control the number of nonzero parameters in `SubspaceDiscrete.from_simplex`
- Temporarily ignore ONNX vulnerabilities
- Better human readable `__str__` representation of search spaces
- `pretty_print_df` function for printing shortened versions of dataframes
- Basic Transfer Learning example
- Repo now has reminders (https://github.com/marketplace/actions/issue-reminder) enabled
- `mypy` for recommenders

### Changed
- `Recommender`s now share their core logic via their base class
- Remove progress bars in examples
- Strategies are now called `MetaRecommender`'s and part of the `recommenders.meta`
  module
- `Recommender`'s are now called `PureRecommender`'s and part of the `recommenders.pure`
  module
- `strategy` keyword of `Campaign` renamed to `recommender`
- `NaiveHybridRecommender` renamed to `NaiveHybridSpaceRecommender`

### Fixed
- Unhandled exception in telemetry when username could not be inferred on Windows
- Metadata is now correctly updated for hybrid spaces
- Unintended deactivation of telemetry due to import problem
- Line wrapping in examples

### Deprecations
- `TwoPhaseStrategy`, `SequentialStrategy` and `StreamingSequentialStrategy` have been
  replaced with their new `MetaRecommender` versions

## [0.7.3] - 2024-02-09
### Added
- Copy button for code blocks in documentation
- `mypy` for campaign, constraints and telemetry
- Top-level example summaries
- `RecommenderProtocol` as common interface for `Strategy` and `Recommender`
- `SubspaceDiscrete.from_simplex` convenience constructor

### Changed
- Order of README sections
- Imports from top level `baybe.utils` no longer possible
- Renamed `utils.numeric` to `utils.numerical`
- Optional `chem` dependencies are lazily imported, improving startup time

### Fixed
- Several minor issues in documentation
- Visibility and constructor exposure of `Campaign` attributes that should be private
- `TaskParameter`s no longer disappear from computational representation when the
  search space contains only one task parameter value
- Failing `baybe` import from environments containing only core dependencies caused by
  eagerly loading `chem` dependencies
- `tox` `coretest` now uses correct environment and skips unavailable tests
- Basic serialization example no longer requires optional `chem` dependencies

### Removed
- Detailed headings in table of contents of examples

### Deprecations
- Passing `numerical_measurements_must_be_within_tolerance` to the `Campaign` 
  constructor is no longer supported. Instead, `Campaign.add_measurements` now
  takes an additional parameter to control the behavior.
- `batch_quantity` replaced with `batch_size`
- `allow_repeated_recommendations` and `allow_recommending_already_measured` are now 
  attributes of `Recommender` and no longer attributes of `Strategy`

## [0.7.2] - 2024-01-24
### Added
- Target enums 
- `mypy` for targets and intervals
- Tests for code blocks in README and user guides
- `hypothesis` strategies and roundtrip tests for targets, intervals, and dataframes
- (De-)serialization of target subclasses via base class
- Docs building check now part of CI
- Automatic formatting checks for code examples in documentation
- Deserialization of classes with classmethod constructors can now be customized
  by providing an optional `constructor` field
- `SearchSpace.from_dataframe` convenience constructor

### Changed
- Renamed `bounds_transform_func` target attribute to `transformation`
- `Interval.is_bounded` now implements the mathematical definition of boundedness
- Moved and renamed target transform utility functions
- Examples have two levels of headings in the table of content
- Fix orders of examples in table of content
- `DiscreteCustomConstraint` validator now expects dataframe instead of series
- `ignore_example` flag builds but does not execute examples when building documentation
- New user guide versions for campaigns, targets and objectives
- Binarization of dataframes now happens via pickling

### Fixed
- Wrong use of `tolerance` argument in constraints user guide
- Errors with generics and type aliases in documentation
- Deduplication bug in substance_data `hypothesis` strategy
- Use pydoclint as flake8 plugin and not as a stand-alone linter
- Margins in documentation for desktop and mobile version
- `Interval`s can now also be deserialized from a bounds iterable
- `SubspaceDiscrete` and `SubspaceContinuous` now have (de-)serialization methods

### Removed
- Conda install instructions and version badge
- Early fail for different Python versions in regular pipeline

### Deprecations
- `Interval.is_finite` replaced with `Interval.is_bounded`
- Specifying target configs without explicit type information is deprecated
- Specifying parameters/constraints at the top level of a campaign configuration JSON is
  deprecated. Instead, an explicit `searchspace` field must be provided with an optional
  `constructor` entry

## [0.7.1] - 2023-12-07
### Added
- Release pipeline now also publishes source distributions
- `hypothesis` strategies and tests for parameters package

### Changed
- Reworked validation tests for parameters package
- `SubstanceParameter` now collects inconsistent user input in an `ExceptionGroup`

### Fixed
- Link handling in documentation

## [0.7.0] - 2023-12-04
### Added
- GitHub CI pipelines
- GitHub documentation pipeline
- Optional `--force` option for building the documentation despite errors
- Enabled passing optional arguments to `tox -e docs` calls
- Logo and banner images
- Project metadata for pyproject.toml
- PyPI release pipeline
- Favicon for homepage
- More literature references
- First drafts of first user guides

### Changed
- Reworked README for GitHub landing page
- Now has concise contribution guidelines
- Use Furo theme for documentation

### Removed
- `--debug` flag for documentation building

## [0.6.1] - 2023-11-27
### Added
- Script for building HTML documentation and corresponding `tox` environment
- Linter `typos` for spellchecking
- Parameter encoding enums
- `mypy` for parameters package
- `tox` environments for `mypy`

### Changed
- Replacing `pylint`, `flake8`, `µfmt` and `usort` with `ruff`
- Markdown based documentation replaced with HTML based documentation

### Fixed
- `encoding` is no longer a class variable
- Now installed with correct `pandas` dependency flag
- `comp_df` column names for `CustomDiscreteParameter` are now safe

## [0.6.0] - 2023-11-17
### Added
- `Raises` section for validators and corresponding contributing guideline
- Bring your own model: surrogate classes for custom model architectures and pre-trained ONNX models
- Test module for deprecation warnings
- Option to control the switching point of `TwoPhaseStrategy` (former `Strategy`)
- `SequentialStrategy` and `StreamingSequentialStrategy` classes
- Telemetry env variable `BAYBE_TELEMETRY_VPN_CHECK` turning the initial connectivity check on/off 
- Telemetry env variable `BAYBE_TELEMETRY_VPN_CHECK_TIMEOUT` for setting the connectivity check timeout

### Changed
- Reorganized modules into subpackages
- Serialization no longer relies on cattrs' global converter
- Refined (un-)structuring logic
- Telemetry env variable `BAYBE_TELEMETRY_HOST` renamed to `BAYBE_TELEMETRY_ENDPOINT`
- Telemetry env variable `BAYBE_DEBUG_FAKE_USERHASH` renamed to `BAYBE_TELEMETRY_USERNAME`
- Telemetry env variable `BAYBE_DEBUG_FAKE_HOSTHASH` renamed to `BAYBE_TELEMETRY_HOSTNAME`
- Bumped cattrs version

### Fixed
- Now supports Python 3.11
- Removed `pyarrow` version pin
- `TaskParameter` added to serialization test
- Deserialization (e.g. from config) no longer silently drops unknown arguments

### Deprecations
- `BayBE` class replaced with `Campaign`
- `baybe.surrogate` replaced with `baybe.surrogates`
- `baybe.targets.Objective` replaced with `baybe.objective.Objective`
- `baybe.strategies.Strategy` replaced with `baybe.strategies.TwoPhaseStrategy`

## [0.5.1] - 2023-10-19
### Added
- Linear in-/equality constraints over continuous parameters
- Constrained optimization for `SequentialGreedyRecommender`
- `RandomRecommender` now supports linear in-/equality constraints via polytope sampling

### Changed
- Include linting for all functions
- Rewrite functions to distinguish between private and public ones
- Unreachable telemetry endpoints now automatically disables telemetry and no longer cause
any data submission loops
- `add_fake_results` utility now considers potential target bounds
- Constraint names have been refactored to indicate whether they operate on discrete 
or continuous parameters

### Fixed
- Random recommendation failing for small discrete (sub-)spaces
- Deserialization issue with `TaskParameter`

## [0.5.0] - 2023-09-15
### Added
- `TaskParameter` for multitask modelling
- Basic transfer learning capability using multitask kernels
- Advanced simulation mechanisms for transfer learning and search space partitioning
- Extensive docstring documentation in all files
- Autodoc using sphinx
- Script for automatic code documentation
- New `tox` environments for a full and a core-only pytest run

### Changed
- Discrete subspaces require unique indices
- Simulation function signatures are redesigned (but largely backwards compatible)
- Docstring contents and style (numpy -> google)
- Regrouped additional dependencies

## [0.4.2] - 2023-08-29
### Added
- Test environments for multiple Python versions via `tox`

### Changed
- Removed `environment.yml`
- Telemetry host endpoint is now flexible via the environment variable `BAYBE_TELEMETRY_HOST`

### Fixed
- Inference for `__version__`

## [0.4.1] - 2023-08-23
### Added
- Vulnerability check via `pip-audit`
- `tests` dependency group

### Changed
- Removed no longer required `fsspec` dependency

### Fixed
- Scipy vulnerability by bumping version to 1.10.1
- Missing `pyarrow` dependency

## [0.4.0] - 2023-08-16
### Added
- `from_dataframe` convenience constructors for discrete and continuous subspaces 
- `from_bounds` convenience constructor for continuous subspaces
- `empty` convenience constructors discrete and continuous subspaces
- `baybe`, `strategies` and `utils` namespace for convenient imports
- Simple test for config validation
- `VarUCB` and `qVarUCB` acquisition functions emulating maximum variance for active learning
- Surrogate model serialization
- Surrogate model parameter passing

### Changed
- Renamed `create` constructors to `from_product`
- Renamed `empty` checks for subspaces to `is_empty`
- Fixed inconsistent class names in surrogate.py
- Fixed inconsistent class names in parameters.py
- Cached recommendations are now private
- Parameters, targets and objectives are now immutable
- Adjusted comments in example files
- Accelerated the slowest tests
- Removed try blocks from config examples
- Upgraded numpy requirement to >= 1.24.1
- Requires `protobuf<=3.20.3`
- `SearchSpace` parameters in surrogate models are now handled in `fit`
- Dataframes are encoded in binary for serialization
- `comp_rep` is loaded directly from the serialization string

### Fixed
- Include scaling in FPS recommender
- Support for pandas>=2.0.0

## [0.3.2] - 2023-07-24
### Added
- Constraints serialization

### Changed
- A maximum of one `DependenciesConstraint` is allowed
- Bumped numpy and matplotlib versions

## [0.3.1] - 2023-07-17
### Added
- Code coverage check with pytest-cov
- Hybrid mode for `SequentialGreedyRecommender`

### Changed
- Removed support for infinite parameter bounds
- Removed not yet implemented MULTI objective mode

### Fixed
- Changelog assert in Azure pipeline
- Bug: telemetry could not be fully deactivated

## [0.3.0] - 2023-06-27
### Added
- `Interval` class for representing parameter/target bounds
- Activated mypy for the first few modules and fixed their type issues
- Automatic (de-)serialization and `SerialMixin` class
- Basic serialization example, demo and tests
- Mechanisms for loading and validating config files
- Telemetry via OpenTelemetry
- More detailed package installation info
- Fallback mechanism for `NonPredictiveRecommender`
- Introduce naive hybrid recommender

### Changed
- Switched from pydantic to attrs in all modules except constraints.py
- Removed subclass initialization hooks and `type` attribute
- Refactored class attributes and their conversion/validation/initialization
- Removed no longer needed `HashableDict` class
- Refactored strategy and recommendation module structures
- Replaced dict-based configuration logic with object-based logic
- Overall versioning scheme and version inference for telemetry
- No longer using private telemetry imports
- Fixed package versions for dev tools
- Revised "Getting Started" section in README.md
- Revised examples

### Fixed
- Telemetry no longer crashing when package was not installed

## [0.2.4] - 2023-03-24
### Added
- Tests for different search space types and their compatible recommenders

### Changed
- Initial strategies converted to recommenders
- Config keyword `initial_strategy` replaced by `initial_recommender_cls`
- Config keywords for the clustering recommenders changed from `x` to `CLUSTERING_x`
- skicit-learn-extra is now optional dependency in the [extra] group
- Type identifiers of greedy recommenders changed to 'SEQUENTIAL_GREEDY_x'

### Fixed
- Parameter bounds now only contain dimensions that actually appear in the search space 

## [0.2.3] - 2023-03-14
### Added
- Parsing for continuous parameters
- Caching of recommendations to avoid unnecessary computations
- Strategy support for hybrid spaces
- Custom discrete constraint with user-provided validator

### Changed
- Parameter class hierarchy
- `SearchSpace` has now a discrete and continuous subspace
- Model fit now done upon requesting recommendations

### Fixed
- Updated BoTorch and GPyTorch versions are also used in pyproject.toml

## [0.2.2] - 2023-01-13
### Added
- `SearchSpace` class
- Code testing with pytest
- Option to specify initial data for backtesting simulations
- SequentialGreedyRecommender class

### Changed
- Switched from miniconda to micromamba in Azure pipeline

### Fixed
- BoTorch version upgrade to fix critical bug (https://github.com/pytorch/botorch/pull/1454)

## [0.2.1] - 2022-12-01
### Fixed
- Parameters cannot be initialized with duplicate values

## [0.2.0] - 2022-11-10
### Added
- Initial strategy: Farthest Point Sampling
- Initial strategy: Partitioning Around Medoids
- Initial strategy: K-means
- Initial strategy: Gaussian Mixture Model
- Constraints and conditions for discrete parameters
- Data scaling functionality
- Decorator for automatic model scaling
- Decorator for handling constant targets
- Decorator for handling batched model input
- Surrogate model: Mean prediction
- Surrogate model: Random forrest
- Surrogate model: NGBoost
- Surrogate model: Bayesian linear
- Save/load functionality for BayBE objects

### Fixed
- UCB now usable as acquisition function, hard-set beta parameter to 1.0
- Temporary GP priors now exactly reproduce EDBO setting

## [0.1.0] - 2022-10-01
### Added
- Code skeleton with a central object to access functionality
- Basic parser for categorical parameters with one-hot encoding
- Basic parser for discrete numerical parameters
- Azure pipeline for code formatting and linting
- Single-task Gaussian process strategy
- Streamlit dashboard for comparing single-task strategies
- Input functionality to read measurements including automatic matching to search space
- Integer encoding for categorical parameters
- Parser for numerical discrete parameters
- Single numerical target with Min and Max mode
- Recommendation functionality
- Parameter scaling depending on parameter types and user-chosen scalers
- Noise and fake-measurement utilities
- Internal metadata storing various info about datapoints in the search space
- BayBE options controlling recommendation and data addition behavior
- Config parsing and validation using pydantic
- Global random seed control
- Strategy connection with BayBE object
- Custom parameters as labels with user-provided encodings
- Substance parameters which are encoded via cheminformatics descriptors
- Data cleaning utilities useful for descriptors
- Simulation capabilities for testing the package on existing data
- Parsing and preprocessing for multiple targets / desirability ansatz
- Basic README file
- Automatic publishing of tagged versions
- Caching of experimental parameters and chemical descriptors
- Choices for acquisition functions and their usage with arbitrary surrogate models
- Temporary logic for selecting GP priors
