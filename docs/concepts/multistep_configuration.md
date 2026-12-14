# Optimizing complete multi-step configurations

Use a complete-configuration campaign when the same parameter assignment should be
carried through every step of a multi-step DAG. The existing
{meth}`~baybe.multistep.MultiStepCampaign.recommend` API remains the local node-action
workflow; it does not change into a full-configuration optimizer.

## Initial configurations

Choose initial configurations explicitly with
{meth}`~baybe.multistep.MultiStepCampaign.sample_configuration`. It independently
samples each owned parameter independently within its bounds or allowed values, then
reserves the result under one experiment identifier. Execute the reserved assignment
with {func}`~baybe.multistep.evaluate_configuration` and the evaluator already used by
your application:

~~~python
from baybe.multistep import evaluate_configuration

configuration = campaign.sample_configuration(sampling_seed=13)
experiment_id = configuration.loc[0, "experiment_id"]
evaluate_configuration(
    campaign,
    experiment_id,
    lambda action: benchmark.evaluate_multistep_actions(action),
)
~~~

The callback receives one local action at a time. It must return one measurement row
for that action. Each valid row is stored immediately; the next action reuses the
reserved parameters and only real parent/ancestor measurements. A failed step stops
that attempt while retaining its actual outputs. Technical exceptions leave the
current action pending and propagate to the caller, so a later explicit call can
resume it without repeating completed steps.

## Bayesian recommendations

Call {meth}`~baybe.multistep.MultiStepCampaign.recommend_configuration` only after the
campaign has at least one complete, successful real process measurement. Incomplete
or failed attempts are not references. They are never filled with a synthetic
terminal value, and failed initial attempts are not silently replaced.

Set the full-configuration acquisition, feasibility scope, optimizer budget, and
scoring policy once in the campaign's
{class}`~baybe.multistep.MultiStepCampaignConfig`. Calls then provide only runtime
inputs such as a sampling seed or an existing experiment identifier. These settings
are separate from the acquisition used for local node actions.

~~~python
from baybe.multistep import MultiStepCampaign, MultiStepCampaignConfig

campaign = MultiStepCampaign.from_dag(
    dag,
    campaign_config=MultiStepCampaignConfig(
        configuration_acquisition_function="qLogEI",
        configuration_feasibility_scope="dag",
        n_mc_samples=512,
        num_restarts=20,
        raw_samples=1024,
    ),
)

configuration = campaign.recommend_configuration(
    sampling_seed=27,
)
experiment_id = configuration.loc[0, "experiment_id"]
evaluate_configuration(
    campaign,
    experiment_id,
    lambda action: benchmark.evaluate_multistep_actions(action),
)
~~~

The configuration acquisition (`qLogEI` by default, or `qEI`) is separate from the
campaign's acquisition and recommender settings for local node actions. Its EI
reference is the maximum objective-transformed network posterior mean over complete
successful process measurements, following BayBE's existing `best_f` semantics; it is
not the maximum observed utility. This singular method selects one complete numeric
configuration and reserves it before execution.

For FIA, construct the policy in the same campaign configuration. The FIA settings are
campaign-scoped and are not passed again to each recommendation:

~~~python
from baybe.multistep import FIA, MultiStepCampaign, MultiStepCampaignConfig

campaign = MultiStepCampaign.from_dag(
    dag,
    campaign_config=MultiStepCampaignConfig(
        configuration_acquisition_function="qLogEI",
        configuration_feasibility_scope="dag",
        configuration_recommendation=FIA(
            c="L/K",
            minimum_scale=1e-6,
            t=1,
        ),
    ),
)
~~~

FIA normalizes singleton qLogEI values with min-max bounds obtained by optimizing
qLogEI and its negation over the full search domain. It uses no sampled reference
configuration set; a degenerate optimized range at or below `minimum_scale` fails
closed.

## Joint batches and multiobjective acquisitions

Use {meth}`~baybe.multistep.MultiStepCampaign.recommend_configurations` to select and
reserve a joint batch of complete configurations. For example, `qLogNEHVI` evaluates
the DAG's full multi-output posterior against the complete successful process
references:

~~~python
from baybe.multistep import MultiStepCampaign, MultiStepCampaignConfig

campaign = MultiStepCampaign.from_dag(
    dag,
    campaign_config=MultiStepCampaignConfig(
        configuration_acquisition_function="qLogNEHVI",
    ),
)

configurations = campaign.recommend_configurations(
    batch_size=2,
    sampling_seed=27,
)
~~~

The acquisition's `supports_batching` capability determines whether a requested batch
larger than one is accepted. Mixed discrete/continuous batch optimization additionally
requires pending-experiment support so later selections account for earlier members of
the same batch. The returned dataframe has one row per configuration, each reserved
under its own `experiment_id`; reservation is atomic.

When the DAG declares feasibility conditions, the batch acquisition gain is weighted
once by the estimated probability that the full DAG succeeds for every configuration
in the batch. This global feasibility factor is separate from node-action scoring.
Batch configuration recommendations do not apply process-cost weighting.

Inspect actual results in the campaign data store, for example with
`campaign.data.complete_measurement_frame(campaign.dag, execution_mode="process")`.
This view contains complete successful measurements only; use the measurement store
for real partial outputs and failure labels.

## Scope and limitations

- The singular EI API supports numerical continuous and numerical discrete parameters.
  The batch optimizer also supports discrete categorical parameters. Task parameters
  and other continuous parameter types are not supported by configuration optimization.
- Configure process execution, `allow_repeats=True`, and `OBSERVED` or `EXCLUDE`
  failure training modes. Only one incomplete process attempt may be active.
- The callback workflow is synchronous and executes one local action at a time. It
  does not refit or re-recommend between nodes.
- Singular {meth}`~baybe.multistep.MultiStepCampaign.recommend_configuration` uses the
  campaign's configured FWA, FCA, or FIA scoring rule and normalizes its score by
  `cost_mode`: the next executable node's cost for `"node"`, or the remaining process
  cost for `"remaining"`. FCA's feasibility threshold and FIA's D-17 blend remain
  distinct. Since the current costs do not depend on parameter values, this cost term
  rescales all candidates equally and does not change their ranking.
- Batched {meth}`~baybe.multistep.MultiStepCampaign.recommend_configurations` applies
  global feasibility weighting when configured, but not process-cost weighting.
  Neither method claims a global optimum.
- qLogEI uses BoTorch's smoothed logarithmic improvement, not the exact logarithm of
  qEI. Posterior means and samples are evaluated in the model's existing target
  scale.
