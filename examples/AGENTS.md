# AGENTS.md — BayBE Example Conventions

## Format
Examples are `.py` files, converted to notebooks, executed, then rendered as Markdown
in Sphinx docs. Must be syntactically valid, runnable end-to-end, and fast in CI via
`SMOKE_TEST`.

## Structure
Every example follows this pattern:
1. Title: `# # Short Descriptive Text in Telegraph Style`
2. Introduction: Comment lines describing what the example demonstrates
3. Section headers: `## Subheading` in comments
4. Imports: stdlib / third-party / BayBE / example utils (same ordering as main
   codebase)
5. SMOKE_TEST: `SMOKE_TEST = "SMOKE_TEST" in os.environ` then conditional
   constants: `N_DOE_ITERATIONS = 2 if SMOKE_TEST else 20`. Smoke values may only
   reduce cost and must keep the current smoke regime (batch 1 stays 1, >1 stays >1;
   at least one Bayesian step; >=2 MC runs if aggregated) as well as values
   referenced in the prose. Note that the docs render smoke values.
6. Constants: `SCREAMING_SNAKE_CASE` (`DIMENSION`, `BATCH_SIZE`)
7. Inline docs: Explanatory comments between code blocks
8. Print results: `print(recommendation)`
9. Fake measurements: Non-simulation examples use
   `recommendation = add_fake_measurements(recommendation, campaign.targets)`
10. File outputs: Guard `plt.savefig(...)` with `if not SMOKE_TEST`.
## Purpose
The purpose of the examples are to demonstrate how to use BayBE and its component.
Ideally, an example should not simply show a feature, but embed the feature into an
interesting and meaningful use case. This style is not yet followed by all examples.
The desired style is demonstrated best by the following examples:
- `Transformations/laser_tuning` demonstrates the use of transformations for a laser tuning example
- `Mixtures/slot_based` uses a specific example for demonstrating how to set up a search space for mixture problems.
## Cross-References
You can embed Sphinx admonitions and cross-references in comments:
"# See {class}`~baybe.campaign.Campaign` for details."

## Directory Layout
Organized by category (`Basics/`, `Backtesting/`, `Constraints_Continuous/`,
`Multi_Target/`, `Serialization/`, `Transfer_Learning/`, etc.). Each category has a
`*_Header.md` for the docs toctree. Shared utilities in `examples/utils.py`.