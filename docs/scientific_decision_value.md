# Decision value of scientific evidence

The finite hypothesis planner in scientific_value.py replaces a task completion
score with a specified loss for scientific decisions, including defer. Given a
joint distribution of hypotheses, initial context and potential diagnostic
outcomes, it conditions on exactly the observed outcomes. For a remaining
integer budget, it minimizes terminal Bayes risk or the immediate cost plus
conditional future risk. All actions are one-shot in this model. Required
evidence and unavailable outcomes constrain terminal decisions. Retraction is
represented by recomputing from the remaining admissible observations, not by
subtracting an approximate posterior increment. It does not authorize reports.

The XOR control shows why multi-step value matters: two individually
uninformative unit-cost tests together identify the hypothesis. With defer
loss .3 and price .04, the exact cost is .08; the one-step risk policy defers.
An independent exhaustive tree implementation verifies the small-model solver.

## Real photometry experiment

Use the existing hash-verified rich_features_v1 cache and identical 6137
object temporal cohort. Three tasks compute simple history statistics,
rich variability statistics and independent/OU predictive diagnostics from
the SAME six prior nights. These are not independent observations or actual
network queries. Costs (1,2,3) are explicit assumed tokens. Loss rows
correspond to predicting AGN, predicting SN and deferring:
[[0,1],[2,0],[.25,.25]]. Evaluate balanced class loss plus price times cost.

Discrete planner: fit each diagnostic scoring model on 2018, estimate a
smoothed joint scenario distribution on 2019, choose the strongest fixed
subset on 2020, evaluate 2021+ (333 AGN, 376 SN). All subsets are compared.
The exact method does not dominate. At prices .01/.03/.06, balanced total
loss is .2582/.2540/.2990 versus .2212/.2612/.2953 for the selected fixed
subset. Always defer costs .25. At .03, exact reduces mean tokens from
2 to 1.625, with lower coverage (.573 vs .625); it still exceeds defer loss.
The full-budget entropy and completion methods spend six tokens. These
findings are not a claim of a better classifier.

Continuous comparator: fit eight subset models in 2018, calibrate in 2019,
fit backward continuation regressions in early 2020, select fixed/adaptive
policies in late 2020, evaluate the same 709 development objects. At
price .01 the learned method has total loss .2326 with 4.172 tokens versus
.2296 with 2 tokens for the selected fixed rich-statistics subset. The
validation-selected policy is fixed at .01/.03 and defer at .06. Thus coarse
discretization alone does not explain the lack of general adaptive gains.
The score-based models and continuation regression remain research
comparators, not a deployed policy.

The evidence files preserve all price conditions, errors, coverage,
costs, and descriptive paired bootstrap intervals. These are observed
development-cohort experiments. Actual scientific utility must come from
independently adjudicated outcomes and measured costs. The claim-based
reviewer has a separate endpoint: rule-backed claims obtained under
controlled provider replies, not physical-class posterior loss.

Reproduce from repository root:
  python -m scripts.benchmark_scientific_value --cache <rich_features_v1.json> --reference research/evidence-revision/value_stopping_replay.json --output <new-json>
  python -m scripts.benchmark_continuous_value --cache <rich_features_v1.json> --reference research/evidence-revision/value_stopping_replay.json --output <new-json>
