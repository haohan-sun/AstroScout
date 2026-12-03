# Dependency-aware budgeted scientific evidence acquisition

## Scope and motivation

This optional experimental policy models task-resolution utility rather than
astrophysical truth. It is a follow-up to the existing evidence revision system,
not a replacement for its scientific eligibility or reporting gate. Related
research includes active feature acquisition (IJCAI 2026 survey,
https://ijcai.org/proceedings/2026/860), Active-Acquisition POMDPs (AISTATS 2025,
https://proceedings.mlr.press/v258/li25h.html), and stochastic Boolean function
evaluation (https://arxiv.org/abs/2208.03810). Exact finite-state planning and
dependent outcome models are established techniques. The contribution under
investigation is their adaptation to revisable scientific evidence prerequisites,
provider availability and durable scientific review. Novelty over the broader
literature is not established by this implementation alone.

## Model

After mandatory synchronization, let R denote the set of completed and
admissible retrieval tasks, A the not-yet-attempted available tasks, b the
remaining integer cost tokens, and H the observed success/failure outcomes.
Cached valid results can contribute to R, but are not observations of current
provider availability in H. A weighted bundle utility U(R) sums nonnegative
weights for completed prerequisite sets, including history+image and all-task
resolution. These bundles are retrieval prerequisites, not positive scientific
claims. We use explicit heuristic cost tokens and weights; they are neither
measured latency nor scientifically calibrated decision losses.

Under a fixed finite distribution over the six binary task-resolution outcomes,
the Bellman recursion is

    V(R,A,b,H) = max(U(R),
      max over a in A with c(a)<=b of [
        q(a|H) V(R union {a}, A-{a}, b-c(a), H union {a=1})
        + (1-q(a|H)) V(R, A-{a}, b-c(a), H union {a=0})
      ])

Memoization enumerates the reachable finite states. Induction on the number of
unattempted tasks proves optimality for this specified model: the base case has
no feasible action, and every feasible first action has exactly two conditional
continuations whose optimal values are given by the induction hypothesis.
This is not an optimality guarantee for the real survey, arbitrary task
dependencies, changing provider state, variable query costs, or astrophysical
risk. In reality later evidence can invalidate earlier results; the runtime
re-audits and replans against its current admissible evidence.

The independent baseline uses smoothed marginal completion estimates. The joint
model enumerates 64 outcome masks with symmetric pseudocount mass 4.
The joint model is only considered with at least 30 full first-round cohorts.
The latest fifth of historical cohorts is held out; a heuristic threshold of
0.02 nats per cohort in log-loss improvement determines whether to use the joint
model, after which the selected distribution is refitted on all earlier cohorts.
No predictive guarantee is claimed for future distribution shifts.

Full nonbudgeted first rounds record one mask per object/version, only when all
six actions were actually attempted for the same version. A budgeted selection
does not fill missing actions with zero and does not train the joint model.
The runtime uses earlier complete cohorts from other objects of the same survey.
Repeated versions can still be correlated; this is an empirical availability
model, not independent population sampling. The evaluation below separates
objects and time. Actual elapsed adapter time is logged separately.

## Controlled experiment

The benchmark uses 12 independent seeds, 128 simulated training cohorts per seed
and exact evaluation over all 64 outcomes of four constructed test distributions.
Costs and utility are the fixed implementation defaults. Five budgets and nine
policies are evaluated (including a true-distribution oracle for simulation only).
At budget 12, the mean terminal utility is:

| Setting | Fixed | Greedy | Independent exact | Joint exact | Selected exact | Oracle joint |
|---|---:|---:|---:|---:|---:|---:|
| independent | 3.6000 | 3.6000 | 4.8950 | 4.8869 | 4.8950 | 4.8950 |
| common_outage | 3.2410 | 3.2410 | 4.8554 | 4.8475 | 4.8475 | 4.8612 |
| complementary_regimes | 2.6600 | 2.6600 | 4.2389 | 4.3605 | 4.3522 | 4.3758 |
| distribution_shift | 3.2410 | 3.2410 | 4.8467 | 4.7415 | 4.7514 | 4.8612 |

These results illustrate complementarity and the possible benefit of dependence
modeling. The independent planner is competitive; a distribution shift degrades
the selected joint model relative to independent exact planning. The held-out
check cannot predict a future regime change. The experiment is synthetic,
not evidence of real-world discovery precision or query-time savings.

Reproduce:

    python -m scripts.benchmark_acquisition --output research/evidence-revision/acquisition_simulation.json

## Deployment and empirical evaluation

The normal runtime behavior is preserved unless the operator explicitly passes
--acquisition-budget <0..100>. This is a per-object, per-cycle token budget,
excluding mandatory synchronization. In this experimental mode a task is
attempted at most once per cycle and no advisor call is made to reorder actions.
It is not a wall-clock deadline; individual tasks may perform multiple network
requests. An unattempted, failed or inadmissible mandatory task remains pending
and cannot produce reporting permission. Revisions and scientific admission
continue to be computed from actual evidence. Do not treat the planner's utility
or estimated task probabilities as a candidate grade or probability of discovery.

Keep collecting unbiased-by-budget full-first-round outcomes by running the
default mode. The offline evaluator takes the earliest cohort per object,
splits chronologically with no shared timestamps between training and test, and
does not use test outcomes to select the model. It emits aggregate results only.
It refuses to score fewer than 30 training and 10 held-out objects.

    python -m scripts.evaluate_acquisition_cohorts --state <private-state-dir> --survey rubin --output <private-evaluation.json>

The new real-cohort evaluation requires actual accumulated records; no such
prospective result is claimed in this release. This cohort remains selected by
the registration and full-review process, not a census of alerts. Evaluation is
offline retrieval-utility replay, not a prospective causal comparison or
scientific-risk validation. A future prospective study must freeze weights,
baselines and endpoints, compare realized costs and scientific outcomes, and
separately account for missing independent labels and selection bias. Existing
prospective studies must keep their original package version to avoid changing
their preregistered method fingerprint.

Full local regression: 239 tests and 11 subtests passed with CUDA-enabled PyTorch 2.12.0+cu130.
