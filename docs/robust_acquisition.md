# Distribution-shift stress test and conservative ZTF temporal evidence

## Conditional ambiguity planner

The previous nominal joint planner relies on estimated conditional completion probabilities. Correlated service failures and changing provider availability can invalidate those estimates. We implement an experimental robust Bellman planner, drawing on Iyengar's Robust Dynamic Programming (https://doi.org/10.1287/moor.1040.0129), Nilim and El Ghaoui's robust MDP work (https://people.eecs.berkeley.edu/~elghaoui/pubs_rob_mdp.html), and the discussion of rectangular ambiguity in Mathematical Programming (https://doi.org/10.1007/s10107-025-02297-y). This is an adaptation of established robust decision theory, not a claim that robust dynamic programming is new.

For each feasible task and observed binary outcome history, construct a conditional probability interval from global and recent independent/joint models. Joint models are admitted only by the earlier historical log-loss check. The recent window contains at most 32 complete cohorts. A fixed contamination parameter epsilon=0.05 expands the minimum and maximum conditional probabilities: lower=(1-epsilon)*min(q), upper=(1-epsilon)*max(q)+epsilon. This is a chosen ambiguity envelope, not a confidence interval. It does not guarantee that the next real provider regime is covered.

The robust recursion maximizes the minimum expected terminal bundle utility over this state-action rectangular interval family. For each action, the inner minimum of q*V_success+(1-q)*V_failure occurs at the lower endpoint when V_success>=V_failure, otherwise at the upper endpoint. Backward induction gives the optimal value for the specified rectangular model, one attempt per task, fixed integer cost tokens and nonnegative bundle utility. The value lower-bounds the expected utility of this policy under any fixed model whose relevant conditionals belong to the intervals. It does not bound scientific false-report risk, latency or accuracy, and is not an exact solution of a nonrectangular global ambiguity problem.

The optional runtime flag --acquisition-robust requires --acquisition-budget. Default full review and nominal experimental acquisition are unchanged; no scientific gate is relaxed. Replanning against revised evidence can break the idealized static binary model, so the formal guarantee applies to the planning model rather than the full live system.

## Prequential controlled evaluation

Each of 12 random seeds begins with 128 synthetic cohorts. Six successive regimes each have 32 new full-cohort outcomes. At each block, all policies are fitted only to previous blocks, scored by exact expected utility under the constructed current distribution, and only then receive the 32 new observations. The regimes include stable, complementary, common outage, repeated common outage, an unseen reversal and a return. This is a controlled simulation with heuristic weights and cost tokens, not a replay of actual provider responses.

| Budget | Policy | Mean across blocks | Worst block mean |
|---:|---|---:|---:|
| 8 | global_selected | 2.4230 | 2.0141 |
| 8 | global_independent | 2.4075 | 2.0750 |
| 8 | recent_selected | 2.3707 | 1.8599 |
| 8 | robust | 2.3939 | 1.9490 |
| 12 | global_selected | 4.4328 | 3.4883 |
| 12 | global_independent | 4.4329 | 3.4885 |
| 12 | recent_selected | 4.3453 | 3.4097 |
| 12 | robust | 4.3897 | 3.4430 |
| 16 | global_selected | 5.0580 | 4.1194 |
| 16 | global_independent | 5.0353 | 4.1205 |
| 16 | recent_selected | 4.9716 | 4.0089 |
| 16 | robust | 5.0235 | 4.0783 |

The robust policy does **not** outperform the global nominal policy in average or worst-block mean utility on this protocol. In particular, at budget 12 its average utility is 4.3897 versus 4.4328 for global selected, and its worst-block mean is 3.4430 versus 3.4883. The robust approach is retained as an opt-in research baseline, not promoted. The uncertainty envelope gives a mathematical guarantee only within its assumed family; it is not evidence of improved robustness under unmodeled shift. The protocol and all negative results are preserved.

Reproduce:

    python -m scripts.benchmark_robust_acquisition --output research/evidence-revision/robust_acquisition_simulation.json

The offline acquisition cohort evaluator also includes robust and recent-only policies. The existing historical astronomical trace has 53 provider probes in eight groups, not complete six-task outcomes. It cannot train or validate the new availability model; no unqueried task is encoded as failure.

## ZTF temporal witness

The additional ZTF diagnostic uses only positive difference detections, exact candid identity, finite photometry, quality criteria and the same filter. It selects one measurement per filter and approximate UTC-noon night bin by reported uncertainty, not measured magnitude. It checks cross-night magnitude differences, with combined reported errors and a heuristic 0.05 magnitude systematic floor. Under an assumed Gaussian error model, two-sided tail probabilities are adjusted by Bonferroni over the tested pairs. A witness requires an adjusted five-sigma-equivalent tail threshold and at least 0.5 magnitude difference. Repeated alerts are not additional night measurements. Leave-one-night-out sensitivity is evaluated for small samples, and coverage is explicitly recorded when the comparison budget truncates observations. Distinct night bins do not establish independent instrumental systematics, and the Gaussian error heuristic is not validated as a calibrated probability.

This diagnostic is recorded in the evidence graph without changing the Rubin gate or granting ZTF reportability. A lack of a witness is not a negative scientific classification.

## Frozen public historical replay

The original trace and label SHA-256 digests are checked without changing the source files. This is the positive-enriched November 2022 trace already in the repository: 188 ZTF objects, 859 measurements, 80 known SN labels and 108 unlabeled background objects. The following compares same-band evidence using only observations earlier than the archived TNS report timestamp, versus using the full trace window. Observation MJD is not delivery time, and this is not a prospective lead-time study.

| Cohort | Objects | Rows | Two quality nights | Same-band pair | Witness | All leave-one-night-out tests survive |
|---|---:|---:|---:|---:|---:|---:|
| Known SN before report timestamp | 80 | 190 | 23 | 20 | 1 | 0 |
| Known SN full window | 80 | 745 | 76 | 74 | 15 | 5 |
| Unlabeled background full window | 108 | 114 | 0 | 0 | 0 | 0 |

Five known SN have no recorded pre-report observations in this trace. Only one has the strict witness before its archived report time. The background cohort is predominantly single-epoch and has no same-band cross-night pairs. It is not a negative-class control, and no precision, specificity, discovery recall or classification accuracy is inferred. The strong temporal witness is therefore unsuitable as a mandatory early-discovery criterion. The next scientific evaluation should obtain actual pre-event forced photometry or nondetection limits and independent labels with event-level time/position matching.

Reproduce:

    python -m scripts.replay_ztf_witness --input research/verification-replay/trace_rest --output research/evidence-revision/ztf_witness_replay.json

Full local regression: 246 tests and 11 subtests passed with CUDA-enabled PyTorch 2.12.0+cu130. The live deployment and prospective scientific validation remain separate acceptance requirements.
