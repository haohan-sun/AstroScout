# AstroScout II research manuscript — revised

This English two-column LaTeX draft emphasizes the evidence-centered research architecture, physical inference, autonomous verification and finite-cohort auditing. The author line is provisional. The main paper is main.tex; build with pdflatex twice or latexmk -pdf from this directory. No TeX engine was present on the local Windows runner; compile and visual PDF preflight are outstanding. All included tables derive from the actual replay JSON. The Meyer figure is derived from original hash-checked FITS, using published labels only for post-search overlays. It is not a synthetic illustration.

## Core experiment: longitudinal scientific verification

The paper now focuses on the operation that distinguishes a persistent scientific reviewer from a classifier: updating a claim when the evidence changes. The actual review_one implementation is exercised with controlled provider responses in 192 paired episodes. Full refresh repeats seven tasks per episode; cache-only reuses the prior records with the same final gate but no saved repair plan; persistent revision repairs the contradicted task after synchronization. Outcomes: full refresh 1344 attempts, 96/96 recovery, 96/96 unresolved blocked; cache-only 192 attempts, 0/96 recovery, 96/96 blocked; persistent revision 384 attempts, 96/96 recovery, 96/96 blocked. The one-round task count reduction is 71.43%. These are controlled software experiments, not real provider timing or independent astrophysical event labels.

The manuscript differentiates the prior APES and ATO research foundations from the new claim-revision contribution. APES/ATO retrospective policies are not claimed as the live implementation evaluated here. The earlier classification and comet experiments are complementary physical-diagnostic tests.

## Supporting comparisons (2026-12-03)

- Same 2018 training cohort (2837 objects), 2021+ development cohort (709), same 6/12/24/64-night budgets, logistic regression, random forest and histogram gradient boosting. Fit models on training only; descriptive paired stratified bootstrap 1000 resamples. Rich statistical features are strong. Physical augmentation improves six-night AUC for all three classifiers; gains at longer budgets are mixed. The development cohort is previously observed; these are not external published-model checkpoint comparisons.
- Motion: 5/12 peak linkage, 10/12 linear stack, 11/12 quadratic stack, on the same 12 controlled injections into nine existing registered C2 images. No independent comet population or matched false-alarm-rate measurement.
- Recomputed early-evidence v2 synthetic model contrast (3000 trials). Strong contrasts for quiet signed 499/500, persistent signed 0/500, faint persistent signed 480/500 against the full persistent alternative. The last result demonstrates why the alternative amplitude matters. These are model contrasts, not classifier labels. Historical v1 packet results remain provenance and are not used as v2 results.

## Reproduction (repository root)

    python -m scripts.benchmark_longitudinal_revision --output <new-json>
    python -m scripts.benchmark_manuscript --cache <rich_features_v1.json> --reference research/evidence-revision/value_stopping_replay.json --output <new-json>
    python -m scripts.benchmark_sungrazer_acceleration --fits <Meyer-fits/c2> --output <new-json>
    python -m scripts.benchmark_early_evidence --output <new-json>
    python -m scripts.plot_meyer_manuscript --fits <Meyer-fits/c2> --labels <native-labels.json> --replay research/sungrazer/meyer_integration_replay.json --output <new-png>

The evidence manifest lists SHA-256 digests. Preserve compact experimental results including negative controls and source data provenance. The one incomplete new JSON from a NumPy scalar serialization failure was removed and replaced after successful rerun. No original FITS, user data or existing research caches were deleted. No prospective metrics are fabricated or included. The first EAAI paper and production Bot are unchanged.

## Before submission

Complete the 30-day frozen prospective study and independent adjudication, external compatible classifier comparisons and event-level comet recovery/false-alarm evaluation. Resolve author list, affiliation and target journal format. Check the real image figure and final PDF layout. Keep the claims aligned with the measured protocols.

The current review now blocks contradictory persisted source identities and mismatched version digests, retains previous same-version dependency information for repair ranking, and stops dependent queries when synchronization fails. The last change preserves all unresolved tasks for subsequent retries. No user data or original research evidence was removed.

## Claim-aware acquisition revision

CASA optimizes the expected utility of actual rule-backed scientific conclusions rather than query completion. With 128 training traces and 64 held-out episodes in each of two controlled response regimes, with six policies and three budgets, the 22-token comparison obtains the same terminal decisions with 23.0% / 28.9% fewer logical tokens versus the earlier retrieval DP. Greedy and open-loop comparators share the same claim model. See docs/scientific_acquisition.md and research/evidence-revision/scientific_acquisition_replay.json. The real runtime records eligible full traces; the new policy is experimental, not deployed.
