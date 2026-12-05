# Integrated research runtime

This isolated runtime collects public survey candidates, dispatches actual scientific
tasks under a fixed request budget, and records local-image candidates without
sending their coordinates outside the machine. It does not submit reports, write
the production archive, or allocate production discovery numbers.

## Run

From the integration worktree, using an environment with the project dependencies:

    python -m astroscout.integrated_runtime --state ../outputs/integration-20261205/research-v2 --extra-brokers --fetch-xmo --fetch-corona --budget 24 --targets 4

For five-hour research cycles, add --daemon --interval 18000 --calibration-every 8.
Calibration cycles use one public object, issue every scientific task even if a
partial result would normally stop the planner, and only admit a complete,
version-matched trace to the cohort. The model remains a fallback until sufficient
survey-specific training evidence exists. Local FITS input may instead be supplied
with --xmo-root and --corona-root; these are separate from the fresh acquisition
options. --checkpoint explicitly enables the existing image detector for research
transfer inference; this is not a newly calibrated HMT classifier.

## Implemented safeguards

- Persistent public-source identity and provenance union; bounded discovery
  with explicit missing/limited coverage states.
- APES guarded enrollment and budgeted scientific dispatch. ATO reorders
  supported Gaia and SIMBAD routes after uncensored observations accumulate.
- Durable task repair trials, alternative task support sets and version-matched
  expected support restoration ranking. Scientific checks remain authoritative.
- Research-only fresh XMO and coronagraph acquisition, four-frame C3 screening,
  separate observation epochs, input and weight hashes, local image quality
  warnings, and per-method scores.
- Restart receipts and a frozen per-cycle configuration; empty reporting outbox.

## Validation and admission

2026-12-05: a bounded real run acquired 17 Rubin and 30 ZTF objects (22 from
Fink ZTF, eight from ALeRCE), used 13 HTTP attempts and four scientific tasks
with an eight-token logical budget. CASA had no trained survey at that point.
Lasair credentials were absent. This does not establish complete alert coverage.
A separate HMT test processed four real image pairs, loaded the existing PS1
checkpoint in every pair, and produced 2821 associated proposals, 138 with at
least two admitted nights. No proposed source is identified as a confirmed
discovery. Unknown filters and transfer calibration remain limitations.
Time-field validation handles the observed MJD-OBS=0 sentinel only when
corroborated by a valid absolute date field.

AEA experiments are stored in ../outputs/integration-20261205/aea-full-cohort
and aea-robust. The new adaptive policy did not beat the static comparator;
the validation-selected policy reverted to static. The 289-object 2025
cohort is previously evaluated, not a fresh independent holdout.

C2/C3 GPU training is a separate frozen campaign; no learned coronagraph
weights are enabled by this runtime. CCOR1/2 have classical research
screening but no verified native-image positive training cohort. No scientific
performance claim follows from a passing integration test. Use separate
real-data admission checks before any production cutover.

Final regression: 388 tests and 29 subtests passed. A separate live calibration
cycle used 31 HTTP attempts, exhausted its logical budget, admitted one complete
version-matched science trace, and kept the reporting outbox empty.

## Expected-value AEA and partial-evidence CASA

The validation-selected expected-value policy uses frozen BTS classifier probabilities and cross-fitted conditional future utility, rather than per-object hindsight maximization. Fit uses the disjoint policy split through 2022; select on 2023; evaluate previously examined 2024 (207) and 2025 (289) cohorts. At budget 6, 2024/2025 macro-F1: .5161/.5326 vs static .5171/.5283; mean logical cost 3.710/3.759 vs static 4.667. The three-seed 2025 paired F1 difference is .00435, 95% CI [-.00310,.01304]; cost difference -.908, CI [-.954,-.864]. The 144 archived callback and failure cases passed. These are research classifiers, not new independent blind evaluations. The external-provider pilot remains separate and does not establish adaptive superiority. Use ExpectedRuntime with a hashed classifier/policy/selection manifest and compatible evidence callbacks, or the replay CLI with --expected-dir. Results: ../outputs/integration-20261205/aea-expected.

CASA now has a partial-evidence prerequisite planner, with explicit Beta priors for missing history and claim-yield weights estimated only from audited subsets. No unattempted task is treated as failure. Learning errors are recorded separately and do not roll back scientific receipts. Full certificate planning is preserved after 64 eligible complete traces; unsupported outcomes fall back to the frozen partial-evidence model. Controlled replay: 128 randomly censored training cases, 64 disjoint test cases per regime. At budget 16, normal/shift net utility .3712/.2599 versus simple ordering .2355/.1187 and full CASA .3720/.2605. This is not a discovery-rate measurement. Live research cycle 3 investigated two Rubin targets, spent 16 logical units, made 28 HTTP requests and selected image/minor-planet tasks via the new quota planner. No new admissible partial-claim labels; one previously completed full trace retained. Zero outbox items.

Final regression: 390 tests and 29 subtests passed. No production cutover. XMO expansion is paused. Lasair remains optional for acquisition; missing independent broker evidence is not falsely certified as verified. Browser-based acquisition can be added later using validated source IDs and photometry; not implemented here.

## Live native-task AEA

Rolling UnifiedRuntime now fits a survey-specific LiveExpectedPolicy at cycle creation. Unlike the BTS feature-group classifier, the live policy uses actual audited outcomes from the six native evidence actions. Its two-step expected information reward includes resolution and bounded surprisal of an admissible outcome, with explicit smoothing, conditional context and logical acquisition cost. Missing actions are not observations. Current targets and outcomes at or after the frozen cutoff are excluded. On an empty corpus it uses an explicit neutral prior. CASA remains the primary scientific value objective; AEA can select a positive-value action only within 5% of the incremental CASA optimum under the allocated quota. Mandatory synchronization, calibration traces, terminal gates and conflict repairs are not overridden. Decisions, training digest and actual observations are persisted and exposed in cycle receipts. The 5% tolerance and two-step horizon are engineering choices; historical BTS weights and performance are not transferred or claimed for this native policy. No production cutover.

Live validation: two consecutive Rubin investigations used 16 and 12 HTTP attempts, each spent 7 of 8 logical units, and each recorded two AEA decisions. Cycle two used the two earlier observed task outcomes and a different frozen model digest. Both observed outcomes were unavailable in both cycles; they are retrieval outcomes, not scientific negative evidence. Actual selected tasks matched CASA in these two live cycles; a controlled test demonstrates an alternative selection under the regret bound. Full regression: 397 tests and 29 subtests passed. Results are stored in ../outputs/integration-20261205/live-aea/.

## Native local-image review scheduler

After the public-alert and image discovery stages, local_review.run schedules separate version-bound evidence tasks for C2/C3/CCOR and private XMO candidates. The local budget is separate from CASA and HTTP budgets. At equal waiting time it prioritizes actual measured support, with background-like/shared-motion flags reducing priority. Frozen per-cycle plans, attempt receipts, current task results and candidate payload digests provide bounded restart behavior. Unavailable or partial native results have at most three attempts; every attempt is retained. Predicted trajectory points are excluded from measured support. Native FITS remeasurement checks digest, exact exposure time, native/world coordinate consistency, aperture coverage and C3 bleed mask; it is a same-exposure diagnostic only. XMO uses local receipt integrity and verified-night support, not new remote requests. Default local budget 12, target limit 4. These are engineering parameters, not learned policy hyperparameters. Existing public alert APES/ATO/AEA/CASA remains separate.

API 1.1 includes public coronagraph discovery/list/review and read-only cycle retrieval, with fetch=false for backlog processing. No production deployment or report queue changes. Existing learned comet research weights remain separate and unadmitted. No automatic catalog/ephemeris exclusion or active acquisition is claimed. Real replay: historical C3 native FITS, 86 candidate tracks, 3 investigated, 9 tasks, 27 native aperture remeasurements, budget 15/15 and zero outbox; same-cycle restart reused receipts. No new celestial discoveries claimed.

## Joint mission planner (API 1.2)

An optional mission_budget activates a frozen cross-domain allocation before investigation. With both domains enabled, reserve three logical units for alert work and two for local-image work; distribute the rest proportionally to 1+sqrt(min(queue_count,64)), cap alert allocation at 64, and retain a single HTTP ledger. This is an interpretable engineering baseline, not a learned globally optimal policy. The queue-count input is prior registered candidates, not verified discoveries or unresolved-only counts. Each domain retains its existing evidence contracts, selection and scientific gates. The mission plan and actual charged units persist in the cycle receipt; same-cycle replay uses stored stages. API joint mission uses the public discovery workspace; the CLI can include private local XMO without exporting coordinates. No new model training, no production deployment, no report submission.

Real joint validation: 9 Rubin, 4 ZTF and 86 historical C3 proposals in one queue; 9 alert + 5 image logical units (14/18), 17/24 HTTP attempts, three native AEA decisions and three local review tasks; same-cycle resume passed; zero outbox. 405 tests and 29 subtests passed.
