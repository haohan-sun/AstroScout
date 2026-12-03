# Prospective scientific decision audit under selective follow-up

## Scientific motivation

Time-domain surveys rarely obtain independent labels for every alert. Follow-up and spectroscopy favor brighter and more interesting objects. The lack of a TNS report is not a negative astrophysical label, and the presence of a report is not independent proof of reportability. Retrospective accuracy computed only on followed objects can be strongly biased.

Relevant work: Learn then Test (https://arxiv.org/abs/2110.01052), Selective Conformal Risk Control (https://arxiv.org/abs/2512.12844), Conformal Selective Prediction with General Risk Control (https://arxiv.org/abs/2603.24704), and Risk-Controlling Predictive Sets for Time-Series Events Under Selective Observation (https://doi.org/10.3390/axioms15090706). These motivate risk-aware selective decisions, but we do not claim their probabilistic guarantees under astronomical selection bias. Our finite-cohort bounds require no assumptions about the missing-label mechanism. They do not provide a confidence interval for a future population.

## Method and endpoint

The primary unit is the first durably enrolled live review attempt of each eligible registered Rubin or ZTF object in a preregistered UTC interval. Already reported or excluded objects at enrollment and private XMO sources are not included. The study covers the registered-target cohort, not the entire alert stream. Runtime failures are recorded as abstentions; repeated reviews of one object do not inflate the sample size. An interrupted, uncommitted attempt may not be recoverable and must not be described as observed.

Before the interval starts, register a study ID, start and end time. The runtime freezes a SHA-256 fingerprint of the Python package, records the evidence and both decisions, and retains the first decision across later observation changes and process restarts. A code change stops enrollment into the study and records an error. A new study must be separately preregistered after the old study interval ends. Immutable checkpoint generations protect the ledger; the actual target filesystem must have passed deployment validation. A SHA-256 digest detects accidental changes, but does not authenticate a malicious operator or establish that an external provider supplied truthful evidence.

The reference label is independently adjudicated reportability at the frozen decision cutoff, not supernova classification or novelty inferred from a later TNS name. Define the adjudication rubric and independent reference data before commencing the study, and apply it consistently. Record a label of 1 only when the independent evidence supports reportability under that rubric at the cutoff; a label of 0 requires affirmative independent evidence of nonreportability. Unresolved, unobserved or insufficiently supported targets stay unlabeled. Later measurements may independently resolve what was present at cutoff, but later changes in a target or registry must not retroactively redefine the endpoint. The assessor should be blind to both methods' decisions. The ingestion schema checks source and timing attestations; it cannot establish the actual independence or expertise of an adjudicator.

The comparator is the preceding scientific assessment without the evidence-revision layer, using the same retrieved evidence. This is a paired assessment comparison, not a full end-to-end comparison with the submitted EAAI system or external brokers. Comparator computation failures are excluded from paired analysis, counted separately via the paired denominator, and must be reported. A missing snapshot produces abstention for both. The current decision remains governed by all existing scientific and reporting safeguards.

## Sharp finite-cohort bounds

For admitted targets let F be adjudicated negatives, U unlabeled targets, and A the total number admitted. The possible false-clearance fraction is [F/A, (F+U)/A], if A>0. The analogous interval for the deferred-positive fraction is based on known positives and unknown labels among deferred targets. Recall is bounded by assigning missing positives to deferred targets for the lower endpoint, and to admitted targets for the upper endpoint. Undefined ratios are represented as null, never as zero.

For the paired binary decision error difference (current minus baseline), agreement contributes zero irrespective of the missing label. An independently labeled disagreement contributes either +1 or -1. Let D be the signed sum over adjudicated disagreements, M the number of unadjudicated disagreements, N the number of available paired decisions. Then the sharp interval is [(D-M)/N, (D+M)/N]. No assumption of random labeling is needed for this finite observed cohort. This metric counts deferral of a truly reportable target as an error; report false-clearance and deferral separately to distinguish the asymmetric consequences.

With equal cost and successful independent adjudication, any unadjudicated disagreement shrinks interval width exactly 2/N, whereas adjudicating an agreement does not shrink this particular paired interval. Therefore disagreement-first selection maximizes guaranteed contraction for this metric at a fixed number of resolved labels. This is not a guarantee for actual follow-up costs, label availability, absolute false-clearance risk, nor an optimal audit policy for every scientific endpoint. A separate representative or exhaustive adjudication process remains necessary for absolute-risk assessment. The blind audit export hides decisions and grades, but sample selection can still bias an auditor who knows the allocation rule.

## Controlled validation

The exhaustive test enumerates every partial label assignment for four paired decision patterns and checks all reported intervals against all possible binary completions.

The simulation in research/evidence-revision/prospective_audit_simulation.json contains 500 synthetic cohorts of 200 objects each, deliberately selective label availability, and a budget of 20 additional successful adjudications. The mean paired error-difference interval width is 0.28314 initially, 0.24390 after random allocation, and 0.08382 after disagreement-first allocation (65.6% narrower than random). There are no containment violations in the simulated paired intervals. The naive labeled-only false-clearance estimate has mean absolute error 0.39893 under this constructed bias. None of these numbers measures AstroScout's astrophysical accuracy.

Reproduce with:

    python -m scripts.benchmark_prospective --output research/evidence-revision/prospective_audit_simulation.json
    python -m pytest -q

## Deployment and independent evaluation

The study is optional and runs in shadow evaluation mode. It never changes scientific grades, grants reporting permission, sends reports, or publishes private cohort records to a public repository. Create a private JSON config with study_id, start_utc and end_utc (timezone-aware; start must not precede registration). Add --study-config <private-config.json> to the live runtime command with verified durable checkpoints. The existing study is resumed from SQLite if the flag is omitted; do not change the code or dates inside a study. Each enrolled attempt is checkpointed before the runtime proceeds. Monitor prospective_study, prospective_decisions and prospective_error in status.json.

Create a blind, private audit list:

    python -m astroscout.prospective --state <private-state> --study-id <id> --blind-audit --audit-budget 20 --output <private-audit.json>

An independent reviewer returns a JSON array of records with decision_id, label (integer 0 or 1), source (independent_adjudication), blinded (true), evidence_ref and adjudicated_utc. Use actual independent measurements and review records; never auto-generate these labels. Omit unresolved cases. To select further audit cases, supply the previous labels file as --labels. Keep the private audit list, reference evidence and labels under access control. To evaluate:

    python -m astroscout.prospective --state <private-state> --study-id <id> --labels <private-labels.json> --output <private-evaluation.json>

Report sample coverage, missing labels, runtime failures, comparator availability and cohort integrity. Do not present the selected label subset as representative. Do not infer a prospective benefit before real independent adjudication. Preregister external baselines and an event-level matching protocol for future full-stream studies; cross-survey duplicates and correlated events must be addressed before population-level inference. Independent real-world evaluation and comparison with established selective-risk and verification methods are required for a high-impact publication.

Full local regression: 222 tests and 11 subtests passed with CUDA-enabled PyTorch 2.12.0+cu130.
