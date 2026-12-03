# Autonomous numbered-candidate review (development branch)

Run after the private cloud survey refreshes its snapshots:

```sh
python -m astroscout.candidate_review --archive /private/candidate-archive --output /private/review-output/run.json
python -m unittest discover -s tests -p test_candidate_review.py -v
```

The reader consumes the existing targets.csv and cloud-followup/latest.json formats.
It requires exact numbered folders and never changes the private archive, old ratings,
or existing report records. Output is a proposed grade, recheck queue and report
preparation queue. A/B/C are priorities; R/P/D require explicit identity proof
(except the separate recorded historical external-report state). S requires all six
version-scoped checks, a fresh multi-night snapshot and a fresh official TNS
negative (15 minutes). A missing result, nearby match or mirror result cannot clear
a required check. Source versions hash exact IDs and content.

Optional per-target autonomous-review/evidence.json is a normalized evidence
interface: {"checks":{"image":{"state":"point_source_verified","oid":"...",
"version":"<source_version>","provider":"...","reference":"...",
"response_sha256":"<64 hex>","checked_utc":"<ISO UTC>"}}}.
Other required checks: history/event_verified, identity/reportable_event,
minor_planet/no_match_verified, non_detection/verified and tns/no_match.
This is an interface for trusted provider adapters, NOT an invitation to fabricate
evidence. It is not an authenticity verifier; producer-side verification and
archived raw responses are still required. See candidate_review.py for R/P/D
conditions. Existing cloud checks are not automatically promoted to these
assertions because their identity and observation-version binding varies.

The initial read-only implementation deliberately does not submit reports. The later persistent runtime and outbox described below add explicit report preparation and submission commands; actual Sandbox acceptance is still required.
No scheduled job or private archive write is installed by this branch.
The policy fixture experiment enumerates all 64 missing/complete masks; it
tests software readiness logic, not astrophysical precision or recall.

## Active review agent v2

The original read-only policy remains frozen. The development-only agent
refreshes every indexed candidate, tracks source-version changes, retries
unresolved tasks for up to five rounds and records full attempt payloads.
It covers Fink Rubin, ALeRCE ZTF, Fink ZTF cross-checks, broker mirror context,
TNS API/public search, Gaia, SIMBAD, VSX, NED, Pan-STARRS, forced/non-detection
photometry, epoch-specific SkyBoT, and source-specific FITS diagnostics.
The Rubin mirror is context, not independent imaging. Catalog coverage,
incomplete results, failed lookups and positive detections remain distinct.
Image sampling is at most six nights per candidate per run; no claim of
complete image coverage is made. ZTF Gaussian PSF diagnostics are a proxy.
The default MPC codes X05 (Rubin) and I41 (ZTF) are listed in the MPC October
2025 newsletter; override only for independently verified observing sites.

```sh
# Offline audit and training-label export:
python -m astroscout.review_agent --archive /private/candidate-archive --output /private/review-001

# Real retrieval, all indexed targets, three bounded rounds:
python -m astroscout.review_agent --archive /private/candidate-archive --output /private/review-002 --live --rounds 3 --workers 2

# Experimental ZTF-only priority training:
python -m astroscout.review_priority --output /private/ztf-priority.json

# Optional score for queue order, not scientific clearance:
python -m astroscout.review_agent --archive /private/candidate-archive --output /private/review-003 --live --priority-model /private/ztf-priority.json
```

Use a new private output directory each run. Output contains per-target
versioned JSON, response records and FITS, plus a manifest and a label
dataset. No private archive data are to be committed to the public code repo.
The historical label dataset distinguishes reported candidates, classified
supernovae and unknown cases. The model trains only on the historical replay,
uses the earliest eligible observation per object, excludes late positive
training labels from a chronological holdout, and measures a recorded-positive
vs sampled-unlabeled proxy. It must not be used as real/bogus ground truth,
calibrated probability, or a Rubin model.

The API advisor is optional (`--advisor`). Configure
`ASTROSCOUT_ADVISOR_URL` (an HTTPS chat-completions endpoint),
`ASTROSCOUT_ADVISOR_KEY` and `ASTROSCOUT_ADVISOR_MODEL`. It receives task
names and status codes, never object IDs, raw private records, paths or secrets.
It can only reorder the task allowlist, never skip tasks, change grades or
execute arbitrary Git/shell commands. Calls fail back to deterministic ordering.

`--write-archive` / `--commit-archive` are explicit local publication options
for the compact generated summary only; a clean named Git branch is required
for commit. Numbering conflicts and unindexed folders block publication.
No push, overwrite of human grades, renumbering, deletion or production TNS
submission occurs. Legacy unindexed XMO entries are audited but require
an XMO-specific retrieval adapter and registry reconciliation before full review.
The standalone v2 command is retained for bounded diagnostic reviews. The newer persistent runtime adds stricter native image diagnostics and a narrow experimental Rubin candidate route; it does not establish general-purpose classification or automatic reportability.
Do not interpret a lower automated grade as an astrophysical rejection.


## Persistent runtime (development branch)

Use the deployment guide for the current service entry point. The SQLite registry imports indexed Rubin/ZTF candidates and recognized legacy Xingming folders, allocates permanent identifiers transactionally and records attempt history. Completed tasks may be reused only for the same observation version and within their freshness interval. An interrupted checkpoint explicitly invalidates prior approval and payload data; the outbox recomputes the scientific decision and version before sending. Offline audit does not poll network receipts.

The runtime distinguishes retrieval completion from scientific completeness. S is report preparation eligibility, not a verified astronomical classification or a TNS receipt. The narrow Rubin path requires all six policy checks and has a synthetic positive-path test; representative independent real-data validation is still required. ZTF original alert packets are bound to exact source and exposure IDs, but authentic cutouts without WCS/masks remain insufficient for native image clearance. Optional local Xingming FITS follow-up measures signed difference flux at a WCS-verified position; missing calibration and conflicting timing remain explicit limitations.

The daemon does not send reports automatically. TNS Sandbox and production are separate, each submission requires an exact payload digest approval, and production requires a current scientific gate, matching Sandbox acceptance, explicit enable flag and fresh official duplicate search. A crash after send intent is reconciled rather than blindly retried.

Private archive export uses a dedicated Git checkout and explicit opt-in remote publication. It does not force-push or overwrite existing human-authored evidence. Credentials and unpublished observations must remain outside this public repository. The experimental model registry can train candidates and assess independently confirmed prospective labels, but no automatic scientific model promotion is enabled.

See [deployment instructions](../deploy/README.md) for commands, limits and outstanding acceptance checks.

## Evidence revision and durable cloud safety

The latest development runtime adds a versioned evidence dependency graph, exact exposure-level photometric witnesses, conflict-driven claim withdrawal and bounded repair-outcome learning. See [methods and experiments](evidence_revision.md). Discovery numbering now requires a verified durable checkpoint lease; XMO external coordinates are default-deny. See [deployment acceptance and restore procedure](../deploy/README.md). These gates do not establish scientific correctness or imply a successful real submission.
# Live evidence revision

The Rubin tag replay retains withdrawal timestamps and gives a withdrawal
precedence over stale copies of the same source ID. When a tagged target has
a local latest history, its withdrawal survives a later stale replay. Tag
selection is bounded and still may miss an object after the broker stops
returning its tag. Silence is an unavailable observation in this path.

The official TNS read-only lookup checks the success code and result type
before interpreting an empty list. It accepts both documented result
envelopes. The public directory cache checks contiguous hourly exports,
including the published short time-range syntax.
