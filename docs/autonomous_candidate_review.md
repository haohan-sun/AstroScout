# Autonomous numbered-candidate review (development branch)

Run after the private cloud survey refreshes its snapshots:

```sh
python -m astroscout.candidate_review --archive /private/shunbianyuan --output /private/review-output/run.json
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

The initial implementation deliberately does not submit reports. A future
adapter must produce complete TNS payloads, recheck official identity and
duplicate status, use a persistent idempotent outbox and poll submission
replies. Validate in TNS sandbox before enabling production credentials.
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
python -m astroscout.review_agent --archive /private/shunbianyuan --output /private/review-001

# Real retrieval, all indexed targets, three bounded rounds:
python -m astroscout.review_agent --archive /private/shunbianyuan --output /private/review-002 --live --rounds 3 --workers 2

# Experimental ZTF-only priority training:
python -m astroscout.review_priority --output /private/ztf-priority.json

# Optional score for queue order, not scientific clearance:
python -m astroscout.review_agent --archive /private/shunbianyuan --output /private/review-003 --live --priority-model /private/ztf-priority.json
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
The agent emits diagnostic evidence only; image WCS/mask validation, event-level
identity, historical interpretation, complete non-detection constraints and
a persistent submission outbox are not yet implemented as trusted assertions.
Do not interpret a lower automated grade as an astrophysical rejection.
