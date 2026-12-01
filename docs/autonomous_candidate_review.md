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
