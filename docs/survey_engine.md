# Autonomous Survey Engine

This v0.6.0 component is a bounded, evidence-driven review engine. It does not
replace the existing V4–V6 experimental research modules.

## Run

Install with `python -m pip install -e ".[test]"`.

```bash
astroscout-survey --hours 48 --pages 2 --page-size 50 --rubin-limit 50 --max-objects 200 --output outputs/survey-001
```

ZTF discovery queries recent ALeRCE object pages by last detection MJD without
requiring a classifier or class. Rubin discovery uses the established Fink
tags. To broaden Rubin coverage, download an unfiltered export through the
Fink Data Transfer service and provide a JSON/JSONL seed list containing native
`r:diaObjectId` values. The engine retrieves their source histories by ID,
regardless of broker classification. This is not a full alert-stream consumer.

A seed file may also use a JSON array with `survey` and `oid` fields. Use strings
for IDs when exporting from spreadsheet or JavaScript programs; floating-point
identifiers are rejected. The tests use synthetic identifiers only.

```bash
astroscout-survey --followup-only --seeds targets.json --output outputs/followup-001
```

Explicit seed targets have priority over discovered targets. The discovery
budget is balanced across surveys. A truncated page, repeated page, failed
request or missing mirror context is recorded as incomplete coverage.

## Official TNS checks

Set `TNS_API_KEY`, `TNS_BOT_ID`, and `TNS_BOT_NAME` in the execution environment
using authorized bot credentials. Opt in with `--tns-limit 5`. The engine
performs a bounded, read-only cone query for top review candidates. Missing
credentials, a rate limit or a malformed response are not negative matches.
A positive search result is routed to known-report review; nearby objects
require manual positional confirmation. No submission endpoint is implemented.

## Evidence model

- Exact source ID deduplication; finite photometry; quality and motion checks.
- Separate full historical and recent-event night counts for ZTF.
- Per-filter historical median and MAD from at least ten pre-window nights,
  using corrected positive detections. This is an alert-sampled baseline,
  not a full forced-photometry light curve or proof of quiescence.
- Existing V3 Rubin same-band review and ZTF baseline review.
- Candidate review, follow-up required, astrometry review, known report,
  insufficient quality, unavailable and empty response are distinct states.

## Outputs

Use a new output directory for each run.

```text
outputs/survey-001/
  manifest.json
  ranked.json
  targets/
    rubin/<object-id>/sources.json
    ztf/<object-id>/sources.json
```

Exit status 2 indicates incomplete coverage and the output can still contain
usable evidence. Exit status 0 is not a discovery or all-sky completeness
claim. A human must verify the final event identity, image evidence, catalog
counterparts, moving-object ephemerides and official duplicate status.

This engine never writes to a remote repository by itself. For unattended
operation, use a private scheduler and archive adapter to reconcile immutable
run snapshots into one target directory per object. Keep credentials in
the scheduler's secret store. Do not put private candidates in public CI.

## Provider documentation

- https://science.alerce.online/services/ztf-database-api/
- https://alerce.readthedocs.io/en/latest/apis.html
- https://doc.lsst.fink-broker.org/services/api/diaobjectid/
- https://doc.lsst.fink-broker.org/services/data_transfer/
- https://www.wis-tns.org/content/tns-getting-started

## Validation

Run the offline CI suite before deploying. Real API behavior, full-stream
coverage, independent photometric evidence, HMT ingestion, and survey-level
discovery precision are not yet established by this release branch.
