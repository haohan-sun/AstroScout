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

## Credential-optional scientific lookup

The automatic lookup engine prefers the authorized TNS API if bot credentials
are configured. Without a key, it queries the official public HTML search,
checks the echoed coordinates, units and radius, parses nearby records, and
requires an explicit verified empty-result message before recording no match.
If neither route succeeds, the broker mirror can supply advisory evidence only.
A positive mirror match conflicting with an official negative is retained for
manual review. Rate limiting is respected; no login or CAPTCHA is bypassed.

```bash
astroscout-lookup --ra 210.9107 --dec 54.3117 --radius 10 --output outputs/lookup.json
```

Public Gaia DR3 TAP, VizieR (Gaia fallback and VSX), SIMBAD TAP and mirror,
NED TAP, Pan-STARRS DR2 cone search and epoch-specific SkyBoT lookup do not
require a personal API key. For moving-object evidence, provide the actual
observation Julian day and MPC observatory code with `--epoch-jd` and
`--observer`. Pan-STARRS coverage is explicitly limited by declination.
A nearby catalog object is evidence, not proof of the candidate's identity.
Provider failures, conflicting evidence, missing coverage and successful
queries are kept separate; sources, query timestamps, parameters and response
hashes are retained where available.

The survey command defaults to three TNS and one catalog lookup per run;
`--tns-limit` and `--catalog-limit` control this budget. The private archive
scheduler can use the same library without a TNS account. The implementation
uses known provider adapters and fallback rules, not unrestricted web search
or an LLM browser. Live availability and HTML parsing are provider-dependent;
no automated discovery report is submitted.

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
