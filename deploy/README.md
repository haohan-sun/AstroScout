# Candidate-mode deployment

For a future rollout, replay TNS responses and a Rubin withdrawal against the
new commit in a separate checkout, then compare its result with the pinned
survey revision in read-only mode. Promote only after the replay and scheduled
run checks pass. Roll back by restoring the prior pin and retaining both audit
logs. No state migration is required for the TNS directory cache.

Run the coronagraph search in a separate research checkout with staged public
FITS and a separate output directory. The optional GPU reranker is offline
and requires the learning dependencies. Keep the scheduled survey on its pinned
revision and leave all report controls in force.

Do not enable production TNS submissions until the real sandbox round trip,
instrument mapping, science validation, and operational soak tests pass.
Install the code in a dedicated checkout, use Python 3.11+ and pip install -e
'.[test]'. Run the full test suite. Configure a dedicated private archive
checkout with its own Git credentials; do not share an active human worktree.
Create /var/lib/astroscout and /srv/astroscout/archive with ownership restricted
to the service user. Copy and fill bot.env.example outside Git with mode 0600.

First run an offline audit:
python -m astroscout.bot_runtime --archive /srv/astroscout/archive --state /var/lib/astroscout

Next run a single live cycle, inspect status.json and the SQLite journal, and
only then install the service after editing the paths. The default service
does not write to the archive remotely and never submits TNS reports.
For automatic archive sync, a verified durable checkpoint directory is required in addition to --archive-remote and the private-repo verification token. See the checkpoint procedure below. Without it, discovery numbering and private publication stay disabled.
For API planning, add --advisor after configuring the endpoint. For weekly
experimental candidate training, add --train-trace /opt/astroscout/research/verification-replay/trace_rest.
The report config example intentionally contains no invented TNS IDs.

Inspect status.json for per-target review age, pending tasks, scan coverage,
outbox states and failures. Backups are private immutable per-cycle SQLite snapshots;
monitor disk growth and manage retention according to local policy.
A scan can be incomplete even when the process exits successfully. Rubin REST
tags are a selected stream, not complete alert coverage. XMO has default-deny external catalog/TNS queries and optional local image coverage/forced photometry via --xmo-root; fully calibrated multi-epoch event interpretation is still outstanding.
A narrow Rubin automatic S path is experimental and must be validated on
representative independent real positives/negatives before unattended reports.
ZTF cutout Gaussian proxies do not prove native WCS/mask validation.

TNS 2.0 outbox command: python -m astroscout.tns_outbox --state <state> status.
Queue a single explicit sandbox payload and approve its exact SHA-256 before
sending, then poll the returned report ID. No actual sandbox acceptance is
claimed by mock tests. A timeout or crash after send intent requires manual
reconciliation and must never cause automatic retransmission. Production
requires an exact prepared payload, current scientific gate, matching sandbox
acceptance, explicit enable flag, digest approval, and immediate official
duplicate check. Never place credentials in a code or evidence repository.

Dot may execute independent bounded read-only scheduled scans without a VM or Codex. Only a verified durable shared filesystem with a single-writer lease can enable numbered candidate mode. A Library file upload alone is not such a filesystem.
This directory is a deployment template, not an installed service.

## Original ZTF and Xingming evidence

The runtime reads matching AVRO packets from the private archive, validates exact object/source/exposure IDs, epoch, filter, position and photometry, and falls back to exact IRSA exposure metadata and a bounded alerts.tar.gz retrieval. Missing WCS or mask planes remain unverified even in authentic packets. Use --xmo-root with an explicitly designated local FITS directory to enable fixed-position reanalysis of Xingming candidates. Image coverage requires celestial WCS and unmasked pixels; unknown passband, contradictory times and uncalibrated counts are not silently promoted to reportable photometry. LASAIR_RUBIN_TOKEN enables the additional authenticated Rubin broker; Fink-derived mirrors do not count as independent broker corroboration. GCVS, Legacy Surveys DR10, AllWISE and 2MASS cone evidence is explicitly tracked. A catalogue no-match is not proof of exposure coverage.


## Pre-deployment acceptance checklist

| Check | Status |
| --- | --- |
| Persistent registry, restart recovery, numbered archive import and outbox state transitions | Local regression tested |
| Full local test suite (2026-12-03, Python 3.11, PyTorch 2.12.0+cu130) | 215 passed plus 11 subtests; no failures or skips |
| Original alert and local Xingming photometry | Real-data sample tested |
| Rubin automatic S candidate path | Synthetic positive-path tested; independent real-data validation outstanding |
| Additional catalogues and authenticated Rubin broker | Adapter implemented; live responses or credentials outstanding |
| TNS Sandbox round trip and verified reporting configuration | Outstanding |
| Private remote write and API advisor integration | Credentials and live acceptance outstanding |
| Multi-day runtime soak, coverage and recovery measurement | Outstanding |

Use a private state directory, monitor due-task age and incomplete windows, and size worker budgets against observed throughput. A five-hour full-registry pass is a target, not a guaranteed service-level result. The default systemd unit has discovery numbering, remote publication and submission disabled. Dot can supervise and inspect the service after connectivity has been established. Do not use this checklist as a claim of completed deployment.

To run all tests including PyTorch, install the learning extra in the test environment and run:

```bash
python -m pip install -e ".[learning,test]"
python -m pytest -q
```


## Dot issues #2, #3, #4 and safe scheduled execution

### Public read-only scan

```bash
astroscout-survey --hours 48 --pages 2 --page-size 30 --rubin-limit 40 --max-objects 20 --workers 4 --tns-limit 0 --catalog-limit 0 --output /private/new-run-directory
```

A new run writes an in-progress manifest before result persistence, then records complete or failed persistence. Exit code 2 denotes incomplete bounded coverage, not necessarily a persistence failure. Check manifest.persistence_state and ranked.json, and retain provider source JSON. In a real local re-run on 2026-12-03, 37 public Rubin IDs were identified and 20 inspected. All 20 raw source files, ranked.json and manifest.json were saved; coverage remained incomplete by budget. NumPy scalars are converted explicitly; exact integer IDs are preserved and NaN is rejected.

The read-only runner now claims its output directory before contacting a
provider. It records requested UTC bounds, per-provider states, deferred
objects, inspection failures, and the scope of optional TNS and catalogue
checks. Each completed object writes its own `inspection.json` and, when
available, its source history as soon as the request returns. After a run,
`followup-seeds.json` lists public objects deferred by the budget or needing
retry. For an interrupted run the seed file can still include objects with
a saved receipt. Check their per-object files before resuming.

Resume in a new output directory. Set the object budget to accommodate the
chosen public seeds, or divide a large seed file into smaller batches.
Use the latest `followup-seeds.json` for each round. It carries independent
TNS and catalog attempt counts so a repeatedly limited target cannot take
every round's budget. Equal counts use the existing scientific priority.
The counts control scheduling only and confer no scientific clearance.

```bash
astroscout-survey --followup-only --seeds /private/prior-run/followup-seeds.json \
  --max-objects 200 --tns-limit 0 --catalog-limit 0 --output /private/followup-run
```

The persistent Bot reports `scan_coverage` by provider in `status.json`.
Check `covered_lag_seconds`, `pending_age_seconds` and `retention_gaps` before
interpreting an empty discovery run. Saturated ALeRCE windows are retried
with a smaller time span. Older intervals beyond the bounded lookback are
recorded as gaps. Fink coverage applies to the configured tag queries.

### Priority Rubin watch

Maintain a JSON array of public Rubin DIA object IDs as strings. The watch
can run independently of tag discovery, and rotates through the list under
the configured per-run limit.

```bash
python -m scripts.live_transient_v2 --watch-only \
  --watch-list /private/public-rubin-priority.json --watch-limit 20 \
  --root /private/rubin-watch-output
```

Use a stable private output path for the cursor and per-object snapshots.
Inspect `watch.json` for newly seen, withdrawn, and changed evidence.
An empty or failed response preserves the previous evidence and reports an
unresolved fetch state. A later stale copy does not reverse a recorded
withdrawal. The watch does not require a candidate archive checkout or call
TNS. Watch-list membership is operator-controlled. Keep the Dot scheduled
version pinned while accepting the changes in a separate read-only run.

### Numbered mode: operator prerequisites

1. Use a clean, dedicated checkout of the canonical private archive, including all numbered targets. Verify the exact remote HEAD and repository privacy. Never reinitialize automatically after checkpoint loss.
2. Provide a private durable filesystem that survives replacement of the executor, supports an exclusive cross-process writer lock and atomic rename, and is accessible to every allocating job. Verify the behavior in the actual deployment environment. An ordinary Library upload, a local ephemeral directory or separate per-worker folders do not establish these properties.
3. Only on intentional first initialization, add --checkpoint-dir /private/durable/astroscout --initialize-checkpoint --canonical-archive-head <approved-full-commit> to a live runtime command. The checkpoint must be outside both archive and runtime state paths. Repository privacy verification requires ASTROSCOUT_ARCHIVE_TOKEN or GH_TOKEN. Do not reuse the initialization flag in scheduled commands.
4. Subsequent cycles use --checkpoint-dir without --initialize-checkpoint or a pinned old archive head. On a fresh local state directory, the runtime verifies and restores the latest immutable database and referenced image/model blobs automatically. A stale local generation, corrupt or absent pointer, missing evidence, or incomplete canonical archive blocks allocation. Reconcile rather than reset the numbering.
5. Before private publication, require the same writer lease for all allocating jobs. The standalone archive-sync and outbox mutation commands also require a verified checkpoint. A real TNS send durably checkpoints send intent before transport. Sandbox acceptance and explicit digest approval remain required; the daemon never sends. No new production credentials or submission were used in local tests.

Each completed cycle and new allocation advances an immutable generation. The pointer is updated atomically after integrity and hash checks. Local tests cover restore in another workspace, stale-generation rejection, multiple same-day backups, and corrupt blobs. Crash recovery and shared-filesystem locking still need validation on the target cloud storage. Keep a retention plan; full databases and cached evidence use disk space. External original XMO files must be separately retained.

### Private XMO coordinates

External TNS and catalogue queries are denied by default and marked privacy_blocked, not no_match. Local FITS reanalysis remains available. An optional --xmo-egress-policy file must be operator-approved, private, and outside public Git. Its schema is astroscout-xmo-egress-v1 with grants containing exact alias, object_id, survey, ra_deg, dec_deg, expires_utc, tasks, and destinations. Each grant must cover the full allowlisted destination set for the named task. Inspect astroscout/privacy.py for the current allowlist; do not grant wildcard or blanket permissions. No private target coordinates were transmitted during the regression tests.

### Research upgrade

See [Evidence Revision Graph and reproducible experiments](../docs/evidence_revision.md). The repair learner records observed, same-version task-resolution outcomes only, never treats a report or a failed query as a confirmed class, and cannot bypass the scientific gate. The local regression run passed 215 tests plus 11 subtests with CUDA-enabled PyTorch. Dot cloud acceptance, canonical archive credentials and storage behavior, representative real scientific labels and real TNS Sandbox acceptance remain outstanding.

### Incremental ephemeris verification

The private FITS cache directory also contains the exact-epoch SkyBoT cache. Keep this directory inside the durable checkpoint scope. Its original provider timestamps are preserved and expire after six hours. The cache never turns a failed request into a negative match. The status and generated archive distinguish last_completed_grade from current readiness. Unconfigured or rate-limited endpoints defer within a bounded review cycle. See docs/evidence_revision.md for request-count replay results.

### Optional prospective scientific audit

After validating durable storage, preregister a private study window using --study-config. The runtime checkpoints each first enrolled decision before continuing. Keep the code fingerprint fixed throughout the window; a change stops enrollment. Independent blind labels and evaluation are handled offline; see [prospective evaluation](../docs/prospective_evaluation.md). No automatic reporting or label generation is enabled. The existing Dot release remains pinned until its deployment acceptance is complete.

## Dot issues #5 and #6: original packets and catalogue fallback

ZTF now tries validated local packets, exact IRSA exposure packets, then the public ALeRCE original AVRO endpoint. ALeRCE uses app/avro+binary in actual responses. The fallback has a 2 MiB packet cap, no redirects, a binary MIME allowlist, AVRO magic and strict identity/physical-field verification; it retains original provider provenance and separate attempts. A provider rate limit defers remote original-packet retrieval for five minutes within the running adapter. Neither packet origin nor complete triplets imply native WCS or mask clearance.

Public Rubin/ZTF catalogue checks now use the IRSA gaia_dr3_source and NASA HEASARC aavsovsx fallback routes, retaining all attempts. VOTable QUERY_STATUS must be OK, schemas and returned cone coordinates must validate, and overflow or HTTP errors do not establish no-match. Private XMO still uses only its existing authorized remote hosts. The new destinations are NOT implicitly authorized for XMO.

### Local Milliquas v8

Stage the original author's complete ZIP at <state>/fits/_catalogs/milliquas.zip (https://www.quasars.org/milliquas.zip). Use the trusted, independently recorded SHA-256 of the actual approved archive, not a guessed checksum. Dot may reuse its already downloaded public artifact. Run:

    python -m astroscout.milliquas --root <state>/fits/_catalogs --sha256 <verified-full-sha256>

The loader validates the archive digest, bounded member sizes, ZIP member CRC, all 1,021,800 records, coordinates and names. It builds a spherical cKDTree in memory, including wraparound and pole handling. The public v8 release covers literature through June 30, 2023; a negative means only absence from that frozen catalogue, not current absence of an AGN. The ZIP and its manifest remain in private durable checkpoints; do not commit the full catalogue or private target coordinates to public Git. The local index can also query XMO without any external coordinate transfer. If the staged index is missing or invalid, the online VizieR route is attempted for public targets and failure stays unresolved.

Public live controls: the IRSA Gaia cone returned 15 verified rows, HEASARC VSX returned one RR Lyr row, and ALeRCE returned a 64,971-byte packet from a public replay object with exact identity and three cutouts. Its WCS/mask evidence was not verified; its packet has zero prior limits. The Milliquas author download returned HTTP 406 in the development environment, although Dot independently reported a successful full download. Full-release indexing of that file and the 3C 273 control remain Dot acceptance items. Synthetic local index tests verify release checksum, incomplete file rejection, wraparound, pole geometry and private-only querying. Do not mark #6 fully accepted until the staged file is actually validated in the target environment.

Latest development regression for the Dot fallback release: 231 tests and 11 subtests passed locally. This does not replace independent Dot cloud acceptance.

### Experimental acquisition policy

Keep the default full review policy for deployment acceptance and prospective cohort collection. Only opt into --acquisition-budget after baseline validation; it counts heuristic cost tokens, not seconds or individual API requests. The new policy does not enable automatic reporting or relax scientific evidence requirements. See [acquisition protocol](../docs/acquisition.md). Do not switch the code version during a registered prospective study.

### Optional robust acquisition research baseline

The --acquisition-robust flag requires --acquisition-budget. It uses the conditional ambiguity model and is not recommended as a production default: its prequential simulated utility did not outperform the nominal global policy. ZTF temporal witnesses are diagnostic only. Keep existing Dot acceptance versions pinned. See [method and negative results](../docs/robust_acquisition.md).

### Early evidence diagnostic

Early evidence is an assessment-only diagnostic using admissible prior forced measurements or exact anchor AVRO nondetection limits. Missing coverage stays unavailable. It does not change grades, the current acquisition policy or reporting authorization. Existing pinned deployments should not change versions during an active preregistered study.

### Predictive innovation diagnostic

The assessment can record a prior-only stochastic variability contrast for graph-admissible Rubin signed measurements. It is not a classifier or reporting gate and does not add outbound calls. The external ZTF nuclear-source benchmark is offline and requires the public ZIP archives and research dependencies; see [protocol](../docs/predictive_innovation.md). Do not change a pinned prospective study version.

### Research-only evidence-value stopping

The new cost-sensitive stopping study is an offline benchmark, not a production flag. The existing prospective audit adds local inbox coverage and timing; neither is equivalent to a complete broker stream or actual alert arrival. Maintain the pinned deployment until storage and source acceptance pass. See [research protocol](../docs/value_stopping.md).

### Offline current-cohort risk audit

After a preregistered study closes and durable storage is validated, use the private cohort audit session CLI to freeze the paired cohort and request blind random adjudication. The certificate is finite-cohort only and never permits automatic reporting. See [audit protocol](../docs/cohort_audit.md). Keep the existing deployment acceptance version pinned.

New closed-study audit sessions default to targeted false-clearance auditing. Use --design uniform for class-conditional risks; both are research certificates, never reporting authorization.

## Integrated development branch

The feature/science-integration branch combines the reviewed transient and comet heads. Follow [integration repairs](../docs/integration_repairs.md). Keep current scheduled Bot pinned; validate persistence and read-only recovery before a rollout. Comet screening remains separate and unverified.
