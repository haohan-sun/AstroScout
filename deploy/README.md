# Candidate-mode deployment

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
For automatic archive sync, add --archive-remote <verified private origin>
--archive-branch main after configuring a private-repo verification token.
For API planning, add --advisor after configuring the endpoint. For weekly
experimental candidate training, add --train-trace /opt/astroscout/research/verification-replay/trace_rest.
The report config example intentionally contains no invented TNS IDs.

Inspect status.json for per-target review age, pending tasks, scan coverage,
outbox states and failures. Backups are private daily SQLite snapshots;
monitor disk growth and manage retention according to local policy.
A scan can be incomplete even when the process exits successfully. Rubin REST
tags are a selected stream, not complete alert coverage. XMO has catalog/TNS
review and optional local image coverage/forced photometry via --xmo-root; fully calibrated multi-epoch event interpretation is still outstanding.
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

Dot may inspect health, review logs and initiate permitted development jobs,
but the daemon must run on a persistent VM or equivalent service host.
This directory is a deployment template, not an installed service.

## Original ZTF and Xingming evidence

The runtime reads matching AVRO packets from the private archive, validates exact object/source/exposure IDs, epoch, filter, position and photometry, and falls back to exact IRSA exposure metadata and a bounded alerts.tar.gz retrieval. Missing WCS or mask planes remain unverified even in authentic packets. Use --xmo-root with an explicitly designated local FITS directory to enable fixed-position reanalysis of Xingming candidates. Image coverage requires celestial WCS and unmasked pixels; unknown passband, contradictory times and uncalibrated counts are not silently promoted to reportable photometry. LASAIR_RUBIN_TOKEN enables the additional authenticated Rubin broker; Fink-derived mirrors do not count as independent broker corroboration. GCVS, Legacy Surveys DR10, AllWISE and 2MASS cone evidence is explicitly tracked. A catalogue no-match is not proof of exposure coverage.


## Pre-deployment acceptance checklist

| Check | Status |
| --- | --- |
| Persistent registry, restart recovery, numbered archive import and outbox state transitions | Local regression tested |
| Full local test suite (2026-12-03, Python 3.11, PyTorch 2.12.0+cu130) | 199 passed; no failures or skips |
| Original alert and local Xingming photometry | Real-data sample tested |
| Rubin automatic S candidate path | Synthetic positive-path tested; independent real-data validation outstanding |
| Additional catalogues and authenticated Rubin broker | Adapter implemented; live responses or credentials outstanding |
| TNS Sandbox round trip and verified reporting configuration | Outstanding |
| Private remote write and API advisor integration | Credentials and live acceptance outstanding |
| Multi-day runtime soak, coverage and recovery measurement | Outstanding |

Use a private state directory, monitor due-task age and incomplete windows, and size worker budgets against observed throughput. A five-hour full-registry pass is a target, not a guaranteed service-level result. The default systemd unit is candidate-only, with no remote publication and no submission. Dot can supervise and inspect the service after connectivity has been established. Do not use this checklist as a claim of completed deployment.

To run all tests including PyTorch, install the learning extra in the test environment and run:

```bash
python -m pip install -e ".[learning,test]"
python -m pytest -q
```
