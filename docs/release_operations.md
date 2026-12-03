# Research preview operation and acceptance

0.7.0rc1 is intended for local research and explicitly selected read-only
public data experiments. The main branch is the public preview; v0.6.0
preserves the original submission baseline. Do not move that tag.

## Preflight

1. Install in a dedicated environment, run the full regression, and
   check CLI help. The optional torch tests need CPU or GPU PyTorch.
2. Use a separate state directory and a private archive. Start with a
   local import without --live. Do not copy runtime state to the public repo.
3. Run astroscout-storage on the state directory. Stop and archive
   evidence when capacity is inadequate. The inventory never deletes
   evidence, receipts, databases or FITS. No unattended raw-data deletion
   policy is enabled.
4. For opt-in shadow review, use --live --unified-budget 24 --limit 6
   and explicit HTTP caps as in README. No production reports are generated.
5. For local coronagraph screening, supply per-camera directories to
   astroscout-coronagraph-batch. Each batch uses the latest filenames
   in that local directory, not a completeness assertion about the sky.
   Identical inputs and method hashes reuse a verified output. Keep the
   original exposures and archive outputs; do not run concurrent writers
   against the same output directory.

## Resource and durability boundaries

The unified runtime uses the existing SQLite writer lease and budget
reservations. Its HTTP ledger counts standard Requests HTTPAdapter and
urllib HTTP(S) attempts within the dispatcher, including redirects that
pass through those adapters. It rejects nonzero adapter retries and
parallel calls in that guarded context. The per-host and total caps persist
across restart; HTTP 429/503 trigger bounded Retry-After cooldown. The
ledger stores host, timing and status, not full URLs or request bodies.
These caps do not instrument arbitrary third-party transports, DNS,
subprocesses or TCP-level retries. They are local limits, not provider-
approved quotas. Default review and separate comet download commands
are not wrapped by the shadow HTTP guard.

A verified durable checkpoint callback preserves reservations before
dispatch and results afterwards. Real cross-executor restore and contention
must be tested on the intended shared storage before enabling production
numbering or reports. Do not initialize checkpoints against the public repo.
See deploy/README.md and docs/unified_runtime.md.

The service-level HMM and ATO experiments remain research components.
The live task adapter combines real service-specific queries; no alternate
endpoint is assumed to be scientifically equivalent without validation.
Coronagraph batches are separate from the unified transient scheduler.

## Acceptance after release

Use a new isolated pilot state, record actual provider call counts, failures,
latencies, storage growth and candidate identities; test restart and shared
writer contention on the real infrastructure. Then freeze the version and
independently adjudicate scientific results according to the prospective
protocol. Live workflows in GitHub Actions are manual opt-in. Offline
regression is the automatic release check. A virtual-time replay is not a
30-day live survey.
