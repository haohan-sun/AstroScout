# Evidence Revision Graph: exposure-bound and revisable scientific claims

**Development research note, 2026-12-03.** This is a candidate method for a second study, not a claim of established novelty, scientific discovery accuracy, or unattended reporting readiness.

## Motivation and related work

- *Reliable Agentic Data Systems: Challenges, Principles, and a Research Agenda* (preprint, 2026-11-27), https://arxiv.org/abs/2611.36738. Completeness, provenance, state changes, and authorization belong in the data system rather than being inferred from model prose.
- *DISCERN: Can AI Agents Work Like Scientists and Guide Discovery?* (preprint, 2026-09-27), https://arxiv.org/abs/2609.33357. Counterfactual evidence and data integrity are central evaluation axes; successful task execution does not imply sound hypothesis revision.
- *DiscoveryAgent: A Framework for Scientist-centric Agentic AI* (preprint, 2026-11-16), https://arxiv.org/abs/2611.21950. Inspectable scientific authority and evidence remain important even for autonomous exploration.
- *Agentic Data Cleaning Without a Clean Reference: An Experimental Study of Capabilities and Trade-offs* (preprint, 2026-08-14), https://arxiv.org/abs/2608.14765. Verification, reversible repair and provenance are useful where direct ground truth is unavailable.
- *The automation of optical transient discovery and classification in Rubin-era time-domain astronomy* (Nature Astronomy 9, 1764–1769, 2025), https://doi.org/10.1038/s41550-025-02720-6. Astronomical discovery is a multi-stage observing and classification problem; alert processing is not equivalent to classification.

We instantiate these principles for evolving optical-transient evidence. This differs from the submitted AstroScout scheduling/ATO work: the new question is **whether the current scientific claim is justified under changed, duplicated, contradictory or expired evidence**, rather than generic selection of the next retrieval task.

## Method

1. Bind the evidence to exact object and observation identities, content digests, task versions and validity intervals. Group photometry and image products by physical exposure, not by number of brokers or APIs returning them.
2. Audit the identity, provenance and cross-provider consistency of native image products, forced photometry, catalogues, broker comparisons, TNS and epoch-specific ephemeris results. Preserve unavailable results and conflicting observations separately from negative scientific evidence.
3. Recompute same-band temporal evolution from one quality-selected measurement per exact Rubin visit. For duplicate measurements of the same visit, select the lowest reported uncertainty deterministically instead of averaging them as independent. Reject contradictory repeated photometry; report a bounded leave-one-night-out sensitivity analysis. This is not a calibrated probability and need not survive removal of a night for two-night candidates.
4. Construct claims from admissible task results. Counterfactually remove each task in turn and re-evaluate the claims to identify necessary dependencies. Invalidating a prerequisite causes affected claims to be withdrawn, never automatically rejected as false astrophysical events. Save the prior and revised graph identities and claims in the SQLite journal.
5. Recheck contradiction-affected tasks within bounded rounds and subsequent cycles. Estimate observed repair yield using Beta(1,1) smoothing, from actual same-version retries, one recorded trial per object/version/task/fault. Use prior outcomes from other targets to rank conflict repairs, with a neutral estimate for fewer than three examples. Preserve mandatory tasks, respect deferred retries, and keep sync first. This learner cannot promote a model or grant reporting eligibility.
6. Before report submission, reconstruct the assessment from raw task records rather than trusting stored S grades or old derived checks. The production route remains experimental and all authorization gates still apply.

## Experiments

```bash
python -m scripts.benchmark_evidence_revision --seeds 32 --output research/evidence-revision/controlled_faults.json
python -m pytest -q
~~~

The paired controlled experiment uses 32 parameterized synthetic object fixtures, each with a clean control, an exact-repeat control and 11 deliberately constructed fault types. The baseline is the preceding scientific gate, exposed as _assess_base, not an external competing broker. This is targeted regression and falsification testing, not a representative population benchmark.

| Case | Legacy gate admits | Revision gate admits |
| --- | ---: | ---: |
| Clean and exact-repeat controls | 64 / 64 | 64 / 64 |
| Injected conflicts and provenance faults | 352 / 352 | 0 / 352 |

Faults include contradictory catalogue responses, conflicting forced measurements, wrong observation binding, relabelled image source, repeated image bytes under distinct exposures, broker ID-only and conflicting comparisons, registry conflict, expired catalogue response, contradictory ephemeris summary and missing native triplet. The synthetic accepted controls only show that the stricter software gate retains its intended narrow path.

A separate live public Rubin scan (2026-12-03) identifies 37 objects and inspects 20 under the explicit query budget. All 20 source files and both output JSON files persist successfully. On these 20 objects the exposure-witness replay processes 197 input rows and 138 quality visits. It identifies no same-visit conflicts and no significant same-band trend under the current thresholds. This is an unlabeled, non-random sample. No scientific recall or precision can be computed from it. The aggregate is stored in research/evidence-revision/public_replay_summary.json; the raw public responses were not committed.

The full local regression run passed 209 tests plus 11 subtests (PyTorch 2.12.0+cu130, CUDA available). Checkpoint and privacy regressions exercise synthetic records and mocked provider authorization, not a verified Dot cloud filesystem. No real TNS report was sent.

## Next empirical evaluation (not completed)

Freeze the implementation, collect prospective time-stamped snapshots under independent labels, and compare (a) old scientific gate, (b) provenance-only audit, (c) exposure witness, (d) revision without repair learner, and (e) revision with repair learner. Report false-clearance and abstention rates, actual conflicts repaired, time to stable decision, cost and provider coverage. Separate same-event detection from astrophysical classification, count one physical exposure once, and separate TNS reported status from independent class labels. Include naturally occurring conflicts, repeated records and clean controls not designed around our own rules. No claim of a superior classifier or a publishable breakthrough is justified by the synthetic experiment alone.


## Incremental exact-epoch verification

A changed observation-set version does not necessarily invalidate every underlying ephemeris query. The runtime now binds cached SkyBoT evidence to the exact coordinates, UTC Julian date, MPC observer code and cone radius. Reuse is limited to six hours from the original provider timestamp, including across restarts or observation-set revisions. Positive matches are cached under the same constraints; transport errors, malformed records and unavailable results are never cached as scientific negatives. Content digests and exact query equality are checked before reuse.

The public-sample replay in research/evidence-revision/incremental_epoch_replay.json uses four increasing observation prefixes, one hour apart, for 19 eligible Rubin objects. It compares full ephemeris re-query against incremental exact-query reuse, using real public observation coordinates and times but a simulated provider. The request count decreases from 366 to 138 (228 reused queries, 62.3% reduction). This is not measured network latency, an astrophysical accuracy result, or an estimate of savings for all future workloads.

Reproduce with python -m scripts.benchmark_incremental_epoch --input <public-survey-run-directory> --output <result.json>.

Permission-required, unconfigured, privacy-blocked and rate-limited tasks defer until a subsequent review cycle. Missing retrieval tasks cannot produce S readiness. The runtime and generated archive distinguish the last completed grade from current readiness; an expired S becomes a follow-up status, and in-progress review is explicitly marked. The production outbox also rechecks the retrieval tasks and their scientific evidence before submission. Broker comparisons reject contradictory duplicate source IDs and nonfinite or boolean scientific fields.

Incremental revision regression: 215 tests and 11 subtests passed locally with PyTorch 2.12.0+cu130 and CUDA available.

## Source integrity before deduplication

The ingest path now checks physical fields of repeated exact source IDs before choosing the quality-preferred row. Inconsistent photometry, epoch, exposure identity or position yields an explicit observation_conflict state, preserves both raw records with field-level conflict descriptions and digests, and prevents sync clearance. Identical repeats and non-scientific metadata variants can still be deduplicated. This prevents evidence loss upstream of the revision graph.

A paired public replay uses 19 eligible Rubin targets and 194 source rows from the previous bounded scan. All 19 clean inputs and 19 identical-repeat controls remain admissible to ingestion. Four injected fault types per target produce 76 cases: all are blocked rather than silently reduced to one row. These are constructed faults on real observations, not estimates of real broker corruption or astrophysical classification performance. See research/evidence-revision/ingestion_conflicts_replay.json. Reproduce with python -m scripts.benchmark_ingestion_conflicts --input <public-survey-run-directory> --output <result.json>.

New typed catalogue cone evidence binds provider responses to exact query coordinates and radius. Local historical catalogue negatives retain their release and cutoff scope. An empty or failed HTTP response is not a verified empty catalogue.

## Longitudinal repair evaluation

The actual review agent was replayed on 192 controlled paired episodes (16 fixtures, 6 injected contradictions, 2 repair outcomes). Full refresh: 1344 task attempts, 96/96 repaired, 96/96 unresolved blocked. Cache without stored repair plan: 192 attempts, 0/96 repaired, 96/96 unresolved blocked. Persistent revision: 384 attempts, 96/96 repaired, 96/96 blocked. Each method has one review round and identical controlled provider replies. The 71.43% task reduction measures the selective repair mechanism, not network latency or naturally occurring fault frequency. Reproduce with scripts/benchmark_longitudinal_revision.py; see research/evidence-revision/longitudinal_revision_ablation.json. The reviewer now rechecks persisted observation identities before deduplication and rebinds the supplied version to the original content, retains prior same-version claim dependencies for repair ranking, and stops downstream queries on failed synchronization. Main and private archive remain unchanged.
