# Persistent Evidence Scheduling (PES): controlled experiment

## Method

PES is the operational follow-up policy used by the private survey adapter.
An object has a stable exact-source-ID observation version, a last attempted
version, a last fully verified version, a per-evidence-group last verified
record, and the latest attempt outcome. Unknown, unavailable and stale
negative evidence are not treated as verified absence.

The policy first excludes fresh targets and targets in retry backoff.
It prioritizes unverified observation versions, newly arrived observations,
age and scientific priority. Every eighth target-bundle slot is reserved
for the oldest overdue targets when they exist. Unresolved attempts use
exponential retry backoff (2, 4, 8, then capped at 12 hours). Historical
verified evidence remains available with its version and timestamp after a
failed refresh; this is not current clearance.

The first development policy used an unconditional overdue queue and
performed poorly when regular refresh alone consumed capacity. That policy
is retained as adaptive_v1. The revised method uses a small fairness quota.

## Frozen controlled evaluation

- 30 development seeds (100–129), 30 disjoint evaluation seeds (200–229).
- 84 rounds at 2-hour cadence (168 hours), 2 target bundles per round.
- 24 targets in sparse, bursty and outage scenarios; 48 in overload.
- Same pre-generated observations, priorities and fault masks across methods.
- A bundle is an abstract verification attempt, not a measured HTTP cost.
- Primary metric: fraction of observed arrivals verified within 12 hours;
  arrivals without a complete 12-hour evaluation window are excluded.
- Restricted latency clips unresolved or late arrivals at 12 hours.
- Pending-target-hours count objects with unresolved arrivals over the run.
- Simulated truth is successful verification of an observed version, NOT
  transient identification accuracy or official TNS discovery.

## Independent-seed evaluation

All policies used 168 bundles per run on average. Values are seed means.
The simple event-only policy is an important strong baseline.

| Scenario | Round-robin 12h | Static priority 12h | Age-only 12h | Event-only 12h | PES v1 12h | PES 12h |
|---|---:|---:|---:|---:|---:|---:|
| Sparse | .5339 | .0794 | .5339 | .9186 | .5373 | .9527 |
| Bursty | .4456 | .0814 | .4456 | .9088 | .5494 | .9199 |
| Outage | .4521 | .0883 | .4521 | .7800 | .4171 | .8174 |
| Overload | .2718 | .0434 | .2718 | .4558 | .2741 | .2917 |

| Scenario | Round-robin restricted latency (h) | Event-only (h) | PES (h) | Round-robin pending-target-h | PES pending-target-h |
|---|---:|---:|---:|---:|---:|
| Sparse | 8.783 | 1.593 | 1.868 | 761.80 | 137.27 |
| Bursty | 9.363 | 2.248 | 2.970 | 1041.93 | 335.47 |
| Outage | 9.272 | 3.538 | 3.981 | 944.93 | 344.40 |
| Overload | 10.387 | 7.334 | 10.160 | 4387.00 | 4328.67 |

PES improves 12-hour verification coverage relative to round-robin in every
scenario and relative to event-only in three of four. Event-only has lower
restricted latency in all four and much higher coverage under overload.
These tradeoffs motivate capacity-aware scheduling in future work; this
experiment does not claim universal superiority. Bootstrap intervals and all
individual seed metrics are included in the machine-readable workflow artifact.

## Reproduction and evidence

```bash
python -m scripts.evaluate_evidence_scheduler --output outputs/pes/results.json
python -m pytest -q tests/test_evidence_scheduler.py
```

- Development run: https://github.com/haohan-sun/AstroScout/actions/runs/46234397830
- Evaluation run: https://github.com/haohan-sun/AstroScout/actions/runs/46234529503
- Evaluation source commit: `7b92a9a73c11d9eb1b12d7f6ef2cd7f17d5a7556`.
- Evaluation JSON SHA-256: `6d7ba5ddb5bda6a9e995ed66d2057f872b9cd3dcce8e18029d6a0c3a1ddfff6b`.

## Paper positioning

Use this experiment as a controlled agent reliability and scheduling
evaluation, alongside actual cross-survey provider tests and archived
prospective candidate timing. It is not a substitute for real event-level
scientific validation. No private candidates or credentials are included.
