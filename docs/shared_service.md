# Shared service-state scientific planning

This research module combines an operational service belief with the CASA
portfolio value envelope. ServiceHealth supports independent or shared route
keys, a constant baseline, discounted Beta reliability (ATO-inspired),
a two-failure four-tick circuit breaker, a binary hidden Markov filter,
and a mixture of four fixed transition pairs. The mixture weights update
using predictive outcome likelihoods with a 1% uniform mixing floor.
Each route has its own state; different routes are not jointly inferred.
One tick is one attempted request, not elapsed seconds. Receipts are unique
within the model lifetime, with duplicate and censored updates suppressed.

ServicePlanner scores target-task-route triples using expected successful
reply and failed-transport continuation values. Failed transport consumes
budget and a retry but does not become a source measurement. Intrinsic
scientific query responses (including unavailable evidence) are evaluated
by the original scientific assessment. Exhausted tasks are masked out,
and a successful transport supplies its actual reply. Every route has an
integer cost; the caller enforces the shared budget and retry count.
The approximate continuation uses nominal task costs and ignores future
transport uncertainty. This is a bounded per-round research planner;
route persistence across runs, actual provider contracts, wall-clock
quotas and fairness remain live integration requirements.

The controlled benchmark uses 128 CASA training traces and four targets
per batch, two with cached evidence. It constructs two possible transport
routes per task, with alternate routes costing one extra token. These
are simulated routes, not assertions that every real data service has a
substitute. Three exogenous transport regimes vary initial availability,
failure probability and recovery probability. All methods use the same
per-batch route trajectories and keyed random draws; each sees only its
own past observed replies. Initial synchronization/caches are fixed and
not charged. A successful transport returns the same constructed scientific
reply for either route. Actual evidence_state computes claims. Full trace
is the rule-backed reference, not an independently adjudicated sky label.

The first experiment used test seeds 41000--41127, five policies and two
budgets. The subsequent mixture evaluation uses 43000--43127 and six
policies. Both use the same constructed family, not independent real
astronomical data. Retain both compact results; the later code can
reproduce the five original policies with the original seed, with the
additional mixture also evaluated. No live requests or production edits.

## Results

| Cohort / regime / budget | Policy | Failed | Repeated failed | Terminal | Mean net utility |
|---|---|---:|---:|---:|---:|
| 1 / ordinary / 24 | Static reliability | 58 | 26 | 25 | 1.3156 |
| 1 / ordinary / 24 | Independent HMM | 58 | 24 | 25 | 1.3069 |
| 1 / ordinary / 24 | Shared breaker | 47 | 14 | 27 | 1.3588 |
| 1 / ordinary / 24 | Shared discounted Beta | 60 | 23 | 25 | 1.3108 |
| 1 / ordinary / 24 | Shared HMM | 54 | 13 | 25 | 1.3331 |
| 1 / ordinary / 36 | Static reliability | 92 | 47 | 27 | 1.3420 |
| 1 / ordinary / 36 | Independent HMM | 83 | 36 | 28 | 1.3663 |
| 1 / ordinary / 36 | Shared breaker | 65 | 23 | 28 | 1.3858 |
| 1 / ordinary / 36 | Shared discounted Beta | 79 | 30 | 28 | 1.3513 |
| 1 / ordinary / 36 | Shared HMM | 70 | 21 | 27 | 1.3672 |
| 1 / persistent_outages / 24 | Static reliability | 163 | 101 | 17 | 0.9263 |
| 1 / persistent_outages / 24 | Independent HMM | 162 | 97 | 17 | 0.9337 |
| 1 / persistent_outages / 24 | Shared breaker | 131 | 58 | 15 | 0.8997 |
| 1 / persistent_outages / 24 | Shared discounted Beta | 165 | 98 | 17 | 0.9256 |
| 1 / persistent_outages / 24 | Shared HMM | 152 | 81 | 15 | 0.9089 |
| 1 / persistent_outages / 36 | Static reliability | 224 | 141 | 14 | 0.8467 |
| 1 / persistent_outages / 36 | Independent HMM | 218 | 122 | 13 | 0.8305 |
| 1 / persistent_outages / 36 | Shared breaker | 169 | 69 | 17 | 0.9511 |
| 1 / persistent_outages / 36 | Shared discounted Beta | 213 | 117 | 15 | 0.8906 |
| 1 / persistent_outages / 36 | Shared HMM | 176 | 71 | 19 | 1.0056 |
| 1 / rapid_recovery / 24 | Static reliability | 83 | 23 | 26 | 1.3095 |
| 1 / rapid_recovery / 24 | Independent HMM | 84 | 22 | 25 | 1.2622 |
| 1 / rapid_recovery / 24 | Shared breaker | 77 | 17 | 26 | 1.3003 |
| 1 / rapid_recovery / 24 | Shared discounted Beta | 83 | 24 | 26 | 1.3256 |
| 1 / rapid_recovery / 24 | Shared HMM | 82 | 24 | 26 | 1.2973 |
| 1 / rapid_recovery / 36 | Static reliability | 95 | 25 | 30 | 1.3692 |
| 1 / rapid_recovery / 36 | Independent HMM | 102 | 27 | 27 | 1.3200 |
| 1 / rapid_recovery / 36 | Shared breaker | 93 | 20 | 30 | 1.3634 |
| 1 / rapid_recovery / 36 | Shared discounted Beta | 100 | 27 | 27 | 1.3161 |
| 1 / rapid_recovery / 36 | Shared HMM | 84 | 8 | 30 | 1.3736 |
| 2 / ordinary / 24 | Static reliability | 42 | 16 | 43 | 1.8197 |
| 2 / ordinary / 24 | Independent HMM | 41 | 13 | 43 | 1.8238 |
| 2 / ordinary / 24 | Shared breaker | 42 | 12 | 41 | 1.7702 |
| 2 / ordinary / 24 | Shared discounted Beta | 42 | 15 | 43 | 1.8223 |
| 2 / ordinary / 24 | Shared HMM | 38 | 8 | 43 | 1.8148 |
| 2 / ordinary / 24 | Shared mixture | 39 | 10 | 43 | 1.8153 |
| 2 / ordinary / 36 | Static reliability | 72 | 32 | 46 | 1.8019 |
| 2 / ordinary / 36 | Independent HMM | 61 | 20 | 47 | 1.8352 |
| 2 / ordinary / 36 | Shared breaker | 62 | 20 | 45 | 1.7922 |
| 2 / ordinary / 36 | Shared discounted Beta | 63 | 19 | 46 | 1.8152 |
| 2 / ordinary / 36 | Shared HMM | 55 | 13 | 47 | 1.8480 |
| 2 / ordinary / 36 | Shared mixture | 59 | 15 | 44 | 1.7938 |
| 2 / persistent_outages / 24 | Static reliability | 124 | 70 | 40 | 1.6062 |
| 2 / persistent_outages / 24 | Independent HMM | 122 | 70 | 38 | 1.5598 |
| 2 / persistent_outages / 24 | Shared breaker | 105 | 40 | 34 | 1.4620 |
| 2 / persistent_outages / 24 | Shared discounted Beta | 126 | 73 | 38 | 1.5562 |
| 2 / persistent_outages / 24 | Shared HMM | 108 | 50 | 37 | 1.5236 |
| 2 / persistent_outages / 24 | Shared mixture | 109 | 54 | 37 | 1.5269 |
| 2 / persistent_outages / 36 | Static reliability | 163 | 84 | 40 | 1.5609 |
| 2 / persistent_outages / 36 | Independent HMM | 148 | 60 | 45 | 1.6497 |
| 2 / persistent_outages / 36 | Shared breaker | 136 | 56 | 41 | 1.5717 |
| 2 / persistent_outages / 36 | Shared discounted Beta | 139 | 60 | 44 | 1.6336 |
| 2 / persistent_outages / 36 | Shared HMM | 130 | 43 | 45 | 1.6503 |
| 2 / persistent_outages / 36 | Shared mixture | 141 | 46 | 42 | 1.5717 |
| 2 / rapid_recovery / 24 | Static reliability | 72 | 21 | 41 | 1.7417 |
| 2 / rapid_recovery / 24 | Independent HMM | 69 | 21 | 40 | 1.7328 |
| 2 / rapid_recovery / 24 | Shared breaker | 72 | 17 | 40 | 1.7180 |
| 2 / rapid_recovery / 24 | Shared discounted Beta | 77 | 23 | 40 | 1.7083 |
| 2 / rapid_recovery / 24 | Shared HMM | 56 | 12 | 41 | 1.7764 |
| 2 / rapid_recovery / 24 | Shared mixture | 65 | 14 | 39 | 1.7181 |
| 2 / rapid_recovery / 36 | Static reliability | 88 | 20 | 46 | 1.7959 |
| 2 / rapid_recovery / 36 | Independent HMM | 100 | 19 | 44 | 1.6980 |
| 2 / rapid_recovery / 36 | Shared breaker | 88 | 17 | 43 | 1.7263 |
| 2 / rapid_recovery / 36 | Shared discounted Beta | 82 | 12 | 43 | 1.7584 |
| 2 / rapid_recovery / 36 | Shared HMM | 93 | 15 | 44 | 1.7297 |
| 2 / rapid_recovery / 36 | Shared mixture | 91 | 16 | 43 | 1.7111 |

The persistent-outage, 36-token condition shows repeatable gains over static reliability, but the second cohort's independent HMM has nearly the same utility as shared HMM. Static or breaker can lead in other conditions. Mixture is not a consistently stronger policy. Keep all results; no selection on test scores for production. No incorrect terminal outcomes relative to the full constructed trace or unsupported findings occurred in either cohort: 0 total inconsistencies. This is not an independent astrophysical false-discovery estimate.

Reproduce final cohort: python -m scripts.benchmark_shared_service --batches 32 --start-seed 43000 --output <new-json>
