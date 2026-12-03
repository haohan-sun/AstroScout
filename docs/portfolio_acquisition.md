# Shared-budget scientific acquisition

The next research step joins candidate-level CASA value curves to a common
budget. The portfolio computes each target's exact finite-model value at
each affordable quota. Multiple-choice knapsack selects the best total
quota allocation. Rolling allocation recomputes it after each reply.
One-step recourse evaluates every affordable target-task pair with the
conditional expectation of a new allocation after its reply. Under the
independent finite scenario model, fixed quotas are a feasible lower bound,
recourse is at least that bound, and full joint tree search is an upper
reference. Exact reference restricted to <=3 targets and <=12 tokens;
general planner limited to 12 targets and 64 tokens by default.

The two-target controlled example gives fixed quota value 1.0025,
recourse and full exact value 1.02375 at budget 8. Theoretical comparison
is for the finite one-shot model, not actual sky observations. The actual
reviewer decides every scientific outcome. A terminal target or a target
outside model support is frozen with actual current utility, never
extrapolated. This is a per-round planner: no retries within that round,
no timing guarantees, no automatic report submission.

## Controlled paired replay

128 complete training scenarios, 32 batches x 4 targets per regime,
two budgets 12 and 24 tokens, price .01, fixed synchronized snapshots,
two predefined partially cached targets per batch. Test seeds 30000--30127
are distinct from training but are reused across regimes and budgets.
The actual evidence_state evaluates selected replies; full trace gives
the rule-backed reference. APES uses actual select() for initial ordering
and local CASA with the remaining budget. It is not a live APES+ATO run.
All methods share initial cached evidence and exclude synchronization
from budget. No live provider requests were performed.

| Regime / budget | Policy | Total tokens | Terminal outcomes | Mean net utility |
|---|---|---:|---:|---:|
| in_distribution / 12 | APES + local CASA | 380 | 5/42 | 0.8266 |
| in_distribution / 12 | Fixed optimal quotas | 356 | 28/42 | 1.4317 |
| in_distribution / 12 | Rolling quotas | 372 | 28/42 | 1.4502 |
| in_distribution / 12 | Global one-step greedy | 372 | 28/42 | 1.4502 |
| in_distribution / 12 | One-step recourse | 372 | 28/42 | 1.4502 |
| in_distribution / 24 | APES + local CASA | 713 | 24/42 | 1.3983 |
| in_distribution / 24 | Fixed optimal quotas | 652 | 28/42 | 1.5306 |
| in_distribution / 24 | Rolling quotas | 699 | 32/42 | 1.5784 |
| in_distribution / 24 | Global one-step greedy | 681 | 28/42 | 1.5411 |
| in_distribution / 24 | One-step recourse | 692 | 30/42 | 1.5533 |
| shift / 12 | APES + local CASA | 370 | 7/30 | 0.8141 |
| shift / 12 | Fixed optimal quotas | 336 | 23/30 | 1.2505 |
| shift / 12 | Rolling quotas | 350 | 23/30 | 1.2695 |
| shift / 12 | Global one-step greedy | 350 | 23/30 | 1.2656 |
| shift / 12 | One-step recourse | 350 | 23/30 | 1.2656 |
| shift / 24 | APES + local CASA | 675 | 21/30 | 1.2617 |
| shift / 24 | Fixed optimal quotas | 604 | 23/30 | 1.3073 |
| shift / 24 | Rolling quotas | 674 | 26/30 | 1.3519 |
| shift / 24 | Global one-step greedy | 657 | 23/30 | 1.3416 |
| shift / 24 | One-step recourse | 669 | 26/30 | 1.3613 |

Rolling quotas improve substantially over sequential APES ordering in
this controlled setup. Fixed optimized quotas and greedy explain much
of the advantage. At budget 24, rolling versus static quota difference
is .0478 ordinary and .0445 increased outages, with descriptive paired
intervals spanning zero. Recourse does not consistently improve rolling.
The entire expanded replay, paired traces, and bootstrap summaries are
retained. The pilot eight batches are nested within the expanded replay
and are not independent validation. No inconsistent terminal outcomes
or unsupported findings appeared in the controlled runs. This does not
establish real-world false-report risk.

Reproduce:
  python -m scripts.benchmark_portfolio_acquisition --batches 32 --output <new-json>

## Deployment boundary

The code is a research planner, not a new bot dispatch mode. APES's real
target eligibility/retry state and ATO's route reliability, provider quotas,
wall-clock costs, shared outages across targets, and rolling fairness
constraints still need binding to actual shared-budget execution. We do
not promote a policy using these constructed outcomes. No production
changes, new astronomical test set or private archive changes.
