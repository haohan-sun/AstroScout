# Claim-Aware Scientific Acquisition (CASA)

The previous retrieval planner rewards completion of predefined task bundles. CASA instead assigns value to actual scientific findings and terminal review endpoints. It distinguishes admissible negative checks, supportive replies, activity, ambiguous replies and unavailability. Unattempted tasks are never treated as failed queries.

## Method

- The transient reviewer maps its actual observations and checks to a finite set of semantic task outcomes. A full nonbudgeted first-round trace supplies the outcome vector and scientific certificates. The prescribed task subset for every certificate is rerun against the real reviewer.
- Partial findings: source reality, event history, checked-epoch minor-planet non-match and current registry non-match. Each contributes 1/8, with a maximum 1/2. A verified same event or eligibility for report preparation gives utility 1 instead. The utility weights are explicit experimental design choices; these are rule-backed findings, not labels for astrophysical truth.
- Filter the empirical scenario cohort by the observed categorical outcomes, retaining correlated joint outcomes. Evaluate every affordable unqueried task, its conditional response distribution and future actions, with the stop option. Memoize finite states and subtract 0.01 times cost tokens. Exactness holds for the stated finite empirical model, not a true or calibrated sky distribution.
- All actual claims remain subject to the existing reviewer; the planner only chooses a task. An unsupported response combination falls back to the previous retrieval DP. Greedy and open-loop replanning use the same model and utility.

## Controlled matched replay

python -m scripts.benchmark_scientific_acquisition --output <new-json>

128 full training traces; held-out 64 episodes per regime, paired across six policies and three budgets (8,16,22). The second regime increases correlated service outages. Half of each test cohort starts with a predefined cached-task subset. Costs exclude mandatory synchronization and are logical cost tokens, not measured provider timing. The complete controlled trace supplies the reference outcome; actual review_one executes every evaluated policy.

At budget 22:

| Regime / policy | Tokens | Verified terminal outcomes | Mean net utility |
|---|---:|---:|---:|
| Ordinary / retrieval DP | 665 | 30/30 | .5230 |
| Ordinary / claim greedy | 465 | 24/30 | .5055 |
| Ordinary / claim open-loop | 546 | 30/30 | .5358 |
| Ordinary / CASA | 512 | 30/30 | .5450 |
| Shift / retrieval DP | 823 | 16/16 | .3265 |
| Shift / claim greedy | 562 | 13/16 | .3438 |
| Shift / claim open-loop | 599 | 16/16 | .3595 |
| Shift / CASA | 585 | 16/16 | .3637 |

All policies have zero inconsistent terminal outcomes in this controlled experiment. CASA reduces total cost by 23.0% / 28.9% against retrieval DP, with the same available terminal decisions. Greedy sometimes achieves slightly greater net utility at 16 tokens; no universal superiority is claimed. See the JSON for every budget, outcome, count and training scenario frequency. This is a controlled response-regime test, not measured discovery purity or real network savings. Full real multi-source traces remain necessary.

## Persistent runtime

Normal complete first-round nonbudgeted reviews record schema-versioned scenario and trace digests in SQLite. Budgeted or partial reviews do not enter the cohort. Learning reads the first trace per other object, from the same survey, at or before the selection time. It verifies the stored digest and retains at most 512 traces. Default review behavior remains unchanged except for collecting eligible records and the authenticated TNS receipt fix. Experimental opt-in:

    astroscout-bot --archive <archive> --state <state> --live --acquisition-budget 22 --scientific-acquisition

At least 64 previous same-survey traces are required; below that threshold the retrieval planner is used and the reason recorded. The experimental acquisition flag is incompatible with robust retrieval planning and with active registered prospective studies. It is not a release permission or an automatic report submission. No production deployment, public report, or real network scan was performed in this development experiment.

The TNS identity fix parses the actual authenticated cone response in attempts.results. It requires a matching coordinate/radius receipt, recent timestamp, digest and unique exact internal identifier. A search result containing only a nearby name is not an exact identity; obtaining official object details may still be necessary.

## Scope

Current certificate extraction implements the narrow optical-transient review rules. The finite-model principle can be extended to other task sets, but it has not yet been integrated into the coronagraph scientific decision workflow. Continuous class-posterior decision models and prospective data collection require separate validation.
