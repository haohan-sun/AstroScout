# AstroScout-AEA final optimization report

## Scope

V0.4.0 checkpoint weights were frozen and hashed before the 2025 evaluation. The 2025 BTS sample contains 289 retained objects from 333 selected, with 21,184 archived alert/upper-limit rows. The original development data and the new selection have disjoint ZTF and TNS IDs. No 2025 object was used to fit the evaluated phase-3 checkpoints. Catalog peak time is used for association screening, not as a model feature. This is retrospective evaluation on a curated labeled BTS cohort, not survey-wide discovery evaluation.

## Frozen external-year evaluation

Primary contrast specified in the saved protocol: Temporal XGBoost, day 30, maximum logical budget 5, no injected failures, conditional lookahead versus validation-selected static subset.

| Strategy | Macro-F1 | Mean logical cost |
| --- | ---: | ---: |
| fixed | 0.5018 | 4.000 |
| static_subset | 0.5018 | 4.000 |
| random | 0.3881 | 4.833 |
| entropy | 0.3099 | 0.935 |
| myopic | 0.4040 | 2.465 |
| aea | 0.4058 | 2.760 |
| conditional | 0.4537 | 3.599 |

Conditional minus static Macro-F1 difference: -0.0480, paired class-stratified bootstrap 95% interval [-0.0827, -0.0182] (500 resamples, shared test objects across seeds). The primary superiority hypothesis is not supported; performance is lower than the static baseline. Costs here are logical evidence-group units rather than actual separate HTTP calls.


## Independent network providers

Gaia DR3, Pan-STARRS DR2 and first-alert difference FITS are retrieved independently. Empty validated Gaia matches are successful queries, distinct from failures. A frozen pre-2024 day-3 ensemble supplies a probability prior. The new regularized log-probability residual learns only from acquired independent evidence. With no acquired evidence, it exactly preserves the prior. Actual request failures and durations are retained. Training uses 2024 objects; the 2025 pilot is a class-capped subset of the frozen evaluation cohort, and is not another independent external population. Each seed has 39 classifier, 22 policy and 18 validation objects and 58 fixed test objects. Cost estimates are 80th percentiles from 2024 development, rounded up to 2-second ticks; actual recorded durations are charged during replay. A live call can overrun its estimated time; no hard deadline is guaranteed.

411 independent acquisition attempts: Gaia 133 valid responses (92 no match, 41 matches), Pan-STARRS 116, FITS 135. 27 unsuccessful attempts retained. The FITS parser emitted a header-format warning but successfully read the image arrays. Batch catalog experiments were abandoned because of CDS/AIP/NOIRLab timeouts.

### 15-second pilot, mean across three seeds

| Strategy | Macro-F1 | Mean recorded seconds |
| --- | ---: | ---: |
| fixed | 0.3659 | 10.192 |
| static | 0.3610 | 6.066 |
| random | 0.3670 | 10.168 |
| myopic | 0.3542 | 1.794 |
| entropy | 0.3453 | 4.086 |
| conditional | 0.3522 | 6.727 |

Conditional minus static: Macro-F1 -0.0088, paired 95% interval [-0.0574, 0.0501]; seconds difference 0.661, interval [0.209, 1.095].

Conditional minus fixed: Macro-F1 -0.0137, paired 95% interval [-0.0506, 0.0239]; seconds difference -3.465, interval [-3.909, -3.050].

A trained policy actually called Pan-STARRS on a known development object, using 4.384 s of a 15 s planned budget; it then stopped and returned DEFER. This demonstrates integration, not confirmation of an astronomical discovery.


## Reproduction

```bash
python -m scripts.collect_aea_real --bts-snapshot bts.html --root datasets/aea/ztf_bts_holdout2025 --min-year 2025 --max-year 2025 --exclude-labels datasets/aea/ztf_bts_expanded/labels.json --per-year 100 --batch 48 --workers 4
python -m scripts.prepare_aea_real --root datasets/aea/ztf_bts_holdout2025
python -m scripts.prepare_aea_temporal --root datasets/aea/ztf_bts_holdout2025
python -m scripts.evaluate_aea_holdout
python -m scripts.collect_aea_external
python -m scripts.train_aea_external
python -m scripts.run_aea_external --checkpoint outputs/aea/final-external/external-20261128.npz --prior outputs/aea/phase3-stats --cohort datasets/aea/ztf_bts_expanded --object-id <known-BTS-ZTF-ID> --seconds 15 --out outputs/aea/external-run
python -m pytest -q
```

Local results: outputs/aea/final-holdout, outputs/aea/final-external, outputs/aea/final_summary.json. The new source and checkpoints are local; public repository not updated by this run. Raw responses and private candidate archives are not published. 76 tests passed, 5 PyTorch-dependent tests skipped. Exact reproduction requires the frozen catalog snapshot and network responses; rerunning live services can differ.

## Conclusion

The integrated provider-specific agent is working. Its empirical superiority over static evidence selection is not established. The five-class BTS dataset cannot measure bogus-alert rejection, discovery completeness, or independent astrophysical confirmation. No official discovery report was sent. Existing baselines are internal implementations (fixed, static, random, learned entropy and one-step utility); the external AFABench reference implementations have not been evaluated. Do not claim publication-level performance or actual discovery gains from these experiments. A software/methods paper may describe the architecture and negative results, but a positive algorithm paper needs a better scientific objective and new confirmatory data.
