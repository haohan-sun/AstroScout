# AstroScout-AEA: real-data research development (Phase 3)

## Scope and cohort

The Caltech ZTF Bright Transient Survey (BTS) sample catalog supplies published labels; Fink provides the original alert photometry. 1,305 candidates were sampled, with 1,157 retained after quality, association, trigger-year and observation-window checks. The archive contains 82,744 response rows (36,616 valid, 35,162 upper limits, 10,966 bad-quality). These are archive row counts, not independent detections. The cohort is class-stratified and not representative of the full alert stream.

- 2020–2022: 474 classifier-training and 259 separate policy-training objects.
- 2023: 217 validation objects.
- 2024: 207 fixed development-test objects.
- Three seeds change training/policy partition and initialization, not test objects. Standard deviations are seed variability, not independent confidence intervals.
- BTS peak time is used only for association screening, not as an input. Spectroscopic labels, spectroscopic redshift and future measurements are never given to the classifier as features. Day-3 models physically exclude post-day-3 evidence; day-30 retrospective models may acquire observations through day 30.
- The previously inspected 2024 test is a development set; a new untouched cohort is needed for confirmatory results. Class labels were not individually reverified against spectra.

## Methods

**Time-kernel features:** the original 119-dimensional grouped statistics are extended to 407 features using irregular-time kernels. Local inverse-variance-weighted magnitude, uncertainty, slope, temporal support and upper-limit channels preserve timing and missingness. This is a deterministic representation, not a trained Transformer.

**Cross-fitted conditional lookahead:** for each remaining budget, regress the immediate realized classification-loss reduction plus predicted continuation after acquisition. The continuation bank for each held-out policy fold is trained exclusively on the other fold; all failure scenarios for an object stay together. Inference uses only visible groups and remaining budget. This reduces reliance on per-object hindsight maximization; it does not prove an unbiased estimate of Bayes-optimal value.

**Controls:** MLP and optional XGBoost classification, statistics and temporal representations, fixed order, validation-selected static subset, random, learned entropy reduction, myopic learned gain, hindsight-subset AEA, and conditional lookahead. Static subsets and fixed orders are selected using 2023 validation loss.

## Results

Macro-F1 (three-seed mean ± sample SD), no injected query failures, full available evidence:

| Classifier / representation | Day 3 | Day 30 |
| --- | ---: | ---: |
| stats | 0.3855 ± 0.0486 | 0.4849 ± 0.0358 |
| temporal | 0.2923 ± 0.0312 | 0.3426 ± 0.0168 |
| boost | 0.3601 ± 0.0110 | 0.4481 ± 0.0146 |
| boost-temporal | 0.3591 ± 0.0050 | 0.5308 ± 0.0334 |

### Matched acquisition results

#### stats, day 30, failure probability 0.0

| Budget | Policy | Macro-F1 | Mean cost | Balanced log loss |
|---:|---|---:|---:|---:|
| 3 | aea | 0.3843 ± 0.0260 | 2.432 | 1.3949 |
| 3 | conditional | 0.3906 ± 0.0332 | 2.459 | 1.4171 |
| 3 | entropy | 0.3706 ± 0.0243 | 2.068 | 1.4394 |
| 3 | fixed | 0.3747 ± 0.0199 | 3.000 | 1.4263 |
| 3 | myopic | 0.3850 ± 0.0358 | 2.362 | 1.4135 |
| 3 | random | 0.3717 ± 0.0317 | 3.000 | 1.4394 |
| 3 | static_subset | 0.3685 ± 0.0176 | 2.333 | 1.4244 |
| 5 | aea | 0.4166 ± 0.0455 | 3.625 | 1.3535 |
| 5 | conditional | 0.4434 ± 0.0215 | 3.776 | 1.3186 |
| 5 | entropy | 0.4304 ± 0.0539 | 3.148 | 1.3201 |
| 5 | fixed | 0.4670 ± 0.0493 | 4.000 | 1.2393 |
| 5 | myopic | 0.4227 ± 0.0439 | 3.380 | 1.3562 |
| 5 | random | 0.3863 ± 0.0199 | 4.808 | 1.4161 |
| 5 | static_subset | 0.4670 ± 0.0493 | 4.000 | 1.2393 |
| 8 | aea | 0.4358 ± 0.0464 | 5.618 | 1.3360 |
| 8 | conditional | 0.4886 ± 0.0309 | 6.011 | 1.2836 |
| 8 | entropy | 0.4291 ± 0.0380 | 3.539 | 1.3142 |
| 8 | fixed | 0.4849 ± 0.0358 | 8.000 | 1.2644 |
| 8 | myopic | 0.4419 ± 0.0454 | 3.977 | 1.3415 |
| 8 | random | 0.4849 ± 0.0358 | 8.000 | 1.2644 |
| 8 | static_subset | 0.4906 ± 0.0348 | 5.333 | 1.2272 |

#### stats, day 30, failure probability 0.25

| Budget | Policy | Macro-F1 | Mean cost | Balanced log loss |
|---:|---|---:|---:|---:|
| 3 | aea | 0.3814 ± 0.0231 | 2.419 | 1.4313 |
| 3 | conditional | 0.3724 ± 0.0325 | 2.478 | 1.4544 |
| 3 | entropy | 0.3597 ± 0.0365 | 2.098 | 1.4809 |
| 3 | fixed | 0.3556 ± 0.0308 | 3.000 | 1.4688 |
| 3 | myopic | 0.3703 ± 0.0418 | 2.354 | 1.4492 |
| 3 | random | 0.3654 ± 0.0378 | 3.000 | 1.4635 |
| 3 | static_subset | 0.3472 ± 0.0199 | 2.333 | 1.4674 |
| 5 | aea | 0.4062 ± 0.0508 | 3.615 | 1.3995 |
| 5 | conditional | 0.4109 ± 0.0500 | 3.749 | 1.3721 |
| 5 | entropy | 0.4049 ± 0.0540 | 3.093 | 1.3816 |
| 5 | fixed | 0.4447 ± 0.0582 | 4.000 | 1.3094 |
| 5 | myopic | 0.3960 ± 0.0583 | 3.366 | 1.4055 |
| 5 | random | 0.3621 ± 0.0278 | 4.808 | 1.4532 |
| 5 | static_subset | 0.4447 ± 0.0582 | 4.000 | 1.3094 |
| 8 | aea | 0.4103 ± 0.0514 | 5.646 | 1.3889 |
| 8 | conditional | 0.4299 ± 0.0564 | 6.047 | 1.3488 |
| 8 | entropy | 0.4022 ± 0.0277 | 3.525 | 1.3775 |
| 8 | fixed | 0.4423 ± 0.0280 | 8.000 | 1.3376 |
| 8 | myopic | 0.4219 ± 0.0825 | 3.947 | 1.3935 |
| 8 | random | 0.4423 ± 0.0280 | 8.000 | 1.3376 |
| 8 | static_subset | 0.4453 ± 0.0561 | 5.333 | 1.2983 |

#### temporal, day 30, failure probability 0.0

| Budget | Policy | Macro-F1 | Mean cost | Balanced log loss |
|---:|---|---:|---:|---:|
| 3 | aea | 0.3124 ± 0.0396 | 2.235 | 1.5184 |
| 3 | conditional | 0.3211 ± 0.0327 | 2.383 | 1.5019 |
| 3 | entropy | 0.3293 ± 0.0066 | 2.303 | 1.5249 |
| 3 | fixed | 0.3111 ± 0.0800 | 3.000 | 1.5137 |
| 3 | myopic | 0.3461 ± 0.0164 | 2.377 | 1.4929 |
| 3 | random | 0.3134 ± 0.0194 | 3.000 | 1.5183 |
| 3 | static_subset | 0.3111 ± 0.0800 | 3.000 | 1.5137 |
| 5 | aea | 0.3702 ± 0.0236 | 3.174 | 1.5004 |
| 5 | conditional | 0.3827 ± 0.0339 | 3.744 | 1.4621 |
| 5 | entropy | 0.3236 ± 0.0020 | 2.591 | 1.5199 |
| 5 | fixed | 0.4017 ± 0.0395 | 4.000 | 1.4242 |
| 5 | myopic | 0.3641 ± 0.0277 | 2.929 | 1.4725 |
| 5 | random | 0.3082 ± 0.0170 | 4.808 | 1.5023 |
| 5 | static_subset | 0.4017 ± 0.0395 | 4.000 | 1.4242 |
| 8 | aea | 0.3796 ± 0.0294 | 4.438 | 1.4716 |
| 8 | conditional | 0.3380 ± 0.0303 | 6.052 | 1.4484 |
| 8 | entropy | 0.3360 ± 0.0167 | 2.694 | 1.5154 |
| 8 | fixed | 0.3426 ± 0.0168 | 8.000 | 1.4332 |
| 8 | myopic | 0.3576 ± 0.0369 | 3.156 | 1.4696 |
| 8 | random | 0.3426 ± 0.0168 | 8.000 | 1.4332 |
| 8 | static_subset | 0.3482 ± 0.0200 | 7.333 | 1.4312 |

#### temporal, day 30, failure probability 0.25

| Budget | Policy | Macro-F1 | Mean cost | Balanced log loss |
|---:|---|---:|---:|---:|
| 3 | aea | 0.3035 ± 0.0328 | 2.245 | 1.5279 |
| 3 | conditional | 0.3116 ± 0.0372 | 2.390 | 1.5137 |
| 3 | entropy | 0.3196 ± 0.0129 | 2.296 | 1.5352 |
| 3 | fixed | 0.3076 ± 0.0773 | 3.000 | 1.5279 |
| 3 | myopic | 0.3416 ± 0.0184 | 2.372 | 1.5018 |
| 3 | random | 0.3082 ± 0.0280 | 3.000 | 1.5228 |
| 3 | static_subset | 0.3076 ± 0.0773 | 3.000 | 1.5279 |
| 5 | aea | 0.3472 ± 0.0322 | 3.185 | 1.5088 |
| 5 | conditional | 0.3622 ± 0.0272 | 3.728 | 1.4733 |
| 5 | entropy | 0.3164 ± 0.0201 | 2.585 | 1.5307 |
| 5 | fixed | 0.3782 ± 0.0306 | 4.000 | 1.4468 |
| 5 | myopic | 0.3621 ± 0.0318 | 2.960 | 1.4860 |
| 5 | random | 0.3007 ± 0.0235 | 4.808 | 1.5098 |
| 5 | static_subset | 0.3782 ± 0.0306 | 4.000 | 1.4468 |
| 8 | aea | 0.3608 ± 0.0404 | 4.557 | 1.4914 |
| 8 | conditional | 0.3413 ± 0.0502 | 6.003 | 1.4642 |
| 8 | entropy | 0.3226 ± 0.0321 | 2.668 | 1.5289 |
| 8 | fixed | 0.3393 ± 0.0343 | 8.000 | 1.4505 |
| 8 | myopic | 0.3554 ± 0.0457 | 3.216 | 1.4885 |
| 8 | random | 0.3393 ± 0.0343 | 8.000 | 1.4505 |
| 8 | static_subset | 0.3380 ± 0.0360 | 7.333 | 1.4489 |

#### boost, day 30, failure probability 0.0

| Budget | Policy | Macro-F1 | Mean cost | Balanced log loss |
|---:|---|---:|---:|---:|
| 3 | aea | 0.3349 ± 0.0239 | 1.837 | 1.4957 |
| 3 | conditional | 0.3709 ± 0.0548 | 2.095 | 1.4451 |
| 3 | entropy | 0.3050 ± 0.0563 | 0.684 | 1.5042 |
| 3 | fixed | 0.3640 ± 0.0150 | 3.000 | 1.4270 |
| 3 | myopic | 0.3403 ± 0.0339 | 1.789 | 1.4880 |
| 3 | random | 0.3493 ± 0.0226 | 3.000 | 1.4777 |
| 3 | static_subset | 0.3640 ± 0.0150 | 1.667 | 1.4270 |
| 5 | aea | 0.3744 ± 0.0276 | 3.003 | 1.4227 |
| 5 | conditional | 0.4116 ± 0.0266 | 3.250 | 1.3861 |
| 5 | entropy | 0.3147 ± 0.0576 | 0.821 | 1.5000 |
| 5 | fixed | 0.4545 ± 0.0181 | 4.000 | 1.3305 |
| 5 | myopic | 0.4044 ± 0.0128 | 2.609 | 1.4059 |
| 5 | random | 0.3799 ± 0.0221 | 4.808 | 1.4531 |
| 5 | static_subset | 0.4545 ± 0.0181 | 4.000 | 1.3305 |
| 8 | aea | 0.3914 ± 0.0253 | 4.560 | 1.3928 |
| 8 | conditional | 0.4275 ± 0.0238 | 5.775 | 1.3662 |
| 8 | entropy | 0.3168 ± 0.0610 | 0.820 | 1.5004 |
| 8 | fixed | 0.4481 ± 0.0146 | 8.000 | 1.3307 |
| 8 | myopic | 0.4067 ± 0.0132 | 2.694 | 1.4035 |
| 8 | random | 0.4481 ± 0.0146 | 8.000 | 1.3307 |
| 8 | static_subset | 0.4489 ± 0.0090 | 4.667 | 1.3309 |

#### boost, day 30, failure probability 0.25

| Budget | Policy | Macro-F1 | Mean cost | Balanced log loss |
|---:|---|---:|---:|---:|
| 3 | aea | 0.3213 ± 0.0055 | 1.812 | 1.5222 |
| 3 | conditional | 0.3419 ± 0.0533 | 2.077 | 1.4887 |
| 3 | entropy | 0.2941 ± 0.0414 | 0.683 | 1.5373 |
| 3 | fixed | 0.3338 ± 0.0258 | 3.000 | 1.4859 |
| 3 | myopic | 0.3186 ± 0.0262 | 1.784 | 1.5331 |
| 3 | random | 0.3308 ± 0.0181 | 3.000 | 1.5100 |
| 3 | static_subset | 0.3338 ± 0.0258 | 1.667 | 1.4859 |
| 5 | aea | 0.3519 ± 0.0197 | 2.971 | 1.4796 |
| 5 | conditional | 0.3643 ± 0.0370 | 3.179 | 1.4574 |
| 5 | entropy | 0.3015 ± 0.0451 | 0.795 | 1.5347 |
| 5 | fixed | 0.4140 ± 0.0239 | 4.000 | 1.4090 |
| 5 | myopic | 0.3648 ± 0.0276 | 2.546 | 1.4832 |
| 5 | random | 0.3566 ± 0.0276 | 4.808 | 1.5000 |
| 5 | static_subset | 0.4140 ± 0.0239 | 4.000 | 1.4090 |
| 8 | aea | 0.3630 ± 0.0207 | 4.643 | 1.4553 |
| 8 | conditional | 0.3929 ± 0.0336 | 5.676 | 1.4329 |
| 8 | entropy | 0.3019 ± 0.0477 | 0.795 | 1.5354 |
| 8 | fixed | 0.4086 ± 0.0156 | 8.000 | 1.4104 |
| 8 | myopic | 0.3658 ± 0.0283 | 2.623 | 1.4822 |
| 8 | random | 0.4086 ± 0.0156 | 8.000 | 1.4104 |
| 8 | static_subset | 0.4079 ± 0.0137 | 4.667 | 1.4093 |

#### boost-temporal, day 30, failure probability 0.0

| Budget | Policy | Macro-F1 | Mean cost | Balanced log loss |
|---:|---|---:|---:|---:|
| 3 | aea | 0.3603 ± 0.0672 | 1.957 | 1.5155 |
| 3 | conditional | 0.3648 ± 0.0097 | 2.195 | 1.4737 |
| 3 | entropy | 0.2803 ± 0.0904 | 0.884 | 1.5301 |
| 3 | fixed | 0.3645 ± 0.0208 | 3.000 | 1.4679 |
| 3 | myopic | 0.3624 ± 0.0226 | 1.831 | 1.4914 |
| 3 | random | 0.3766 ± 0.0094 | 3.000 | 1.4754 |
| 3 | static_subset | 0.3645 ± 0.0208 | 2.333 | 1.4679 |
| 5 | aea | 0.4117 ± 0.1013 | 2.712 | 1.4384 |
| 5 | conditional | 0.4449 ± 0.0621 | 3.634 | 1.3944 |
| 5 | entropy | 0.2921 ± 0.1015 | 1.000 | 1.5171 |
| 5 | fixed | 0.5333 ± 0.0460 | 4.000 | 1.3153 |
| 5 | myopic | 0.4285 ± 0.0027 | 2.483 | 1.4253 |
| 5 | random | 0.4074 ± 0.0508 | 4.808 | 1.4471 |
| 5 | static_subset | 0.5333 ± 0.0460 | 4.000 | 1.3153 |
| 8 | aea | 0.4644 ± 0.0559 | 3.559 | 1.3956 |
| 8 | conditional | 0.4957 ± 0.0239 | 5.976 | 1.3528 |
| 8 | entropy | 0.2871 ± 0.0962 | 1.053 | 1.5261 |
| 8 | fixed | 0.5308 ± 0.0334 | 8.000 | 1.3158 |
| 8 | myopic | 0.4265 ± 0.0089 | 2.581 | 1.4252 |
| 8 | random | 0.5308 ± 0.0334 | 8.000 | 1.3158 |
| 8 | static_subset | 0.5257 ± 0.0367 | 4.667 | 1.3162 |

#### boost-temporal, day 30, failure probability 0.25

| Budget | Policy | Macro-F1 | Mean cost | Balanced log loss |
|---:|---|---:|---:|---:|
| 3 | aea | 0.3448 ± 0.0474 | 1.965 | 1.5418 |
| 3 | conditional | 0.3448 ± 0.0186 | 2.190 | 1.5104 |
| 3 | entropy | 0.2749 ± 0.0866 | 0.876 | 1.5499 |
| 3 | fixed | 0.3477 ± 0.0098 | 3.000 | 1.5150 |
| 3 | myopic | 0.3428 ± 0.0063 | 1.836 | 1.5217 |
| 3 | random | 0.3602 ± 0.0214 | 3.000 | 1.5002 |
| 3 | static_subset | 0.3477 ± 0.0098 | 2.333 | 1.5150 |
| 5 | aea | 0.3930 ± 0.0802 | 2.729 | 1.4814 |
| 5 | conditional | 0.4198 ± 0.0435 | 3.599 | 1.4399 |
| 5 | entropy | 0.2736 ± 0.0852 | 0.989 | 1.5489 |
| 5 | fixed | 0.4741 ± 0.0381 | 4.000 | 1.3886 |
| 5 | myopic | 0.4086 ± 0.0138 | 2.477 | 1.4515 |
| 5 | random | 0.3788 ± 0.0661 | 4.808 | 1.4874 |
| 5 | static_subset | 0.4741 ± 0.0381 | 4.000 | 1.3886 |
| 8 | aea | 0.4151 ± 0.0809 | 3.718 | 1.4575 |
| 8 | conditional | 0.4463 ± 0.0103 | 5.910 | 1.4136 |
| 8 | entropy | 0.2746 ± 0.0859 | 1.039 | 1.5482 |
| 8 | fixed | 0.4735 ± 0.0222 | 8.000 | 1.3899 |
| 8 | myopic | 0.4130 ± 0.0130 | 2.588 | 1.4509 |
| 8 | random | 0.4735 ± 0.0222 | 8.000 | 1.3899 |
| 8 | static_subset | 0.4679 ± 0.0291 | 4.667 | 1.3894 |


The full tables for every budget, mode, representation and strategy are in [phase3_aggregate.csv](phase3_aggregate.csv). Temporal features are detrimental for the current MLP but can help the boosted classifier. Conditional lookahead is not uniformly superior to the strong static subset, hindsight, or myopic controls. Costs 1/2/2/3 are *logical evidence units*, not actual separate HTTP requests; all four classification groups are from one Fink archive. The 25% independent failure condition is simulated.

## Real network budget

Gaia, Pan-STARRS and Fink difference FITS providers were measured on five known sources per tool. The separate execution layer estimates a latency quantile and smoothed success probability, selects positive-utility calls within the remaining planned budget, and charges actual wall time. Network requests can overrun a prediction; the scheduler records this, not a hard deadline. The example uses illustrative fixed utilities, not the trained BTS classifier; no discovery report is submitted. Independent live-provider outputs are not yet input features for the trained acquisition model.

One known-source demonstration: planned 15.0 s, actual 12.38 s; completed difference_stamp (ok), gaia (ok).

## Reproduction

Use a Python environment with the base dependencies; install the optional research extra for the boosted models.

```bash
python -m pip install -e ".[test,research]"
# Obtain the BTS Sample Explorer HTML snapshot (the catalog is mutable).
python -m scripts.collect_aea_real --bts-snapshot bts.html --root datasets/aea/ztf_bts_expanded --per-year 80 --batch 48 --workers 4
python -m scripts.prepare_aea_real --root datasets/aea/ztf_bts_expanded
python -m scripts.prepare_aea_temporal --root datasets/aea/ztf_bts_expanded
python -m scripts.train_aea_real --data datasets/aea/ztf_bts_expanded/groups.npz --out outputs/aea/phase3-stats --conditional
python -m scripts.train_aea_real --data datasets/aea/ztf_bts_expanded/temporal_groups.npz --out outputs/aea/phase3-temporal --conditional
python -m scripts.train_aea_real --data datasets/aea/ztf_bts_expanded/groups.npz --out outputs/aea/phase3-boost --conditional --classifier boost
python -m scripts.train_aea_real --data datasets/aea/ztf_bts_expanded/temporal_groups.npz --out outputs/aea/phase3-boost-temporal --conditional --classifier boost
python -m scripts.replay_aea_real_episode --checkpoint outputs/aea/phase3-stats/model-day3-20261128.npz --data datasets/aea/ztf_bts_expanded/groups.npz --splits outputs/aea/phase3-stats/splits-20261128.npz --budget 5 --output outputs/episode.json
python -m pytest -q
```

BTS: https://sites.astro.caltech.edu/ztf/bts/explorer.php?f=s&subsample=trans&endpeakmag=25

Fink: https://api.ztf.fink-portal.org/api/v1/objects

Original snapshot SHA256 and derived feature hashes are recorded in [phase3_aggregate.json](phase3_aggregate.json). Exact reproduction requires the same snapshot and broker responses; the public repository intentionally excludes raw data and checkpoints. Code regenerates data from publicly available services.

## Remaining research questions

A larger untouched evaluation cohort, independent physical labels beyond BTS, true provider-specific acquired features, observation waiting costs, and statistically rigorous matched-cost comparisons are needed before a publication claim. No survey-wide precision or discovery completeness is established.
