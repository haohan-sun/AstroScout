# AstroScout V5 / V5.1 ? nuclear candidate sequential review

## Scientific scope

Test identification of catalog-labeled SN/TDE against catalog AGN controls, using a causal prefix. This is not a complete blind transient-discovery benchmark; AGN labels are source labels and do not exclude rare transient episodes. No bogus, variable star, or real survey prevalence claim. No automatic report submission.

Source: Anilkumar et al. (2026), ZTF forced-photometry light curves of nuclear transient candidates, DOI 10.5281/zenodo.21628415. Used the published classified_sources.csv only (verified MD5), not the preprocessed light curves or classifier scores; individual alert photometry fetched independently through Fink. Related work includes Fink anomaly detection arXiv:2603.29511, ALeRCE stamp classifier arXiv:2008.03309 and light curve classifier arXiv:2008.03311. Conformal calibration is an established statistical technique; novelty as a method is not established.

Selected 1110 distinct objects, 198196 response records including upper limits/bad-quality, 70 successful batches, 982 QA-retained objects. Original 2022 split observed during V5 development; V5.1 held out remaining disjoint 2022 IDs, not a new calendar year. Earlier BTS research may overlap catalog SN IDs, but previous weights and predictions were not reused for fitting. 2020 fit 347, 2021 independent reference 95 and calibration 96 controls, original 2022 dev 154, extension test 211 (111 SN/TDE, 100 AGN; 6 TDE). 79 2021 positive objects not used in fit/calibration. Feature dimension 74. Five scheduled looks: 0,1,3,7,14 days after first quality g/r positive alert. No future rows used. Position agreement and same-calendar-year QA.

## Method

Equal logit fusion of pooled and per-horizon gradient boosted classifiers. Robust location and MAD scale of fused logit fitted by initial brightness stratum on reference controls. Running maximum of normalized evidence; independent full-trajectory calibration maxima, conservative p-value (1 + number of maxima >= prefix max)/(n + 1). Two strata split at reference-control median first magnitude. Continuous tie-break for ranking, never for p-value threshold. Under within-stratum exchangeability and fixed schedule, event-level false-review probability is bounded by nominal alpha; chronological distribution shift can break that assumption. The first V5 used finite empirical ranks to standardize, saturated above reference maximum and failed: 0 recall at nominal .10, AP .890, versus pooled GBT AP .972 on original 2022 dev. V5.1 fixes saturation and enlarges data; all V5 negative results retained.

Boundary 20.21686 mag; calibration controls [51, 45]. At nominal .10 on fresh test:

| Method | AP | ROC-AUC | Recall | AGN control review rate |
|---|---:|---:|---:|---:|
| conditional_trajectory | 0.9607 | 0.9562 | 0.9369 | 0.1500 |
| fusion_global | 0.9669 | 0.9686 | 0.9550 | 0.1700 |
| pooled_gbt | 0.9684 | 0.9673 | 0.9550 | 0.2000 |
| horizon_gbt | 0.9633 | 0.9683 | 0.9640 | 0.1800 |
| pooled_stratified | 0.9356 | 0.9406 | 0.9009 | 0.1400 |
| brightness | 0.9354 | 0.9608 | 0.9369 | 0.1000 |
| brightness_stratified | 0.9240 | 0.9455 | 0.9009 | 0.1700 |
| logistic | 0.9393 | 0.9623 | 0.9550 | 0.1600 |
| isolation_forest | 0.9459 | 0.9482 | 0.8919 | 0.1300 |
| v3_count_proxy | 0.8408 | 0.8846 | 0.0000 | 0.0000 |
| uncorrected_per_look | 0.9669 | 0.9686 | 0.9550 | 0.2500 |

Paired AP delta vs pooled GBT: {'ap_delta': -0.007688837720460251, 'ci95': [-0.020857546764341258, 0.005521893562895021]}; vs brightness: {'ap_delta': 0.025336301870457767, 'ci95': [-0.019994336235984612, 0.08213630523007161]}. Nominal .10 does not imply matched realized FPR. Conditional trajectory has 15/100 control reviews vs 25/100 uncorrected per-look, recall 104/111 vs 106/111; global fusion 17/100 and pooled GBT 20/100. Brightness baseline 10/100, same 104/111 recall. No superiority over strong baselines. At 20% fixed object review budget, 43/43 positives for both proposed and pooled GBT, vs 42/43 for brightness. At day zero proposed recall 73/111 (8/100 controls), brightness 61/111 (7/100 controls). Only five faint positives, so faint subgroup not robust. Actual 15% exceeds nominal 10%; report chronological calibration drift, not a guaranteed operational bound.

Native NumPy runtime replay: all 211 objects reproduce frozen risk values exactly; prefix checks at days 0 and 3. Uses explicitly marked archive completeness, not proof of live completeness. 89 tests passed, 5 old torch tests skipped. No BTSbot dependencies, no deployment or public push. No scientific candidate was reported by this experiment.

## Reproduction

python -m scripts.collect_discovery_controls
python -m scripts.train_discovery_rank
python -m scripts.collect_discovery_extension  # frozen extension protocol already present
python -m scripts.evaluate_discovery_extension
python -m pytest -q

Frozen model.json, protocol.json, metrics.json, features.npz, runtime-audit.json, summary.json. Original failure archived in discovery-v5. Candidate archives unchanged.

## Submission gate

Not met. Need a non-curated time-sampled alert stream, independent event-level labels including contaminants and scientifically novel events, matched-budget and matched-FPR comparisons with deployed methods, verified lead times and prospective results. Do not infer a high-impact paper from catalog classification AP alone. Retain the architecture as an experimental local module.
