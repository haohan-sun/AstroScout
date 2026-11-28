# AstroScout V4 ZTF priority (offline candidate)

## Architecture

54 causal alert features: photometric history, early color, upper limits, reference context, error and DRB; first-alert and day-3 gradient-boosted models. Native JSON inference with NumPy only, no external model or runtime dependency. Independent robust normalization and Gaussian PSF/dipole/impulse diagnostics. V3 dispositions remain authoritative. Optional brightness review list never overrides known SSO, known reports, stellar/variable context or insufficient evidence. Model scores predict eventual BTS peak <=18.5 conditional on known extragalactic objects; not calibrated discovery probabilities.

## Frozen protocol

950 training objects (2020?23), 207 validation objects (2024); 289 development test objects (2025); fresh 2026 catalog collection: 177 selected, 170 quality-screened, 11,290 records, 129 with peak before pre-specified maturity cutoff MJD 61299. Labels from published BTS, no future measurements used as features. Causal cutoff first quality g/r trigger or +3 days. Candidate models selected on 2024 validation only. 2025 was already used in BTSbot and AEA studies, not pristine. 2026 labels not used for selection. Both models frozen before evaluating 2026. BTS peak not guaranteed final physical peak. Sample class-stratified; excludes nontransient contaminants.

| Horizon | Year | Learned AUC | First mag AUC | Same-window brightest AUC | Paired 95% CI vs same-window |
|---|---|---:|---:|---:|---|
| 0d | 2025 | 0.7270 | 0.7087 | 0.7087 | [-0.0249, 0.0647] |
| 0d | 2026 | 0.7025 | 0.6989 | 0.6989 | [-0.0718, 0.0844] |
| 3d | 2025 | 0.8157 | 0.7087 | 0.7615 | [0.0168, 0.0976] |
| 3d | 2026 | 0.8325 | 0.6989 | 0.8275 | [-0.0541, 0.0671] |

## Same 46 BTSbot objects

| Method | ROC-AUC | AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| BTSbot | 0.7150 | 0.7780 | 1.0000 | 0.4545 | 0.6250 |
| AstroScout_V4 | 0.7670 | 0.8300 | 0.4737 | 0.8182 | 0.6000 |
| first_mag | 0.7765 | 0.8261 | 1.0000 | 0.4545 | 0.6250 |

Paired AUC difference vs BTSbot 0.0521, 95% CI [-0.06683238636363625, 0.1767282196969696]. Same object and first magnitude matched, Fink vs Avro features; comparison uses retained prior results, no BTSbot reinstallation. BTSbot score used packet DRB in place of regenerated DRB. First magnitude remains a strong baseline. Neither day-0 nor day-3 model establishes improvement on the new 2026 sample vs same-window brightness. Learned validation-F1 thresholds trade precision for recall; at fixed top 20% budget, no recall improvement on either full test year.

## Real archive shadow replay

157 Avro packets decoded, 123 known SSO, 0 given a bright score. {'incomplete_trigger_history': 15, 'gated': 132, 'scored_brightness_only': 10}. {'unavailable': 20, 'point_source_supported': 137}. 21 packets had at least one image diagnostic/normalization failure. Gaussian proxy confirms point-like morphology, not stationarity or astrophysical class. No unconfirmed candidate assigned a truth label. Synthetic impulse and dipole tests passed.

## Recommended use

Keep V3 online unchanged. Use direct observed magnitude as a first-alert baseline, retain learned score as advisory especially after three days; do not substitute it for evidence quality. Actual sky-discovery precision/recall requires an independently labeled alert-stream cohort. No claim of overall BTSbot superiority. No new third-party models installed. Generic temporary Avro decoder removed after replay.

## Reproduce

python -m scripts.train_ztf_priority (requires sklearn only for training)
python -m scripts.train_ztf_priority --test-2026
python -m scripts.replay_ztf_priority --out outputs/benchmark/ztf-priority-v4/live-shadow.json (optional fastavro)
python -m pytest -q

Models: priority-day0.json and priority-day3.json. Protocol and metrics retained in this directory.
