# Stronger baseline audit and learned evidence stopping

## Research scope

This is a follow-on exploratory experiment on the already observed 2026
Anilkumar et al. ZTF nuclear-source data release
(https://doi.org/10.5281/zenodo.21628415).
It is NOT a new untouched test. The SN versus catalogue-AGN label is not
equivalent to reportability, novelty or a spectroscopic classification of every
individual alert. The released parent sample was selected retrospectively.

The previously published benchmark and model results remain unchanged.
This experiment adds 24 general statistical descriptors (weighted baseline,
reduced chi-square, robust spread, trend, lag covariance, von Neumann ratio,
shape, sampling and photometric uncertainty descriptors) computed solely on
the same selected prior nightly flux values plus the anchor. The strong
baseline is a locally trained histogram gradient-boosting classifier, not an
implementation of a published classifier. The physical extension adds the
existing anchor contrast and stochastic predictive features. A metadata-only
control uses number and span of prior nights. All archives are verified against
published MD5 values. The reference feature cache and rich feature cache
SHA-256 are recorded; anchor time, label and per-stage history size must match
the earlier reference. Coordinates are read only for spatial grouping, not as
model inputs. One-arcsecond connected groups are kept in their earliest
partition; conflicting-label groups are removed entirely. This is a limited
near-coordinate audit, not proof of independent astrophysical identities.

## Learned decision policy

Use 2018 anchors to train each stage classifier, 2019 to fit the stopping
policy and its separate class-balanced logistic probability recalibration,
2020 to calibrate the policy, and 2021+ for exploratory evaluation.
At each stage the observed state consists of the stage scores so far and
the consumed count; no future scores or costs are features. A backward
fitted-value recursion estimates the expected loss of requesting the next
stage. Stop actions have class-balanced conditional error loss or an explicit
deferral penalty 0.18. Continue has expected downstream realized loss plus
a fixed cost per additional night. The four preselected cost values are
0, 0.001, 0.003, 0.008. Fit a bounded-complexity histogram regression model
on the 2019 development cohort. Inference chooses the minimum estimated
loss among permitted actions. The risk-calibration margin may prohibit
a class action; the continuation estimate was fitted without that constraint,
so this is an approximate fitted policy, not a proof of optimal stopping.

Compare with fixed budgets and simple sequential stopping, both with raw
stage scores and with the *same* 2019 recalibrated score histories.
This avoids attributing the benefit of extra calibration data to stopping.
On the 2020 cohort, select among predefined margins using
coverage minus 0.005 times consumed nights, subject to per-class
wrong-admission upper bounds <=0.10 with a Bonferroni-corrected
one-sided Clopper-Pearson interval across 784 combinations. Error among
all members of a true class differs from conditional error among accepted
predictions. Calibration assumes independent and identically distributed
objects within a class; temporal shifts violate that premise. The 2021+
values are observed outcomes, not future guarantees. The measurement
budget is not wall-clock or network cost, and availability of prior time/error
metadata is assumed.

## Results

No pair within one arcsecond was found among 6,137 eligible objects.
Partitions (catalogue AGN, SN) are 2018 (2591,246), 2019 (1447,225),
2020 (727,192), 2021+ (333,376).

| Nights | Metadata AUC | Rich baseline AUC | Rich + physical AUC |
|---:|---:|---:|---:|
| 6 | 0.5666 | 0.8795 | 0.8953 |
| 12 | 0.5469 | 0.9128 | 0.9120 |
| 24 | 0.5698 | 0.9086 | 0.9108 |
| 64 | 0.5145 | 0.9149 | 0.9143 |


The physical augmentation improves the six-night baseline but does not
consistently improve the stronger classifier across longer budgets.
This limits the earlier claim of improvement over simpler features.

| Model and policy | Coverage | Error among accepted | Mean nights | Wrong-admission AGN | Wrong-admission SN |
|---|---:|---:|---:|---:|---:|
| rich recalibrated_fixed12 | 0.4175 | 0.1014 | 11.93 | 0.0901 | 0.0000 |
| rich recalibrated_fixed24 | 0.6023 | 0.0796 | 23.25 | 0.0901 | 0.0106 |
| rich recalibrated_fixed64 | 0.6953 | 0.0791 | 51.14 | 0.0991 | 0.0160 |
| rich recalibrated_sequential | 0.4443 | 0.1175 | 32.99 | 0.1111 | 0.0000 |
| rich learned_0.0 | 0.7094 | 0.0915 | 28.76 | 0.1231 | 0.0133 |
| rich learned_0.008 | 0.5599 | 0.0856 | 11.10 | 0.0901 | 0.0106 |
| rich_physical recalibrated_fixed12 | 0.4104 | 0.1065 | 11.93 | 0.0931 | 0.0000 |
| rich_physical recalibrated_fixed24 | 0.6192 | 0.0774 | 23.25 | 0.0841 | 0.0160 |
| rich_physical recalibrated_fixed64 | 0.4260 | 0.0927 | 51.14 | 0.0841 | 0.0000 |
| rich_physical recalibrated_sequential | 0.4584 | 0.1108 | 32.23 | 0.1081 | 0.0000 |
| rich_physical learned_0.0 | 0.7320 | 0.0925 | 28.89 | 0.1171 | 0.0239 |
| rich_physical learned_0.008 | 0.6051 | 0.0979 | 12.50 | 0.1021 | 0.0213 |


Calibration selected learned_0.008 for rich and learned_0.0 for rich_physical.
The latter exceeds the 10% AGN wrong-admission target on the observed
temporal test. The rich policy is more economical than a recalibrated
fixed12 policy at higher observed coverage and lower observed selective error,
but comparison with fixed24/64 shows coverage tradeoffs. There is no
uniform dominance. No learned policy or classifier is promoted. Keep all
results including failures; do not optimize further against these test labels.

## Reproduction

Run the original innovation and sequential benchmarks to generate the local
reference caches, then:

    python -m scripts.benchmark_value_stopping --input <data-dir> --reference <sequential-features.json> --cache <new-rich-cache.json> --output <new-result.json>

Install .[research,test]. Full local regression: 265 tests and 11 subtests
passed. The CI research job installs the research extras.

## Remaining external and prospective acceptance

ORACLE-2 Lite provides a public checkpoint and expects alert sequence flux,
error, wavelength, time since first detection and photflag, with a hierarchical
taxonomy (https://huggingface.co/vedshah30/Oracle-2-Lite_BTS).
The Standard and Omni variants additionally need context or image inputs.
Our curated forced-photometry benchmark does not supply that exact alert
sequence and may overlap BTS training objects. Do not fabricate photflag,
image inputs, missing alert-arrival times or a contamination-free comparison.
A credible comparison requires a new frozen, object/position-disjoint cohort,
verified model training cutoff and exact published input transformations;
compare matching class definitions, observation cutoffs and resource budgets.
If training membership is unknown, report contamination uncertainty rather
than calling the cohort independent.

Prospective audit now records the local inbox first-seen timestamp at decision
time, when present, and reports inbox denominator, enrollment count, missing
enrollment, scan-window status and local queue-to-decision delays. These are
local system times, not broker delivery timestamps. Inbox states reflect the
evaluation time. Tag-filtered discovery is not a complete alert feed. The
existing blinded independent adjudication and finite-cohort missing-label
bounds remain unchanged. No production reportability, numbering, egress,
archive sync, or default scientific policy changes. No real prospective
campaign or published-model head-to-head was completed in this release.
Use the existing durable checkpoint acceptance before registering a future
study; freeze the model/version and independent rubric, and retain unobserved
objects as unknown. A real discovery claim requires independently confirmed
scientific evidence, not a classification score.
