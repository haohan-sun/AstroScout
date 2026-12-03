# Causal predictive innovation under sparse signed photometry

## Research question and scope

Can a new positive difference-flux measurement be explained by a source's
historical stochastic variability, rather than requiring an additive positive
innovation? The previous anchor-conditioned evidence diagnostic compares a
quiet history to fractions of the current amplitude and cannot distinguish
many variable sources. This new method models temporal covariance and the
uncertainty of a persistent baseline. It never claims that a positive
innovation is a supernova or a previously unreported transient.

Related work includes ALeRCE light-curve classification (Sánchez-Sáez et al.,
2021, https://arxiv.org/abs/2008.03311), active early SN Ia classification
with Fink (https://doi.org/10.1051/0004-6361/202142715), and ORACLE-2
(Shah et al., 2026, https://arxiv.org/abs/2607.00228). ORACLE-2 reports
real ZTF BTS multimodal classification and live deployment; its reported
multiclass scores must not be compared numerically to our binary
nuclear-source experiment. Ornstein-Uhlenbeck / damped random walk models,
Kalman filters and truncated likelihoods are established methods. The
specific combination with evidence revision and an explicitly causal
anchor diagnostic is under investigation; algorithmic novelty over the
literature is not established by this release.

## Conditional predictive mixture

Model each same-band signed prior datum as y(t)=b+x(t)+e(t), with unknown
constant reference offset b, stationary OU process x and heteroscedastic
Gaussian measurement noise plus an optional jitter term. For fixed
amplitude A and time scale tau, the transition is phi=exp(-dt/tau),
innovation variance=A^2*(1-phi^2). Include independent constant-plus-jitter
models as a nested ablation. Condition on the first measurement with a flat
intercept prior, so the joint initial state (b,x) has means (y0,0),
variances (A^2+s0^2+jitter^2,A^2), and covariance -A^2. This integrates
out the unknown offset without fitting it using the anchor.

The fixed grid spans four time scales (3,30,180,1000 days), five nonzero
amplitudes relative to median prior uncertainty (.5,2,8,32,128) and two
jitter levels (0,1), plus four independent noise models. The scale is
computed from prior observations only; grid weights start uniform and
are updated by the prior predictive Gaussian log likelihoods. Kalman
updates evaluate each grid component in O(n) time and constant state size.
Dense Gaussian conditioning on differences from the first datum is used
as an independent numerical control in tests. The model grid and noise
scale are heuristic, not a calibrated population prior.

At an anchor t*, the null predictive density is the weighted mixture
of Gaussians p0(y). The alternative p1(y) adds a positive innovation
with a fixed discrete amplitude mixture in units of prior median
uncertainty (2,5,10,20,50,100,300,1000). Report log p1(y)-log p0(y),
plus a trigger-conditioned contrast if a known one-sided threshold h
was used:

    log[p1(y)/p0(y)] + log[P0(Y>h)/P1(Y>h)]

This is the correct conditional density ratio at a fixed threshold
given the fitted models and past measurements, not an exact likelihood
for the entire survey selection/stopping rule. In particular, real
detection quality, image completeness, dependence between observations,
reference construction, variable selection, nonstationary activity and
model misspecification can affect it. Neither contrast is a posterior
class probability. The runtime does not assume the external benchmark's
synthetic trigger threshold for Rubin.

## External retrospective real-photometry protocol

Data are the independently published ZTF nuclear transient candidate
forced photometry from Anilkumar et al. (2026),
https://doi.org/10.5281/zenodo.21628415 and
https://arxiv.org/abs/2607.28510 (CC BY 4.0).
Use the published SN and AGN ZIP archives (1,042 and 5,113 files,
respectively) verified against the dataset MD5 values. The SN labels
come from published classification catalogues; AGN labels are
catalogue-based, not independent spectroscopic classifications of
each alert. An AGN can also host a transient, so AGN is not a negative
label for scientific reportability. Do not use unknown objects as
negatives. The standalone catalogue CSV download is not necessary
for archive membership labels and was unavailable during the download.

Use flux_org and flux_unc_org, before the published full-curve baseline
correction, rather than flux and flux_unc. Static extinction correction
and the source selection/quality cuts have already been applied by
the dataset authors. For each object select its earliest individual
positive signed measurement above five times its reported uncertainty
with at least six distinct same-band prior noon bins spanning 20 days
within the preceding 365 days. Exclude the entire anchor noon bin from
prior fitting, retain up to 64 previous nights, and select each prior
night's lowest uncertainty measurement. This is a synthetic trigger
on a curated forced photometry series, not an actual alert timestamp
or original discovery. All models see the same anchor and historical
prefix, not future flux, peak time or released classifier probabilities.
The retrospective parent sample itself may depend on later observations.

Freeze a calendar split of 2021-01-01 UTC by anchor time. Each object
appears once, with all training anchors preceding the test anchors.
The benchmark compares univariate scores, logistic regression on
simple causal features, logistic ablations of the previous witness,
independent predictive and correlated predictive contrasts, and random
forest models with/without the predictive features. Use fixed model
settings and report ROC AUC, average precision, balanced accuracy at
0.5 and Brier score where probabilities are available. A paired
class-stratified object bootstrap reports the sampling variation of
AUC differences on this selected test set; correlated nearby sources
or shared survey systematics may violate independent-object resampling.
This does not evaluate discovery recall, novelty, real-time performance,
or population-level risk. A separate external held-out campaign is
needed after method selection.

Reproduce using the [data release](https://zenodo.org/records/21628415)
and installed research dependencies:

    python -m scripts.benchmark_innovation --input <local-data-dir> --features-cache <new-private-feature-file> --output <result.json>

The ZIP archives are not committed. The aggregate result and checksums
are versioned. The feature file is derived public data stored outside
the repository. The runtime diagnostic currently uses only
graph-admissible Rubin signed history with exact object/visit identity,
position and time binding; ZTF limit-only histories remain handled by
the earlier diagnostic. No grade, reportability policy, data egress,
or acquisition strategy is changed. The diagnostic is not a production
classification model.

## Completed external replay

Of 6,155 objects, 6,137 met the eligibility rule: 5,098 catalogue AGN and 1,039 SN. Training anchors before 2021 include 4,765 AGN and 663 SN; the held-out 709 objects include 333 AGN and 376 SN. The 18 ineligible objects were retained in coverage counts. The class proportions and calendar composition differ substantially across the split.

| Model | ROC AUC | Average precision | Balanced accuracy (0.5) | Brier |
|---|---:|---:|---:|---:|
| logistic_basic | 0.8877 | 0.8819 | 0.7050 | 0.2013 |
| logistic_previous_witness | 0.9009 | 0.8902 | 0.7278 | 0.1773 |
| logistic_independent | 0.8963 | 0.8854 | 0.7326 | 0.1771 |
| logistic_correlated | 0.9280 | 0.9160 | 0.8039 | 0.1321 |
| random_forest_basic | 0.9020 | 0.8944 | 0.7636 | 0.1639 |
| random_forest_correlated | 0.9289 | 0.9225 | 0.8477 | 0.1159 |
| anchor_snr | 0.7447 | 0.7830 | — | — |
| previous_witness | 0.8286 | 0.8111 | — | — |
| independent_ratio | 0.8684 | 0.8615 | — | — |
| ou_ratio | 0.9260 | 0.9091 | — | — |
| ou_trigger_conditioned | 0.7803 | 0.8278 | — | — |

- logistic_correlated_minus_logistic_basic: paired AUC difference 0.04031; bootstrap interval [0.02655, 0.05566].
- logistic_correlated_minus_logistic_independent: paired AUC difference 0.03166; bootstrap interval [0.02020, 0.04312].
- random_forest_correlated_minus_random_forest_basic: paired AUC difference 0.02685; bootstrap interval [0.01465, 0.03941].

The unconditioned OU contrast outperforms the independent contrast on this particular cohort. The trigger-conditioned contrast alone performs worse than the raw contrast (0.7803 versus 0.9260 AUC). This is a negative result for using the correction as a standalone ranking score, not evidence against the conditional likelihood identity. The augmented supervised models improve against these internal baselines. The differences do not establish superiority over ORACLE-2, Fink, ALeRCE or other externally deployed methods, and are not a prospective discovery experiment. The current benchmark has been observed and must not be reused as an untouched test set for future method selection.

## Staged evidence consumption and selective decision evaluation

The exploratory follow-on experiment reuses the same external cohort and verifies identical full-budget features and anchor identity for every object. It is not a new independent test. It splits by time into 2018–2019 training (4,509), 2020 calibration (919), and 2021+ test (709). A separate balanced logistic model is trained per budget (6, 12, 24, 64 available prior nights, most recent first); short histories use all available nights. No future values are used. Anchor and history metadata are assumed available; the cost counts consumed prior-night flux values rather than actual query time or requests.

Fixed-budget and sequential policies compare a class-balanced model score to symmetric margins around 0.5. The sequential policy stops at the first confident decision and otherwise defers. Fourteen fixed margins are compared on calibration data, maximizing coverage subject to one-sided Clopper-Pearson bounds <=0.10 for wrong-admission fraction among all members of each true class, with Bonferroni correction across 280 class/policy/margin/model combinations. If none pass, the policy abstains. These bounds require within-class independent identically distributed calibration and future objects; real temporal shift violates that assumption. Test results are empirical, not a future error guarantee. Wrong admission among all true class members is distinct from the error among accepted predictions. No classifier is promoted to the production scientific gate.

| Prior-night budget | Basic AUC | Physical AUC |
|---:|---:|---:|
| 6 | 0.8897 | 0.9088 |
| 12 | 0.8976 | 0.9124 |
| 24 | 0.8848 | 0.9154 |
| 64 | 0.8799 | 0.9226 |

| Policy | Test coverage | Selective error | Mean prior nights | AGN wrong-admission fraction | SN wrong-admission fraction |
|---|---:|---:|---:|---:|---:|
| basic fixed6 | 0.6432 | 0.0987 | 6.00 | 0.0991 | 0.0319 |
| basic fixed12 | 0.7109 | 0.1071 | 11.93 | 0.1381 | 0.0213 |
| basic fixed24 | 0.6065 | 0.1000 | 23.25 | 0.1111 | 0.0160 |
| basic fixed64 | 0.5303 | 0.0904 | 51.14 | 0.0901 | 0.0106 |
| basic sequential | 0.6248 | 0.0790 | 23.88 | 0.0811 | 0.0213 |
| physical fixed6 | 0.5346 | 0.0660 | 6.00 | 0.0511 | 0.0213 |
| physical fixed12 | 0.6389 | 0.0706 | 11.93 | 0.0751 | 0.0186 |
| physical fixed24 | 0.5896 | 0.0670 | 23.25 | 0.0661 | 0.0160 |
| physical fixed64 | 0.6925 | 0.0774 | 51.14 | 0.0961 | 0.0160 |
| physical sequential | 0.5783 | 0.0683 | 28.79 | 0.0631 | 0.0186 |

The physical model improves discrimination across all four budgets. The sequential physical policy consumes 28.79 nights on average versus 51.14 for fixed64 (43.7% fewer) but has lower coverage (57.83% versus 69.25%). Fixed12 uses only 11.93 nights, has 63.89% coverage and 7.06% selective error, compared with 6.83% for sequential. Thus staged stopping is not a uniformly superior cost-risk tradeoff. The simple fixed12 alternative is competitive and should remain a comparison, not be displaced by an unproven adaptive policy. The temporal test also shows that some basic policies exceed the calibration risk target for AGN. The experiment does not establish deployment risk guarantees or actual query savings.

Reproduce after the preceding benchmark creates its reference features:

    python -m scripts.benchmark_sequential_innovation --input <local-data-dir> --reference <reference-features> --cache <new-feature-file> --output <result.json>

Full local regression: 260 tests and 11 subtests passed. This is the first substantial external retrospective classification result for this diagnostic, not evidence that the complete autonomous discovery system meets top-journal publication standards. A new untouched population, strong external published baselines on the same prefix data, actual alert-arrival replay and prospective discovery labels remain necessary. Keep this cohort frozen as an observed benchmark rather than tuning repeatedly on its held-out portion.
