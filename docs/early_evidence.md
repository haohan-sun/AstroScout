# Early anchor-conditioned evidence contrasts

## Scientific motivation and scope

The historical ZTF replay showed that a strict multi-night temporal witness is
available for very few known supernovae before the archived report timestamp.
Instead of requiring an observable rise or decline, this diagnostic asks whether
earlier photometry is compatible with the measured anchor-level difference
flux. It is deliberately not a classifier or a reportability rule. Earlier
signed forced measurements and non-detection limits carry different information.
The ZTF original alert schema documents diffmaglim as a 5-sigma difference-image
limit (https://zwickytransientfacility.github.io/ztf-avro-alert/schema.html).
The magnitude limit can be image-wide, and alert selection is more complicated
than thresholding a Gaussian random variable. Flux-space treatment of early
non-detections is established in transient science (e.g.
https://doi.org/10.1093/mnras/staf888). No novelty claim is made for censored
Gaussian likelihoods or numerical marginalization.

## Method

Select the earliest quality positive difference detection in the supplied
snapshot as the anchor. Its flux is A and uncertainty is s. For Rubin,
select graph-admissible, same-band prior signed forced photometry with exact
source and visit identity, position agreement within 0.8 arcsec and no
withdrawal or PSF flag. For ZTF, use only earlier same-filter null-candid
limits from the original AVRO bound to that anchor by exact candidate ID and
row digest. Do not transfer earlier-limit evidence from a later packet to an
earlier anchor. Limit selection to the preceding 30 days, one quality-selected
measurement per approximate night, and at most 16 nights. Duplicate physical
identities do not add evidence; conflicting representations block the
diagnostic. The first quality observation in a snapshot is not necessarily the
first ever alert. Missing prior coverage is unavailable, not a zero flux.

Condition on the anchor measurement with a nonnegative flat amplitude prior and
Gaussian noise with an additional fractional uncertainty floor. Evaluate the
resulting truncated-normal amplitude distribution using 128 midpoint quantile
nodes. Compare prior zero difference flux to prior activity at a fraction f
of the anchor amplitude (f in {0.1,0.2,0.5,1}). For a signed observation y,
the model likelihood is Gaussian with mean f*A and combined uncertainty.
For a limit L, the model probability is P(-L < Y < L) for that same Gaussian
measurement model. Convert ZTF AB limits to relative flux, with nominal
sigma=L/5. Use log-space computation. Integrate the likelihood product over
the shared uncertain amplitude rather than substituting a perfectly known
anchor. Report log likelihood contrasts and sensitivity to 5%, 10% and 20%
fractional systematic floors. The assumed independence of selected nights
and Gaussian threshold model are approximations. Selection of detected anchors
and censored-only records is not modeled as a full survey likelihood.
The amplitude integration is numerical, not an exact integral. Positive
contrasts are not posterior class probabilities or proof of historical silence.
The model does not distinguish supernovae, novae, AGN variability, stellar
activity or subtraction artifacts; earlier alert rows omitted from the model
are explicitly counted in the runtime diagnostic.

The diagnostic runs after the evidence graph audit and does not change any
scientific checks, grades, reporting or default task acquisition. The
historical activity alternatives and the systematic sensitivity are deliberately
retained so that a large contrast against a constant anchor-level model
cannot be presented as proof of a novel event.

## Controlled model-mismatch experiment

500 simulated targets per condition, three earlier epochs each, fixed seed.
The anchor flux is around 100 units. Earlier mean flux is zero, 100, or 20.
The censored-only experiments retain only the simulated nondetection epochs;
this intentionally exposes selection effects. Strong contrast means log
likelihood ratio greater than log(100), not a reporting criterion.

| Prior model | Measurements | Strong vs full persistent | Strong vs 20% persistent |
|---|---|---:|---:|
| Quiet | Signed | 499/500 | 115/500 |
| Quiet | Censored | 386/500 | 0/500 |
| Persistent | Signed | 0/500 | 0/500 |
| Persistent | Censored | 1/300 available | 0/300 |
| Faint persistent | Signed | 487/500 | 0/500 |
| Faint persistent | Censored | 385/500 | 0/500 |

The full-persistence contrast confuses faint persistent activity with a quiet
prior. The weaker alternative greatly reduces apparent evidence, also reducing
sensitivity for genuine quiet controls. This is an expected tradeoff and a
negative result for using a simple zero-versus-full-persistence test as a
novelty classifier. Real selection, calibration, reference contamination and
negative-class controls require further evaluation.

## Bounded original-packet controls

The frozen public trace is checked against its existing manifest hashes.
Retrieve eight hash-ranked known-SN objects' earliest quality recorded
measurements from the historical observation window through ALeRCE, parse
the exact original AVRO with the existing physical-field identity checks,
and score the associated prior limits. This is a small selected positive
control, not a representative sample. No prior labels are used by the score.
Observation time is not alert delivery time. The snapshot starts at the
selected historical anchor, not at the first ever detection. No scientific
class accuracy, discovery recall or lead-time advantage is estimated. Results
including per-packet SHA-256, unavailable histories and alternative contrasts
are saved in research/evidence-revision/early_packet_controls.json.

Reproduce:

    python -m scripts.benchmark_early_evidence --output research/evidence-revision/early_evidence_simulation.json
    python -m scripts.replay_early_packets --input research/verification-replay/trace_rest --output research/evidence-revision/early_packet_controls.json

Original-packet replay requires network access and fastavro; provider failures
stay visible. The next scientific experiment needs larger, independently
labeled transient and contaminant cohorts, pre-discovery signed forced
photometry, actual survey completeness and temporally isolated validation.

Final public controls: 8/8 retrieved, 7/8 with eligible history, 6 strong full-persistence contrasts, 1 strong 20%-persistence contrasts. These are model contrasts, not classification success counts. A FITS standard-format warning was recorded during packet parsing; native astrometric/mask clearance is not implied.

Local regression: 251 tests and 11 subtests passed with PyTorch 2.12.0+cu130, CUDA available.

## Numerical revision (2026-12-03)

The original 128 equal-mass quadrature nodes may miss rare anchor-amplitude tails that dominate persistent-model marginal likelihood. Signed observations now use the exact truncated Gaussian integral, censored observations use mode-centered log-domain numerical integration. See tests/test_final_repairs.py. Old simulation and packet replay results are v1 provenance and must be recomputed before using as v2 quantitative results. This change does not establish astrophysical calibration or novelty.
