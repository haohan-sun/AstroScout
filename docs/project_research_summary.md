# AstroScout research status (2026-12-03)

This is the integrated development branch, not the EAAI submission or the
production Bot. The original main remains frozen. The project is a research
system for evidence-driven astronomical discovery, covering stationary
optical transients and moving coronagraph sources. It does not yet establish
a unified, validated optimal decision algorithm across those two tasks.

## Core scientific question

How can a survey system identify scientifically interesting events with
incomplete, dependent and changing observations, request the evidence that
matters, revise its claims when evidence changes, and quantify what cannot
be established? Physical models and learned features support hypotheses;
scientific claims retain raw observation identity, provider provenance and
uncertainty. Reporting is gated separately from detection and ranking.

## Implemented architecture

1. Image processing: FITS ingestion, astrometric registration, difference
   imaging, PSF/local source diagnostics and learnable detection.
2. Public transient discovery: ZTF and Rubin broker searches with exact IDs,
   bounded queries, incomplete-window tracking, and durable candidate queues.
   Local XMO processing and privacy-governed public lookups are separate.
3. Scientific evidence: source/visit/packet identities, signed photometry,
   upper limits, temporal witnesses, original exposure and catalogue checks,
   TNS, observer-specific minor-planet lookup. Source conflicts precede
   deduplication. Unavailable evidence is not a scientific negative.
4. Physical inference: early anchor-conditioned photometry and causal
   predictive innovation against historical stochastic variability; not
   calibrated class probabilities. Predictive mixture and stopping policies
   studied on retrospective SN/AGN data.
5. Active verification: repair memory, incremental exact-epoch reuse,
   task acquisition under logical budgets, learned and robust acquisition
   experiments, and evidence graph claim revision/counterfactual tests.
   Exact planning assumptions do not establish optimal scientific acquisition.
6. Scientific evaluation: prospective frozen decisions, incomplete-label
   bounds, disagreement audits, finite-cohort randomized risk certification,
   targeted wrong-admission/false-clearance audits. Independent adjudication
   is required; certification alone grants no reporting permission.
7. Persistent Bot: SQLite state, bounded retries, durable checkpoints,
   immutable evidence records, archive sync and submission outbox. Production
   cloud persistence and actual submission remain separately gated.
8. Sungrazer: four instrument FITS adapters, background subtraction, weak
   peak and tracklet detection, missed-frame and multi-hypothesis search,
   bounded linear/quadratic shift-and-stack, original exposure evidence,
   explicit-ID ephemerides, limited star checks, same-observer angular and
   different-observer geometric association. No confirmed new comet claim.

## Final repair round

All four instruments now receive a default contiguous reference-detector
search without an outer radial cutoff. It retains the conservative inner
mask, existing known masks, three-frame background support, six-pixel
erosion and finite score requirement. Core and C2 edge passes are retained.
One common score image and per-frame peak list allow association across
the former outer radius. The inner region has a stricter threshold, so
very faint crossing objects can still be missed. This covers the reference
grid, not a union mosaic of every rotated footprint, and is not a certified
instrument occulting/support mask. Numeric field coverage and budget caps
are explicit. The optional stack and beam search share the wider grid.

Real replay (research/sungrazer/native_field_replay.json): 16 C2 Meyer
frames plus existing 12-file sets from C3, CCOR-1 and CCOR-2. C2 sampled
maximum radius 8560.2 arcsec; C3 41094.2; CCOR-1 21977.8; CCOR-2 27211.4.
The C2 native-field pass returns 17 hypotheses and matches 6/6 labeled
Meyer positions. The older edge pass also matches 6/6. A controlled
boundary-crossing trajectory retains 9/9 peaks. C3/CCOR-1/CCOR-2 produce
500/769/755 native-field proposals. These are not unique objects,
confirmed comets or labeled false positives; increased review load is real.
The case was already used in development. No new independent test set.

Transient repairs: keep the earliest observed full acquisition cohort per
alias, avoiding repeated versions in temporal train/validation splits.
Do not allow unbound experimental acquisition-budget treatments during
registered prospective studies. Disallow reactivation of closed study
windows; validate decision identity/time against the ledger.
Replace finite equal-mass amplitude sampling in early_evidence by exact
truncated Gaussian integration for signed data and mode-centered
log-domain quadrature for censored data. Independent analytic and
quadrature controls pass; malformed evidence returns unavailable.
Old early-evidence simulation and packet records use the v1 integration
and are retained for provenance, not current numerical performance.
No promotion of experimental policies or relaxation of the scientific gate.

## Evidence inventory (read the linked original protocols)
- docs/aea_final.md: frozen 2025 BTS external-year 289 objects / 21,184
  archived rows. Conditional acquisition underperforms static subset in
  the primary contrast (Macro-F1 0.4537 vs 0.5018). Real independent-provider
  pilot has 411 attempts, 27 unsuccessful; superiority not established.
- docs/evidence_revision.md: controlled faults and real-source-based
  injected conflicts. Exact epoch cache replay 366 to 138 requests on
  19 targets using simulated provider transport, not real latency.
- docs/acquisition.md and docs/robust_acquisition.md: finite outcome
  models and controlled simulations. Robust design did not consistently
  outperform nonrobust planning.
- docs/predictive_innovation.md and docs/value_stopping.md: retrospective
  nuclear SN/AGN photometry. At 12 prior nights basic AUC 0.8976 vs physical
  0.9124. Rich learned policy on the 709-object temporal cohort coverage
  55.99%, selective error 8.56%, mean 11.10 prior nights. Catalogue
  membership does not establish reportability.
- docs/cohort_audit.md: fixed finite cohort 709 objects. In 20 randomized
  runs 320 audits obtain a class-risk certificate for a conservative
  strategy 20/20 times. The conservative strategy admits zero positives
  in the false-clearance study. Actual positive-set error fractions
  11.67%, 11.57%, 10.38% for three nonempty policies, above 10%.
  The targeted audit detects the problem; it does not lower actual error.
- docs/sungrazer.md and docs/sungrazer_advanced.md: real four-instrument
  ingestion, Meyer 6/6 recovery, optional beam 5/6 with cap, 12 Gaussian
  injections on nine registered real frames (10/12 linear vs 11/12
  quadratic), explicit Mercury/Venus/Mars/Halley ephemeris comparisons,
  bounded star cones and controlled stereo geometry. All tests use
  observed development data or controlled injections, not a new blind
  independent population.

## Paper framing and remaining acceptance

Potential organizing contribution: provenance-bound, revisable scientific
hypotheses under incomplete observations, with physical task-specific
diagnostics and auditable verification. The methods are not all novel;
likelihood models, exact finite-population inference, beam association,
shift-and-stack and ray triangulation have established antecedents.
A single coherent objective across detection tasks, independent external
strong baselines, new blind event-level evaluation, calibrated false alarm
and completeness estimates, true prospective discoveries, instrument
astrometric/mask calibration, comprehensive known-comet clearance and
durable cloud deployment acceptance remain outstanding. The project can
support a methods manuscript draft now, but top-journal readiness is not
established. Main, private archive and Dot production pin stay unchanged.
