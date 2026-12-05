---
name: lightcurve-analysis
description: Analyze transient or variable-source photometry, prior activity, physical signatures and uncertainty without inventing observations.
---

# Light-curve science

First obtain real, source-bound observations with the scientific-evidence skill. Use modules early_evidence, innovation, temporal_witness and research_stopping as applicable; inspect their actual input contracts before use.

1. Preserve original measurements, time system, filters, uncertainty, flags and non-detection limits; deduplicate by exposure ID.
2. Separate quality-filtered detections from upper limits. Distinguish lack of historical observations from a meaningful non-detection.
3. Examine rise, decline, repeated activity, color and possible host association. For variable-source hypotheses, assess period coverage, aliases and independent nights before claiming periodicity.
4. Use appropriate physical models and compare alternatives. Quote the actual fit statistics and uncertainty, not a classification inferred from a single color or magnitude.
5. Keep catalogue class, model advisory probabilities, independent spectroscopic classification and a TNS registration separate.

Output a reproducible light-curve summary with observation IDs, filters, epochs, data coverage, fit method and unresolved alternatives. Do not invent photometry, spectra or redshifts. No direct live classifier is exposed by the external agent API.
