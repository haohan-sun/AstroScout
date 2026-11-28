# AstroScout

**Autonomous Astronomical Discovery Agent**

AstroScout is a research-oriented system for stationary optical transient detection and evidence-driven candidate review. It connects calibrated FITS image analysis, physically motivated source verification, learnable pixel-level detection, and public-survey alert mining in a single Python codebase.

The goal is to recover scientifically interesting events that may be overlooked by conventional alert filters: faint transients, long-lived unreported candidates, nuclear activity, and unusual stellar brightening.

## Architecture

```mermaid
flowchart TD
    A[Science and reference FITS] --> B[Registration and PSF estimation]
    B --> C[Threshold / PSF / ZOGY-style subtraction]
    C --> D[Physical source measurement]
    B --> E[AstroScoutNet]
    E --> F[Hybrid evidence]
    D --> F
    G[Rubin and ZTF public alerts] --> H[Quality filtering and deduplication]
    F --> I[Scientific review]
    H --> I
    I --> J[Same-band evolution and historical baseline]
    J --> K[Extragalactic / nuclear / unresolved / stellar]
    K --> L[Duplicate status and review priority]
```

## Core methods

| Component | Method |
| --- | --- |
| Image preparation | FITS calibration, celestial registration, PSF and variance estimation |
| Difference detection | Threshold, PSF-matched and ZOGY-style subtraction |
| AstroScoutNet | Full-resolution epoch and residual encoders, half-scale context path, dense detection heads |
| Hybrid detector | Physical evidence and learned logits |
| Candidate agent | Budgeted adaptive evidence selection and follow-up checks |
| Pixel evidence | Local PSF fit versus impulse and dipole alternatives |
| V3 review | Same-filter temporal evolution, robust baseline anomalies, independent-visit counting and physical routing |
| Long-history recovery | Review queue for multi-night events spanning at least six days without a known report |

### Evidence-driven temporal review

For Rubin alerts, the nightly flux estimate uses inverse-variance weighting and a configurable systematic error floor. AB difference magnitudes are computed as

```math
m_{AB}=31.4-2.5\log_{10}(F_{nJy}).
```

Same-band evolution is evaluated in flux space and converted to magnitude differences. Both significant brightening and fading can increase review priority. Age alone does not disqualify an event.

For ZTF stellar activity, the observed total-light magnitude is compared with a per-band historical median. The robust dispersion is 1.4826 times the median absolute deviation. A strong anomaly requires a measured baseline, a brightening of at least 0.5 mag, and a robust excess of at least five after including measurement uncertainty and a 0.05 mag floor. Different filters do not establish a decay rate.

Catalog counterparts are used for routing, not as universal rejection criteria. A point-like counterpart is not sufficient to establish stellar identity. Known reports, mirror-only non-matches, and unverified or expired official checks are represented separately.

## Installation

Python 3.11 or newer is required.

```bash
git clone https://github.com/haohan-sun/AstroScout.git
cd AstroScout
python -m venv .venv
# Activate your environment, then:
python -m pip install -e ".[test]"
# Optional trainable image detector:
python -m pip install -e ".[learning,test]"
```

## FITS image search

Provide calibrated science and reference images covering the same field and filter.

```bash
python -m astroscout detect science.fits reference.fits \
  --method zogy --agent adaptive --budget 6 --output outputs/image-review
```

Optional: use a later same-filter exposure with `--followup followup.fits`, allow Gaia queries with `--gaia`, or add a locally trained checkpoint with `--checkpoint model.pt`. Use a new output directory for each image run.

## Public alert search

```bash
python -m scripts.live_transient_v2 --hours 24 --recovery-hours 168 --limit 100
```

The script obtains tag-selected Rubin alerts from Fink, fetches source histories and public context, and writes the ranked candidates, review queues and request manifest under `outputs/live-survey/`. The historical retrieval window is bounded by provider limits. Saturated tags are reported, not treated as complete coverage. No discovery report is submitted automatically.

Offline mixed-survey review:

```bash
python -m scripts.review_transient_v3 candidates.json --output outputs/review.json
```

The input is a JSON array. Rubin records have `oid`, `survey: "rubin"`, `rows`, and optional `context`. ZTF records have `oid`, `survey: "ztf"`, `detections`, optional per-band `history` and `context`. Source rows retain their native broker field names. See the unit tests for synthetic examples.

## Learning and evaluation

```bash
python -m astroscout.learning train --manifest manifest.json \
  --output checkpoints/run-001 --epochs 10 --device auto
python -m astroscout.learning infer --science science.fits \
  --reference reference.fits --checkpoint model.pt --output outputs/predictions
python -m pytest -q
```

The learning module supports injected-source training, a baseline CNN, checkpointed training and full-image inference. Training data and weights are not included in this source release. V3 review scores are heuristic priorities, not calibrated astrophysical class probabilities.

## Scientific workflow

1. Establish a credible stationary signal using image and photometric evidence.
2. Recover same-band evolution, earlier measurements and genuine non-detections.
3. Identify host or stellar counterparts and assess alternative physical explanations.
4. Check public reporting catalogs independently.
5. Prepare a human-reviewed report for the appropriate scientific service.

Missing archival coverage is never a non-detection. Automatic broker labels are advisory. A public-alert candidate is not a confirmed discovery; classification and discovery credit depend on subsequent scientific review and reporting.

## Data sources and references

- [Rubin Observatory](https://rubinobservatory.org/)
- [Fink broker](https://fink-broker.org/)
- [Lasair](https://lasair.lsst.ac.uk/)
- [Zwicky Transient Facility](https://www.ztf.caltech.edu/)
- [IRSA](https://irsa.ipac.caltech.edu/)
- [Gaia Archive](https://gea.esac.esa.int/archive/)
- [Transient Name Server](https://www.wis-tns.org/)
- [AAVSO VSX](https://vsx.aavso.org/)
- Zackay, Ofek & Gal-Yam (2016), [Proper Image Subtraction](https://doi.org/10.3847/0004-637X/830/1/27).

Survey products and broker data remain subject to their respective terms and attribution requirements.

## Release scope

This repository contains the algorithmic source, CLI, alert-review scripts and synthetic regression tests. Private observation records, live candidate identities, credentials, caches, FITS datasets and trained checkpoints are not published. The desktop workbench is outside this core release.

AstroScout is an independent research project in active development. The current code establishes a reproducible review workflow; it does not claim independently validated survey-wide completeness or discovery precision.
