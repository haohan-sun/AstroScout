<div align="center">

<img src="assets/astroscout-banner.svg" width="100%" alt="AstroScout — Autonomous Astronomical Discovery Agent">

<br>

[![Version](https://img.shields.io/badge/version-1.0.0-8b75e8?style=flat-square)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-optional-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Rubin](https://img.shields.io/badge/Survey-Rubin%20LSST-7055b8?style=flat-square)](https://rubinobservatory.org/)
[![ZTF](https://img.shields.io/badge/Survey-ZTF-396a93?style=flat-square)](https://www.ztf.caltech.edu/)
[![Regression](https://github.com/haohan-sun/AstroScout/actions/workflows/regression.yml/badge.svg?branch=main)](https://github.com/haohan-sun/AstroScout/actions/workflows/regression.yml)
[![Status](https://img.shields.io/badge/status-research%20preview-2d8c78?style=flat-square)](#project-status)

**Autonomous evidence acquisition and optical transient discovery.**

[Overview](#overview) · [Architecture](#architecture) · [Autonomous Bot](#persistent-autonomous-bot) · [Quickstart](#quickstart) · [Methods](#methods) · [Training](#training--evaluation) · [AEA Research](#active-evidence-acquisition) · [References](#references)

</div>

---

## Overview

AstroScout is an independent research system for **optical transient detection and evidence-driven astronomical discovery**. It unifies physical image subtraction, learnable source detection, public alert mining, and adaptive scientific review in a single Python workflow.

AstroScout turns heterogeneous astronomical observations into a traceable candidate-review process: discover sources, acquire evidence, revise conclusions when observations change, and prepare reproducible reports. It targets faint transients, long-history events, nuclear activity, and unusual stellar brightening.

### What is new in v1.0.0

- **Persistent survey and recovery:** provider-specific coverage tracking, exact-ID deduplication, deferred-object recovery, a durable candidate registry and restart-safe checkpoints.
- **Evidence Revision Graph:** versioned evidence, temporal witnesses, explicit contradictions and targeted rechecks instead of repeatedly rebuilding an entire candidate dossier.
- **Independent scientific verification:** Rubin pixel diagnostics, original ZTF AVRO packets, local Xingming FITS photometry, catalogue and TNS crossmatches, with missing coverage distinguished from negative evidence.
- **Adaptive research methods:** budgeted acquisition, conditional ambiguity planning, predictive innovation, cohort risk audits, and cost-sensitive stopping, with reproducible replay experiments.
- **Controlled report preparation:** version-bound payloads, explicit approval, duplicate protection and a durable TNS outbox; production submission is not enabled by default.

| Start here | Documentation |
| :--- | :--- |
| Search public alerts | [Quickstart](#quickstart) · [Survey engine](docs/survey_engine.md) |
| Run a persistent candidate service | [Autonomous Bot](#persistent-autonomous-bot) · [Deployment](deploy/README.md) |
| Understand the research algorithms | [Evidence revision](docs/evidence_revision.md) · [Acquisition](docs/acquisition.md) · [Predictive innovation](docs/predictive_innovation.md) |
| Reproduce evaluations | [Cohort audit](docs/cohort_audit.md) · [Stopping](docs/value_stopping.md) · [Prospective evaluation](docs/prospective_evaluation.md) |

**Release scope:** open-source research software and controlled candidate-mode operation. A source release is not a production service installation or a claim of validated autonomous discovery. No credentials, private candidate archive, or unpublished observations are required for offline tests.

<table>
<tr>
<td width="50%" valign="top">

### 01 · Image intelligence

Calibrated FITS processing, astrometric registration, PSF-aware difference imaging, and dense source detection.

</td>
<td width="50%" valign="top">

### 02 · Survey intelligence

Rubin alert ingestion, live ZTF recent-object search, exact-ID deduplication, and long-history candidate recovery.

</td>
</tr>
<tr>
<td valign="top">

### 03 · Physical evidence

Local source fitting, same-band evolution, uncertainty propagation, historical photometry, and counterpart-aware routing.

</td>
<td valign="top">

### 04 · Adaptive review

Budgeted evidence selection, independent-visit counting, public-report crossmatching, and traceable candidate priorities.

</td>
</tr>
</table>


## V4–V6 research archive

The 0.5.0 research freeze introduced experimental V4–V6 review modules and final AEA research code. These remain separately reproducible; the 0.6.0 survey engine uses the established V3 review core.

- [Early brightness prioritization](research/experiments/ztf-priority-v4/report.md): native NumPy inference and independent ZTF image diagnostics.
- [Nuclear-source trajectory review](research/experiments/discovery-v5.1/report.md): 1,110 selected catalog objects and 198,196 retrieved records; 211 independent held-out objects.
- [Archived candidate-queue replay](research/snapshot-v6/snapshot_results.json): eight public object snapshots, 2,724 eligible survey objects, three subsequent TNS reports. The actual archived case AT 2026akxw preceded official receipt by 7.91 hours. Retrospective replay is not an actual discovery claim.
- [AEA final evaluation](docs/aea_final.md): chronological holdout and external-evidence experiments.

Results include negative findings; none establishes overall superiority over a complete production broker. No specialized, validated classical-nova versus variable-star classifier is included. The original raw archives are not bundled; evaluation scripts require the corresponding local data layout, and published protocols and aggregate results document their scope. No unpublished candidate archives or BTSbot weights are distributed.

## Autonomous Survey Engine (v0.6.0)

The new bounded multi-survey engine queries recent ZTF objects without a broker class requirement, queries Rubin Fink tags, and accepts externally supplied object seeds independently of classification. It records incomplete retrieval, preserves exact source IDs and separates recent-event coverage from historical observations.

```bash
astroscout-survey --hours 48 --pages 2 --max-objects 200 --output outputs/survey
```

For private follow-up, supply a user-maintained JSON or JSONL file of object identifiers:

```bash
astroscout-survey --followup-only --seeds targets.json --output outputs/followup
```

Optional official TNS cone searches use bot credentials from environment variables, never from source files. The engine does not send discovery reports. See [survey engine documentation](docs/survey_engine.md) for limits, configuration and output schema.

The repository includes offline CI; provider behavior and full-stream discovery performance still require live validation.

### Xingming Observatory public archive discovery

```bash
astroscout-xingming --projects PSP NEXT HMT CSP PAT EAST KATS \
  --days 3 --max-pages 24 --output outputs/xingming
```

The bounded web discovery module reads official public archive links when no API is available, follows eligible HTML directory links and records FITS resources. Use `--download 3 --max-mib 100` to download a small sample and inspect FITS headers. Unavailable sources and unverified endpoints are recorded explicitly; a raw image is not a confirmed transient. See [Xingming archive integration](docs/xingming.md).


## Persistent autonomous Bot

The persistent Bot extends the research engine with a persistent, evidence-gated candidate-review service. It is ready for controlled candidate-mode deployment tests; unattended scientific reporting is not yet validated. Recent ingestion changes preserve explicit Rubin withdrawals and distinguish official TNS lookup errors from empty results.

| Capability | Implementation |
| :--- | :--- |
| Long-running survey | SQLite registry, scan inbox, bounded retries, restart recovery and immutable per-cycle checkpoints |
| Scientific review | Evidence Revision Graph, exposure-level temporal witnesses, contradiction-aware retries, incremental exact-epoch verification and explicit unresolved states |
| Pixel evidence | Rubin native PSF/WCS/mask diagnostics, original ZTF AVRO triplets, local Xingming difference photometry |
| Repository maintenance | Verified durable checkpoint lease before numbering, private archive staging, fast-forward-only synchronization |
| Experimental learning | Observed conflict-repair yield, frozen-data checksums, chronological training and independent shadow-model admission |
| Reporting | Rubin candidate payload builder, durable TNS outbox, receipt polling, explicit approval and duplicate protection |

```mermaid
flowchart TD
    A[Bounded survey ingestion] --> B[Persistent registry and task queue]
    B --> C[Observation refresh and version check]
    C --> D[Broker, catalogue, image and history evidence]
    D --> J[Evidence revision and temporal witnesses]
    J --> E{Scientific evidence gate}
    J --> K[Observed repair outcomes]
    K --> B
    E -->|Unresolved| B
    E -->|Report preparation eligible| F[Version-bound candidate payload]
    F --> G[Explicitly approved TNS outbox]
    B --> H[Private archive and audit records]
    H --> I[Experimental training and independent validation]
    I --> B
```

### Run the Bot

Use a dedicated private archive checkout and a separate writable state directory. Install optional learning dependencies when training or testing the PyTorch detector.

```bash
python -m pip install -e ".[learning,test]"
# Offline registry audit (no network polling or report submission).
astroscout-bot --archive /srv/astroscout/archive --state /var/lib/astroscout
# Bounded live candidate-mode cycle; discovery numbering disabled without durable checkpoints.
astroscout-bot --archive /srv/astroscout/archive --state /var/lib/astroscout --live --discover
# Continuous candidate mode on a persistent host; numbering still disabled by default.
astroscout-bot --archive /srv/astroscout/archive --state /var/lib/astroscout --live --discover --daemon
```

See [autonomous review documentation](docs/autonomous_candidate_review.md) and the [deployment guide](deploy/README.md) for optional API credentials, private archive synchronization, local FITS roots and TNS controls. The default daemon does not send external reports, allocate discovery aliases or modify human-authored evidence. Private Xingming coordinates are not transmitted without an explicit per-record egress grant. See the deployment guide before enabling allocation or publication.

### Validation and release boundaries

A recorded local regression run on 2026-12-03 passed all 215 tests plus 11 subtests with PyTorch 2.12.0+cu130 (CUDA available), with no skipped tests. This is software verification, not a measurement of survey completeness or astrophysical accuracy.

- The evidence revision fault-injection benchmark contains 416 constructed cases. Both methods retain 64 clean controls; the legacy gate admits 352 targeted fault cases, while the revision gate admits none. This is a targeted software stress experiment, not real-sky precision or recall. A separate public Rubin replay processed 20 objects and 197 alert rows. See [research notes and reproduction](docs/evidence_revision.md).
- Incremental ephemeris replay on 19 eligible public Rubin objects reduces simulated provider requests from 366 to 138 (62.3%); original evidence timestamps and exact query identities are preserved. This is a request-count experiment, not real-provider latency or scientific accuracy.
- Original ZTF packet parsing and Xingming fixed-position difference photometry have been exercised on real archived observations. Missing WCS, mask, passband or timing evidence is not cleared by a successful fit.
- The experimental ZTF ranking baseline measures recorded-positive versus unlabeled-background discrimination (chronological holdout proxy AUC 0.689), not calibrated transient classification.
- Rubin tag-selected retrieval is not a complete alert stream. Additional broker and catalogue adapters may require credentials or encounter incomplete responses.
- Real TNS Sandbox acceptance, authenticated private archive publication, representative end-to-end scientific validation and long-running operational acceptance remain deployment gates.

No private candidate identifiers, unpublished observations, credentials or trained weights are included in the public release.

## Architecture

```mermaid
flowchart TD
    subgraph INPUT["01 / Observation"]
        A["Science + reference FITS"]
        B["Rubin + ZTF alert records"]
    end
    subgraph DETECT["02 / Detection"]
        C["Calibration · registration · PSF"]
        D["Physical difference imaging"]
        E["AstroScoutNet"]
        F["Hybrid evidence"]
        G["Alert QC · exact-ID deduplication"]
    end
    subgraph REVIEW["03 / Scientific review"]
        H["Pixel and temporal evidence"]
        I["Historical baseline · counterpart context"]
        J["Physical routing"]
    end
    subgraph OUTPUT["04 / Candidate discovery"]
        K["Extragalactic"]
        L["Nuclear"]
        M["Unresolved"]
        N["Stellar activity"]
        O["Ranked evidence · duplicate status"]
    end
    A --> C
    C --> D & E
    D & E --> F
    B --> G
    F & G --> H
    H --> I --> J
    J --> K & L & M & N
    K & L & M & N --> O
    classDef input fill:#252344,stroke:#8272c8,color:#f1edff
    classDef process fill:#352d59,stroke:#a193e9,color:#f5f1ff
    classDef output fill:#504184,stroke:#c0abff,color:#ffffff
    class A,B input
    class C,D,E,F,G,H,I,J process
    class K,L,M,N,O output
```

## Quickstart

### Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/haohan-sun/AstroScout.git
cd AstroScout
python -m venv .venv
```

Activate the environment, then install the core package:

```bash
python -m pip install -e ".[test]"
```

<details>
<summary>Environment activation and optional PyTorch support</summary>

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Learnable detector**

```bash
python -m pip install -e ".[learning,test]"
```

</details>

### 1. Search a FITS image pair

Use calibrated science and reference images of the same field and filter.

```bash
python -m astroscout detect science.fits reference.fits --method zogy --agent adaptive --budget 6 --output outputs/image-review
```

| Option | Purpose |
| :--- | :--- |
| `--method threshold\|psf\|zogy` | Select the difference detector |
| `--followup followup.fits` | Verify a stationary source in a later same-filter exposure |
| `--gaia` | Enable Gaia catalog queries |
| `--checkpoint model.pt` | Add a locally trained image detector |

### 2. Search public Rubin alerts

```bash
python -m scripts.live_transient_v2 --hours 24 --recovery-hours 168 --limit 100
```

This queries tag-selected Fink alerts, retrieves source histories, and evaluates candidates with the V3 review module. The request manifest records incomplete and saturated queries.

```text
outputs/live-survey/<run>/
├── ranked.json
├── review_queues.json
├── manifest.json
└── ...                 # provider response snapshots
```

### 3. Review a mixed-survey batch offline

```bash
python -m scripts.review_transient_v3 candidates.json --output outputs/review.json
```

<details>
<summary>Input schema</summary>

The input is a JSON array. Rubin objects contain `oid`, `survey: "rubin"`, `rows`, and optional `context`. ZTF objects contain `oid`, `survey: "ztf"`, `detections`, optional per-band `history`, and `context`.

Source rows retain native broker field names. Synthetic examples are available in [the review tests](tests/test_transient_review.py).

</details>

## Methods

| Module | Implementation |
| :--- | :--- |
| **AstroScoutNet** | Full-resolution epoch and residual encoders, a half-scale context path, and dense detection heads |
| **Image subtraction** | Threshold, PSF-matched and ZOGY-style detection |
| **Hybrid detector** | Physical evidence fused with learned logits |
| **Adaptive agent** | Budgeted tool selection and follow-up verification |
| **Pixel verification** | Local PSF fitting against impulse and dipole alternatives |
| **Transient Review V3** | Same-band evolution, robust baseline anomalies, independent visits, and physical routing |
| **Long-history recovery** | Multi-night candidates spanning at least six days without a known report |

### Evidence-driven temporal review

Rubin nightly fluxes are aggregated by inverse-variance weighting with a systematic error floor. Difference flux is converted to AB magnitude as

```math
m_{\mathrm{AB}}=31.4-2.5\log_{10}(F_{\mathrm{nJy}}).
```

The same-band magnitude evolution is

```math
\Delta m=2.5\log_{10}\left(\frac{F_{\mathrm{late}}}{F_{\mathrm{early}}}\right).
```

Significant brightening **and** fading contribute to review priority. Age and the presence of a catalog counterpart are not universal rejection criteria.

For ZTF stellar activity, the historical baseline is characterized by a per-filter median and robust dispersion:

```math
\sigma_{\mathrm{robust}}=1.4826\,\mathrm{median}(|m_i-\widetilde{m}|).
```

A strong brightening anomaly requires a measured baseline, an amplitude of at least 0.5 mag, and a robust excess of at least five after accounting for measurement uncertainty and a 0.05 mag systematic floor.

<details>
<summary>Scientific review and reporting safeguards</summary>

- Independent visits are distinguished from repeated broker records.
- Different filters cannot establish a same-band decay rate.
- Missing historical coverage is not treated as a non-detection.
- A point-like counterpart alone does not establish stellar identity.
- Known reports, mirror-only non-matches, and missing or expired official checks are kept separate.
- Review scores are heuristic priorities, not calibrated astrophysical class probabilities.
- The standalone image and survey commands do not submit reports. The separate TNS outbox requires explicit approval and production enablement.

</details>

## Training & evaluation

```bash
python -m astroscout.learning train --manifest manifest.json --output checkpoints/run-001 --epochs 10 --device auto
```

```bash
python -m astroscout.learning infer --science science.fits --reference reference.fits --checkpoint model.pt --output outputs/predictions
```

The learning module supports injected-source training, a baseline CNN, checkpointed training, and full-image inference. Training requires user-supplied data; pretrained weights are not included.

Run the regression suite:

```bash
python -m pytest -q
```

## Repository map

```text
AstroScout/
├── assets/              Project graphics
├── astroscout/
│   ├── imaging.py       Calibration and image preparation
│   ├── subtraction.py   Physical difference imaging
│   ├── pipeline.py      Source detection and measurement
│   ├── learning.py      AstroScoutNet and training
│   ├── hybrid.py        Physical–learned fusion
│   ├── agent.py         Adaptive candidate review
│   ├── transient_evidence.py
│   ├── transient_search.py
│   ├── survey_engine.py  Bounded live search and follow-up
│   ├── transient_review.py
│   ├── bot_runtime.py   Persistent survey and numbered registry
│   ├── production_live.py
│   ├── scientific_assessment.py
│   ├── archive_sync.py
│   ├── model_registry.py
│   ├── tns_outbox.py
│   └── data/           Survey and catalog interfaces
├── scripts/            Live search and offline review
├── deploy/             Candidate-mode service and configuration
├── tests/              Regression tests
└── pyproject.toml
```

## Active evidence acquisition

**AstroScout-AEA** is an experimental budget-aware scientific evidence planner. A masked hypothesis classifier updates as evidence is acquired, while a learned policy estimates the next evidence group's utility. Cross-fitted conditional lookahead learns continuation from the observable next state instead of maximizing per-object hindsight gains.

| Research stage | Data | Scope |
| :--- | :--- | :--- |
| Phase 1 | 6,560 PLAsTiCC simulated objects | Masked classifier and active acquisition |
| Phase 2 | 340 real ZTF BTS objects | Chronological early/late evidence replay |
| Phase 3 | 1,157 real ZTF BTS objects | Matched time-kernel and classifier ablations, conditional lookahead, static-subset controls |

The phase-3 cohort includes 82,744 archived alert and upper-limit rows. The 2024 development test contains 207 distinct objects. The full results include unsuccessful ablations and stronger static baselines; the method is not yet established as uniformly superior.

[**Research report and reproduction**](docs/aea_phase3.md) · [Aggregate results (CSV)](docs/phase3_aggregate.csv) · [Machine-readable results](docs/phase3_aggregate.json)

For real-data research, use the optional `research` extra and the scripts described in the report. Independently measured Gaia, Pan-STARRS and FITS acquisition costs are supported by a separate live-provider budget module. No external LLM is required for the research module.

## Project status

AstroScout is an active independent research project. This public source release includes the core algorithms, CLI, alert-review scripts, and regression tests. The desktop workbench, datasets, trained weights, unpublished candidate records, and credentials are not distributed.

The next research priorities are prospective survey validation, independent scientific confirmation, and measurement of provider coverage, candidate precision, latency and long-running reliability. Production deployment additionally requires the acceptance checks in the deployment guide.

## References

**Surveys and scientific services**

[Rubin Observatory](https://rubinobservatory.org/) · [ZTF](https://www.ztf.caltech.edu/) · [Fink](https://fink-broker.org/) · [Lasair](https://lasair.lsst.ac.uk/) · [IRSA](https://irsa.ipac.caltech.edu/) · [Gaia Archive](https://gea.esac.esa.int/archive/) · [TNS](https://www.wis-tns.org/) · [AAVSO VSX](https://vsx.aavso.org/)

**Methods**

Zackay, B., Ofek, E. O., & Gal-Yam, A. (2016). [Proper Image Subtraction](https://doi.org/10.3847/0004-637X/830/1/27). *The Astrophysical Journal*, 830, 27.

Survey products and broker data remain subject to their respective terms and attribution requirements.

---

<div align="center">

**AstroScout**

*Observe · Detect · Verify · Discover*

[Report an issue](https://github.com/haohan-sun/AstroScout/issues) · [Source code](https://github.com/haohan-sun/AstroScout)

</div>

## License

AstroScout is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Survey data and third-party dependencies remain subject to their own terms.

For academic work using AstroScout, please cite the repository and the specific version or commit used. A formal paper citation will be added when available.

## Prospective scientific evaluation

Optional shadow studies freeze first-review evidence and paired assessment decisions before independent adjudication. Sharp finite-cohort bounds retain unlabeled cases, and disagreement-first audit allocation reduces uncertainty in paired error differences without assuming random follow-up. See [protocol and reproducible controlled simulation](docs/prospective_evaluation.md). This does not change report eligibility or establish real-sky accuracy.

## Resilient public evidence acquisition

Original ZTF AVRO retrieval includes a bounded ALeRCE fallback after IRSA. Gaia and VSX add typed IRSA/HEASARC routes; Milliquas v8 supports a pinned local spherical index. Duplicate observation conflicts are quarantined before deduplication. See [deployment and source acceptance](deploy/README.md) and [evidence-revision experiments](docs/evidence_revision.md). Private XMO external egress permissions are unchanged.

Latest development regression for the Dot fallback release: 231 tests and 11 subtests passed locally. This does not replace independent Dot cloud acceptance.

## Experimental budgeted evidence acquisition

The optional dependency-aware planner uses a finite conditional outcome model and exact budgeted dynamic programming. Default reviews collect full first-round retrieval cohorts; experimental budgeted reviews never treat unqueried tasks as negative evidence. See [method, limits and replay protocol](docs/acquisition.md). The production reporting gate remains unchanged.

## Robust planning and ZTF evidence diagnostics

Experimental conditional-ambiguity planning and a same-band ZTF temporal witness are evaluated in [robust planning and historical replay](docs/robust_acquisition.md). The controlled shift benchmark does not establish an advantage over nominal global planning; neither the default acquisition policy nor the scientific admission gate is relaxed.

## Early scientific evidence diagnostics

Anchor-conditioned signed and censored photometry contrasts are recorded after the evidence audit. The diagnostic compares zero prior difference flux with several levels of persistent activity and reports model sensitivity; it never grants reporting permission. See [method and model-mismatch experiments](docs/early_evidence.md).

## Causal predictive innovation

The experimental signed-history diagnostic compares stationary variability with a positive innovation, using a prior-only OU/independent predictive mixture. A timestamp-separated external nuclear ZTF benchmark evaluates class discrimination, not reportability. See [method and benchmark](docs/predictive_innovation.md). Scientific admission remains unchanged.

## Evidence-value stopping and stronger baseline audit

An exploratory real-data study compares richer statistical light-curve baselines, physical predictive features and learned cost-sensitive stopping, with time-separated fitting/calibration and a spatial identity audit. See [results and limitations](docs/value_stopping.md). No learned policy is promoted. Prospective evaluation reports local inbox coverage and queue-to-decision delay separately from scientific adjudication.

## Current-cohort scientific risk audit

An offline randomized audit certifies frozen policy class-wise error bounds without assuming that historical calibration transfers across distribution shift. The direct uniform and shared stratified designs handle unresolved sampled labels conservatively. See [protocol and limitations](docs/cohort_audit.md). This is not reporting authorization or a future-population guarantee.

The current-cohort audit also supports direct false-clearance and nonadmitted-positive proportion bounds, with shared randomized prefixes and conservative unresolved labels. See the targeted audit follow-up in [cohort audit](docs/cohort_audit.md).
