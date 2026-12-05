<div align="center">

<img src="assets/astroscout-banner.svg" width="100%" alt="AstroScout — Autonomous Astronomical Discovery Agent">

**An autonomous research system for discovering, investigating and revising astronomical candidates.**

[![Release](https://img.shields.io/badge/release-1.0.0-8270c5?style=flat-square)](https://github.com/haohan-sun/AstroScout/releases)
[![License](https://img.shields.io/badge/license-Apache%202.0-527da3?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Regression](https://github.com/haohan-sun/AstroScout/actions/workflows/candidate-review.yml/badge.svg?branch=main)](https://github.com/haohan-sun/AstroScout/actions/workflows/candidate-review.yml)
[![Stage](https://img.shields.io/badge/stage-research%20release-8b75e8?style=flat-square)](#release-status)

[Discoveries](#recent-discoveries-reported-to-tns) · [Scientific evidence](#scientific-evidence-in-action) · [Quickstart](#quickstart) · [Architecture](#architecture) · [Algorithms](#research-methods) · [Results](#research-evidence) · [Deployment](#deployment) · [中文说明](docs/quickstart_zh.md)

</div>

---

## Discovering a source is only the beginning

A promising alert starts an investigation. Which observations are independent? Does an earlier light curve support a new event? Is a moving point consistent with a comet, a star or an instrument artifact? Which query is worth making next when the network, time and computing budget are limited?

**AstroScout treats discovery as a persistent scientific process.** It searches public surveys and local images, builds physical evidence for competing interpretations, revisits conclusions when new observations arrive, and allocates limited resources across candidates. Scientific support, operational reliability and permission to report are separate states.

<table>
<tr>
<td width="50%" valign="top">

**Optical transients**

Rubin and ZTF alert mining, calibrated image diagnostics, signed photometry, stochastic historical variability, counterpart searches and evidence-dependent scientific review.

</td>
<td width="50%" valign="top">

**Solar-system candidates**

SOHO LASCO C2/C3 and NOAA CCOR-1/2 image screening, weak motion recovery, multi-hypothesis tracks, quadratic shift-and-stack, and observer-aware geometry.

</td>
</tr>
<tr>
<td valign="top">

**Autonomous investigation**

Persistent queues, versioned evidence, selective repair, scientific-value acquisition and shared resource allocation.

</td>
<td valign="top">

**Reproducible research**

Machine-readable experiment records, chronological comparisons, controlled fault injection, finite-cohort audits and traceable original exposures.

</td>
</tr>
</table>

## Recent discoveries reported to TNS

AstroScout independently identified the following four optical transient candidates in public Rubin Observatory LSST alerts via Fink. All four received public Transient Name Server designations on 2 December 2026. The panels show real Rubin reference, science and difference-image cutouts at two observing epochs. The AT designations are discovery registrations, not spectroscopic classifications.

<div align="center">
<table>
<tr>
<td width="50%" align="center">
<a href="https://www.wis-tns.org/object/2026almj"><b>AT 2026almj</b></a><br>
<a href="assets/discoveries/AT2026almj.png"><img src="assets/discoveries/AT2026almj.png" width="100%" alt="Rubin reference, science and difference images of AT 2026almj"></a><br>
<sub>TNS report 335051</sub>
</td>
<td width="50%" align="center">
<a href="https://www.wis-tns.org/object/2026alpt"><b>AT 2026alpt</b></a><br>
<a href="assets/discoveries/AT2026alpt.png"><img src="assets/discoveries/AT2026alpt.png" width="100%" alt="Rubin reference, science and difference images of AT 2026alpt"></a><br>
<sub>TNS report 335145</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
<a href="https://www.wis-tns.org/object/2026alpu"><b>AT 2026alpu</b></a><br>
<a href="assets/discoveries/AT2026alpu.png"><img src="assets/discoveries/AT2026alpu.png" width="100%" alt="Rubin reference, science and difference images of AT 2026alpu"></a><br>
<sub>TNS report 335147</sub>
</td>
<td width="50%" align="center">
<a href="https://www.wis-tns.org/object/2026alpx"><b>AT 2026alpx</b></a><br>
<a href="assets/discoveries/AT2026alpx.png"><img src="assets/discoveries/AT2026alpx.png" width="100%" alt="Rubin reference, science and difference images of AT 2026alpx"></a><br>
<sub>TNS report 335150</sub>
</td>
</tr>
</table>
<sub>Observations: Rubin Observatory / LSST. Public alerts: Fink. Evidence visualization: AstroScout. Select any image for full resolution.</sub>
</div>

## Scientific evidence in action

<div align="center">
<img src="assets/readme-ztf-evidence.png" width="100%" alt="Three labeled ZTF transient light curves with measured difference magnitudes and uncertainty bars">
<br>
<sub>Actual public ZTF photometry from the frozen historical replay. These are previously reported events, not new AstroScout discoveries.</sub>
</div>

<div align="center">
<img src="papers/astroscout-ii/figures/meyer_native.png" width="100%" alt="Real SOHO LASCO C2 exposures and residual crops from historical Meyer comet recovery">
<br>
<sub>Historical Meyer comet recovery: original C2 exposures and temporal residuals, with post-search position overlays.</sub>
</div>

[Optical replay data](research/verification-replay/trace_rest) · [Meyer replay](research/sungrazer/meyer_integration_replay.json) · [Figure reproduction](scripts/render_readme_figures.py)

## What is new in v1.0.0

- **Evidence-driven review:** version-bound evidence, temporal witnesses, physical inference and selective repair of contradictory or expired observations.
- **Autonomous scientific acquisition:** claim-aware evidence selection, shared budgets, service availability and restart-safe task reservations.
- **Multi-survey discovery:** Rubin, ZTF and local FITS investigation, alongside a separate resumable coronagraph workflow for SOHO and NOAA images.
- **Reproducible evaluation:** chronological comparisons, controlled fault injection, cohort risk audits and historical comet recovery.
- **Controlled reporting:** durable candidate registry, explicit report authorization and a separate TNS outbox.

Version 1.0.0 is the first public major source release. Production reporting and unattended service acceptance remain separate from software availability.

## Architecture

```mermaid
flowchart TD
    A["Public alerts / calibrated FITS / local coronagraph sequences"] --> B["Detection and candidate identity"]
    B --> C["Persistent target queue"]
    C --> D["Scientific evidence graph"]
    D --> E["Physical inference and competing explanations"]
    E --> F["Scientific findings and candidate decision"]
    F --> G["CASA: choose evidence with scientific value"]
    G --> H["Shared budget and task availability"]
    H --> I["Bounded task dispatch and provider adapters"]
    I --> D
    D --> J["Conflict or expired observation"]
    J --> K["Selective repair"]
    K --> I
    F --> L["Independent audit / explicit report authorization"]
```

The diagram describes the research architecture. The opt-in unified runtime currently dispatches Rubin and ZTF review tasks using the existing adapters. Coronagraph screening is a separate, resumable workflow; the experimental service-level planning and observer-geometry modules have their own interfaces.

## Quickstart

Python 3.11 or newer is required. Use a dedicated virtual environment.

```bash
git clone https://github.com/haohan-sun/AstroScout.git
cd AstroScout
git checkout v1.0.0
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -e ".[test,research]"
python -m pytest -q
astroscout --help
astroscout-bot --help
```

For the optional neural image detector, install a PyTorch build appropriate to your hardware and `.[learning]`. A GPU is not required for the core scientific review. The repository contains source code and compact experiment records, not private candidate archives or raw survey archives.

### 1. Local image investigation

Provide aligned or astrometrically compatible calibrated images of the same field and filter.

```bash
astroscout detect science.fits reference.fits --method zogy --agent adaptive --budget 6 --output outputs/image-review
```

Use `--followup later.fits` for a later same-filter exposure. Catalog queries are opt-in via `--gaia`. See the historical [image and learning implementation](astroscout/learning.py) and [survey documentation](docs/survey_engine.md).

### 2. Search public alerts

These commands contact public data providers. Start small and obey provider usage policies.

```bash
astroscout-survey --hours 48 --pages 2 --max-objects 200 --output outputs/survey
```

For a user-supplied object list:

```bash
astroscout-survey --followup-only --seeds targets.json --output outputs/followup
```

Rubin Fink queries and ZTF searches preserve source identities and explicitly record saturated or incomplete retrieval. A completed query is not proof of full sky coverage. Details and input schema: [survey engine](docs/survey_engine.md).

### 3. Search coronagraph images locally

Supply a directory containing FITS exposures from one camera:

```bash
astroscout-sungrazer --camera c2 --date 2026-12-02 --input local-fits/c2 --output outputs/c2.json --limit 12 --beam-search
```

Or arrange local files in camera subdirectories `c2/`, `c3/`, `ccor1/` and `ccor2/` under a common input directory:

```bash
astroscout-coronagraph-batch --input local-fits --output outputs/coronagraph --limit 12 --beam-search
```

The batch tool hashes input files, method code and configuration; an identical completed batch reuses its verified result. It never downloads files or sends reports. Optional `--shift-and-stack` enables bounded weak-motion screening. For explicit public downloads, instrument metadata and limits, see [sungrazer search](docs/sungrazer.md) and [motion and geometry methods](docs/sungrazer_advanced.md).

### 4. Persistent scientific review

Prepare your own candidate archive using the documented `targets.csv` and per-object metadata structure. Keep it private and separate from runtime state.

```bash
astroscout-bot --archive private/candidate-archive --state runtime-state
```

This command imports the local archive and summarizes state without performing live review.

**Research preview: shared-budget shadow mode.** Explicitly opt in to public-data queries while keeping scientific trial results separate from ordinary grades, numbering and report submission.

```bash
astroscout-bot --archive private/candidate-archive --state shadow-state --live --unified-budget 24 --limit 6 --http-budget 120 --http-per-host 40
```

The scheduler retains reservations, evidence versions and receipts across local restarts. It uses historical same-survey CASA traces when at least 64 eligible full reviews are available, otherwise a bounded fallback. Logical task tokens and HTTP attempt quotas are different resources. The HTTP guard covers standard Requests and urllib HTTP(S) sends in the isolated dispatcher; it is not an operating-system network firewall.

Read [unified runtime](docs/unified_runtime.md), [release operation guide](docs/release_operations.md) and [deployment instructions](deploy/README.md) before enabling a daemon.

## Research methods

| Method | Research question | Implementation / protocol |
|---|---|---|
| Physical image evidence | Is the residual consistent with a real source? | [Image and transient review](docs/autonomous_candidate_review.md) |
| APES / ATO | Which targets and service routes deserve limited resources? | [AEA research](docs/aea_final.md) |
| Predictive innovation | Does a new flux measurement exceed historical stochastic variability? | [Causal prediction](docs/predictive_innovation.md) · [Early evidence](docs/early_evidence.md) |
| Evidence Revision | Which scientific claim loses support when an observation changes? | [Evidence graph](docs/evidence_revision.md) |
| Selective Repair | Can a disputed claim be repaired without repeating the whole investigation? | [Longitudinal verification](docs/evidence_revision.md#longitudinal-repair-evaluation) |
| CASA | Which additional evidence can produce a valuable scientific conclusion? | [Claim-aware acquisition](docs/scientific_acquisition.md) |
| Portfolio Acquisition | How should candidates share a finite scientific budget? | [Cross-target allocation](docs/portfolio_acquisition.md) |
| Shared Service Planning | Can one failed query inform the planning of other targets? | [Shared operational states](docs/shared_service.md) |
| ScientificValue / stopping | How should decision loss and information cost determine acquisition? | [Decision value](docs/scientific_decision_value.md) · [Stopping](docs/value_stopping.md) |
| Risk Certification | What risk is supported by independent labels of a frozen cohort? | [Finite-cohort auditing](docs/cohort_audit.md) |
| Motion and geometry | Can weak moving evidence be combined across exposures and observers? | [Coronagraph research](docs/sungrazer_advanced.md) |

## Research evidence

The research program evaluates different capabilities with matched baselines rather than treating every metric as a discovery-rate estimate.

| Experiment | Representative measured result | Evidence type |
|---|---|---|
| [Selective repair](research/evidence-revision/longitudinal_revision_ablation.json) | 384 versus 1,344 task attempts, same 96 repaired and 96 unresolved-blocked cases | Controlled repeated review |
| [CASA](research/evidence-revision/scientific_acquisition_replay.json) | 23.0% and 28.9% lower logical cost than retrieval planning at matched terminal outcomes in two selected conditions | Controlled provider responses |
| [Shared allocation](research/evidence-revision/portfolio_acquisition_expanded.json) | 32 versus 24 terminal outcomes at 24 tokens, ordinary-service condition | Controlled four-target batches |
| [Persistent runtime](research/evidence-revision/unified_runtime_replay.json) | 75 versus 35 terminal target-cycle outcomes, 3.0% more tokens; all 34 targets served | 144-cycle virtual-time replay |
| [Historical stopping](research/evidence-revision/value_stopping_replay.json) | 55.99% versus 41.75% coverage at 11.10 versus 11.93 mean prior nights | Retrospective ZTF cohort |
| [Meyer replay](research/sungrazer/meyer_integration_replay.json) | Six of six reported positions recovered after widening the image search | Real historical C2 exposures |
| [Motion recovery](research/sungrazer/manuscript_motion_baselines.json) | 11/12 quadratic stack, 10/12 linear stack, 5/12 peak linkage | Injections on real C2 backgrounds |

<div align="center">
<img src="assets/readme-research-results.png" width="100%" alt="Controlled benchmarks for selective repair, shared allocation and motion recovery">
<br>
<sub>Selected controlled comparisons; not a measurement of sky-wide discovery accuracy.</sub>
</div>

The tables report development-cohort and controlled experiments; repeated target-cycle outcomes are not unique discoveries. Strong fixed-feature, fixed-budget and circuit-breaker baselines remain competitive in some conditions. Full results retain both positive and negative comparisons.

The evolving manuscript and evidence inventory are in [AstroScout II](papers/astroscout-ii). The original 0.6.0 research baseline is preserved at [v0.6.0](https://github.com/haohan-sun/AstroScout/tree/v0.6.0).

## Deployment

- [Persistent runtime and configuration](docs/unified_runtime.md)
- [Release operation guide](docs/release_operations.md)
- [Linux service and durable state](deploy/README.md)
- [Prospective study protocol](docs/prospective_evaluation.md)
- [Security and responsible use](SECURITY.md)

Inspect local disk usage without deleting data:

```bash
astroscout-storage --state shadow-state --max-state-mib 10240 --min-free-mib 1024
```

The deployment guide describes the separate writer lease and verified checkpoint requirements. Long-term public-data traffic, cloud cross-executor durability, and independent event adjudication are acceptance tests for a real prospective campaign. No discovery or submission task is enabled by installing the package.

## Release status

**1.0.0 is the first public major research release.** The release candidate passed 364 regression tests and 29 subtests, with no failures or skips, in the Windows Python 3.11 environment. Local regression, controlled replay and source-package installation are the release gates. The sustained live survey, endpoint-specific quota calibration, cloud deployment, and prospective scientific evaluation are separate milestones. Coronagraph batch screening does not yet share the Bot's live target budget. Check [CHANGELOG](CHANGELOG.md) for changes and [release operations](docs/release_operations.md) for scope.

## Citation and license

If AstroScout is useful in your research, cite the software version and the exact experiment protocol. See [CITATION.cff](CITATION.cff). References for astronomical data sources and related work are included in the [manuscript](papers/astroscout-ii/main.tex), [AEA research archive](docs/aea_final.md), and instrument documentation.

Released under [Apache License 2.0](LICENSE). Third-party data, survey terms and model weights retain their respective licenses. AstroScout is an independent research project, not an official Rubin, ZTF, SOHO, NOAA or TNS service.

[Report a bug](https://github.com/haohan-sun/AstroScout/issues) · [Security](SECURITY.md) · [Releases](https://github.com/haohan-sun/AstroScout/releases)

## External agents

AstroScout exposes a provider-neutral public research tool API for Codex and other agents. See [AGENTS.md](AGENTS.md), [the API contract](docs/agent_api.md) and the task skills in [.agents/skills](.agents/skills). No external model or production service is enabled by default.
