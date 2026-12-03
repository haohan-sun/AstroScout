# Experimental sungrazer search

This branch adds a separate read-only search for moving objects in public
coronagraph FITS images. It does not create transient-source aliases, write
to the private archive, run the existing Bot or submit observations.

## Input sources

- SOHO LASCO C2/C3 level 0.5: https://umbra.nascom.nasa.gov/pub/lasco/lastimage/level_05/
- NOAA CCOR-1: https://services.swpc.noaa.gov/products/ccor1/fits/
- NOAA CCOR-2: https://services.swpc.noaa.gov/products/ccor2/fits/

See the [Sungrazer official guide](https://sungrazer.nrl.navy.mil/soho_guide)
and [NOAA coronagraph information](https://www.spaceweather.gov/products/coronagraph).
The CCOR feeds are rolling. The downloader filters their filenames to the
requested UTC day before applying the frame limit. Use the NCEI archive or locally staged historic
FITS for reproducibility. The current downloader is bounded and requires the
expected FITS signature. Public input files are not committed.

## Processing

Separate instrument/product/shape/filter groups. Reject conflicting repeated
exposures, including identical times with distinct file hashes. For LASCO use
the legacy linear solar-coordinate header transform and exposure-normalized
counts; for CCOR use the compressed science HDU and its ZPN WCS, retaining
instrument-specific processing. Use LASCO MID_DATE/MID_TIME with a check
against exposure start and duration, and check the CCOR exposure midpoint
against its recorded time window. Mask missing native CCOR pixels and
LASCO C3 bright horizontal detector-row bleed before interpolation.
The C3 warning flags a morphology shared by planets and bright stars.
Register onto the first retained frame and
mask conservative annuli. Subtract temporal median background, apply compact
spatial bandpass and local MAD normalization. The score is not calibrated SNR.
Link peaks with time-aware velocity prediction and least squares motion
residuals across at least five consecutive retained compatible frames. These
are not necessarily consecutive original exposures. Preserve every track's
native 1-based FITS pixel locations, UTC and file SHA-256. Flag approximate
sidereal drift and common motion as unresolved contaminants. The geometric
velocity and background model are screening heuristics, not orbit fits.

The output is explicitly unverified. Existing star, planet, known comet,
dust, CME, detector artifact and calibration checks are not sufficient for
reporting. No negative result establishes absence of a comet. FITS header
warnings were encountered in real inputs. Cross-instrument astrometric
validation, observer ephemerides, moving-object catalogue comparison, native
PSF/noise characterization, historical known-comet recovery and training
data for learned detection remain necessary before deployment. No automatic
reporting is implemented.

## Usage

    python -m astroscout.sungrazer --camera c2 --date 2026-12-02 --input <directory> --output <new-json> --download --limit 12

For CCOR use ccor1 or ccor2; for a local sequence omit --download.
Use the reproducible local smoke test to inspect all four data directories:

    python -m scripts.sungrazer_smoke --input <parent-with-c2-c3-ccor1-ccor2> --output <summary-json> --date 2026-12-02

Use `--shift-and-stack` with `astroscout.sungrazer` for a bounded secondary
search. It sums signed residuals on a linear velocity grid, drops the strongest
positive epoch, requires positive support in multiple epochs, and refines
surviving positions and velocities by bilinear interpolation. Search scores
depend on template count and background structure. The output retains an
explicit state when the motion span or search budget is insufficient.
The default covers up to 30 analysis pixels per hour. The labeled historical
C2 sample includes faster motion (median 42–100 native pixels per hour across
individual sequences). For a separately budgeted diagnostic adjust
`--stack-max-speed` with `--stack-velocity-step`. Higher velocity coverage
does not establish completeness, especially between widely separated templates.

The offline GPU experiment in `scripts/train_sungrazer.py` compares a small
learned reranker with an aligned physical score on grouped exposure sequences.
Injected targets and annotated SOHO display frames have separate evaluation
protocols. Keep models in shadow and retain the simpler score as the reference.

This is an initial separate research module, not a trained detector or an
operational automated comet discovery service. The public smoke record
contains the actual acquisition filenames, dates, hashes and screening counts.

## Initial live-file smoke result

2026-12-02 UTC LASCO files and 2026-12-03 UTC CCOR files: 12 files per instrument, 48 total. 44 frames entered compatible processing groups. C3 had two distinct files sharing the same observation timestamp and onboard time; both were excluded, along with two singleton filter groups. After the duplicate handling fix all four instruments completed. Results: C2 2/2 background-drift-like tracks; C3 47/48 drift-like, one shared-motion unresolved; CCOR-1 69/69 drift-like; CCOR-2 34/35 drift-like, one unverified. This is a heuristic classification of tracklets, not validated true-negative elimination. The remaining public evidence is in research/sungrazer/unresolved_tracks.json. The CCOR-2 track has five retained exposures from 01:45 to 02:45 UTC and includes repeated quantized positions, so it is particularly important not to infer smooth physical motion from its linear fit alone. Neither candidate has known-object clearance. A NumPy integer serialization error was found in the real-data run, fixed, and the four-instrument smoke repeated successfully. No independent comet test set or learned model has been introduced.

## Recheck of the two historical tracks

The [recheck record](../research/sungrazer/track_recheck.json) links the initial
manifest to native-pixel diagnostics. Run `research/sungrazer/recheck.py`
against the original FITS and any additional public exposures to regenerate
science and differential panels, time tracks, and coordinate tables. The C3
track is a bright-source saturation warning. The CCOR-2 track traces the
differential response of a dark feature. Neither passes positive-source
morphology review. The updated smoke run contains other unverified proposals
and is a system rehearsal, with no completeness or sky-absence inference.

## Meyer edge omission repair

The observed 2026-12-02 Meyer candidate has six published positions
5699–6319 arcsec from the solar center, beyond the former 5500 arcsec
core radius. A separate image-only outer annulus pass (5350–6900 arcsec)
is now part of the default C2 search. Preserve the original core pass.
Use a 3.5 local MAD residual threshold, 3x3 nonmaximum suppression,
120 native pixels/hour maximum speed and 3 analysis-pixel linkage
tolerance. The parameters are inherited from the prior Meyer development
experiment, not optimized or validated on an untouched cohort. The
outer limit is not a proof of complete coverage of the detector.
Per-frame valid score-pixel counts, peak caps and seed-pair caps are
recorded; a saturated budget produces an explicit incomplete result.
Core and edge hypotheses may overlap, so proposal counts are not unique
objects. No photometric or catalogue clearance is inferred.

The secondary edge pass permits one missed interior peak after a valid
two-frame seed, with no more than one hour between linked observations
and at least five actual peaks. The missing frame is recorded separately
and never counted as a detection. The strict pass remains unchanged;
the secondary pass consumes the same explicit seed-pair budget.
Greedy nearest-neighbor continuation is not exhaustive, and gaps before
the initial two-frame seed are not handled. This is not orbital fitting.

On the same 16 real C2 FITS, the integrated image-only search produces
3 core, 4 strict edge and 2 gap proposals, with 0/6 core and 6/6 strict
edge matches to the published native-pixel labels (maximum error
1.422 pixels). The gap pass adds two other unverified proposals, not
additional known comets. The labels are loaded only after the blind
output is written; the case itself was previously observed. See
research/sungrazer/meyer_integration_replay.json. Actual recovery rates,
false positives and the general applicability of the edge settings
remain unknown. No new test population is introduced.

    python -m scripts.replay_sungrazer_edge --fits <fits/c2> --labels <native-labels.json> --blind-output <new-blind.json> --output <new-evaluation.json>

Next work: instrument-native valid field and masking coverage, gap-aware
multi-hypothesis association across core/edge boundaries, motion-compensated
weak search with bounded velocity/acceleration templates, and known-object
checks. The report gate remains closed for all hypotheses.

See [advanced motion and observer geometry](sungrazer_advanced.md) for optional beam, acceleration, catalogue and cross-camera checks and their limitations.

## Reference-detector coverage revision

All four cameras now run a default additional continuous reference-detector search without a fixed outer radius. It records eligible pixel counts, inner mask, footprint, budget limits and cross-former-boundary track flags. Reference footprint, unknown instrument masks and edge erosion remain limitations. See the [project research summary](project_research_summary.md) and research/sungrazer/native_field_replay.json. The optional beam/stack now share the expanded grid; their earlier measured replay results describe their original field. No claim of full physical instrument coverage.
