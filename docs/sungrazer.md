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
The CCOR feeds are rolling, not a historical date-specific retrieval interface.
The --date option selects LASCO directories only. Use locally staged historic
FITS for reproducibility. The current downloader is bounded and requires the
expected FITS signature. Public input files are not committed.

## Processing

Separate instrument/product/shape/filter groups. Reject conflicting repeated
exposures, including identical times with distinct file hashes. For LASCO use
the legacy linear solar-coordinate header transform and exposure-normalized
counts; for CCOR use the compressed science HDU and its ZPN WCS, retaining
instrument-specific processing. Register onto the first retained frame and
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

This is an initial separate research module, not a trained detector or an
operational automated comet discovery service. The public smoke record
contains the actual acquisition filenames, dates, hashes and screening counts.

## Initial live-file smoke result

2026-12-02 UTC LASCO files and 2026-12-03 UTC CCOR files: 12 files per instrument, 48 total. 44 frames entered compatible processing groups. C3 had two distinct files sharing the same observation timestamp and onboard time; both were excluded, along with two singleton filter groups. After the duplicate handling fix all four instruments completed. Results: C2 2/2 background-drift-like tracks; C3 47/48 drift-like, one shared-motion unresolved; CCOR-1 69/69 drift-like; CCOR-2 34/35 drift-like, one unverified. This is a heuristic classification of tracklets, not validated true-negative elimination. The remaining public evidence is in research/sungrazer/unresolved_tracks.json. The CCOR-2 track has five retained exposures from 01:45 to 02:45 UTC and includes repeated quantized positions, so it is particularly important not to infer smooth physical motion from its linear fit alone. Neither candidate has known-object clearance. A NumPy integer serialization error was found in the real-data run, fixed, and the four-instrument smoke repeated successfully. No independent comet test set or learned model has been introduced.
