# Bounded multi-hypothesis coronagraph motion inference

## Scope
The following are research modules, not an operational discovery claim.
The existing strict core and edge passes stay intact. The optional
--beam-search flag uses a contiguous C2 2400–6900 arcsec field, including
the boundary, but does not establish complete instrument coverage.
No changed settings have been validated on an untouched comet population.

## Multi-hypothesis association
Construct bounded pairs of measured peaks over at most two missed frames.
Use a loose third-frame reachable-position test with the prescribed
acceleration and centroid tolerance. Rank retained seeds by normalized
third-hit residual with a small peak-support term. Expand at most 1200
seeds, maintaining at most four branches per seed and three alternative
matches per step. Fit linear paths, optionally quadratic paths after four
observations when the bounded acceleration fit reduces residual by at
least 0.2 pixels. Require at least five actual measurements; missing
exposures are never detections. Limit speed, acceleration, per-fit RMS,
gap duration and total missing observations. The ranking and tolerances
are heuristic, not a probabilistic association model. Pruning and output
caps are explicit. Alternatives may refer to the same object.
The search is not exhaustive, globally optimal, or calibrated.

## Quadratic motion compensation
For reference position r, velocity v, acceleration a, and centered time t,
sample at r + v*t + 0.5*a*t^2. Each integer template accumulates signed
local robust residuals. The strongest contribution is removed and at
least the configured number of finite samples and positive supports are
required. The residual sum is divided by sqrt(n-1). This is a screening
score, not a Gaussian detection significance. The velocity and acceleration
grids are bounded by template and pixel budgets; refine surviving positions
with bilinear samples and bounded continuous optimization. Record each
per-exposure residual, native aperture diagnostic and leave-one-out
fixed-path score. Neither subpixel centroids nor full orbit uncertainty
are calibrated. Linear mode remains the default. With --beam-search,
the C2 stack covers the same contiguous annulus.

## Observer geometry
Use exact FITS UTC midpoints. Obtain SOHO heliocentric vectors from JPL
Horizons at TDB-converted epochs; validate the returned target, observer,
row count and epoch. Use CCOR HCI vectors only when the units are consistent
with DSUN_OBS. The tested CCOR-1 and CCOR-2 files use different HCI vector
units. Use solar-west and solar-north basis vectors following the
helioprojective coordinate convention. Transform J2000 ecliptic vectors
using the mean solar equator. SOHO known-object checks use apparent
(LT+S) observer-centered target and Sun vectors. CCOR explicit target
checks use geometric heliocentric vectors with one light-time correction
and omit stellar aberration. Known comet SPK IDs are resolved through
Horizons Lookup and matched to the primary designation; the CAP command
selects the returned apparition solution, not a discovery-era orbit.
Query explicit IDs only; no complete comet list or discovery novelty check
has been established. Bright Gaia and SIMBAD initial-cone checks reuse
the same source's proper-motion prediction across measured exposures.
The approximate ICRS transformation lacks parallax/aberration correction;
catalogue availability, high proper motion, brightness and bounded cone
coverage limit the result. All matches remain hypotheses.

For cross-camera association, form 3-D rays from the actual observers
and measured peak coordinates. Pair observations within 90 seconds of
approximate emission time, subtracting Sun-observer light travel time.
Find closest points by least squares and record ray separation, radial
distance, condition proxy, and the observer baseline. Reject short
baselines and near parallel rays; the proxy is not a calibrated confidence
interval. Require three usable pairs spanning at least 600 seconds and
a consistent local linear 3-D fit before marking a pair geometrically
compatible. This is not an orbit fit, nor a calibrated cross-instrument
association probability. C2/C3 share SOHO and lack a useful stereo baseline
at these time separations. For C2/C3, a separate same-observer angular trajectory comparison now uses the common time interval and rejects incompatible fits. It does not estimate depth. Only controlled tests currently validate this mode; longer-arc orbit fitting remains necessary.

Reference documentation:
- https://ssd-api.jpl.nasa.gov/doc/horizons.html
- https://ssd-api.jpl.nasa.gov/doc/horizons_lookup.html
- https://docs.sunpy.org/en/stable/generated/api/sunpy.coordinates.Helioprojective.html
- https://docs.sunpy.org/en/stable/generated/api/sunpy.coordinates.frames.HeliocentricInertial.html

## Reproduction
Use original public FITS; all records retain hashes. No private data or
formal reports are sent. Examples:

    python -m astroscout.sungrazer --camera c2 --date 2026-12-02 --input <fits> --output <new-json> --limit 16 --beam-search
    python -m astroscout.sungrazer --camera c2 --date 2026-12-02 --input <fits> --output <new-json> --limit 9 --shift-and-stack --stack-max-speed 24 --stack-velocity-step 6 --stack-max-acceleration 12 --stack-acceleration-step 12
    python -m scripts.replay_sungrazer_edge --fits <fits/c2> --labels <native-labels.json> --blind-output <new-blind> --output <new-evaluation> --beam-search
    python -m scripts.benchmark_sungrazer_acceleration --fits <fits/c2> --output <new-result>
    python -m scripts.sungrazer_geometry_check --camera c2 --fits <fits/c2> --track <track-json> --target 199 --target 299 --target 499 --target 1000036 --stars --output <new-result>

Geometry CLI expects a single track dict from the search output. Cross-camera
use --other-camera, --other-fits and --other-track. Known-object checking is
explicit opt-in, not part of the default all-candidate sweep.

## Observed development results
The 16-frame Meyer case is already known. The original edge pass recovers
6/6 published positions, while the optional full-annulus beam pass reaches
5/6 with 128 hypotheses and a reached seed/output cap. It is not superior
to strict edge search on this case. Of 85,761 pair seeds, 23,676 satisfy the
third-frame screen and 1,200 are expanded; the entire run takes 25.03 s.
The cap prevents a completeness claim.

Twelve fixed controlled Gaussian signal injections into nine existing
registered C2 backgrounds compare identical linear and quadratic stack
protocols. Four patches are selected with a fixed random seed; amplitudes
are 2, 4, and 8 times a robust raw temporal residual scale. Two linear and
two accelerating trajectories per amplitude; no labels enter the search.
Recovery requires RMS <=2.5 pixels and >=7/9 positions within 3 pixels.
Linear recovers 10/12, quadratic 11/12; at amplitude 2, 2/4 versus 3/4.
For the six accelerating trials, 4/6 versus 5/6. Four moderate/strong
accelerating cases have approximately 1.56–1.71 pixel RMS for linear,
0.38–0.49 for quadratic. The two successfully recovered faint linear
injections have all center samples below the former 5 MAD threshold;
this is not proof that no nearby peak exceeds that threshold. The failed
weak accelerating injection is retained. The 48 versus 152 template
counts illustrate a cost tradeoff, not a general runtime speedup.
These are registered-background Gaussian injections, not native instrument
PSFs, real comet photometry, empirical false positive rates or independent
population recall.

SOHO real ephemeris queries for Mercury, Venus, Mars and Halley succeed and
do not match the observed Meyer track. This does not establish unknown
status. CCOR-1/2 real headers pass the observer-distance check. Nine
existing first-three-by-first-three tracklet pairings are inconclusive.
A controlled projected common 3-D trajectory is separately evaluated on
the actual CCOR cadence and observer geometry. See the machine-readable
reports for results and unavailable star catalogue receipts.
No automatic reporting or new independent population is introduced.

Final catalog controls: Gaia ESA rate limited, IRSA Gaia DR3 returned no match in the bounded bright-star cone; SIMBAD primary unavailable, the mirror returned no match. These are query-specific results, not an exclusion of all background stars. The real CCOR pairings all remain inconclusive. The controlled common 3-D track projected onto actual CCOR observation times/observers yields 12 usable pairs, estimated speed 45.539 km/s (input 45.826 km/s) and local linear fit residual RMS 282.525 km. No empirical astrometric accuracy claim is made. The experiment uses a 5 arcsec assumed uncertainty, not a measured instrument calibration. C2/C3 angular association is tested on synthetic coordinates only.
