# Independent integration repairs

The integration branch combines the exact reviewed public heads
2bc6df1c46383028b0dc20b3f059c7d34eb52b5e and
03941537eb9cfee99bd28f92dc61b1aaf0e0404f.
The original dirty checkout, main branch, private archive and deployed Bot
pin are not changed. The integration branch is not a production rollout.

## Public survey coverage

Fink's actual Rubin tags POST endpoint was probed with identical start date
2026-11-28 00:00:00 UTC, tag most_likely_sn and n=10. Without stopdate it
returned ten detections several days later. With stopdate 04:00 it returned
ten detections around the earlier epoch; with stopdate 00:01 it returned an
empty list. The bounded implementation repeats the latter two controls,
validates returned epochs in TAI, and marks a material out-of-window result
as incomplete, not success. This verifies the behavior of this endpoint on
these public controls, not completeness of a live broker stream.

Both surveys now retain and shrink an oldest pending interval on saturation.
Rubin uses a 60-second floor and doubles its result limit up to 1000 when
the minimum interval is saturated. Persistent saturation is explicitly
visible; a separate bounded fresh probe then enqueues recent candidates
without moving the contiguous coverage watermark. The implementation cannot
recover more than the provider permits (e.g. >1000 same-epoch results);
the unresolved interval remains visible. No unfiltered-alert completeness
claim is made. Date bounds are at second precision.

## Explicit follow-up task state

Candidate verification records distinguish complete, retry, pending_budget,
disabled, missing_position and not_applicable. The public catalog result
must include Gaia, SIMBAD, VSX, NED and Pan-STARRS with a usable, nontruncated
receipt for each before this task is marked complete. Missing configured
TNS or catalog checks keep targets in followup-seeds.json; disabled checks
are not scientific clearance. Persist individual receipts and follow-up lists
during verification and on handled failure. The follow-up script is still
not a durable task-level fair scheduler; a user should use the persistent
Bot for ongoing scheduling. All existing scientific admission gates remain.

## Coronagraph evidence

Each bounded stack hypothesis now has a score for every input frame
(invalid samples remain null), explicit positive-support indices, and
leave-one-frame-out scores at the *fixed* fitted trajectory. This last
diagnostic is not an independent refit or a calibrated false-alarm probability.
Every predicted position is mapped back to native FITS coordinates with
the original exposure hash/time, and receives a local aperture/background
contrast when the native image supports it. This is a predicted position,
not a measured centroid, astrometric covariance, PSF-fit photometry or
confirmation. Known-object clearance is not run and reporting is forbidden.

The optional --stack-grid-drift argument bounds the maximum temporal
displacement from nearest interior square-grid velocity rounding, using
the actual time span. The boundary of the clipped annulus is not guaranteed
to satisfy this bound. If the resulting grid exceeds the configured template
or pixel budget, return a budget failure rather than silently coarsen it.
The 30 analysis-pixel/hour default remains; larger searches need an explicit
--stack-max-speed and compatible resource budget. Efficient complete
high-speed coverage, multiresolution search and calibrated error estimates
remain research tasks. Candidate/proposal caps are surfaced explicitly.

## Validation

The public integration smoke record documents the repeated two Fink bounds
and six existing real exposures each from C2 and CCOR-2. Both coronagraph
groups reached the 24-hypothesis cap and are not complete searches. FITS
header warnings remain visible. No comet is confirmed, no new independent
classification test set is introduced. The workflow on the integration
branch now includes all three development branches in its trigger list and
runs full pytest including CPU PyTorch learning tests. Other branches must
merge this change before their own workflows inherit it. No hosted CI or
Dot cloud acceptance is claimed.
