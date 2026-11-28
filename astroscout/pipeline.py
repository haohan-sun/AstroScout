"""Reusable image-pair preparation, full-field detection, and candidate evidence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.wcs import WCS
from numpy.typing import NDArray
from scipy import ndimage, optimize

from .imaging import (
    Calibration, Image, Mask, MetadataValue, background_subtracted, cosmic_mask, load_frame,
    psf_sigma, registration_residuals, reproject_frame, robust_sigma, scale_reference, stars,
)
from .subtraction import subtract

FWHM_PER_SIGMA = float(np.sqrt(8. * np.log(2.)))


@dataclass(frozen=True)
class PreparedPair:
    science: Image
    reference: Image
    science_variance: Image
    reference_variance: Image
    mask: Mask
    science_sigma: float
    reference_sigma: float
    wcs: WCS | None
    metadata: dict[str, MetadataValue]


@dataclass(frozen=True)
class Candidate:
    x: float
    y: float
    ra: float | None
    dec: float | None
    snr: float
    flux: float
    flux_err: float
    mag: float | None
    mag_err: float | None
    psf_chi2: float
    position_error: float | None
    significance: float
    position_error_arcsec: float | None = None


@dataclass(frozen=True)
class Result:
    science: Image
    reference: Image
    difference: Image
    score: Image
    variance: Image
    mask: Mask
    psf: Image
    wcs: WCS | None
    candidates: list[Candidate]
    metadata: dict[str, MetadataValue]

    def evidence(self, candidate: Candidate, radius: int = 12) -> dict[str, Image]:
        """Fixed-size science-grid cutouts, NaN-padded outside the footprint."""
        if radius < 1:
            raise ValueError("Cutout radius must be positive.")
        x, y = int(round(candidate.x)), int(round(candidate.y))
        h, w = self.science.shape
        left, right = max(0, x - radius), min(w, x + radius + 1)
        top, bottom = max(0, y - radius), min(h, y + radius + 1)
        if left >= right or top >= bottom:
            raise ValueError("Candidate lies outside the image.")
        output: dict[str, Image] = {}
        for key, plane in (
            ("science", self.science), ("reference", self.reference), ("difference", self.difference),
            ("score", self.score), ("variance", self.variance),
        ):
            cutout = np.full((2 * radius + 1, 2 * radius + 1), np.nan, dtype=np.float32)
            dy, dx = top - (y - radius), left - (x - radius)
            cutout[dy:dy+bottom-top, dx:dx+right-left] = plane[top:bottom, left:right]
            output[key] = cutout
        return output


def prepare_pair(
    science: Path, reference: Path, *, raw: bool = False,
    science_calibration: Calibration | None = None, reference_calibration: Calibration | None = None,
    science_wcs: WCS | None = None, reference_wcs: WCS | None = None, mesh: int = 64,
    science_sigma: float | None = None, reference_sigma: float | None = None,
    photometric_scale: float | None = None, mask_cosmics: bool = True,
    allow_filter_mismatch: bool = False,
) -> PreparedPair:
    """Read, mask, level, register, and normalize one science/reference pair."""
    if mesh < 8:
        raise ValueError("Sky mesh must be at least eight pixels.")
    new = load_frame(science, raw=raw, calibration=science_calibration)
    ref = load_frame(reference, raw=raw, calibration=reference_calibration)
    science_filter = str(new.metadata.get("filter") or "").strip().casefold()
    reference_filter = str(ref.metadata.get("filter") or "").strip().casefold()
    mismatch = bool(science_filter and reference_filter and science_filter != reference_filter)
    if mismatch and not allow_filter_mismatch:
        raise ValueError("Science and reference passbands differ; use same-filter images.")
    filter_match = ("different passbands explicitly allowed" if mismatch else
                    "same passband" if science_filter and reference_filter else "passband unknown")
    new_wcs = new.wcs if science_wcs is None else science_wcs
    ref_wcs = ref.wcs if reference_wcs is None else reference_wcs

    n, vn = background_subtracted(new, mesh)
    r, vr = background_subtracted(ref, mesh)
    new_stars = stars(n, vn, new.mask)
    sigma_n = psf_sigma(new_stars, science_sigma, new.metadata["header_seeing_fwhm_pixels"])
    new_mask = new.mask
    ref_mask = ref.mask
    if mask_cosmics:
        new_mask = new_mask | cosmic_mask(n, vn, new_mask, sigma_n)
        # The raw reference seeing in pixels is needed only for the conservative
        # impulse mask. Scale the science seeing by the two WCS pixel scales.
        pixel_ratio = 1.
        if new_wcs is not None and ref_wcs is not None:
            pixel_ratio = np.sqrt(
                abs(np.linalg.det(new_wcs.pixel_scale_matrix) / np.linalg.det(ref_wcs.pixel_scale_matrix))
            )
        ref_mask = ref_mask | cosmic_mask(r, vr, ref_mask, sigma_n * pixel_ratio)

    aligned, aligned_variance, aligned_mask = reproject_frame(r, vr, ref_mask, ref_wcs, new_wcs, n.shape)
    if (~aligned_mask & ~new_mask).sum() < 100:
        raise ValueError("Images have fewer than 100 usable overlapping pixels.")
    ref_stars = stars(aligned, aligned_variance, aligned_mask)
    dx, dy, rms, matches = registration_residuals(new_stars, ref_stars, 3. if new_wcs is not None else 16.)
    if rms is None and new_wcs is None:
        raise ValueError("No celestial WCS or verified stellar translation; image alignment is unknown.")
    if rms is not None and rms > 1.:
        raise ValueError(f"Matched stars show excessive registration residuals ({rms:.2f} px).")
    if np.hypot(dx, dy) > .025:
        aligned, aligned_variance, aligned_mask = reproject_frame(
            r, vr, ref_mask, ref_wcs, new_wcs, n.shape, shift=(dx, dy),
        )
        ref_stars = stars(aligned, aligned_variance, aligned_mask)
        _, _, residual, count = registration_residuals(new_stars, ref_stars, 2.)
        if residual is not None:
            rms, matches = residual, count
    sigma_r = psf_sigma(ref_stars, reference_sigma, ref.metadata["header_seeing_fwhm_pixels"])
    scale, scale_basis = scale_reference(new_stars, ref_stars, new.metadata["zeropoint"],
                                        ref.metadata["zeropoint"], photometric_scale)
    common_mask = new_mask | aligned_mask
    if (~common_mask).sum() < 100:
        raise ValueError("Registration left fewer than 100 valid common pixels.")
    if new_wcs is None:
        registration_mode = "stellar translation"
    elif rms is None:
        registration_mode = "celestial WCS without sufficient matched stars for independent refinement"
    else:
        registration_mode = "celestial WCS checked against matched stars"
    metadata = new.metadata | {
        "science_path": str(Path(science).resolve()),
        "reference_path": str(Path(reference).resolve()),
        "reference_observation_time": ref.metadata["observation_time"],
        "reference_filter": ref.metadata["filter"],
        "filter_match": filter_match,
        "zeropoint": None if mismatch else new.metadata.get("zeropoint"),
        "science_psf_stars": len(new_stars), "reference_psf_stars": len(ref_stars),
        "science_fwhm_pixels": FWHM_PER_SIGMA * sigma_n,
        "reference_fwhm_pixels": FWHM_PER_SIGMA * sigma_r,
        "registration_mode": registration_mode,
        "registration_dx_pixels": dx, "registration_dy_pixels": dy,
        "registration_rms_pixels": rms, "registration_matched_stars": matches,
        "photometric_scale": scale, "photometric_scale_basis": scale_basis,
        "usable_area_fraction": float((~common_mask).mean()),
        "science_cosmic_pixels": int(new_mask.sum() - new.mask.sum()),
        "reference_cosmic_pixels": int(ref_mask.sum() - ref.mask.sum()),
    }
    return PreparedPair(
        np.where(common_mask, 0., n), np.where(common_mask, 0., aligned * scale),
        np.where(common_mask, 0., vn), np.where(common_mask, 0., aligned_variance * scale**2),
        common_mask, sigma_n, sigma_r, new_wcs, metadata,
    )


def _fit_source(
    image: Image, variance: Image, spline_psf: Image, x: int, y: int,
    significance: float, zeropoint: MetadataValue, wcs: WCS | None,
    registration_rms: MetadataValue, noise_inflation: float,
) -> Candidate | None:
    radius = spline_psf.shape[0] // 2 - 3
    # Trim to the grid even though the detection center is already edge-masked.
    y0, y1 = max(0, y - radius), min(image.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(image.shape[1], x + radius + 1)
    cut = np.s_[y0:y1, x0:x1]
    values, weights = image[cut], variance[cut]
    good = np.isfinite(values) & np.isfinite(weights) & (weights > 0.)
    if good.sum() < max(9, values.size * .6):
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    gx, gy = xx[good] + radius + 3. - x, yy[good] + radius + 3. - y
    observed = values[good].astype(np.float64)
    sigma = np.sqrt(weights[good].astype(np.float64))

    def psf_at(dx: float, dy: float) -> NDArray[np.float64]:
        return ndimage.map_coordinates(
            spline_psf, [gy - dy, gx - dx], order=3, mode="constant", prefilter=False
        )

    def residuals(params: NDArray[np.float64]) -> NDArray[np.float64]:
        flux, dx, dy, sky = params
        return (flux * psf_at(dx, dy) + sky - observed) / sigma

    # Weighted linear estimate of flux and local constant sky at the peak.
    design = np.column_stack((psf_at(0., 0.), np.ones(observed.size)))
    flux, sky = np.linalg.lstsq(design / sigma[:, None], observed / sigma, rcond=None)[0]
    fit = optimize.least_squares(
        residuals, [max(flux, 0.), 0., 0., sky],
        bounds=([0., -1.75, -1.75, -np.inf], [np.inf, 1.75, 1.75, np.inf]),
        max_nfev=30, diff_step=1e-3,
    )
    if not np.isfinite(fit.x).all() or fit.x[0] <= 0.:
        return None
    # The interpolation routine returns float32 by default. Constructing its
    # inputs as float64 preserves small derivatives for covariance estimation.
    flux, dx, dy, _ = fit.x
    covariance = np.linalg.pinv(fit.jac.T @ fit.jac, hermitian=True)
    chi2 = float(np.sum(np.square(fit.fun)) / (observed.size - 4))
    scale = max(noise_inflation, np.sqrt(chi2), 1.)
    flux_error = float(np.sqrt(max(covariance[0, 0], 0.)) * scale)
    if not np.isfinite(flux_error) or flux_error <= 0.:
        return None
    x_fit, y_fit = float(x + dx), float(y + dy)
    astrometric_rms = float(registration_rms) if isinstance(registration_rms, (float, int)) else 0.
    position_error = (
        float(np.sqrt(max(covariance[1, 1] + covariance[2, 2], 0.) * scale**2 + astrometric_rms**2))
        if np.linalg.matrix_rank(fit.jac) == 4 else None
    )
    ra = dec = position_arcsec = None
    if wcs is not None:
        position = wcs.pixel_to_world(x_fit, y_fit).icrs
        ra, dec = float(position.ra.deg), float(position.dec.deg)
        if position_error is not None:
            average_scale = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))) * 3600.
            position_arcsec = position_error * average_scale
    mag = mag_err = None
    if isinstance(zeropoint, (int, float)):
        mag = float(zeropoint - 2.5 * np.log10(flux))
        mag_err = float(2.5 / np.log(10.) * flux_error / flux)

    return Candidate(
        x_fit, y_fit, ra, dec, float(flux / flux_error), float(flux), flux_error,
        mag, mag_err, chi2, position_error, significance, position_arcsec,
    )


def run_prepared(
    pair: PreparedPair, method: str = "zogy", threshold: float = 5., *,
    tile_size: int = 1024, max_candidates: int = 3000,
) -> Result:
    """Find positive candidates across all useful pixels and PSF-fit their difference flux."""
    if not np.isfinite(threshold) or threshold <= 0. or max_candidates < 1:
        raise ValueError("Specify a positive finite threshold and candidate limit.")
    rms = pair.metadata.get("registration_rms_pixels")
    astrometric_sigma = (rms / np.sqrt(2.)) if isinstance(rms, (int, float)) else 0.
    diff = subtract(
        pair.science, pair.reference, pair.science_variance, pair.reference_variance,
        pair.mask, pair.science_sigma, pair.reference_sigma, method, tile_size,
        astrometric_sigma=float(astrometric_sigma),
    )
    score = diff.score
    # Resampling correlations and sky nonstationarity can broaden the nominal
    # score. Use blank pixels only and inflate significance errors conservatively.
    n, r, s = pair.science[::4, ::4], pair.reference[::4, ::4], score[::4, ::4]
    v1, v2 = pair.science_variance[::4, ::4], pair.reference_variance[::4, ::4]
    blank = np.isfinite(s) & (abs(n) < 3.5 * np.sqrt(v1)) & (abs(r) < 3.5 * np.sqrt(v2))
    blank_width = robust_sigma(s[blank]) if blank.sum() >= 100 else 1.
    inflation = max(1., blank_width)
    score = score / inflation

    finite = np.where(np.isfinite(score), score, -np.inf)
    neighborhood = max(3, 2 * int(round(max(pair.science_sigma, pair.reference_sigma))) + 1)
    peaks = (finite >= threshold) & (finite == ndimage.maximum_filter(finite, size=neighborhood))
    ys, xs = np.where(peaks)
    order = np.argsort(finite[ys, xs])[::-1][:max_candidates]
    coefficients = ndimage.spline_filter(np.pad(diff.psf, 3).astype(np.float64), order=3)
    candidates: list[Candidate] = []
    for rank in order:
        x, y = int(xs[rank]), int(ys[rank])
        candidate = _fit_source(
            diff.difference, diff.variance, coefficients, x, y, float(score[y, x]),
            pair.metadata.get("zeropoint"), pair.wcs, rms, inflation,
        )
        if candidate is not None:
            candidates.append(candidate)

    cy, cx = np.array(diff.psf.shape) // 2
    y, x = np.indices(diff.psf.shape)
    psf_second_moment = np.sum(diff.psf * ((x - cx)**2 + (y - cy)**2)) / 2.
    metadata = pair.metadata | {
        "method": method, "threshold": float(threshold), "tile_size": tile_size,
        "difference_fwhm_pixels": FWHM_PER_SIGMA * float(np.sqrt(max(psf_second_moment, 0.))),
        "raw_blank_score_sigma": blank_width, "score_noise_inflation": inflation,
        "detected_peaks": int(len(order)), "total_threshold_peaks": int(ys.size),
        "candidate_limit": max_candidates, "candidates_truncated": bool(ys.size > max_candidates),
        "searchable_pixels": int((~diff.mask).sum()),
        "searchable_area_deg2": (
            float(abs(np.linalg.det(pair.wcs.pixel_scale_matrix)) * (~diff.mask).sum())
            if pair.wcs is not None else None
        ),
    }
    return Result(
        np.where(pair.mask, np.nan, pair.science), np.where(pair.mask, np.nan, pair.reference),
        diff.difference, score, diff.variance, diff.mask, diff.psf, pair.wcs, candidates, metadata,
    )


def run_pipeline(
    science: Path, reference: Path, method: str = "zogy", threshold: float = 5., *,
    tile_size: int = 1024, max_candidates: int = 3000, raw: bool = False,
    science_calibration: Calibration | None = None, reference_calibration: Calibration | None = None,
    science_wcs: WCS | None = None, reference_wcs: WCS | None = None, mesh: int = 64,
    science_sigma: float | None = None, reference_sigma: float | None = None,
    photometric_scale: float | None = None, mask_cosmics: bool = True,
    allow_filter_mismatch: bool = False,
) -> Result:
    """Load full-size FITS frames and run one reproducible search."""
    pair = prepare_pair(
        science, reference, raw=raw, science_calibration=science_calibration,
        reference_calibration=reference_calibration, science_wcs=science_wcs, reference_wcs=reference_wcs,
        mesh=mesh, science_sigma=science_sigma, reference_sigma=reference_sigma,
        photometric_scale=photometric_scale, mask_cosmics=mask_cosmics,
        allow_filter_mismatch=allow_filter_mismatch,
    )
    return run_prepared(pair, method, threshold, tile_size=tile_size, max_candidates=max_candidates)

