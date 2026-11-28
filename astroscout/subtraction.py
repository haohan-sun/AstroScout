"""Positive-transient score images and difference variances for three baselines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage, signal

from .imaging import Image, Mask, gaussian_kernel


@dataclass(frozen=True)
class Difference:
    difference: Image
    variance: Image
    score: Image
    psf: Image
    mask: Mask


def _transfer(psf: Image, shape: tuple[int, int]) -> Image:
    py, px = psf.shape
    if py > shape[0] or px > shape[1]:
        raise ValueError("FFT tile is smaller than the PSF support.")
    canvas = np.zeros(shape, dtype=np.float32)
    canvas[:py, :px] = psf
    canvas = np.roll(canvas, (-(py // 2), -(px // 2)), axis=(0, 1))
    return fft.rfft2(canvas).real


def _positive_variance(variance: Image) -> Image:
    # FFT roundoff can produce tiny negative values near masked pixels.
    return np.maximum(variance, 0.)


def _zogy(
    science: Image, reference: Image, science_variance: Image, reference_variance: Image,
    sn: float, sr: float, pn: Image, pr: Image, astrometric_sigma: float,
) -> tuple[Image, Image, Image, Image]:
    """Evaluate ZOGY eqs. 13–16, 25–27 and 29–30 with equal flux scales.

    Astrometric error is modeled as isotropic independent per-axis jitter;
    resampling-induced pixel covariance is not represented by the input planes.
    """
    shape = science.shape
    h_n, h_r = _transfer(pn, shape), _transfer(pr, shape)
    denom = np.sqrt(sn * h_r**2 + sr * h_n**2)
    denominator_floor = np.sqrt(sn + sr) * 1e-7
    usable = denom > denominator_floor
    # Divide D by F_D to keep units in science counts and the effective PSF unit-sum.
    prefactor = np.divide(
        np.sqrt(sn + sr), denom, out=np.zeros_like(denom), where=usable
    )
    kn = h_r * prefactor
    kr = h_n * prefactor
    pd = h_n * kn
    n, r = fft.rfft2(science), fft.rfft2(reference)
    vn, vr = fft.rfft2(science_variance), fft.rfft2(reference_variance)
    d_hat = kn * n - kr * r
    difference = fft.irfft2(d_hat, s=shape)

    def propagated_variance(kernel_n: Image, kernel_r: Image) -> Image:
        squared_n = np.square(fft.irfft2(kernel_n, s=shape))
        squared_r = np.square(fft.irfft2(kernel_r, s=shape))
        return _positive_variance(
            fft.irfft2(vn * fft.rfft2(squared_n) + vr * fft.rfft2(squared_r), s=shape)
        )

    variance = propagated_variance(kn, kr)
    # The common multiplicative F_D factors in S and sqrt(Var S) cancel.
    score_n, score_r = kn * pd, kr * pd
    score_variance = propagated_variance(score_n, score_r)
    if astrometric_sigma > 0.:
        for filtered in (fft.irfft2(n * score_n, s=shape), fft.irfft2(r * score_r, s=shape)):
            gy, gx = np.gradient(filtered)
            score_variance += astrometric_sigma**2 * (gx**2 + gy**2)
    score = np.divide(
        fft.irfft2(d_hat * pd, s=shape), np.sqrt(score_variance),
        out=np.full_like(science, np.nan), where=score_variance > 0.,
    )
    proper_psf = fft.fftshift(fft.irfft2(pd, s=shape))
    radius = max(pn.shape[0] // 2, pr.shape[0] // 2)
    cy, cx = shape[0] // 2, shape[1] // 2
    psf = proper_psf[cy-radius:cy+radius+1, cx-radius:cx+radius+1].copy()
    psf /= psf.sum()
    return difference, variance, score, psf


def _psf_match(
    science: Image, reference: Image, science_variance: Image, reference_variance: Image,
    science_sigma: float, reference_sigma: float, pn: Image, pr: Image, astrometric_sigma: float,
) -> tuple[Image, Image, Image, Image]:
    if science_sigma >= reference_sigma:
        sharp, blurred, v_sharp, v_blurred = reference, science, reference_variance, science_variance
        sign, psf = -1., pn
    else:
        sharp, blurred, v_sharp, v_blurred = science, reference, science_variance, reference_variance
        sign, psf = 1., pr
    width = np.sqrt(abs(science_sigma**2 - reference_sigma**2))
    # PSF matching is intentionally a simple circular Gaussian baseline.
    kernel = gaussian_kernel(width) if width > .12 else np.ones((1, 1), dtype=np.float32)
    smooth = signal.fftconvolve(sharp, kernel, mode="same")
    difference = sign * (smooth - blurred)
    variance = signal.fftconvolve(v_sharp, kernel**2, mode="same") + v_blurred
    composite = signal.fftconvolve(
        psf, kernel, mode="full"
    )
    score_variance = (
        signal.fftconvolve(v_sharp, composite**2, mode="same")
        + signal.fftconvolve(v_blurred, psf**2, mode="same")
    )
    if astrometric_sigma > 0.:
        for image in (smooth, blurred):
            gy, gx = np.gradient(signal.fftconvolve(image, psf, mode="same"))
            score_variance += astrometric_sigma**2 * (gx**2 + gy**2)
    score_variance = _positive_variance(score_variance)
    score = np.divide(
        signal.fftconvolve(difference, psf, mode="same"), np.sqrt(score_variance),
        out=np.full_like(difference, np.nan), where=score_variance > 0.,
    )
    return difference, variance, score, psf


def subtract(
    science: Image, reference: Image, science_variance: Image, reference_variance: Image,
    mask: Mask, science_sigma: float, reference_sigma: float, method: str,
    tile_size: int = 1024, overlap: int = 32, *, astrometric_sigma: float = 0.,
) -> Difference:
    """Process the entire common footprint, with halos on FFT tiles.

    Only the central region of each extended tile contributes to the output.
    Global scalar background variances define one effective PSF across all tiles.
    """
    if method not in {"threshold", "psf", "zogy"}:
        raise ValueError(f"Unknown subtraction method: {method}")
    if tile_size < 16:
        raise ValueError("Tile size must be at least 16 pixels.")
    if any(plane.shape != science.shape for plane in (reference, science_variance, reference_variance, mask)):
        raise ValueError("Subtraction inputs must share a grid.")
    pn, pr = gaussian_kernel(science_sigma), gaussian_kernel(reference_sigma)
    support = max(pn.shape[0], pr.shape[0]) // 2
    halo = max(overlap, 3 * support)
    # Fill masked pixels independently with the zero-centered local sky. Dilate
    # the mask so the fill does not create reportable subtraction candidates.
    mask = mask | ~np.isfinite(science) | ~np.isfinite(reference)
    mask |= ~np.isfinite(science_variance) | ~np.isfinite(reference_variance)
    mask |= (science_variance <= 0.) | (reference_variance <= 0.)
    if not (~mask).any():
        raise ValueError("Images have no usable common pixels.")
    science = np.where(mask, 0., science)
    reference = np.where(mask, 0., reference)
    science_variance = np.where(mask, 0., science_variance)
    reference_variance = np.where(mask, 0., reference_variance)
    reject = ndimage.maximum_filter(mask, size=2 * support + 1, mode="constant", cval=1)
    if method == "threshold":
        difference = science - reference
        variance = science_variance + reference_variance
        score = np.divide(
            difference, np.sqrt(variance), out=np.full_like(science, np.nan), where=variance > 0.
        )
        return Difference(
            np.where(reject, np.nan, difference), np.where(reject, np.nan, variance),
            np.where(reject, np.nan, score), pn, reject,
        )

    # Infer the background-dominated variance robustly; high-variance sources
    # still contribute via the propagated per-pixel planes.
    sample_n = science_variance[::4, ::4][~mask[::4, ::4]]
    sample_r = reference_variance[::4, ::4][~mask[::4, ::4]]
    sn = float(np.median(sample_n if sample_n.size > 16 else science_variance[~mask]))
    sr = float(np.median(sample_r if sample_r.size > 16 else reference_variance[~mask]))
    shape = science.shape
    outputs = [np.empty(shape, dtype=np.float32) for _ in range(3)]
    psf = pn
    for y in range(0, shape[0], tile_size):
        top, bottom = max(0, y - halo), min(shape[0], y + tile_size + halo)
        y_stop = min(y + tile_size, shape[0])
        for x in range(0, shape[1], tile_size):
            left, right = max(0, x - halo), min(shape[1], x + tile_size + halo)
            x_stop = min(x + tile_size, shape[1])
            cut = np.s_[top:bottom, left:right]
            inputs = (science[cut], reference[cut], science_variance[cut], reference_variance[cut])
            if method == "zogy":
                # Additional zero padding protects the outside image borders
                # from the FFT's circular boundary condition.
                margins = (
                    (max(0, halo - (y - top)), max(0, halo - (bottom - y_stop))),
                    (max(0, halo - (x - left)), max(0, halo - (right - x_stop))),
                )
                padded = [np.pad(image, margins) for image in inputs]
                d, v, s, psf = _zogy(*padded, sn, sr, pn, pr, astrometric_sigma)
                y_offset = y - top + margins[0][0]
                x_offset = x - left + margins[1][0]
            else:
                d, v, s, psf = _psf_match(*inputs, science_sigma, reference_sigma, pn, pr, astrometric_sigma)
                y_offset, x_offset = y - top, x - left
            local = np.s_[y_offset:y_offset+y_stop-y, x_offset:x_offset+x_stop-x]
            for output, computed in zip(outputs, (d, v, s), strict=True):
                output[y:y_stop, x:x_stop] = computed[local]

    d, v, s = outputs
    for output in outputs:
        output[reject] = np.nan
    return Difference(d, v, s, psf, reject)
