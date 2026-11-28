"""Photon-counting artificial-source injection on pre-existing observed images."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class GaussianPSF:
    fwhm_x: float
    fwhm_y: float | None = None
    angle_deg: float = 0
    integration: int = 5

    def __post_init__(self) -> None:
        axes = (self.fwhm_x, self.fwhm_y if self.fwhm_y is not None else self.fwhm_x)
        if not all(np.isfinite(axes)) or min(axes) <= 0:
            raise ValueError("PSF axes must be positive finite FWHM values")
        if self.integration < 1 or not np.isfinite(self.angle_deg):
            raise ValueError("Invalid PSF integration sampling or angle")


@dataclass(frozen=True)
class PSFStamp:
    rows: slice
    columns: slice
    weights: NDArray[np.float64]


@dataclass(frozen=True)
class InjectionTruth:
    x: float
    y: float
    flux: float
    snr: float
    mag: float | None
    psf: GaussianPSF
    gain: float


@dataclass(frozen=True)
class Injection:
    image: NDArray[np.float32]
    variance: NDArray[np.float32]
    truth: InjectionTruth


def pixel_psf(x: float, y: float, psf: GaussianPSF) -> PSFStamp:
    """Integrate a normalized, rotated Gaussian over detector pixels."""
    if not np.isfinite([x, y]).all():
        raise ValueError("Source coordinates must be finite")
    sigma_x = psf.fwhm_x / 2.354820045
    sigma_y = (psf.fwhm_y or psf.fwhm_x) / 2.354820045
    extent = max(2, int(np.ceil(5 * max(sigma_x, sigma_y))))
    xc, yc = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
    rows = slice(yc - extent, yc + extent + 1)
    columns = slice(xc - extent, xc + extent + 1)
    yy, xx = np.mgrid[rows, columns]
    subs = (np.arange(psf.integration) + 0.5) / psf.integration - 0.5
    xx = xx[..., None, None] + subs[None, None, None, :] - x
    yy = yy[..., None, None] + subs[None, None, :, None] - y
    theta = np.radians(psf.angle_deg)
    along_x = (np.cos(theta) * xx + np.sin(theta) * yy) / sigma_x
    along_y = (-np.sin(theta) * xx + np.cos(theta) * yy) / sigma_y
    weights = np.exp(-0.5 * (along_x**2 + along_y**2)).mean(axis=(-1, -2))
    return PSFStamp(rows, columns, weights / weights.sum())


def _region(
    image: NDArray[np.floating], variance: NDArray[np.floating], stamp: PSFStamp
) -> NDArray[np.float64]:
    if image.ndim != 2 or image.shape != variance.shape:
        raise ValueError("Image and variance must have identical 2D shapes")
    if (stamp.rows.start < 0 or stamp.columns.start < 0
            or stamp.rows.stop > image.shape[0] or stamp.columns.stop > image.shape[1]):
        raise ValueError("PSF stamp intersects image boundary")
    region = np.asarray(variance[stamp.rows, stamp.columns], dtype=np.float64)
    if not np.all(np.isfinite(region) & (region > 0)):
        raise ValueError("Variance under the injection must be finite and positive")
    if not np.all(np.isfinite(image[stamp.rows, stamp.columns])):
        raise ValueError("The source overlaps invalid image pixels")
    return region


def _snr(flux: float, weights: NDArray[np.float64], var: NDArray[np.float64], gain: float) -> float:
    variance = var + flux * weights / gain
    return float(flux * np.sqrt(np.sum(weights**2 / variance)))


def _inject(
    image: NDArray[np.floating], variance: NDArray[np.floating], stamp: PSFStamp,
    x: float, y: float, flux: float, snr: float, psf: GaussianPSF, gain: float,
    zeropoint: float | None, rng: np.random.Generator,
) -> Injection:
    pixels = (stamp.rows, stamp.columns)
    source_electrons = flux * gain * stamp.weights
    noisy = np.array(image, dtype=np.float32, copy=True)
    noisy[pixels] += (rng.poisson(source_electrons) / gain).astype(np.float32)
    measured_variance = np.array(variance, dtype=np.float32, copy=True)
    measured_variance[pixels] += (source_electrons / gain**2).astype(np.float32)
    mag = None if zeropoint is None else float(zeropoint - 2.5 * np.log10(flux))
    return Injection(noisy, measured_variance, InjectionTruth(x, y, flux, snr, mag, psf, gain))


def inject_at_snr(
    image: NDArray[np.floating], variance: NDArray[np.floating], *, x: float, y: float,
    psf: GaussianPSF, snr: float, gain: float, rng: np.random.Generator,
    zeropoint: float | None = None,
) -> Injection:
    """Add a source whose expected PSF-weighted SNR includes its own shot noise.

    The background and detector noise already in the observed image are kept.
    Variance may include reference-image noise when simulating subtraction.
    Pixel values and flux use image units. Gain is electrons per image unit.
    """
    if not np.isfinite([snr, gain]).all() or min(snr, gain) <= 0:
        raise ValueError("SNR and gain must be positive and finite")
    if zeropoint is not None and not np.isfinite(zeropoint):
        raise ValueError("Zeropoint must be finite")
    stamp = pixel_psf(x, y, psf)
    background = _region(image, variance, stamp)
    lo = 0.0
    hi = max(snr / np.sqrt(np.sum(stamp.weights**2 / background)), snr**2 / gain)
    while _snr(hi, stamp.weights, background, gain) < snr:
        hi *= 2
    for _ in range(40):
        mid = (lo + hi) / 2
        if _snr(mid, stamp.weights, background, gain) < snr:
            lo = mid
        else:
            hi = mid
    return _inject(image, variance, stamp, x, y, (lo + hi) / 2, snr, psf, gain, zeropoint, rng)


def inject_at_flux(
    image: NDArray[np.floating], variance: NDArray[np.floating], *, x: float, y: float,
    psf: GaussianPSF, flux: float, gain: float, rng: np.random.Generator,
    zeropoint: float | None = None,
) -> Injection:
    """Inject a prescribed epoch flux for calibrated or time-series experiments."""
    if not np.isfinite([flux, gain]).all() or min(flux, gain) <= 0:
        raise ValueError("Flux and gain must be positive and finite")
    if zeropoint is not None and not np.isfinite(zeropoint):
        raise ValueError("Zeropoint must be finite")
    stamp = pixel_psf(x, y, psf)
    background = _region(image, variance, stamp)
    snr = _snr(flux, stamp.weights, background, gain)
    return _inject(image, variance, stamp, x, y, flux, snr, psf, gain, zeropoint, rng)
