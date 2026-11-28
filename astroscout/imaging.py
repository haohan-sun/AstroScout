"""FITS input, detector calibration, PSF estimation, and WCS registration."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import NoConvergence, WCS
from numpy.typing import NDArray
from scipy import ndimage, optimize, spatial

Image: TypeAlias = NDArray[np.float32]
Mask: TypeAlias = NDArray[np.bool_]
MetadataValue: TypeAlias = str | float | int | bool | None


@dataclass(frozen=True)
class Calibration:
    """Bias/master dark rate and normalized flat in the detector's native geometry."""

    bias: float | Image = 0.
    dark_per_second: float | Image = 0.
    flat: float | Image = 1.
    bad_pixels: Mask | None = None


@dataclass(frozen=True)
class Frame:
    data: Image
    variance: Image | None
    mask: Mask
    header: fits.Header
    wcs: WCS | None
    metadata: dict[str, MetadataValue]


@dataclass(frozen=True)
class Star:
    x: float
    y: float
    sigma: float
    flux: float


def _number(header: fits.Header, *keys: str) -> float | None:
    for key in keys:
        try:
            value = float(header[key])
        except (KeyError, ValueError, TypeError):
            continue
        if np.isfinite(value):
            return value
    return None


def valid_wcs(header: fits.Header, shape: tuple[int, int]) -> WCS | None:
    """Reject non-celestial, singular, and non-invertible pixel transformations."""
    try:
        wcs = WCS(header, relax=True).celestial
        if not wcs.has_celestial or abs(np.linalg.det(wcs.pixel_scale_matrix)) < 1e-20:
            return None
        h, w = shape
        x, y = np.meshgrid([0., (w - 1) / 2, w - 1.], [0., (h - 1) / 2, h - 1.])
        sky = wcs.pixel_to_world(x, y)
        xr, yr = wcs.world_to_pixel(sky)
        error = np.hypot(xr - x, yr - y)
        if not np.isfinite(error).all() or error.max() > .1:
            return None
        return wcs
    except (ValueError, ArithmeticError, TypeError, RuntimeError, NoConvergence):
        return None


def solve_astrometry(
    path: Path, output_dir: Path, *, executable: str = "solve-field", timeout: int = 300
) -> WCS:
    """Run a user-installed Astrometry.net solver with locally configured indexes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output = (output_dir / f"{path.stem}.wcs").resolve()
    # Keep existing results untouched and only trust files from this invocation.
    if output.exists():
        raise FileExistsError(output)
    result = subprocess.run(
        [executable, "--no-plots", "--no-verify", "--dir", str(output_dir.resolve()),
         "--wcs", str(output), "--cpulimit", str(timeout), str(path.resolve())],
        timeout=timeout + 15, capture_output=True, text=True, check=True,
        cwd=output_dir,
    )
    if not output.is_file():
        raise ValueError(f"Astrometry.net did not solve {path.name}: {result.stdout[-500:]}")
    header = fits.getheader(output)
    frame = load_frame(path)
    wcs = valid_wcs(header, frame.data.shape)
    if wcs is None:
        raise ValueError(f"Invalid solved WCS in {output}")
    return wcs


def _companion(
    hdus: fits.HDUList, names: tuple[str, ...], version: int, shape: tuple[int, int],
) -> tuple[str, NDArray[np.generic]] | None:
    for hdu in hdus:
        if str(hdu.name).upper() in names and int(hdu.header.get("EXTVER", 1)) == version:
            array = hdu.data
            if array is not None and array.shape == shape:
                return str(hdu.name).upper(), np.array(array, copy=True)
    return None


def load_frame(path: Path, *, raw: bool = False, calibration: Calibration | None = None) -> Frame:
    """Read the primary or first SCI plane; honor matching variance and DQ extensions."""
    path = Path(path)
    if raw != (calibration is not None):
        raise ValueError("Pass both raw=True and an explicit detector calibration, or neither.")
    with fits.open(path, memmap=False) as hdus:
        images = [
            hdu for hdu in hdus
            if hdu.header.get("NAXIS") == 2 and (hdu is hdus[0] or hdu.name == "SCI")
        ]
        if not images:
            raise ValueError(f"No 2D image found in the primary or SCI extensions of {path}.")
        hdu = images[0]
        image = np.asarray(hdu.data, dtype=np.float32).copy()
        header = hdus[0].header.copy()
        header.extend(hdu.header, update=True, strip=False)
        version = int(hdu.header.get("EXTVER", 1))
        packed_variance = _companion(hdus, ("VAR", "VARIANCE", "ERR", "IVAR"), version, image.shape)
        dq = _companion(hdus, ("DQ", "MASK", "BPM"), version, image.shape)

    mask = ~np.isfinite(image)
    if dq is not None:
        mask |= dq[1] != 0
    variance = None
    if packed_variance is not None:
        name, variance_array = packed_variance
        variance = np.asarray(variance_array, dtype=np.float32)
        if name == "ERR":
            variance = np.where(variance > 0, np.square(variance), np.nan)
        elif name == "IVAR":
            variance = np.divide(
                1., variance, out=np.full_like(variance, np.nan), where=variance > 0.
            )
        mask |= ~np.isfinite(variance) | (variance <= 0.)
    exposure = _number(header, "EXPTIME", "EXPOSURE")
    gain = _number(header, "GAIN", "CCDGAIN", "EGAIN", "CELL.GAIN")
    unit = str(header.get("BUNIT", "")).lower().replace(" ", "")
    if unit in {"electron", "electrons", "e-"}:
        gain = 1.
    elif unit in {"electron/s", "electrons/s", "e-/s"}:
        gain = exposure
    elif any(token in unit for token in ("jy", "erg", "/s")):
        gain = None
    if calibration is not None:
        if calibration.bad_pixels is not None:
            if calibration.bad_pixels.shape != image.shape:
                raise ValueError("Bad-pixel map shape differs from the exposure.")
            mask |= calibration.bad_pixels
        masters = [np.asarray(master, dtype=np.float32) for master in
                   (calibration.bias, calibration.dark_per_second, calibration.flat)]
        for master in masters:
            if master.ndim != 0 and master.shape != image.shape:
                raise ValueError("Calibration master shape differs from the exposure.")
        bias, dark, flat = masters
        mask |= ~np.isfinite(bias) | ~np.isfinite(dark) | ~np.isfinite(flat) | (flat <= 0.)
        if np.any(dark != 0.) and (exposure is None or exposure <= 0.):
            raise ValueError("Dark correction requires positive exposure seconds.")
        safe_flat = np.where(flat > 0., flat, 1.)
        image = (image - bias - dark * (exposure or 0.)) / safe_flat
        if variance is not None:
            variance = variance / np.square(safe_flat)
        # An array flat makes effective gain spatially dependent. Without a
        # supplied variance plane, use the empirical background estimate.
        gain = gain * float(flat) if gain is not None and flat.ndim == 0 and flat > 0 else None
    saturated = _number(header, "SATURATE", "SATLEVEL", "SATURLEV", "CELL.SATURATION")
    if saturated is not None and saturated > 0 and not raw:
        mask |= image >= saturated
    observation = header.get("DATE-OBS") or header.get("DATEOBS") or header.get("UTCSHUT")
    observation_mjd = _number(header, "MJD-OBS", "MJDOBS", "OBSMJD")
    timesys = str(header.get("TIMESYS", "UTC")).strip().lower()
    if observation_mjd is not None and timesys in Time.SCALES:
        time = Time(observation_mjd, format="mjd", scale=timesys).utc
        observation_mjd = float(time.mjd)
        if observation is None:
            observation = time.isot
    instrument = str(header.get("INSTRUME", header.get("FPA.INSTRUMENT", "")) or "").strip()
    zeropoint = _number(header, "MAGZP", "MAGZERO", "ZPMAG", "PHOTZP")
    seeing = None
    if instrument == "GPC1":
        seeing = _number(header, "CHIP.SEEING")
        rate_zp = _number(header, "FPA.ZP")
        if zeropoint is None and rate_zp is not None and exposure is not None and exposure > 0.:
            zeropoint = rate_zp + 2.5 * float(np.log10(exposure))
    elif instrument.startswith("ZTF"):
        seeing = _number(header, "SEEING")
    return Frame(
        image, variance, mask, header, valid_wcs(header, image.shape),
        {
            "path": str(path.resolve()), "observation_time": str(observation) if observation else None,
            "observation_mjd": observation_mjd,
            "exposure_seconds": exposure, "filter": str(header.get("FILTER", header.get("FPA.FILTER", header.get("FILTERID", ""))) or "").strip(),
            "telescope": str(header.get("TELESCOP", header.get("FPA.TELESCOPE", "")) or "").strip(),
            "instrument": instrument,
            "unit": str(header.get("BUNIT", "") or ""), "gain": gain,
            "zeropoint": zeropoint, "header_seeing_fwhm_pixels": seeing,
            "raw_calibrated": raw, "variance_source": packed_variance[0] if packed_variance else None,
        },
    )


def robust_sigma(values: NDArray[np.floating]) -> float:
    median = np.median(values)
    return float(1.4826022185 * np.median(np.abs(values - median)))


def background(data: Image, mask: Mask, mesh: int = 64) -> tuple[Image, Image]:
    """SEP mesh background and spatial RMS with a scalar fallback for small images."""
    sample = data[::2, ::2][~mask[::2, ::2]]
    if sample.size < 16:
        sample = data[~mask]
    if sample.size < 16:
        raise ValueError("Insufficient valid pixels for sky estimation.")
    location = float(np.median(sample))
    rms = robust_sigma(sample)
    floor = max(1e-5, abs(location) * 1e-7, .10 * rms)
    if min(data.shape) >= 2 * mesh:
        import sep

        try:
            sky = sep.Background(
                np.ascontiguousarray(np.where(mask, location, data), dtype=np.float32),
                mask=np.ascontiguousarray(mask), bw=mesh, bh=mesh, fw=3, fh=3,
            )
            return sky.back(), np.maximum(sky.rms(), floor)
        except (ValueError, RuntimeError):
            # SEP can reject images with nearly empty mesh cells.
            pass
    return np.full_like(data, location), np.full_like(data, max(rms, floor))


def background_subtracted(frame: Frame, mesh: int) -> tuple[Image, Image]:
    sky, rms = background(frame.data, frame.mask, mesh)
    data = np.where(frame.mask, 0., frame.data - sky)
    variance = frame.variance
    if variance is None:
        variance = np.square(rms)
        gain = frame.metadata["gain"]
        if isinstance(gain, (int, float)) and gain > 0.:
            variance += np.maximum(data, 0.) / gain
    return data, np.where(frame.mask, 0., variance)


def gaussian_image(x: NDArray[np.floating], y: NDArray[np.floating], cx: float, cy: float, sigma: float) -> NDArray[np.floating]:
    """Pixel-integrated circular Gaussian PSF, normalized over the infinite plane."""
    from scipy.special import erf

    denom = np.sqrt(2.) * sigma
    return .25 * (
        erf((x - cx + .5) / denom) - erf((x - cx - .5) / denom)
    ) * (
        erf((y - cy + .5) / denom) - erf((y - cy - .5) / denom)
    )


def gaussian_kernel(sigma: float) -> Image:
    radius = max(2, int(np.ceil(5 * sigma)))
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1].astype(np.float32)
    kernel = gaussian_image(x, y, 0., 0., sigma).astype(np.float32)
    return kernel / np.sum(kernel)


def stars(data: Image, variance: Image, mask: Mask, max_stars: int = 80) -> list[Star]:
    """Fit bright isolated edge-safe point-source profiles with constant local sky."""
    smooth = ndimage.gaussian_filter(data, .8)
    rms = float(np.sqrt(np.median(variance[~mask])))
    peaks = (smooth == ndimage.maximum_filter(smooth, size=11)) & (smooth > 12 * rms) & ~mask
    peaks[:8, :] = peaks[-8:, :] = peaks[:, :8] = peaks[:, -8:] = False
    ys, xs = np.where(peaks)
    order = np.argsort(smooth[ys, xs])[::-1][:3 * max_stars]
    output: list[Star] = []
    local_y, local_x = np.mgrid[-7:8, -7:8].astype(np.float64)
    for idx in order:
        cy, cx = int(ys[idx]), int(xs[idx])
        stamp = np.s_[cy-7:cy+8, cx-7:cx+8]
        if mask[stamp].any():
            continue
        pixels = data[stamp].astype(np.float64)
        root_variance = np.sqrt(variance[stamp].astype(np.float64))
        initial = (max(0., float(pixels[7, 7]) * 12), 0., 0., 1.4, float(np.median(pixels)))

        def residuals(params: NDArray[np.float64]) -> NDArray[np.float64]:
            flux, x, y, sigma, sky = params
            model = flux * gaussian_image(local_x, local_y, x, y, sigma) + sky
            return ((model - pixels) / root_variance).ravel()

        fit = optimize.least_squares(
            residuals, initial,
            bounds=([0., -2.5, -2.5, .45, -np.inf], [np.inf, 2.5, 2.5, 5.5, np.inf]),
            max_nfev=30,
        )
        flux, x, y, sigma, _ = fit.x
        if fit.success and .51 < sigma < 5.4 and abs(x) < 2.4 and abs(y) < 2.4:
            output.append(Star(float(cx + x), float(cy + y), float(sigma), float(flux)))
        if len(output) >= max_stars:
            break
    return output


def psf_sigma(
    sources: list[Star], override: float | None = None, header_fwhm: MetadataValue = None,
) -> float:
    if override is not None:
        if not np.isfinite(override) or not .35 <= override <= 12.:
            raise ValueError("PSF sigma override must be finite and 0.35–12 pixels.")
        return float(override)
    if len(sources) < 3:
        if isinstance(header_fwhm, (int, float)) and .9 <= header_fwhm <= 25.:
            sigma_squared = header_fwhm**2 / (8. * np.log(2.)) - 1. / 12.
            return float(np.sqrt(sigma_squared))
        raise ValueError("Cannot estimate PSF from fewer than three stars. Supply an independently measured PSF sigma.")
    widths = np.array([star.sigma for star in sources])
    sigma = float(np.median(widths))
    clipped = abs(widths - sigma) <= max(.15, 2.5 * robust_sigma(widths))
    return float(np.median(widths[clipped]))


def cosmic_mask(data: Image, variance: Image, mask: Mask, sigma: float) -> Mask:
    """Conservative isolated impulses only; disabled for undersampled images."""
    if sigma < .75:
        return np.zeros_like(mask)
    neighbors = np.ones((3, 3), dtype=bool)
    neighbors[1, 1] = False
    neighbor_max = ndimage.maximum_filter(data, footprint=neighbors)
    noise = np.sqrt(variance)
    return (
        ~mask & (data > 12. * noise)
        & (neighbor_max < np.maximum(data * .18, 3. * noise))
    )


def _sample_bilinear(
    data: Image, variance: Image, mask: Mask,
    x: NDArray[np.float64], y: NDArray[np.float64]
) -> tuple[Image, Image, Mask]:
    finite = np.isfinite(x) & np.isfinite(y)
    x = np.where(finite, x, -2.)
    y = np.where(finite, y, -2.)
    # Preserve exact-alignment edges and avoid marking zero-weight neighbors.
    x = np.where(abs(x - np.rint(x)) < 1e-6, np.rint(x), x)
    y = np.where(abs(y - np.rint(y)) < 1e-6, np.rint(y), y)
    height, width = data.shape
    valid = finite & (x >= 0.) & (y >= 0.) & (x <= width - 1) & (y <= height - 1)
    x = np.clip(x, 0., width - 1)
    y = np.clip(y, 0., height - 1)
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    dx, dy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    image, var = np.zeros(x.shape, dtype=np.float32), np.zeros(x.shape, dtype=np.float32)
    for i, j, weight in ((0, 0, (1-dx)*(1-dy)), (1, 0, dx*(1-dy)), (0, 1, (1-dx)*dy), (1, 1, dx*dy)):
        index = (np.minimum(y0 + j, height - 1), np.minimum(x0 + i, width - 1))
        valid &= ~mask[index] | (weight < 1e-6)
        image += data[index] * weight
        var += variance[index] * np.square(weight)
    return np.where(valid, image, 0.), np.where(valid, var, 0.), ~valid


def reproject_frame(
    data: Image, variance: Image, mask: Mask, reference_wcs: WCS | None,
    science_wcs: WCS | None, shape: tuple[int, int], shift: tuple[float, float] = (0., 0.),
) -> tuple[Image, Image, Mask]:
    """Resample into science pixels and propagate the diagonal of the variance."""
    if reference_wcs is None and shape != data.shape:
        raise ValueError("An image pair with different dimensions requires two celestial WCS solutions.")
    if (reference_wcs is None) != (science_wcs is None):
        raise ValueError("Supply two valid WCS solutions or a same-grid geometry with neither.")
    if science_wcs is None and shift == (0., 0.):
        return data, variance, mask
    image, output_variance, output_mask = (
        np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=bool)
    )
    for top in range(0, shape[0], 128):
        bottom = min(shape[0], top + 128)
        y, x = np.mgrid[top:bottom, :shape[1]].astype(np.float64)
        x, y = x + shift[0], y + shift[1]
        if science_wcs is not None and reference_wcs is not None:
            sky = science_wcs.pixel_to_world(x, y)
            with np.errstate(invalid="ignore"):
                x, y = reference_wcs.world_to_pixel(sky)
        image[top:bottom], output_variance[top:bottom], output_mask[top:bottom] = _sample_bilinear(
            data, variance, mask, x, y
        )
    return image, output_variance, output_mask


def match_stars(a: list[Star], b: list[Star], radius: float) -> list[tuple[Star, Star]]:
    """Mutual-nearest stellar pairs within a radius in a common pixel system."""
    if not a or not b:
        return []
    ac, bc = [[(star.x, star.y) for star in sequence] for sequence in (a, b)]
    distance, nearest_b = spatial.cKDTree(bc).query(ac)
    _, nearest_a = spatial.cKDTree(ac).query(bc)
    return [
        (a[i], b[j]) for i, (d, j) in enumerate(zip(distance, nearest_b, strict=True))
        if d <= radius and nearest_a[j] == i
    ]


def registration_residuals(
    science: list[Star], reference: list[Star], radius: float,
) -> tuple[float, float, float | None, int]:
    pairs = match_stars(science, reference, radius)
    if len(pairs) < 3:
        return 0., 0., None, len(pairs)
    offsets = np.array([(b.x - a.x, b.y - a.y) for a, b in pairs])
    center = np.median(offsets, axis=0)
    distances = np.linalg.norm(offsets - center, axis=1)
    good = distances <= max(.15, 3 * np.median(distances))
    center = np.median(offsets[good], axis=0)
    residual = np.linalg.norm(offsets[good] - center, axis=1)
    return float(center[0]), float(center[1]), float(np.sqrt(np.mean(residual**2))), int(good.sum())


def scale_reference(
    science: list[Star], reference: list[Star], science_zp: MetadataValue,
    reference_zp: MetadataValue, fallback: float | None = None,
) -> tuple[float, str]:
    if fallback is not None:
        if not np.isfinite(fallback) or fallback <= 0.:
            raise ValueError("Photometric scale override must be positive and finite.")
        return float(fallback), "explicit"
    pairs = match_stars(science, reference, 2.)
    if len(pairs) >= 3:
        ratios = np.log([a.flux / b.flux for a, b in pairs])
        median = np.median(ratios)
        good = abs(ratios - median) <= max(.1, 3 * robust_sigma(ratios))
        return float(np.exp(np.median(ratios[good]))), "matched stellar PSF flux"
    if isinstance(science_zp, (int, float)) and isinstance(reference_zp, (int, float)):
        return float(10. ** (.4 * (science_zp - reference_zp))), "header zeropoints"
    raise ValueError("Photometric scale unavailable. Supply a measured scale or additional matched stars.")


def stack_frames(images: list[Image], variances: list[Image]) -> tuple[Image, Image]:
    """Inverse-variance combine already aligned, flux-normalized exposures."""
    if not images or len(images) != len(variances):
        raise ValueError("Stacking requires one positive variance plane per image.")
    shape = images[0].shape
    numerator, denominator = np.zeros(shape, dtype=np.float64), np.zeros(shape, dtype=np.float64)
    for image, variance in zip(images, variances, strict=True):
        if image.shape != shape or variance.shape != shape:
            raise ValueError("Stack inputs must share the same pixel grid.")
        good = np.isfinite(image) & np.isfinite(variance) & (variance > 0.)
        weight = np.divide(1., variance, out=np.zeros(shape, dtype=np.float64), where=good)
        numerator += weight * np.where(good, image, 0.)
        denominator += weight
    empty = np.full(shape, np.nan, dtype=np.float64)
    return (
        np.divide(numerator, denominator, out=empty.copy(), where=denominator > 0.).astype(np.float32),
        np.divide(1., denominator, out=empty, where=denominator > 0.).astype(np.float32),
    )
