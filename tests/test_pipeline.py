"""Numerical unit tests with controlled noise; these are not survey metrics."""
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage

from astroscout.imaging import Calibration, load_frame, stack_frames
from astroscout.pipeline import prepare_pair, run_pipeline, run_prepared
from astroscout.subtraction import subtract


def fixture_image(path: Path, shape: tuple[int, int], seed: int, sigma: float, transient: float, offset: tuple[float, float]) -> None:
    rng = np.random.default_rng(seed)
    y, x = np.indices(shape)
    image = 400 + rng.normal(0, 4, shape)
    for cx, cy, flux in [(32, 21, 8000), (64, 23, 9000), (97, 28, 8500), (24, 68, 9000), 
                          (69, 77, 12000), (105, 72, 14000), (18, 108, 13000), (87, 108, 7500),
                          (103, 105, 9000)]:
        image += flux * np.exp(-((x - cx - offset[0])**2 + (y - cy - offset[1])**2)/(2*sigma**2))/(2*np.pi*sigma**2)
    image += transient * np.exp(-((x - 43.25)**2 + (y - 49.65)**2)/(2*sigma**2))/(2*np.pi*sigma**2)
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [65 + offset[0], 65 + offset[1]]
    wcs.wcs.cdelt = [-1/3600, 1/3600]
    wcs.wcs.crval = [210, 32]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = wcs.to_header()
    header["MAGZP"] = 25.0
    header["EXPTIME"] = 20
    fits.writeto(path, image.astype("f4"), header, overwrite=True)


def test_calibration_and_stack(tmp_path: Path) -> None:
    path = tmp_path / "image.fits"
    fits.writeto(path, np.full((32, 32), 30, dtype="f4"), fits.Header({"EXPTIME": 5}))
    calibration = Calibration(bias=2., dark_per_second=2., flat=2.)
    with pytest.raises(ValueError, match="raw"):
        load_frame(path, calibration=calibration)
    frame = load_frame(path, raw=True, calibration=calibration)
    np.testing.assert_allclose(frame.data, 9)
    coadd, variance = stack_frames([frame.data, frame.data * 2], [np.ones((32, 32)), np.ones((32, 32)) * 3])
    np.testing.assert_allclose(coadd, 11.25)
    np.testing.assert_allclose(variance, 0.75)


@pytest.mark.parametrize("method", ["threshold", "psf", "zogy"])
def test_full_image_point_source(tmp_path: Path, method: str) -> None:
    science, reference = tmp_path / "science.fits", tmp_path / "reference.fits"
    fixture_image(science, (128, 128), 6, 1.55, 650., (0., 0.))
    fixture_image(reference, (128, 128), 91, 1.27, 0., (2., -3.))
    pair = prepare_pair(science, reference)
    assert abs(pair.metadata["photometric_scale"] - 1.) < .07
    result = run_prepared(pair, method=method, threshold=6, tile_size=64)
    candidate = min(result.candidates, key=lambda c: np.hypot(c.x - 43.25, c.y - 49.65))
    assert np.hypot(candidate.x - 43.25, candidate.y - 49.65) < 0.4
    assert 400 < candidate.flux < 900
    expected = result.wcs.pixel_to_world(43.25, 49.65)
    assert candidate.ra == pytest.approx(expected.ra.deg, abs=.4 / 3600)
    assert result.evidence(candidate)["difference"].shape == (25, 25)
    assert np.isnan(result.score[0, :]).all()
    assert np.isfinite(result.score[50, 43])
    if method == "zogy":
        assert np.isclose(result.psf.sum(), 1.0, atol=1e-5)


def test_zogy_white_score_matches_theory() -> None:
    rng = np.random.default_rng(1)
    variance = np.ones((256, 256), dtype="f4") * 9
    noise_a, noise_b = [rng.normal(0, 3, variance.shape).astype("f4") for _ in range(2)]
    output = subtract(noise_a, noise_b, variance, variance, np.zeros(variance.shape, dtype=bool), 1.0, 1.7, "zogy", 100, 20)
    assert .87 < np.nanstd(output.score) < 1.13
    assert abs(np.nanmean(output.score)) < .12


def test_matching_fits_companion_planes(tmp_path: Path) -> None:
    path = tmp_path / "multi.fits"
    image = np.full((32, 32), 100.0, dtype=np.float32)
    error = np.full_like(image, 3.)
    dq = np.zeros(image.shape, dtype=np.uint16)
    dq[2, 3] = 4
    variants = [
        fits.PrimaryHDU(header=fits.Header({"EXPTIME": 90.})),
        fits.ImageHDU(image, name="SCI", ver=2),
        fits.ImageHDU(np.full_like(image, 900.), name="ERR", ver=1),
        fits.ImageHDU(error, name="ERR", ver=2),
        fits.ImageHDU(dq, name="DQ", ver=2),
    ]
    fits.HDUList(variants).writeto(path)
    frame = load_frame(path)
    assert frame.metadata["exposure_seconds"] == 90.
    np.testing.assert_allclose(frame.variance, 9.)
    assert frame.mask.sum() == 1
    assert frame.mask[2, 3]


def test_zogy_tiled_preserves_full_grid(tmp_path: Path) -> None:
    science, reference = tmp_path / "science.fits", tmp_path / "reference.fits"
    fixture_image(science, (128, 128), 6, 1.55, 650., (0., 0.))
    fixture_image(reference, (128, 128), 91, 1.27, 0., (2., -3.))
    pair = prepare_pair(science, reference)
    planes = (pair.science, pair.reference, pair.science_variance, pair.reference_variance, pair.mask,
              pair.science_sigma, pair.reference_sigma, "zogy")
    tiled = subtract(*planes, tile_size=37)
    whole = subtract(*planes, tile_size=512)
    np.testing.assert_array_equal(tiled.mask, whole.mask)
    np.testing.assert_allclose(tiled.score, whole.score, atol=2e-3, equal_nan=True)


def test_cross_filter_pairs_rejected(tmp_path: Path) -> None:
    science, reference = tmp_path / "science.fits", tmp_path / "reference.fits"
    fixture_image(science, (128, 128), 6, 1.55, 650., (0., 0.))
    fixture_image(reference, (128, 128), 91, 1.27, 0., (2., -3.))
    fits.setval(science, "FILTER", value="r")
    fits.setval(reference, "FILTER", value="g")
    with pytest.raises(ValueError, match="passbands"):
        prepare_pair(science, reference)
    pair = prepare_pair(science, reference, allow_filter_mismatch=True)
    assert pair.metadata["filter_match"] == "different passbands explicitly allowed"
    result = run_prepared(pair, "zogy")
    assert result.candidates
    assert all(candidate.mag is None for candidate in result.candidates)
