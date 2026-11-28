from types import SimpleNamespace

import numpy as np
import pytest

from astroscout.anomaly import ReferenceAnomaly
from astroscout.simulation import GaussianPSF, inject_at_snr, pixel_psf


def test_psf_preserves_total_flux_and_subpixel_centroid():
    psf = GaussianPSF(2.8, 2, 24)
    stamp = pixel_psf(31.22, 30.7, psf)
    yy, xx = np.mgrid[stamp.rows, stamp.columns]
    assert stamp.weights.sum() == pytest.approx(1)
    assert (xx * stamp.weights).sum() == pytest.approx(31.22, abs=1e-3)
    assert (yy * stamp.weights).sum() == pytest.approx(30.7, abs=1e-3)


def test_injection_records_expected_flux_poisson_variance_and_magnitude():
    sky = np.full((48, 48), 200, dtype=np.float32)
    variance = np.full_like(sky, 20)
    out = inject_at_snr(sky, variance, x=22.3, y=20.4, psf=GaussianPSF(2.5),
                        snr=8, gain=2, zeropoint=25, rng=np.random.default_rng(3))
    changed = out.image != sky
    assert changed.any()
    assert np.all(out.variance[changed] > variance[changed])
    assert np.sum(out.variance - variance) == pytest.approx(out.truth.flux / 2, rel=1e-5)
    assert out.truth.snr == pytest.approx(8)
    assert out.truth.mag == pytest.approx(25 - 2.5 * np.log10(out.truth.flux))
    assert np.all(sky == 200)


def test_anomaly_distance_ranks_farther_examples():
    known = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    model = ReferenceAnomaly.fit(known, neighbors=2)
    result = model.score(np.array([[0.5, 0.5], [20, 10]]), threshold=2)
    assert result[1].distance > result[0].distance
    assert not result[0].unknown and result[1].unknown


def test_learning_output_and_tiled_coordinates(tmp_path):
    torch = pytest.importorskip("torch")
    from astroscout.learning import AstroScoutNet, infer_full

    model = AstroScoutNet()
    batch = torch.zeros((1, 6, 32, 32))
    scores, offsets, log_variance, artifacts, embeddings = model(batch)
    assert scores.shape == log_variance.shape == artifacts.shape == (1, 32, 32)
    assert offsets.shape == (1, 2, 32, 32)
    assert embeddings.shape[-2:] == (32, 32)
    for parameter in model.parameters():
        parameter.data.zero_()
    model.detector.bias.data[0] = -25
    path = tmp_path / "model.pt"
    torch.save({"architecture": "astroscout", "model": model.state_dict()}, path)
    image = np.random.default_rng(2).normal(size=(81, 91)).astype(np.float32)
    result = SimpleNamespace(science=image, reference=image, variance=np.ones_like(image),
                             difference=np.zeros_like(image), metadata={}, wcs=None)
    assert infer_full(result, path, threshold=0.8, device="cpu", tile_size=64) == []


def test_manifest_rejects_field_and_exposure_leakage(tmp_path):
    import json
    pytest.importorskip("torch")
    from astroscout.learning import load_manifest

    manifest = tmp_path / "learning.json"
    train = dict(science="n.fits", reference="r.fits", split="train", group="group-a")
    val = dict(science="n2.fits", reference="r2.fits", split="val", group="group-a")
    manifest.write_text(json.dumps({"pairs": [train, val]}))
    with pytest.raises(ValueError, match="Group"):
        load_manifest(manifest)
    val.update(group="group-b", reference="n.fits")
    manifest.write_text(json.dumps({"pairs": [train, val]}))
    with pytest.raises(ValueError, match="Image"):
        load_manifest(manifest)


def test_tiled_inference_preserves_local_maximum_across_boundary(tmp_path):
    torch = pytest.importorskip("torch")
    from astroscout.learning import BaselineCNN, infer_full

    model = BaselineCNN()
    for parameter in model.parameters():
        parameter.data.zero_()
    for convolution in model.encoder[::2]:
        convolution.weight.data[0, 0, 1, 1] = 1
    model.detector.weight.data[0, 0, 0, 0] = 12
    model.detector.bias.data[0] = -4
    path = tmp_path / "model.pt"
    torch.save({"architecture": "cnn", "model": model.state_dict()}, path)
    science = np.zeros((91, 93), dtype=np.float32)
    science[65, 64] = 36
    result = SimpleNamespace(science=science, reference=np.zeros_like(science), variance=np.ones_like(science),
                             difference=science, metadata={}, wcs=None)
    tiled = infer_full(result, path, threshold=0.8, device="cpu", tile_size=64)
    single = infer_full(result, path, threshold=0.8, device="cpu", tile_size=128)
    assert len(single) == len(tiled) == 1
    assert (tiled[0].x, tiled[0].y) == (64, 65)
    assert tiled[0].score == pytest.approx(single[0].score)
