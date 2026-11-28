"""AstroScout-Net training and inference on registered scientific image pairs."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from math import ceil, isfinite
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, Sequence

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import ndimage
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .simulation import GaussianPSF, inject_at_snr

LOG = logging.getLogger(__name__)
FloatImage = NDArray[np.float32]
ARCHITECTURES = ("astroscout", "cnn")
CHANNELS = 6
PREPROCESSING_VERSION = 1


class RegisteredPair(Protocol):
    science: FloatImage
    reference: FloatImage
    difference: FloatImage
    variance: FloatImage
    metadata: dict[str, Any]
    wcs: Any


class AstroScoutNet(nn.Module):
    """Full-resolution temporal and residual encoders with a half-scale context path."""

    def __init__(self) -> None:
        super().__init__()
        self.epochs = nn.Sequential(nn.Conv2d(2, 12, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(12, 12, 3, padding=1), nn.SiLU())
        self.residual = nn.Sequential(nn.Conv2d(4, 12, 3, padding=1), nn.SiLU(),
                                       nn.Conv2d(12, 12, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(nn.Conv2d(24, 16, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(16, 16, 3, padding=1), nn.SiLU())
        self.fusion = nn.Sequential(nn.Conv2d(40, 24, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(24, 16, 3, padding=1), nn.SiLU())
        self.detector = nn.Conv2d(16, 5, 1)
        with torch.no_grad():
            self.detector.bias[0] = -3.0

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        high = torch.cat((self.epochs(features[:, :2]), self.residual(features[:, 2:])), dim=1)
        context = self.context(F.avg_pool2d(high, 2, ceil_mode=True))
        context = F.interpolate(context, scale_factor=2, mode="bilinear", align_corners=False)
        context = context[:, :, :high.shape[-2], :high.shape[-1]]
        return _heads(self.detector, self.fusion(torch.cat((high, context), dim=1)))


class BaselineCNN(nn.Module):
    """One-branch convolutional baseline with identical inputs and outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(CHANNELS, 16, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(16, 16, 3, padding=1), nn.SiLU())
        self.detector = nn.Conv2d(16, 5, 1)
        with torch.no_grad():
            self.detector.bias[0] = -3.0

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        return _heads(self.detector, self.encoder(features))


def _heads(head: nn.Module, features: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    values = head(features)
    return values[:, 0], 0.5 * values[:, 1:3].tanh(), values[:, 3].clamp(-7, 3), values[:, 4], features


def _model(architecture: str) -> AstroScoutNet | BaselineCNN:
    if architecture == "astroscout":
        return AstroScoutNet()
    if architecture == "cnn":
        return BaselineCNN()
    raise ValueError(f"Unknown architecture {architecture!r}")


@dataclass(frozen=True)
class Prediction:
    x: float
    y: float
    score: float
    pixel_sigma: float
    artifact_score: float | None
    embedding: tuple[float, ...]
    ra: float | None = None
    dec: float | None = None


@dataclass(frozen=True)
class PairSpec:
    science: Path
    reference: Path
    group: str
    split: str
    fwhm: float | None = None
    reference_fwhm: float | None = None
    gain: float | None = None
    zeropoint: float | None = None
    artifacts: tuple[tuple[float, float], ...] = ()


def load_manifest(manifest: Path) -> list[PairSpec]:
    """Load fixed group partitions and reject duplicate observations across splits."""
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))["pairs"]
    groups: dict[str, str] = {}
    exposures: dict[Path, str] = {}
    specs = []
    for row in rows:
        group, split = str(row["group"]).strip(), str(row["split"])
        if not group or split not in ("train", "val", "test"):
            raise ValueError("Each pair requires a group and a train, val or test split")
        if groups.setdefault(group, split) != split:
            raise ValueError(f"Group {group!r} leaks across data splits")
        science, reference = ((manifest.parent / row[key]).resolve() for key in ("science", "reference"))
        for exposure in (science, reference):
            if exposures.setdefault(exposure, split) != split:
                raise ValueError(f"Image {exposure} leaks across data splits")
        artifacts = tuple((float(x), float(y)) for x, y in row.get("artifacts", []))
        if artifacts and not np.isfinite(artifacts).all():
            raise ValueError("Artifact locations must be finite")
        specs.append(PairSpec(science, reference, group, split, row.get("fwhm"),
                              row.get("reference_fwhm"), row.get("gain"), row.get("zeropoint"), artifacts))
    return specs


def _positive(value: object, fallback: float) -> float:
    try:
        number = float(str(value))
    except (ValueError, TypeError):
        return fallback
    return number if isfinite(number) and number > 0 else fallback


@dataclass(frozen=True)
class Prepared:
    science: FloatImage
    reference: FloatImage
    difference: FloatImage
    variance: FloatImage
    valid: NDArray[np.bool_]
    sky: tuple[float, float]
    typical_noise: float
    fwhm: float
    reference_fwhm: float
    gain: float
    zeropoint: float | None


def _prepare(result: RegisteredPair, spec: PairSpec | None = None) -> Prepared:
    science, reference, difference, variance = (
        np.asarray(image, dtype=np.float32)
        for image in (result.science, result.reference, result.difference, result.variance)
    )
    if not science.ndim == 2 or not all(img.shape == science.shape for img in (reference, difference, variance)):
        raise ValueError("Model inputs must share a two-dimensional science grid")
    valid = (np.isfinite(science) & np.isfinite(reference) & np.isfinite(difference)
             & np.isfinite(variance) & (variance > 0))
    mask = getattr(result, "mask", None)
    if mask is not None:
        valid &= ~np.asarray(mask, dtype=bool)
    if not valid.any():
        raise ValueError("No scientifically valid pixels in image pair")
    step = max(1, int(np.sqrt(science.size / 100000)))
    sample = np.s_[::step, ::step]
    sampled_valid = valid[sample]
    if not sampled_valid.any():
        sample = np.s_[:, :]
        sampled_valid = valid
    sky = tuple(float(np.median(img[sample][sampled_valid])) for img in (science, reference))
    typical = float(np.sqrt(np.median(variance[sample][sampled_valid])))
    fwhm = _positive(spec.fwhm if spec and spec.fwhm is not None else result.metadata.get("science_fwhm_pixels"), 2.7)
    ref_fwhm = _positive(spec.reference_fwhm if spec and spec.reference_fwhm is not None
                         else result.metadata.get("reference_fwhm_pixels"), fwhm)
    gain = _positive(spec.gain if spec and spec.gain is not None else result.metadata.get("gain"), 1.0)
    zeropoint = spec.zeropoint if spec and spec.zeropoint is not None else result.metadata.get("zeropoint")
    calibrated = float(zeropoint) if isinstance(zeropoint, (int, float)) and isfinite(zeropoint) else None
    return Prepared(science, reference, difference, variance, valid, (sky[0], sky[1]),
                    typical, fwhm, ref_fwhm, gain, calibrated)


def _features(
    p: Prepared, region: tuple[slice, slice], *, injected: FloatImage | None = None,
    new_variance: FloatImage | None = None, fwhm: float | None = None,
    reference: FloatImage | None = None,
) -> FloatImage:
    original_science = p.science[region]
    original_reference = p.reference[region]
    science = original_science if injected is None else injected
    updated_reference = original_reference if reference is None else reference
    delta = p.difference[region] + (science - original_science) - (updated_reference - original_reference)
    variance = p.variance[region] if new_variance is None else new_variance
    valid = p.valid[region]
    noise = np.sqrt(np.where(valid, variance, p.typical_noise**2))
    features = np.stack((
        np.arcsinh((science - p.sky[0]) / noise),
        np.arcsinh((updated_reference - p.sky[1]) / noise),
        np.arcsinh(delta / noise),
        np.log(noise / p.typical_noise),
        np.full_like(noise, (fwhm if fwhm is not None else p.fwhm) / 4),
        np.full_like(noise, p.reference_fwhm / 4),
    ))
    features[:, ~valid] = 0
    return np.clip(features, -12, 12).astype(np.float32, copy=False)


class InjectionPatches(Dataset):
    """Deterministic train/validation samples with simulated sources in observed sky."""

    def __init__(self, pairs: Sequence[tuple[Prepared, PairSpec]], samples: int, size: int, seed: int) -> None:
        if samples < 1 or size < 32 or not pairs:
            raise ValueError("Require at least one observed pair, positive samples and patches >=32")
        if min(min(p.science.shape) for p, _ in pairs) < size:
            raise ValueError("Patch size exceeds an observation's dimensions")
        self.pairs, self.samples, self.size, self.seed = pairs, samples, size, seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        p, spec = self.pairs[index % len(self.pairs)]
        size = self.size
        height, width = p.science.shape
        target, offsets = np.zeros((size, size), np.float32), np.zeros((2, size, size), np.float32)
        artifact, artifact_mask = np.zeros_like(target), np.zeros_like(target, dtype=bool)
        best: tuple[slice, slice] | None = None
        best_fraction = 0.0
        for _ in range(64):
            x0 = int(rng.integers(width - size + 1))
            y0 = int(rng.integers(height - size + 1))
            region = np.s_[y0:y0 + size, x0:x0 + size]
            fraction = float(p.valid[region].mean())
            if fraction > best_fraction:
                best, best_fraction = region, fraction
            if fraction >= 0.97:
                break
        if best is None or best_fraction < 0.75:
            raise ValueError(f"No sufficiently valid {size}-pixel patch in {spec.science}")
        region = best
        y0, x0 = region[0].start, region[1].start
        valid = p.valid[region]
        for ax, ay in spec.artifacts:
            ix, iy = round(ax - x0), round(ay - y0)
            if 0 <= ix < size and 0 <= iy < size and valid[iy, ix]:
                artifact[iy, ix] = 1
                artifact_mask[iy, ix] = True
        original = p.science[region]
        variance = p.variance[region]
        snr = 0.0
        injected = None
        ref_patch = None
        fwhm = None
        if rng.random() < 0.12:
            shift = rng.normal(0, 0.18, size=2)
            ref_patch = ndimage.shift(p.reference[region], shift, order=1, mode="nearest", prefilter=False)
            ref_patch[~np.isfinite(ref_patch)] = p.reference[region][~np.isfinite(ref_patch)]
        if rng.random() < 0.8:
            fwhm = p.fwhm * float(rng.uniform(0.8, 1.2))
            psf = GaussianPSF(fwhm, fwhm * float(rng.uniform(0.75, 1.1)), float(rng.uniform(0, 180)))
            margin = max(3, ceil(5 * max(psf.fwhm_x, psf.fwhm_y or psf.fwhm_x) / 2.354820045) + 1)
            if margin * 2 + 1 >= size:
                raise ValueError(f"Patch size {size} is too small for the observed PSF")
            requested = float(np.exp(rng.uniform(np.log(3), np.log(32))))
            for _ in range(24):
                x, y = rng.uniform(margin, size - margin - 1, size=2)
                ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
                if artifact[max(0, iy - 3):iy + 4, max(0, ix - 3):ix + 4].any():
                    continue
                try:
                    injection = inject_at_snr(original, variance, x=float(x), y=float(y),
                                              psf=psf, snr=requested, gain=p.gain,
                                              zeropoint=p.zeropoint, rng=rng)
                except ValueError:
                    continue
                injected, variance, snr = injection.image, injection.variance, injection.truth.snr
                target[iy, ix] = 1
                offsets[:, iy, ix] = x - ix, y - iy
                artifact_mask[iy, ix] = True
                break
            if injected is None:
                fwhm = None
        return {"features": _features(p, region, injected=injected, new_variance=variance,
                                      fwhm=fwhm, reference=ref_patch),
                "center": target, "offset": offsets, "valid": valid, "artifact": artifact,
                "artifact_mask": artifact_mask, "snr": snr}


def _loss(values: tuple[Tensor, Tensor, Tensor, Tensor, Tensor], batch: dict[str, Tensor]) -> Tensor:
    logits, offsets, log_var, artifact_logits, _ = values
    target = batch["center"]
    probabilities = logits.sigmoid()
    positive = target.bool()
    negatives = batch["valid"] & ~positive
    zeros = logits.sum() * 0
    positive_loss = (((1 - probabilities[positive]) ** 2) * F.softplus(-logits[positive])).mean() if positive.any() else zeros
    negative_loss = ((probabilities[negatives] ** 2) * F.softplus(logits[negatives])).mean() if negatives.any() else zeros
    offset_loss = zeros
    if positive.any():
        errors = (offsets.permute(0, 2, 3, 1)[positive] - batch["offset"].permute(0, 2, 3, 1)[positive]).square()
        log_var = log_var[positive]
        offset_loss = (0.5 * errors.sum(dim=-1) * (-log_var).exp() + log_var).mean()
    artifact_mask = batch["artifact_mask"]
    artifact_loss = (F.binary_cross_entropy_with_logits(artifact_logits[artifact_mask],
                     batch["artifact"][artifact_mask]) if artifact_mask.any() else zeros)
    return positive_loss + 8 * negative_loss + 0.1 * offset_loss + 0.2 * artifact_loss


def _runtime(device: str, size: int, batch: int | None = None) -> tuple[torch.device, int, bool]:
    target = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                          else "cpu" if device == "auto" else device)
    if target.type == "cuda":
        free, _ = torch.cuda.mem_get_info(target)
        estimated_batch = min(16, max(1, int(0.18 * free / (size**2 * 900))))
    else:
        estimated_batch = 4
    return target, batch if batch is not None else estimated_batch, target.type == "cuda"


def _prepare_specs(specs: Sequence[PairSpec]) -> list[tuple[Prepared, PairSpec]]:
    from .pipeline import run_pipeline

    return [(_prepare(run_pipeline(s.science, s.reference, method="threshold", threshold=8), s), s)
            for s in specs]


def _atomic_json(path: Path, data: object) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def _run_training(
    train: InjectionPatches, validation: InjectionPatches | None, output: Path, *, epochs: int,
    device: str, resume: Path | None, architecture: str, seed: int, batch_size: int | None,
    run_kind: str,
) -> dict[str, Any]:
    if epochs < 1 or (batch_size is not None and batch_size < 1):
        raise ValueError("Epochs and batch size must be positive")
    if (output / "latest.pt").exists() and resume is None:
        raise FileExistsError(f"{output} already has a checkpoint. Resume or choose a different output.")
    started = perf_counter()
    target, batch_size, amp = _runtime(device, train.size, batch_size)
    if target.type == "cpu" and torch.get_num_threads() > 4:
        torch.set_num_threads(4)
    if amp:
        torch.cuda.reset_peak_memory_stats(target)
    torch.manual_seed(seed)
    model = _model(architecture).to(target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    settings = {
        "patch_size": train.size, "samples": train.samples, "seed": seed,
        "training_pairs": [
            {**asdict(spec), "science": str(spec.science), "reference": str(spec.reference),
             "artifacts": [list(item) for item in spec.artifacts]}
            for _, spec in train.pairs
        ],
        "run_kind": run_kind,
    }
    artifact_labels = sum(len(spec.artifacts) for _, spec in train.pairs)
    prior: list[dict[str, Any]] = []
    first = 0
    if resume is not None:
        checkpoint = torch.load(resume, map_location=target, weights_only=True)
        if (checkpoint["architecture"] != architecture or checkpoint["settings"] != settings
                or checkpoint["preprocessing"] != PREPROCESSING_VERSION):
            raise ValueError("Resume requires the same model, preprocessing and training dataset settings")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if amp and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        first, prior = checkpoint["epoch"], list(checkpoint["history"])
        if epochs <= first:
            raise ValueError(f"Checkpoint already reached epoch {first}; choose a larger total epoch count")
    blocked = [number for number in range(first + 1, epochs + 1)
               if (output / f"epoch-{number:04d}.pt").exists()]
    if blocked:
        raise FileExistsError(f"Refusing to overwrite epoch {blocked[0]}; select a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(train, batch_size=batch_size, shuffle=False, pin_memory=amp)
    for epoch in range(first, epochs):
        train.epoch = epoch
        subtotal = 0.0
        model.train()
        for batch in loader:
            batch = {key: value.to(target, non_blocking=amp) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(target.type, dtype=torch.float16, enabled=amp):
                loss = _loss(model(batch["features"]), batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
            scaler.step(optimizer)
            scaler.update()
            subtotal += float(loss.detach()) * len(batch["features"])
        entry = {"epoch": epoch + 1, "train_loss": subtotal / len(train)}
        if validation is not None:
            entry["validation_injections"] = evaluate_patches(model, validation, target, batch_size=batch_size)
        prior.append(entry)
        checkpoint = {"epoch": epoch + 1, "architecture": architecture, "model": model.state_dict(),
                      "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "history": prior,
                      "settings": settings, "artifact_labels": artifact_labels,
                      "preprocessing": PREPROCESSING_VERSION}
        _save_checkpoint(output / f"epoch-{epoch + 1:04d}.pt", checkpoint)
        _save_checkpoint(output / "latest.pt", checkpoint)
        LOG.info("epoch=%s train_loss=%.5f", epoch + 1, entry["train_loss"])
    metrics = {"architecture": architecture, "device": str(target), "amp": amp, "batch_size": batch_size,
               "elapsed_seconds": perf_counter() - started, "kind": run_kind,
               "history": prior, "artifact_labels": artifact_labels,
               "peak_gpu_bytes": torch.cuda.max_memory_reserved(target) if amp else None}
    _atomic_json(output / "training.json", metrics)
    return metrics


@torch.inference_mode()
def evaluate_patches(
    model: nn.Module, patches: InjectionPatches, device: torch.device, *, threshold: float = 0.5,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Measure recovery of grouped holdout injections in real sky patches."""
    if not 0 < threshold < 1:
        raise ValueError("Evaluation threshold must be between 0 and 1")
    model.eval()
    totals = {"matched": 0, "injected": 0, "detections": 0}
    by_snr = {"3-5": [0, 0], "5-10": [0, 0], "10-20": [0, 0], "20-32": [0, 0]}
    distances: list[float] = []
    for batch in DataLoader(patches, batch_size=batch_size, shuffle=False):
        logits, offsets, *_ = model(batch["features"].to(device))
        scores, offsets = logits.sigmoid().cpu().numpy(), offsets.cpu().numpy()
        for score, offset, valid, center, target_offset, snr in zip(
                scores, offsets, batch["valid"].numpy(), batch["center"].numpy(),
                batch["offset"].numpy(), batch["snr"].numpy()):
            peaks = valid & (score >= threshold) & (score == ndimage.maximum_filter(score, size=5))
            peaks[:4] = peaks[-4:] = False
            peaks[:, :4] = peaks[:, -4:] = False
            ys, xs = np.nonzero(peaks)
            totals["detections"] += len(xs)
            if snr <= 0:
                continue
            totals["injected"] += 1
            key = tuple(by_snr)[int(np.searchsorted([5, 10, 20], snr, side="right"))]
            by_snr[key][1] += 1
            (actual_y,), (actual_x,) = np.nonzero(center)
            dx = xs + offset[0, ys, xs] - actual_x - target_offset[0, actual_y, actual_x]
            dy = ys + offset[1, ys, xs] - actual_y - target_offset[1, actual_y, actual_x]
            closest = float(np.min(np.hypot(dx, dy), initial=np.inf))
            if closest <= 2:
                totals["matched"] += 1
                by_snr[key][0] += 1
                distances.append(closest)
    precision = totals["matched"] / totals["detections"] if totals["detections"] else None
    recall = totals["matched"] / totals["injected"] if totals["injected"] else None
    return {**totals, "threshold": threshold, "injection_recovery": recall,
            "fraction_matched_to_injection": precision, "snr_bins_matched_and_injected": by_snr,
            "median_position_error_px": float(np.median(distances)) if distances else None}

def train_manifest(
    manifest: Path, output: Path, *, epochs: int = 2, samples: int = 64,
    patch_size: int = 64, device: str = "auto", resume: Path | None = None,
    architecture: str = "astroscout", seed: int = 42, batch_size: int | None = None,
) -> dict[str, Any]:
    """Train on observed fields with deterministic simulated labels and held-out validation."""
    specs = load_manifest(manifest)
    train_specs = [spec for spec in specs if spec.split == "train"]
    validation_specs = [spec for spec in specs if spec.split == "val"]
    if not train_specs or not validation_specs:
        raise ValueError("Manifest training needs distinct train and validation groups. Use smoke for one pair.")
    train = InjectionPatches(_prepare_specs(train_specs), samples, patch_size, seed)
    validation = InjectionPatches(_prepare_specs(validation_specs), max(16, samples // 2), patch_size, seed + 1)
    return _run_training(train, validation, output, epochs=epochs, device=device,
                         resume=resume, architecture=architecture, seed=seed, batch_size=batch_size,
                         run_kind="grouped-real-background-injections")


def train_smoke(
    science: Path, reference: Path, output: Path, *, epochs: int = 2, samples: int = 64,
    patch_size: int = 64, device: str = "auto", resume: Path | None = None, gain: float | None = None,
    architecture: str = "astroscout", seed: int = 42, batch_size: int | None = None,
) -> dict[str, Any]:
    """Exercise train/checkpoint/inference on one field without held-out evaluation."""
    spec = PairSpec(science.resolve(), reference.resolve(), "smoke-only", "train", gain=gain)
    train = InjectionPatches(_prepare_specs([spec]), samples, patch_size, seed)
    return _run_training(train, None, output, epochs=epochs, device=device,
                         resume=resume, architecture=architecture, seed=seed, batch_size=batch_size,
                         run_kind="single-field-training-smoke")


def _load_predictor(checkpoint: Path, device: str) -> tuple[nn.Module, dict[str, Any], torch.device]:
    target, _, _ = _runtime(device, 64)
    if target.type == "cpu" and torch.get_num_threads() > 4:
        torch.set_num_threads(4)
    state = torch.load(checkpoint, map_location=target, weights_only=True)
    if state.get("preprocessing", PREPROCESSING_VERSION) != PREPROCESSING_VERSION:
        raise ValueError("Checkpoint preprocessing version is incompatible with this release")
    model = _model(state["architecture"]).to(target)
    model.load_state_dict(state["model"])
    return model.eval(), state, target


def evaluate_manifest(
    manifest: Path, checkpoint: Path, *, device: str = "auto",
    samples: int = 64, threshold: float = 0.5, seed: int = 2026,
) -> dict[str, Any]:
    model, state, target = _load_predictor(checkpoint, device)
    settings = state.get("settings", {})
    train_rows = settings.get("training_pairs", [])
    if not train_rows:
        raise ValueError("Checkpoint must record its training fields for holdout evaluation")
    seen_groups = {r["group"] for r in train_rows}
    seen_images = {Path(r[key]).resolve() for r in train_rows for key in ("science", "reference")}
    test = [spec for spec in load_manifest(manifest) if spec.split == "test"]
    if not test:
        raise ValueError("Evaluation requires an explicit test split")
    if any(s.group in seen_groups or s.science in seen_images or s.reference in seen_images for s in test):
        raise ValueError("Evaluation fields overlap checkpoint training fields")
    patches = InjectionPatches(_prepare_specs(test), samples, settings.get("patch_size", 64), seed)
    return {
        "kind": "real-background-test-injections", "architecture": state["architecture"],
        "groups": sorted({s.group for s in test}),
        **evaluate_patches(model, patches, target, threshold=threshold),
    }


@torch.inference_mode()
def infer_full(
    result: RegisteredPair, checkpoint: Path, *, threshold: float = 0.5,
    device: str = "auto", tile_size: int | None = None, border: int = 4,
) -> list[Prediction]:
    """Scan the complete science coordinate grid with haloed, memory-bounded tiles.

    Scores and pixel errors are learned estimates. They require independent
    calibration before interpretation as probabilities or astrometric errors.
    """
    if not 0 < threshold < 1 or border < 0:
        raise ValueError("Require a threshold between 0 and 1 and nonnegative border")
    model, state, target = _load_predictor(checkpoint, device)
    if tile_size is None:
        tile_size = 256 if target.type == "cpu" else 384
        if target.type == "cuda" and torch.cuda.mem_get_info(target)[0] < 512 * 1024**2:
            tile_size = 128
    if tile_size < 32 or tile_size % 2:
        raise ValueError("Tile size must be even and at least 32")
    prepared = _prepare(result)
    artifact_trained = bool(state.get("artifact_labels", 0))
    height, width = prepared.science.shape
    halo = 16
    found: list[Prediction] = []
    use_amp = target.type == "cuda"
    for y0 in range(0, height, tile_size):
        for x0 in range(0, width, tile_size):
            y1, x1 = min(y0 + tile_size, height), min(x0 + tile_size, width)
            ty, tx = max(0, y0 - halo), max(0, x0 - halo)
            region = np.s_[ty:min(y1 + halo, height), tx:min(x1 + halo, width)]
            input_tensor = torch.from_numpy(_features(prepared, region)).unsqueeze(0).to(target)
            with torch.autocast(target.type, dtype=torch.float16, enabled=use_amp):
                logits, offsets, log_var, artifacts, embeddings = model(input_tensor)
            score = logits[0].float().sigmoid().cpu().numpy()
            quality = prepared.valid[region]
            valid_score = np.where(quality, score, -np.inf)
            peaks = (valid_score >= threshold) & (valid_score == ndimage.maximum_filter(valid_score, size=5))
            interior = np.s_[y0 - ty:y1 - ty, x0 - tx:x1 - tx]
            py, px = np.nonzero(peaks[interior])
            if not len(px):
                continue
            global_x, global_y = px + x0, py + y0
            use = ((global_x >= border) & (global_x < width - border)
                   & (global_y >= border) & (global_y < height - border))
            positions_x = px[use] + x0 - tx
            positions_y = py[use] + y0 - ty
            iy = torch.as_tensor(positions_y, dtype=torch.long, device=target)
            ix = torch.as_tensor(positions_x, dtype=torch.long, device=target)
            predicted_offsets = offsets[0, :, iy, ix].float().cpu().numpy()
            sigmas = (0.5 * log_var[0, iy, ix].float()).exp().cpu().numpy()
            artifact_scores = artifacts[0, iy, ix].float().sigmoid().cpu().numpy()
            vectors = embeddings[0, :, iy, ix].float().cpu().numpy()
            for index, (yy, xx) in enumerate(zip(positions_y, positions_x)):
                x = float(tx + xx + predicted_offsets[0, index])
                y = float(ty + yy + predicted_offsets[1, index])
                ra = dec = None
                if result.wcs is not None and getattr(result.wcs, "has_celestial", False):
                    obj = result.wcs.pixel_to_world(x, y).icrs
                    ra, dec = float(obj.ra.deg), float(obj.dec.deg)
                found.append(Prediction(x, y, float(score[yy, xx]), float(sigmas[index]),
                                        float(artifact_scores[index]) if artifact_trained else None,
                                        tuple(map(float, vectors[:, index])), ra, dec))
    return sorted(found, key=lambda p: p.score, reverse=True)


def _parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    train, smoke = sub.add_parser("train"), sub.add_parser("smoke")
    train.add_argument("--manifest", required=True, type=Path)
    smoke.add_argument("--science", required=True, type=Path)
    smoke.add_argument("--reference", required=True, type=Path)
    smoke.add_argument("--gain", type=float)
    for command in (train, smoke):
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--resume", type=Path)
        command.add_argument("--epochs", type=int, default=2)
        command.add_argument("--samples", type=int, default=64)
        command.add_argument("--patch-size", type=int, default=64)
        command.add_argument("--device", default="auto")
        command.add_argument("--architecture", choices=ARCHITECTURES, default="astroscout")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--batch-size", type=int)
    evaluate, infer = sub.add_parser("evaluate"), sub.add_parser("infer")
    evaluate.add_argument("--manifest", required=True, type=Path)
    evaluate.add_argument("--samples", type=int, default=64)
    infer.add_argument("--science", required=True, type=Path)
    infer.add_argument("--reference", required=True, type=Path)
    for command in (evaluate, infer):
        command.add_argument("--checkpoint", required=True, type=Path)
        command.add_argument("--threshold", type=float, default=0.5)
        command.add_argument("--device", default="auto")
        command.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    args = vars(_parse(argv))
    action = args.pop("action")
    output = args.pop("output")
    if action == "train":
        summary = train_manifest(output=output, **args)
    elif action == "smoke":
        summary = train_smoke(output=output, **args)
    elif action == "evaluate":
        summary = evaluate_manifest(**args)
    else:
        from .pipeline import run_pipeline
        result = run_pipeline(args.pop("science"), args.pop("reference"), method="threshold", threshold=8)
        summary = {"detections": [asdict(p) for p in infer_full(result, **args)]}
    if action in ("evaluate", "infer"):
        output.parent.mkdir(parents=True, exist_ok=True)
        _atomic_json(output, summary)
    LOG.info("Saved results to %s", output)


if __name__ == "__main__":
    main()



