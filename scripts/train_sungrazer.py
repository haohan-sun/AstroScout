"""Research-only test of a moving-track reranker on raw calibrated FITS backgrounds.

One sample is a supplied motion hypothesis, not a blind-discovery search.
Non-injected backgrounds have no independently verified object labels.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.ndimage import minimum_filter
import torch
from torch import nn
from torch.nn import functional as F

from astroscout.sungrazer import INSTRUMENTS, load, register


NFRAMES = 8
SCENE = 48
CROP = 15
AMPLITUDES = (2., 4., 7., 11.)
CUTOFF_FPR = .01


def read_unit(spec):
    exposures = defaultdict(dict)
    failures = {}
    for path in sorted(Path(spec["folder"]).iterdir()):
        if path.suffix.lower() not in (".fts", ".fits"):
            continue
        try:
            frame = load(path, spec["camera"])
            if frame.t >= spec.get("start", -float("inf")) and frame.t < spec.get("stop", float("inf")):
                # Count exact aliases once and exclude conflicting product revisions.
                exposures[frame.group].setdefault(frame.t, {})[frame.digest] = frame
        except (ValueError, KeyError, OSError) as error:
            failures[path.name] = str(error)
    groups = []
    for timestamps in exposures.values():
        confirmed = {}
        for stamp, variants in timestamps.items():
            if len(variants) != 1:
                for frame in variants.values():
                    failures[frame.name] = "conflicting bytes at same compatible exposure time"
                continue
            confirmed[stamp] = next(iter(variants.values()))
        groups.append(confirmed)
    compatible = max(groups, key=len, default={})
    cardinality = len(compatible)
    if cardinality < NFRAMES:
        raise ValueError(f'{spec["id"]}: requires {NFRAMES} distinct compatible exposures; found {cardinality}; {failures}')
    frames = [compatible[t] for t in sorted(compatible)[-NFRAMES:]]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered")
        cube, _, step = register(frames)
    valid = np.isfinite(cube).all(axis=0)
    eligible = minimum_filter(valid, SCENE, mode="constant", cval=False)
    centers = np.argwhere(eligible).astype(np.int32)
    if len(centers) < 128:
        raise ValueError(f'{spec["id"]}: insufficient common valid support for full patches')
    times = np.array([f.t for f in frames])
    return dict(
        id=spec["id"], camera=spec["camera"], cube=np.nan_to_num(cube),
        centers=centers, times=times, step=step, digests=[f.digest for f in frames],
        filenames=[f.name for f in frames], failures=failures, compatible_frames=cardinality,
    )


def split_units(units, validation, test, secondary_tests=()):
    seen = set()
    exposures = set()
    by_id = {}
    for unit in units:
        if unit["id"] in by_id:
            raise ValueError("duplicate observation unit")
        identifiers = set(zip([unit.get("camera")] * len(unit.get("times", [])), unit.get("times", [])))
        if seen.intersection(unit["digests"]) or exposures.intersection(identifiers):
            raise ValueError("input exposure shared between observation units")
        seen.update(unit["digests"])
        exposures.update(identifiers)
        by_id[unit["id"]] = unit
    held_out = (validation, test, *secondary_tests)
    train = [unit for unit in units if unit["id"] not in held_out]
    if len(set(held_out)) != len(held_out) or not train or not all(k in by_id for k in held_out):
        raise ValueError("need disjoint nonempty train, validation and test observation units")
    return train, by_id[validation], by_id[test]


def physics_score(aligned):
    """Signed multi-epoch DoG brightness, excluding strongest positive epoch."""
    stamps = aligned[:, 0]
    core = stamps[:, :, 6:9, 6:9].mean(dim=(-1, -2))
    background = F.avg_pool2d(stamps, 9, stride=1)[:, :, 3, 3]
    signed = core - background
    return (signed.sum(1) - signed.amax(1).clamp_min(0)) / (signed.shape[1] - 1) ** .5


class Reranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(1, 8, 3, padding=1), nn.SiLU(),
            nn.Conv3d(8, 12, 3, stride=(1, 2, 2), padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool3d((2, 3, 3)), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(217, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, aligned):
        science = physics_score(aligned).unsqueeze(1)
        return self.head(torch.cat((self.layers(aligned), science), dim=1)).squeeze(1)


def batches(units, count, batch_size, rng, device, morphology=None, template_fraction=0.):
    # Offsets are centered on integer crop centers. Only complete raw coverage is sampled.
    pixel = np.arange(SCENE) - SCENE // 2
    lattice = torch.arange(SCENE, dtype=torch.float32, device=device) - SCENE // 2
    offset = torch.arange(CROP, dtype=torch.float32, device=device) - CROP // 2
    for start in range(0, count, batch_size):
        num = min(count - start, batch_size)
        unit = units[int(rng.integers(len(units)))]
        y, x = unit["centers"][rng.integers(len(unit["centers"]), size=num)].T
        raw = unit["cube"][:, y[:, None, None] + pixel[None, :, None], x[:, None, None] + pixel[None, None, :]]
        raw = torch.as_tensor(np.moveaxis(raw, 0, 1).copy(), device=device)
        is_injected = np.arange(start, start + num) % 2 == 0
        truth = torch.as_tensor(is_injected, device=device)
        levels = torch.as_tensor(np.asarray(AMPLITUDES)[(np.arange(start, start + num) // 2) % len(AMPLITUDES)], device=device, dtype=torch.float32)
        normalized = (unit["times"] - unit["times"][0]) / np.ptp(unit["times"]) - .5

        def random(values):
            return torch.as_tensor(values, device=device, dtype=torch.float32)

        tau = random(normalized)[None, :, None]
        angles = rng.uniform(-np.pi, np.pi, size=num)
        distances = rng.uniform(4., 16., size=num)
        travel = random(np.column_stack((np.cos(angles), np.sin(angles))) * distances[:, None])
        trajectory = travel[:, None, :] * tau + random(rng.uniform(-1., 1., (num, 1, 2)))
        # Small curvature and target mismatch test imperfect velocity hypotheses.
        physical = trajectory + random(rng.normal(0, .25, (num, 1, 2))) + random(rng.uniform(-3, 3, (num, 1, 2))) * tau ** 2

        def radius_squared(positions):
            px = lattice[None, None, None, :] - positions[:, :, 0, None, None]
            py = lattice[None, None, :, None] - positions[:, :, 1, None, None]
            return px ** 2 + py ** 2

        # The amplitude unit is robust raw residual noise with a float-scale floor.
        raw_residual = raw - raw.median(dim=1, keepdim=True).values
        flattened = raw_residual.flatten(start_dim=2)
        mad = (flattened - flattened.median(dim=2, keepdim=True).values).abs().median(dim=2).values * 1.4826
        floor = raw.abs().flatten(start_dim=1).amax(dim=1)[:, None] * 2e-7
        scale = mad.maximum(floor).clamp_min(torch.finfo(torch.float32).tiny)
        profile = random(rng.uniform(.66, 1.34, (num, NFRAMES))) * random(rng.random((num, NFRAMES)) > .1)
        psf = random(rng.uniform(.85, 1.75, (num, 1, 1, 1)))
        comet = torch.exp(-radius_squared(physical) / (2 * psf ** 2))
        if morphology is not None:
            can_use = is_injected & (rng.random(num) < template_fraction)
            rows = np.flatnonzero(can_use)
            if len(rows):
                empirical = morphology[rng.integers(len(morphology), size=len(rows))]
                phi = rng.uniform(-np.pi, np.pi, size=(len(rows), 1, 1, 1))
                cos, sin = random(np.cos(phi)), random(np.sin(phi))
                x_ = lattice[None, None, None, :] - physical[rows, :, 0, None, None]
                y_ = lattice[None, None, :, None] - physical[rows, :, 1, None, None]
                xx = x_ * cos - y_ * sin
                yy = y_ * cos + x_ * sin
                half_width = (morphology.shape[-1] - 1) / 2
                grid = torch.stack((xx, yy), dim=-1) / half_width
                shape = (len(rows), NFRAMES, SCENE, SCENE)
                warped = F.grid_sample(empirical[:, None], grid.reshape(len(rows), NFRAMES * SCENE, SCENE, 2),
                                       mode="bilinear", align_corners=True, padding_mode="zeros").reshape(shape)
                comet[rows] = warped
        # Distinguish a one-frame bright contamination control from unknown background.
        streak = rng.random(num) < .22
        chosen_epoch = rng.integers(NFRAMES, size=num)
        spike = random((np.arange(NFRAMES)[None] == chosen_epoch[:, None]) & streak[:, None])
        spike *= random(rng.uniform(12., 30., (num, 1)))
        raw = raw + scale[..., None, None] * (
            comet * (truth * levels)[:, None, None, None] * profile[..., None, None]
            + torch.exp(-radius_squared(trajectory) / .7) * spike[..., None, None]
        )
        residual = (raw - raw.median(dim=1, keepdim=True).values) / scale[..., None, None]
        longitudes = trajectory[:, :, 0, None, None] + offset[None, None, None, :]
        latitudes = trajectory[:, :, 1, None, None] + offset[None, None, :, None]
        unit_grid = 2 * (torch.stack(torch.broadcast_tensors(longitudes, latitudes), dim=-1) + SCENE // 2) / (SCENE - 1) - 1
        aligned = F.grid_sample(
            residual.reshape(-1, 1, SCENE, SCENE), unit_grid.reshape(-1, CROP, CROP, 2),
            mode="bilinear", align_corners=True, padding_mode="zeros",
        ).reshape(num, 1, NFRAMES, CROP, CROP)
        yield aligned.clamp(-32, 32), truth, levels


def ranking_metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels, dtype=bool), np.asarray(scores)
    order = np.argsort(-scores, kind="stable")
    end_of_ties = np.r_[scores[order][1:] != scores[order][:-1], True]
    pos = labels.sum()
    neg = len(labels) - pos
    tp = labels[order].cumsum()[end_of_ties]
    fp = np.arange(1, len(labels) + 1)[end_of_ties] - tp
    tpr = tp / pos
    fpr = fp / neg
    precision = tp / (tp + fp)
    passed = scores >= threshold
    return {
        "auroc": float(((fpr - np.r_[0., fpr[:-1]]) * (tpr + np.r_[0., tpr[:-1]]) / 2).sum()),
        "average_precision": float(((tpr - np.r_[0., tpr[:-1]]) * precision).sum()),
        "recall": float(passed[labels].mean()), "background_accept_fraction": float(passed[~labels].mean()),
        "threshold": float(threshold),
    }


@torch.inference_mode()
def evaluate(model, unit, count, batch, seed, device, morphology=None):
    model.eval()
    columns = [[] for _ in range(4)]
    for aligned, truth, levels in batches([unit], count, batch, np.random.default_rng(seed), device,
                                           morphology=morphology, template_fraction=1.):
        for arr, spectrum in zip(columns, (truth, levels, model(aligned), physics_score(aligned))):
            arr.append(spectrum.cpu().numpy())
    return [np.concatenate(values) for values in columns]


def comparison(validation, test):
    labels, levels, model, physical = test
    val_labels = validation[0]
    results = {}
    for index, (name, scores) in enumerate((("model", model), ("physics", physical)), start=2):
        negatives = validation[index][~val_labels]
        threshold = np.nextafter(np.quantile(negatives, 1 - CUTOFF_FPR, method="higher"), np.float32(np.inf))
        result = ranking_metrics(labels, scores, threshold)
        result["validation_background_accept_fraction"] = float((negatives >= threshold).mean())
        result["recall_by_raw_mad_amplitude"] = {
            str(level): float((scores[labels & (levels == level)] >= threshold).mean()) for level in AMPLITUDES
        }
        results[name] = result
    return results


@torch.inference_mode()
def benchmark_intrinsic_scores(model, matched_unit, batch, device):
    """Timing on already aligned patches. This excludes registration and search."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 4))
    try:
        data = next(batches([matched_unit], batch, batch, np.random.default_rng(42), device))[0]
        cpu = Reranker()
        cpu.load_state_dict(model.state_dict())
        cpu.eval()
        functions = {"cpu": (cpu, data.cpu())}
        if device.type == "cuda":
            functions["cuda"] = (model, data)
        metrics = {}
        for hardware, (classifier, patches) in functions.items():
            for name, function in (("model", classifier), ("physics", physics_score)):
                for _ in range(5):
                    function(patches)
                if hardware == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                for _ in range(25):
                    function(patches)
                if hardware == "cuda":
                    torch.cuda.synchronize(device)
                metrics[f"{hardware}_{name}_milliseconds_per_batch"] = (time.perf_counter() - start) * 40
        return metrics
    finally:
        torch.set_num_threads(previous_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="Parent of instrument directories")
    source.add_argument("--manifest", type=Path, help="JSON list with id, camera, folder and optional UTC epoch start/stop")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", default="ccor1")
    parser.add_argument("--test", default="ccor2")
    parser.add_argument("--secondary-test", action="append", default=[])
    parser.add_argument("--morphology", type=Path, help="Optional comet-disjoint NASA PDS template bank")
    parser.add_argument("--morphology-training-fraction", type=float, default=.5,
                        help="Fraction of simulated train signals drawn from PDS. With zero, only evaluation uses the bank.")
    parser.add_argument("--allow-excluded-units", action="store_true",
                        help="Record and skip invalid training groups; held-out groups must always load")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=63021)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples", type=int, default=8192, help="Injected/background hypotheses per epoch")
    parser.add_argument("--evaluation-samples", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=64)
    options = parser.parse_args()
    if options.samples % 8 or options.evaluation_samples % 8 or min(options.samples, options.evaluation_samples) < 8:
        parser.error("train and evaluation sample counts must be positive and divisible by eight")
    if options.epochs < 1 or options.batch < 2 or not 0 <= options.morphology_training_fraction <= 1:
        parser.error("epochs must be positive, batch size at least two, and morphology fraction between zero and one")
    torch.manual_seed(options.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(options.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    specs = (json.loads(options.manifest.read_text(encoding="utf-8")) if options.manifest else
             [dict(id=camera, camera=camera, folder=str(options.root / camera)) for camera in INSTRUMENTS])
    units, excluded = [], {}
    required = {options.validation, options.test, *options.secondary_test}
    for spec in specs:
        try:
            units.append(read_unit(spec))
        except (OSError, ValueError) as error:
            if not options.allow_excluded_units or spec["id"] in required:
                raise
            excluded[spec["id"]] = str(error)
    train, validation, test = split_units(units, options.validation, options.test, options.secondary_test)
    options.out.mkdir(parents=True, exist_ok=True)
    model = Reranker().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    generator = np.random.default_rng(options.seed)
    templates = {}
    if options.morphology:
        with np.load(options.morphology, allow_pickle=False) as bank:
            for key in ("train", "validation", "test"):
                data = bank[key]
                if data.ndim != 3 or not len(data) or not np.isfinite(data).all() or data.shape[1:] != (23, 23):
                    raise ValueError(f"invalid morphology array: {key}")
                templates[key] = torch.from_numpy(data).to(device)
    timer = time.perf_counter()
    losses = []
    for epoch in range(options.epochs):
        model.train()
        loss_total = torch.zeros((), device=device)
        for aligned, truth, _ in batches(train, options.samples, options.batch, generator, device,
                                          morphology=templates.get("train"), template_fraction=options.morphology_training_fraction):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(aligned), truth.float())
            loss.backward()
            optimizer.step()
            loss_total += loss.detach() * len(truth)
        losses.append(float(loss_total / options.samples))
        print(json.dumps({"epoch": epoch + 1, "mean_train_loss": losses[-1]}), flush=True)
    elapsed = time.perf_counter() - timer
    validation_scores = evaluate(model, validation, options.evaluation_samples, options.batch, options.seed + 1, device,
                                 templates.get("validation"))
    test_scores = evaluate(model, test, options.evaluation_samples, options.batch, options.seed + 2, device,
                           templates.get("test"))
    results = {
        "production_allowed": False, "blind_search_evaluated": False,
        "positive_labels": "controlled PSF/morphology injections; independent comet reranking evaluated separately"
                           if templates else "controlled PSF injections; no real comet confirmations",
        "templates": {key: len(value) for key, value in templates.items()},
        "morphology_training_fraction": options.morphology_training_fraction if templates else 0.,
        "background_labels": "no injection on hypothesis, not independently labelled clear sky",
        "dataset": [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in unit.items()
                     if k not in ("cube", "centers")} for unit in units],
        "excluded_training_groups": excluded,
        "splits": {"train": [x["id"] for x in train], "validation": validation["id"], "test": test["id"]},
        "train_draws": options.epochs * options.samples, "validation_hypotheses": options.evaluation_samples,
        "test_hypotheses": options.evaluation_samples, "seed": options.seed, "batch_size": options.batch,
        "epoch_losses": losses, "training_seconds": elapsed, "device": str(device), "torch": torch.__version__,
        "comparison": comparison(validation_scores, test_scores),
        "secondaries": {},
    }
    if device.type == "cuda":
        results["gpu"] = torch.cuda.get_device_name(device)
        results["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        results["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    results["score_benchmark"] = benchmark_intrinsic_scores(model, test, options.batch, device)
    score_arrays = {"validation": np.column_stack(validation_scores), "test": np.column_stack(test_scores)}
    for index, name in enumerate(options.secondary_test, start=3):
        unit = next(unit for unit in units if unit["id"] == name)
        scores = evaluate(model, unit, options.evaluation_samples, options.batch, options.seed + index, device,
                          templates.get("test"))
        results["secondaries"][name] = comparison(validation_scores, scores)
        score_arrays[name] = np.column_stack(scores)
    torch.save(model.state_dict(), options.out / "weights.pt")
    np.savez_compressed(options.out / "scores.npz", **score_arrays)
    (options.out / "run.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: results[k] for k in ("comparison", "train_draws", "training_seconds")}), flush=True)


if __name__ == "__main__":
    main()
