"""External known-positive track reranking on NRL's published LASCO practice sets.

Display GIFs are quantized processed products. Ranks are within the same movie
and compare an annotated trajectory with translated control trajectories.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import warnings
import zipfile

from astropy.io import fits
import numpy as np
from PIL import Image
import torch

from scripts.train_sungrazer import CROP, NFRAMES, Reranker, physics_score


DATE_FORMAT = "%Y/%m/%d %H:%M:%S"
LABEL = re.compile(r"^(\d+/\d+/\d+ \d+:\d+:\d+)\s+(\d+)\s+(\d+)\s+\(\d+\)\s*(\[c2\])?$")
CONTROL_DISTANCE = (28, 42, 65, 84)


def read_archive(path):
    with zipfile.ZipFile(path) as archive:
        labels = [n for n in archive.namelist() if n.endswith("_positions.txt")]
        if len(labels) != 1:
            raise ValueError("archive must contain exactly one official position table")
        gifs = {}
        for name in archive.namelist():
            match = re.search(r"_(\d{6}_\d{4})\.gif$", name)
            if match is None:
                continue
            minute = match.group(1)
            if minute in gifs:
                raise ValueError(f"ambiguous official image minute: {minute}")
            gifs[minute] = name
        groups = defaultdict(list)
        for line in archive.read(labels[0]).decode().splitlines():
            match = LABEL.match(line.strip())
            if match is None:
                continue
            stamp, x, y, c2 = match.groups()
            epoch = datetime.strptime(stamp, DATE_FORMAT)
            minute = epoch.strftime("%y%m%d_%H%M")
            filename = gifs.pop(minute, None)
            if filename is None:
                raise ValueError(f"official label without a unique matching GIF: {stamp}")
            with Image.open(io.BytesIO(archive.read(filename))) as img:
                gif = np.asarray(img.convert("L"), dtype=np.float32)
            if gif.shape != (1024, 1024) or not (0 <= int(y) < 1024 and 0 <= int(x) < 1024):
                raise ValueError("official label or image is outside the supported geometry")
            groups["c2" if c2 else "c3"].append((epoch, int(y), int(x), gif))
        if gifs:
            raise ValueError(f"display GIFs without matching official labels: {sorted(gifs)}")
        return groups


def read_native(manifest):
    root = manifest.parent.resolve()
    groups = defaultdict(list)
    with manifest.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["fits_state"] != "verified_exposure" or not row["pixel_transform"].startswith("rot90="):
                continue
            path = (root / row["fits_file"]).resolve()
            if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != row["fits_sha256"]:
                raise ValueError("registered FITS manifest differs from local provenance")
            stamp = datetime.strptime(row["date"] + " " + row["time"], DATE_FORMAT)
            with fits.open(path, memmap=False) as hdus:
                exptime = float(hdus[0].header["EXPTIME"])
                if not np.isfinite(exptime) or exptime <= 0:
                    raise ValueError(f"invalid exposure: {path.name}")
                pixels = np.asarray(hdus[0].data, dtype=np.float32) / exptime
            groups[row["comet"], row["camera"]].append(
                (stamp, int(row["y_fits0"]), int(row["x_fits0"]), pixels)
            )
    return groups


@torch.inference_mode()
def rank_windows(model, rows, device, noise_floor=1.):
    rows.sort(key=lambda r: r[0])
    time0, y, x, frames = map(np.asarray, zip(*rows))
    results = []
    if len(rows) < NFRAMES:
        return results
    direction = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    theta = np.column_stack((np.cos(direction), np.sin(direction)))
    offsets = np.vstack(([[0, 0]], np.concatenate([np.round(theta * d).astype(int) for d in CONTROL_DISTANCE])))
    patch = np.arange(CROP) - CROP // 2
    # Disjoint windows; any leftover frames remain visible in the raw inventory.
    for start in range(0, len(rows) - (NFRAMES - 1), NFRAMES):
        indexes = slice(start, start + NFRAMES)
        movie = frames[indexes]
        ypos = y[indexes][None, :] + offsets[:, 0, None]
        xpos = x[indexes][None, :] + offsets[:, 1, None]
        margin = CROP // 2
        valid = ((ypos >= margin) & (xpos >= margin) & (ypos < 1024 - margin) & (xpos < 1024 - margin)).all(axis=1)
        if not valid[0]:
            continue
        iy = ypos[valid, :, None, None] + patch[None, None, :, None]
        ix = xpos[valid, :, None, None] + patch[None, None, None, :]
        source = movie[np.arange(NFRAMES)[None, :, None, None], iy, ix]
        # Background computed in detector coordinates before shifting.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "All-NaN slice encountered")
            residual = source - np.nanmedian(movie, axis=0)[iy, ix]
        flat = residual.reshape(*residual.shape[:2], -1)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "All-NaN slice encountered")
            noise = 1.4826 * np.nanmedian(np.abs(flat - np.nanmedian(flat, axis=-1)[..., None]), axis=-1)
        acceptable = ((np.isfinite(residual) & (source != 0)).mean(axis=(-1, -2)) > .85).all(axis=1)
        if not acceptable[0] or acceptable.sum() < 13:
            continue
        normalized = np.nan_to_num((residual / np.maximum(noise, noise_floor)[..., None, None])[acceptable])
        data = torch.from_numpy(normalized[:, None]).to(device).clamp(-32, 32)
        entry = {"first_utc": time0[start].isoformat(), "controls": int(acceptable.sum() - 1)}
        for name, score in (("model", model(data)), ("physics", physics_score(data))):
            score = score.cpu().numpy()
            entry[name] = {
                "annotated_track_score": float(score[0]),
                "better_controls": int((score[1:] > score[0]).sum()),
                "tied_controls": int((score[1:] == score[0]).sum()),
            }
        results.append(entry)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--practice", type=Path)
    source.add_argument("--native", type=Path, help="Exposure-verified, pixel-registered FITS manifest")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    options = parser.parse_args()
    model = Reranker().to(options.device)
    model.load_state_dict(torch.load(options.weights, map_location=options.device, weights_only=True))
    model.eval()
    results = []
    if options.native:
        for (comet, camera), rows in read_native(options.native).items():
            results.append({
                "comet": comet, "camera": camera, "annotated_images": len(rows),
                "score_basis": "native exposure-normalized FITS matched by date, time and detector",
                "scores": rank_windows(model, rows, options.device, noise_floor=1e-4),
            })
    else:
        for path in sorted(options.practice.glob("soho*.zip")):
            for camera, rows in read_archive(path).items():
                results.append({
                    "comet": path.stem, "camera": camera, "annotated_images": len(rows),
                    "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "archive_url": f"https://sungrazer.nrl.navy.mil/sites/sungrazer/files/images/sets/{path.name}",
                    "scores": rank_windows(model, rows, options.device),
                })
    if not results:
        raise ValueError("no official practice archives are available")
    output = {
        "evaluation": "known-location translated-hypothesis ranking on " + ("native FITS" if options.native else "display GIFs"),
        "blind_detection_evaluated": False, "calibration_applied": False,
        "negative_controls": "translated paths; no independent labels at control coordinates",
        "by_comet_and_instrument": results,
    }
    options.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
