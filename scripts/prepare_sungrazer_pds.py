"""Build empirical comet morphology stamps from NASA PDS in comet-disjoint years."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter, label


DATASET = "SOHO-C-LASCO-4-COMETIMAGES-V1.0"
MEMBER = re.compile(r"/data/(\d{4})/([\w-]+)/([^/]+)\.fit$")
MD5 = "cd823b49c6af0275a27b066d63c97f12"
PIXELS = 23
Y, X = np.ogrid[-PIXELS // 2 + 1:PIXELS // 2 + 1, -PIXELS // 2 + 1:PIXELS // 2 + 1]
RADIUS = np.hypot(X, Y)


def partition_year(year):
    return "train" if int(year) <= 2002 else "validation" if year == "2003" else "test"


def extract_template(frames):
    """Keep mainly connected central signal and reduce fluctuations in PDS cutouts."""
    normalized = []
    for _, _, data in frames:
        residual = data - np.median(data[RADIUS > 8])
        sign = gaussian_filter(residual, .75)
        sigma = 1.4826 * np.median(np.abs(residual[RADIUS > 8]))
        peak = sign[RADIUS < 3].max()
        if peak > max(0., sigma):
            normalized.append(sign / peak)
    if len(normalized) < 4:
        return None
    avg = np.median(normalized, axis=0)
    sigma = 1.4826 * np.median(np.abs(avg[RADIUS > 8]))
    components, _ = label((avg > max(2.5 * sigma, .06)) & (RADIUS < 11))
    center = np.unravel_index(np.where(RADIUS < 3, avg, -np.inf).argmax(), avg.shape)
    tag = components[center]
    if tag <= 0:
        return None
    taper = np.minimum((11 - RADIUS).clip(0, None) / 3, 1)
    clean = gaussian_filter(np.where(components == tag, avg, 0) * taper, .55)
    return (clean / clean.max()).astype(np.float32)


def prepare(archive, output):
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "md5").hexdigest()
    if digest != MD5:
        raise ValueError("bulk archive does not match the NASA PDS published checksum")
    groups = defaultdict(dict)
    exposure_partitions = defaultdict(set)
    seen = set()
    rejects = defaultdict(int)
    with tarfile.open(archive, "r|gz") as volume:
        for member in volume:
            match = MEMBER.search(member.name) if member.isfile() else None
            if match is None:
                continue
            year, object_id, file = match.groups()
            if member.size > 1_000_000:
                raise ValueError(f"oversize cutout in {file}")
            if file in seen:
                raise ValueError(f"duplicate cutout {file}")
            seen.add(file)
            with fits.open(io.BytesIO(volume.extractfile(member).read()), memmap=False) as hdu:
                header = hdu[0].header
                instrument = str(header.get("DETECTOR")).lower()
                band = header.get("FILTER")
                exposure = header.get("FILENAME")
                mid = header.get("MID_TIME")
                if instrument not in ("c2", "c3") or not band or not exposure or not isinstance(mid, (int, float)) or not np.isfinite(mid):
                    rejects["invalid_identity_or_instrument"] += 1
                    continue
                bounds = [header.get(key) for key in ("XMIN", "XMAX", "YMIN", "YMAX")]
                if any(not isinstance(value, int) for value in bounds) or bounds[1] - bounds[0] != 40 or bounds[3] - bounds[2] != 40:
                    rejects["padded_or_invalid_coverage"] += 1
                    continue
                data = np.array(hdu[0].data, dtype=np.float32)
            if data.shape != (41, 41) or not np.isfinite(data).all():
                rejects["invalid_cutout"] += 1
                continue
            start = (41 - PIXELS) // 2
            crop = data[start:start + PIXELS, start:start + PIXELS].copy()
            identity = (year, object_id, instrument, band)
            groups[identity][str(exposure)] = (mid, file, crop)
            exposure_partitions[instrument, str(exposure)].add(partition_year(year))
    output.mkdir(exist_ok=True, parents=True)
    arrays = defaultdict(list)
    index = defaultdict(list)
    for (year, object_id, instrument, band), raw in sorted(groups.items()):
        frames = []
        for exposure, record in raw.items():
            if len(exposure_partitions[instrument, exposure]) == 1:
                frames.append(record)
            else:
                rejects["shared_underlying_exposure"] += 1
        frames.sort(key=lambda item: item[0])
        partition = partition_year(year)
        for i in range(0, len(frames) - 3, 10):
            window = frames[i:i + 10]
            image = extract_template(window)
            if image is None:
                rejects["low_signal_or_no_connected_core"] += 1
                continue
            arrays[partition].append(image)
            index[partition].append({
                "year": year, "comet": object_id, "camera": instrument, "filter": band,
                "source_products": [file for _, file, _ in window],
            })
    ids = {key: {row["comet"] for row in value} for key, value in index.items()}
    if len(ids) != 3 or any(ids[a].intersection(ids[b]) for a in ids for b in ids if a != b):
        raise ValueError("unavailable or overlapping comet partitions")
    np.savez_compressed(output / "templates.npz", **{key: np.stack(value) for key, value in arrays.items()})
    stage = {
        "dataset": DATASET, "archive": PurePosixPath(archive.name).name, "archive_md5": digest,
        "source_cutouts": len(seen), "rejection_counts": dict(rejects),
        "partition_counts": {key: {"comets": len(ids[key]), "templates": len(rows)} for key, rows in index.items()},
        "templates": index,
    }
    (output / "manifest.json").write_text(json.dumps(stage, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in stage.items() if k != "templates"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.out)
