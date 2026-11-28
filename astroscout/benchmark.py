"""Reproducible full-quadrant tests with separate observed and injection truth."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree

from .agent import analyze_candidate, builtin_tools
from .pipeline import PreparedPair, prepare_pair, run_prepared
from .simulation import GaussianPSF, InjectionTruth, inject_at_snr, pixel_psf
from .reports import write_json

METHODS = ("threshold", "psf", "zogy")


def _coord(items: list[Any]) -> np.ndarray:
    return np.array([(item.x, item.y) for item in items], dtype=float).reshape(-1, 2)


def _scores(items: list[Any]) -> np.ndarray:
    return np.array([item.significance if hasattr(item, "significance") else item.score
                     for item in items], dtype=float)


def match_catalog(truth: list[Any], detections: list[Any], radius: float = 2.0) -> dict[str, Any]:
    """Match highest-scoring detections first, with at most one match per injection."""
    truth_xy, detection_xy = _coord(truth), _coord(detections)
    scores = _scores(detections)
    order = np.argsort(-scores, kind="stable")
    used: set[int] = set()
    matched: list[tuple[int, int, float]] = []
    flags: list[int] = []
    for index in order:
        distances = np.linalg.norm(truth_xy-detection_xy[index], axis=1)
        nearby = sorted(np.flatnonzero(distances <= radius), key=distances.__getitem__)
        target = next((int(item) for item in nearby if item not in used), None)
        flags.append(int(target is not None))
        if target is not None:
            used.add(target)
            matched.append((target, int(index), float(distances[target])))
    tp = np.cumsum(flags)
    recall = tp / max(len(truth), 1)
    precision = tp / np.arange(1, len(tp)+1)
    keep = np.r_[np.diff(scores[order]) != 0, True] if len(order) else np.array([], dtype=bool)
    ap = float(np.sum(np.diff(np.r_[0, recall[keep]]) * precision[keep]))
    return {"matched": matched, "labels": flags, "thresholds": list(scores[order][keep]),
            "precision_curve": list(precision[keep]), "recall_curve": list(recall[keep]), "ap": ap}


def _observed(result: Any, known: list[dict[str, Any]], radius_arcsec: float) -> list[dict[str, Any]]:
    catalog = [(index, item) for index, item in enumerate(result.candidates) if item.ra is not None and item.dec is not None]
    if catalog:
        coords = SkyCoord([item.ra for _, item in catalog] * u.deg, [item.dec for _, item in catalog] * u.deg)
    matches = []
    for source in known:
        matched = {"truth": source, "recovered": False}
        if catalog:
            target = SkyCoord(source["ra"] * u.deg, source["dec"] * u.deg)
            sep = target.separation(coords).arcsec
            nearest = int(np.argmin(sep))
            matched["nearest_arcsec"] = float(sep[nearest])
            if sep[nearest] <= radius_arcsec:
                index, candidate = catalog[nearest]
                matched.update(recovered=True, candidate=asdict(candidate), candidate_index=index)
        matches.append(matched)
    return matches


def _plot_summary(output: Path, summaries: dict[str, Any], real_result: Any, known: list[dict[str, Any]]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 8), layout="constrained")
    FigureCanvasAgg(figure)
    pr, snr, mag, false, compute, _ = figure.subplots(2, 3).flat
    for method, stats in summaries.items():
        pr.step(stats["recall_curve"], stats["precision_curve"], where="post", label=method)
        bins = stats["snr_bins"]
        snr.plot([b["snr"] for b in bins], [b["recall"] for b in bins], "o-", label=method)
        mag.plot([b["magnitude"] for b in stats["magnitude_bins"]],
                 [b["recall"] for b in stats["magnitude_bins"]], "o-")
        if stats["area_sqdeg"]:
            false.step(stats["unmatched_per_sqdeg_curve"], stats["recall_curve"], where="post")
        compute.scatter(stats["seconds"], stats["recall"], label=method)
    pr.set(xlabel="Recall", ylabel="Precision (injection protocol)", title="Precision–recall")
    snr.set(xlabel="Injected SNR", ylabel="Recall", title="Injection recovery")
    mag.set(xlabel="Injected magnitude", ylabel="Completeness", title="Magnitude recovery")
    mag.invert_xaxis()
    false.set(xlabel="Unmatched candidates / deg²", ylabel="Recall", title="Unmatched rate")
    compute.set(xlabel="Detection seconds (registration excluded)", ylabel="Recall", title="Compute and recovery")
    if summaries:
        pr.legend()
        snr.legend()
    figure.axes[-1].axis("off")
    figure.savefig(output / "benchmark.png", dpi=125)

    if known and real_result.wcs is not None:
        source = known[0]
        x, y = real_result.wcs.world_to_pixel(SkyCoord(source["ra"]*u.deg, source["dec"]*u.deg))
        if not np.isfinite([x, y]).all():
            return
        ix, iy = int(round(float(x))), int(round(float(y)))
        if not (0 <= ix < real_result.science.shape[1] and 0 <= iy < real_result.science.shape[0]):
            return
        region = np.s_[max(iy-17, 0):iy+18, max(ix-17, 0):ix+18]
        fig = Figure(figsize=(10, 3.5), layout="constrained")
        FigureCanvasAgg(fig)
        for axis, name in zip(fig.subplots(1, 3), ("science", "reference", "difference"), strict=True):
            pixels = getattr(real_result, name)[region]
            low, high = np.nanpercentile(pixels, [5, 99])
            axis.imshow(pixels, origin="lower", cmap="gray", vmin=low, vmax=high)
            axis.plot(x-max(ix-17, 0), y-max(iy-17, 0), marker="+", color="#b694ef")
            axis.set_title(name.capitalize())
        fig.suptitle(f"{source.get('name', 'Known source')} · catalog position")
        fig.savefig(output / "observed_case.png", dpi=150)


def _bins(truth: list[Any], matched_indices: set[int]) -> tuple[list[Any], list[Any]]:
    levels = sorted({float(item.snr) for item in truth})
    snr_bins = []
    for level in levels:
        indices = [index for index, item in enumerate(truth) if float(item.snr) == level]
        snr_bins.append({"snr": level, "count": len(indices),
                         "recall": sum(i in matched_indices for i in indices) / len(indices)})
    mags = [float(item.mag) for item in truth if item.mag is not None]
    mag_bins = []
    if mags:
        edges = np.arange(math.floor(min(mags)), math.floor(max(mags))+2, 1)
        for low, high in zip(edges[:-1], edges[1:], strict=True):
            indices = [index for index, item in enumerate(truth)
                       if item.mag is not None and low <= item.mag < high]
            if indices:
                mag_bins.append({"magnitude": (low+high)/2, "count": len(indices),
                                 "recall": sum(i in matched_indices for i in indices) / len(indices)})
    return snr_bins, mag_bins


def _injected_metrics(
    truth: list[Any], candidates: list[Any], control: list[Any], seconds: float,
    area: float | None, operating_score: float,
) -> dict[str, Any]:
    if control and candidates:
        distance, _ = cKDTree(_coord(control)).query(_coord(candidates))
        # Keep every proposal near a truth location even if it also appeared in the original frame.
        truth_distance, _ = cKDTree(_coord(truth)).query(_coord(candidates))
        candidates = [item for item, d, t in zip(candidates, distance, truth_distance, strict=True) if d > 2 or t <= 2]
    pr = match_catalog(truth, candidates)
    tested = [item for score, item in zip(_scores(candidates), candidates, strict=True) if score >= operating_score]
    measures = match_catalog(truth, tested)
    matches = measures["matched"]
    tp = len(matches)
    precision = tp/max(len(tested), 1)
    recall = tp/len(truth)
    snr_bins, mag_bins = _bins(truth, {i for i, _, _ in matches})
    mag_errors = [abs(truth[i].mag-tested[j].mag) for i, j, _ in matches
                  if truth[i].mag is not None and getattr(tested[j], "mag", None) is not None]
    no_matches = [int(round(r * len(truth) * (1/p-1))) if p else int(np.count_nonzero(_scores(candidates) >= t))
                  for r, p, t in zip(pr["recall_curve"], pr["precision_curve"], pr["thresholds"], strict=True)]
    return {**pr, "seconds": seconds, "truth": len(truth), "proposals": len(tested), "matches": tp,
            "precision": precision, "recall": recall, "f1": 2*precision*recall/(precision+recall) if tp else 0,
            "operating_score": operating_score, "unmatched": len(tested)-tp, "area_sqdeg": area,
            "unmatched_per_sqdeg_curve": [item/area for item in no_matches] if area else [],
            "median_localization_error_px": float(np.median([d for _, _, d in matches])) if matches else None,
            "median_magnitude_error": float(np.median(mag_errors)) if mag_errors else None,
            "recovered_injection_indices": [i for i, _, _ in matches],
            "snr_bins": snr_bins, "magnitude_bins": mag_bins}


def make_injections(
    pair: PreparedPair, count: int, seed: int, excluded_centers: np.ndarray,
) -> tuple[PreparedPair, list[InjectionTruth]]:
    rng = np.random.default_rng(seed)
    height, width = pair.science.shape
    fwhm = pair.science_sigma * 2.354820045
    gain = pair.metadata.get("gain")
    if not isinstance(gain, (int, float)) or not np.isfinite(gain) or gain <= 0:
        raise ValueError("Injection benchmark requires a documented FITS gain in electrons per ADU")
    psf = GaussianPSF(fwhm)
    margin = max(16, int(np.ceil(5 * pair.science_sigma)) + 3)
    if min(height, width) <= 2 * margin:
        raise ValueError("Image too small for the PSF and injection margin")
    zp = pair.metadata.get("zeropoint")
    image = pair.science.copy()
    science_var = pair.science_variance.copy()
    truth: list[InjectionTruth] = []
    levels = (3., 4., 5., 6., 8., 12., 20.)
    excluded_tree = cKDTree(excluded_centers) if len(excluded_centers) else None
    for attempt in range(count * 100):
        x = float(rng.uniform(margin, width-margin))
        y = float(rng.uniform(margin, height-margin))
        if excluded_tree is not None and excluded_tree.query((x, y))[0] <= 4:
            continue
        stamp = pixel_psf(x, y, psf)
        radius = stamp.rows.stop - stamp.rows.start
        if any(math.hypot(item.x-x, item.y-y) < radius for item in truth):
            continue
        region = stamp.rows, stamp.columns
        if pair.mask[region].any():
            continue
        total_var = science_var[region] + pair.reference_variance[region]
        origin_x, origin_y = stamp.columns.start, stamp.rows.start
        simulation = inject_at_snr(
            image[region], total_var, x=x-origin_x, y=y-origin_y, psf=psf,
            snr=levels[len(truth) % len(levels)], gain=float(gain), rng=rng,
            zeropoint=float(zp) if isinstance(zp, (int, float)) else None,
        )
        image[region] = simulation.image
        science_var[region] += simulation.variance-total_var
        truth.append(replace(simulation.truth, x=x, y=y))
        if len(truth) == count:
            return replace(pair, science=image, science_variance=science_var), truth
    raise ValueError(f"Only {len(truth)} valid separated injection sites found")


def run_benchmark(
    science: Path, reference: Path, output: Path, *, known: list[dict[str, Any]] | None = None,
    samples: int = 70, seed: int = 31, threshold: float = 5.0, checkpoints: tuple[Path, ...] = (),
) -> dict[str, Any]:
    if samples < 1 or threshold < 3:
        raise ValueError("Require at least one injection and an operating significance of at least 3")
    output.mkdir(parents=True, exist_ok=True)
    known = known or []
    start = time.perf_counter()
    pair = prepare_pair(science, reference)
    preparation = time.perf_counter() - start
    observed, injected, results = {}, {}, {}
    for method in METHODS:
        print(f"Running observed {method}", flush=True)
        start = time.perf_counter()
        real = run_prepared(pair, method, threshold=3)
        elapsed = time.perf_counter()-start
        results[method] = real
        real_operating = replace(real, candidates=[item for item in real.candidates if item.significance >= threshold])
        observed[method] = {"seconds": elapsed, "candidate_count": len(real_operating.candidates),
                            "known_sources": _observed(real_operating, known, 3), "detection": real.metadata}
    excluded = np.concatenate([_coord(item.candidates) for item in results.values()])
    common_mask = np.logical_or.reduce([pair.mask, *(item.mask for item in results.values())])
    synthetic_pair, truth = make_injections(replace(pair, mask=common_mask), samples, seed, excluded)
    synthetic_pair = replace(synthetic_pair, mask=pair.mask)
    write_json(output / "injection_truth.json", truth)
    for method, real in results.items():
        print(f"Running injected {method}", flush=True)
        start = time.perf_counter()
        proposed = run_prepared(synthetic_pair, method, threshold=3)
        elapsed = time.perf_counter()-start
        injected[method] = _injected_metrics(truth, proposed.candidates, real.candidates, elapsed,
                                             real.metadata.get("searchable_area_deg2"), threshold)
        injected[method]["detection"] = proposed.metadata

    if checkpoints:
        from .learning import infer_full
        import torch
        baseline = results["threshold"]
        altered = run_prepared(synthetic_pair, "threshold", threshold=threshold)
        for checkpoint in checkpoints:
            name = checkpoint.parent.name or checkpoint.stem
            print(f"Evaluating {name}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            control = infer_full(baseline, checkpoint, threshold=0.20)
            start = time.perf_counter()
            predicted = infer_full(altered, checkpoint, threshold=0.20)
            elapsed = time.perf_counter()-start
            injected[name] = _injected_metrics(truth, predicted, control, elapsed, baseline.metadata.get("searchable_area_deg2"), 0.5)
            injected[name]["cuda_peak_mib_in_process"] = (
                torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else None)
            if baseline.wcs is not None:
                rows = []
                for source in known:
                    x, y = baseline.wcs.world_to_pixel(SkyCoord(source["ra"]*u.deg, source["dec"]*u.deg))
                    positions = _coord(control)
                    distance = np.hypot(positions[:, 0]-x, positions[:, 1]-y)
                    scores = _scores(control)
                    nearby = np.flatnonzero((distance <= 3) & (scores >= 0.5))
                    rows.append({"truth": source, "recovered": bool(len(nearby)),
                                 "nearest_px": float(min(distance[nearby])) if len(nearby) else None})
                observed[name] = {"candidate_count": int(np.count_nonzero(_scores(control) >= 0.5)),
                                  "known_sources": rows}

    zogy = replace(results["zogy"], candidates=[item for item in results["zogy"].candidates
                                                 if item.significance >= threshold])
    agent = _agent_comparison(zogy, results["psf"], observed["zogy"]["known_sources"])
    summary = {"observed": observed, "injected": injected, "agent_observed": agent,
               "registration_seconds": preparation, "shape": list(pair.science.shape), "seed": seed,
               "truth_scope": "Catalog coordinates are a positive-only check. Injection metrics condition on "
                              "control-image filtering, minimum proposal score and candidate caps. Injection sites "
                              "exclude recorded control peaks, and the metrics do not measure real-survey precision.",
               "registration": pair.metadata}
    write_json(output / "benchmark.json", summary)
    _plot_summary(output, injected, zogy, known)
    return summary


def _agent_comparison(result: Any, alternate: Any, observed: list[dict[str, Any]]) -> dict[str, Any]:
    from .agent import _alternate_evidence

    evaluated = [result.candidates[item["candidate_index"]] for item in observed if item.get("recovered")
                 and item.get("candidate_index", -1) < len(result.candidates)]
    ids = {id(item) for item in evaluated}
    evaluated += [item for item in result.candidates[:10] if id(item) not in ids]
    tools = tuple(replace(tool, execute=lambda _, candidate: _alternate_evidence(alternate, candidate, "psf"))
                  if tool.name == "alternate_subtraction" else tool for tool in builtin_tools())
    summary = {}
    for strategy in ("none", "fixed", "random", "adaptive"):
        states = [analyze_candidate(result, item, strategy, 6, tools=tools) for item in evaluated]
        summary[strategy] = {"states": states, "sample_size": len(states),
                             "mean_tool_calls": sum(len(item.actions) for item in states)/len(states) if states else None,
                             "cost_units": sum(6-item.remaining_budget for item in states),
                             "positive_controls_reviewed": len(ids)}
    return summary


def load_truth(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as stream:
        value = json.load(stream)
    return value if isinstance(value, list) else value["known"]
