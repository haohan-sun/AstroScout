"""Budgeted evidence selection for a previously detected source."""
from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Protocol

import numpy as np

if TYPE_CHECKING:
    from .pipeline import Candidate, Result

LOG = logging.getLogger(__name__)


@dataclass
class Action:
    name: str
    status: str
    cost: int
    evidence: dict[str, Any]


@dataclass
class CandidateState:
    x: float
    y: float
    snr: float
    uncertainty: float
    remaining_budget: int
    actions: list[Action] = field(default_factory=list)
    recommendation: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Tool:
    name: str
    cost: int
    utility: Callable[[CandidateState], float]
    execute: Callable[[Any, Any], dict[str, Any]]


class Planner(Protocol):
    """An external planner can choose among eligible tools without doing measurements."""

    def choose(self, state: CandidateState, eligible: tuple[Tool, ...]) -> str | None: ...


def _psf(result: Result, candidate: Candidate) -> dict[str, Any]:
    return {
        "flux": candidate.flux, "flux_error": candidate.flux_err,
        "reduced_chi2": candidate.psf_chi2, "position_error_px": candidate.position_error,
        "band_magnitude": candidate.mag, "magnitude_error": candidate.mag_err,
        "uses_detection_epoch": True,
    }


def _artifact(result: Result, candidate: Candidate) -> dict[str, Any]:
    cutout = result.evidence(candidate, radius=9)
    difference = np.asarray(cutout["difference"], dtype=float)
    finite = np.isfinite(difference)
    if not finite.any():
        raise ValueError("Candidate cutout contains no finite data")
    med = np.nanmedian(difference)
    positive = float(np.nanmax(difference) - med)
    negative = float(med - np.nanmin(difference))
    return {
        "finite_fraction": float(finite.mean()),
        "negative_to_positive_peak": negative / positive if positive > 0 else None,
        "possible_dipole": bool(negative > 0.7 * positive),
    }


def _alternate(result: Result, candidate: Candidate) -> dict[str, Any]:
    from .pipeline import run_pipeline
    from pathlib import Path

    science = result.metadata.get("science_path")
    reference = result.metadata.get("reference_path")
    if not science or not reference:
        raise ValueError("Original FITS paths are unavailable")
    method = "psf" if result.metadata.get("method") == "zogy" else "zogy"
    alternate = run_pipeline(Path(science), Path(reference), method=method, threshold=4.5)
    return _alternate_evidence(alternate, candidate, method)


def _alternate_evidence(alternate: Result, candidate: Candidate, method: str) -> dict[str, Any]:
    near = [item for item in alternate.candidates if math.hypot(item.x-candidate.x, item.y-candidate.y) <= 2]
    match = min(near, key=lambda item: math.hypot(item.x-candidate.x, item.y-candidate.y), default=None)
    return {"method": method, "recovered": match is not None,
            "snr": match.snr if match else None, "independent_observation": False}


def _history(result: Result, candidate: Candidate) -> dict[str, Any]:
    cut = result.evidence(candidate, radius=7)
    planes = {}
    for name in ("science", "reference"):
        image = np.asarray(cut[name], dtype=float)
        iy, ix = np.array(image.shape) // 2
        yy, xx = np.indices(image.shape)
        radius = np.hypot(yy-iy, xx-ix)
        local = image[(radius >= 4) & np.isfinite(image)]
        aperture = image[radius <= 2]
        if len(local) < 5 or not np.isfinite(aperture).all():
            continue
        bg = np.median(local)
        rms = 1.4826 * np.median(np.abs(local-bg))
        planes[name] = {"background": float(bg), "aperture_flux": float(np.sum(aperture-bg)),
                        "local_pixel_rms": float(rms)}
    return {"planes": planes, "kind": "local aperture diagnostics", "independent_observation": False}


def builtin_tools() -> tuple[Tool, ...]:
    return (
        Tool("inspect_psf", 1, lambda state: 0.65, _psf),
        Tool("check_artifact", 1, lambda state: 0.8, _artifact),
        Tool("compare_reference", 1, lambda state: 0.4, _history),
        Tool("alternate_subtraction", 3, lambda state: 2.8 * state.uncertainty, _alternate),
    )


def analyze_candidate(
    result: Result, candidate: Candidate, strategy: str = "adaptive", budget: int = 6,
    *, tools: tuple[Tool, ...] | None = None, seed: int = 42, planner: Planner | None = None,
) -> CandidateState:
    if strategy not in {"none", "fixed", "random", "adaptive"}:
        raise ValueError(f"Unknown evidence strategy {strategy!r}")
    if budget < 0:
        raise ValueError("A tool budget cannot be negative")
    snr = float(candidate.snr)
    significance = float(getattr(candidate, "significance", snr))
    strength = max(0.0, significance) if math.isfinite(significance) else 0.0
    state = CandidateState(float(candidate.x), float(candidate.y), snr, 1 / (1 + strength / 5), budget)
    state.evidence["initial_significance"] = significance
    state.evidence["uncertainty_kind"] = "heuristic review priority"
    pending = {tool.name: tool for tool in (builtin_tools() if tools is None else tools)}
    rng = random.Random(seed)
    while strategy != "none":
        eligible = tuple(tool for tool in pending.values() if 0 < tool.cost <= state.remaining_budget)
        if not eligible:
            break
        if planner is not None and strategy == "adaptive":
            choice = planner.choose(state, eligible)
            if choice is None:
                break
            tool = next((item for item in eligible if item.name == choice), None)
            if tool is None:
                raise ValueError(f"External planner selected ineligible tool {choice!r}")
        elif strategy == "random":
            tool = rng.choice(eligible)
        elif strategy == "adaptive":
            if len(state.actions) >= 2 and state.uncertainty < 0.18 and not any(t.name == "followup_exposure" for t in eligible):
                break
            tool = max(eligible, key=lambda item: item.utility(state) / item.cost)
        else:
            tool = eligible[0]
        pending.pop(tool.name)
        state.remaining_budget -= tool.cost
        try:
            evidence = tool.execute(result, candidate)
        except Exception as exc:
            LOG.warning("Evidence tool %s failed: %s", tool.name, exc)
            state.actions.append(Action(tool.name, "error", tool.cost, {"error": str(exc)}))
            continue
        state.actions.append(Action(tool.name, "ok", tool.cost, evidence))
        if tool.name == "check_artifact" and evidence.get("possible_dipole"):
            state.uncertainty += 0.25
        if tool.name == "alternate_subtraction":
            state.uncertainty += -0.12 if evidence.get("recovered") else 0.2
        if tool.name == "followup_exposure" and evidence.get("recovered"):
            state.uncertainty -= 0.15
        if tool.name == "inspect_psf":
            chi2 = evidence.get("reduced_chi2")
            if chi2 is not None and math.isfinite(chi2):
                state.uncertainty += 0.15 if chi2 > 4 else -0.05
        state.uncertainty = float(np.clip(state.uncertainty, 0, 1))
    state.recommendation = (
        "Review image artifacts and obtain an independent same-filter exposure."
        if state.uncertainty >= 0.35 else
        "Review the evidence and obtain independent astrometric and photometric confirmation."
    )
    return state
