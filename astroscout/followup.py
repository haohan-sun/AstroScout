"""Independent-exposure evidence for stationary transient candidates."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np

from .agent import Tool
from .pipeline import Result, run_pipeline


def compare_epoch(primary: Result, followup: Result, candidate: Any, radius_arcsec: float = 3.) -> dict[str, Any]:
    """Match in celestial coordinates, not detector pixels. A shared template is not independent noise."""
    if not np.isfinite(radius_arcsec) or radius_arcsec <= 0:
        raise ValueError("Positive finite match radius required")
    a, b = primary.metadata, followup.metadata
    p1, p2 = a.get("science_path"), b.get("science_path")
    if not p1 or not p2 or Path(p1).resolve() == Path(p2).resolve():
        raise ValueError("Follow-up requires distinct science FITS files")
    t1, t2 = a.get("observation_mjd"), b.get("observation_mjd")
    if not isinstance(t1, (int, float)) or not isinstance(t2, (int, float)) or not np.isfinite([t1,t2]).all() or t2 <= t1:
        raise ValueError("Follow-up requires a verified later observation MJD")
    f1, f2 = (str(m.get("filter") or "").strip().casefold() for m in (a,b))
    if not f1 or f1 != f2:
        raise ValueError("Follow-up requires verified matching science passbands")
    if candidate.ra is None or candidate.dec is None or followup.wcs is None:
        raise ValueError("Celestial coordinates required")
    target = SkyCoord(candidate.ra*u.deg, candidate.dec*u.deg)
    x, y = followup.wcs.world_to_pixel(target)
    x, y = float(x), float(y)
    if not np.isfinite([x,y]).all():
        raise ValueError("Target cannot be projected onto follow-up")
    ix, iy = round(x), round(y)
    h,w = followup.mask.shape
    inside = bool(0 <= ix < w and 0 <= iy < h)
    covered = bool(inside and not followup.mask[iy,ix])
    coverage_reason = "usable" if covered else "masked" if inside else "outside_footprint" 
    valid = [c for c in followup.candidates if c.ra is not None and c.dec is not None]
    nearest = None
    if covered and valid:
        coords = SkyCoord([c.ra for c in valid]*u.deg,[c.dec for c in valid]*u.deg)
        separation = target.separation(coords).arcsec
        j = int(np.argmin(separation))
        if separation[j] <= radius_arcsec:
            nearest = (valid[j], float(separation[j]))
    hit = nearest[0] if nearest else None
    return {"covered": covered, "coverage_reason": coverage_reason, "recovered": hit is not None,
            "independent_science_exposure": True,
            "shared_reference": a.get("reference_path") == b.get("reference_path"),
            "observation_mjd": t2, "elapsed_days": t2-t1, "filter": f2,
            "science_path": p2, "separation_arcsec": nearest[1] if nearest else None,
            "snr": hit.snr if hit else None, "difference_mag": hit.mag if hit else None,
            "local_score": float(followup.score[iy,ix]) if covered and np.isfinite(followup.score[iy,ix]) else None,
            "candidate_list_truncated": bool(b.get("candidates_truncated")),
            "interpretation": "Positional repeat detection, not source classification" if hit else
                "No matching detection in usable pixels; fading and sensitivity must be considered" if covered else
                "No usable measurement at this position; no conclusion about source existence"}


def followup_tool(primary: Result, path: Path, reference: Path, threshold: float = 5.) -> Tool:
    cached: Result | None = None
    def execute(_: Any, candidate: Any) -> dict[str, Any]:
        nonlocal cached
        if cached is None:
            cached = run_pipeline(path, reference, method=str(primary.metadata.get("method", "zogy")), threshold=threshold)
        return compare_epoch(primary, cached, candidate)
    return Tool("followup_exposure", 3, lambda state: 2.0 + state.uncertainty, execute)
