"""Human-review exports with original-grid WCS and machine-readable provenance."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from astropy.io import fits
from astropy.table import MaskedColumn, Table

if TYPE_CHECKING:
    from .agent import CandidateState
    from .pipeline import Result


def finite_json(value: Any) -> Any:
    if is_dataclass(value):
        return finite_json(asdict(value))
    if isinstance(value, dict):
        return {str(key): finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return finite_json(value.item())
    if isinstance(value, np.ndarray):
        return finite_json(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(finite_json(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def export_run(result: Result, output: Path, states: Sequence[CandidateState] = ()) -> Path:
    from .pipeline import Candidate
    if output.is_dir() and any(output.iterdir()):
        raise FileExistsError(f"Choose a new or empty report directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cutouts = output / "evidence"
    cutouts.mkdir()
    header = result.wcs.to_header(relax=True) if result.wcs is not None else fits.Header()
    image_names = ("science", "reference", "difference", "score", "variance")
    products = [fits.PrimaryHDU(np.asarray(result.science, dtype=np.float32), header=header)]
    for name in image_names[1:]:
        products.append(fits.ImageHDU(np.asarray(getattr(result, name), dtype=np.float32), header=header, name=name))
    fits.HDUList(products).writeto(output / "products.fits", overwrite=True)
    rows = []
    for number, candidate in enumerate(result.candidates, start=1):
        row = {"candidate_id": number, **finite_json(candidate)}
        rows.append(row)
        radius = 12
        evidence = result.evidence(candidate, radius)
        left = int(round(candidate.x))-radius
        top = int(round(candidate.y))-radius
        if result.wcs is not None:
            from copy import deepcopy

            cut_wcs = deepcopy(result.wcs)
            cut_wcs.wcs.crpix -= (left, top)
            if cut_wcs.sip is not None:
                from astropy.wcs import Sip
                sip = cut_wcs.sip
                cut_wcs.sip = Sip(sip.a, sip.b, sip.ap, sip.bp, sip.crpix - (left, top))
            sub_header = cut_wcs.to_header(relax=True)
        else:
            sub_header = fits.Header()
        sub_header["ORIGX"] = (left, "Cutout x origin, science pixels (0-based)")
        sub_header["ORIGY"] = (top, "Cutout y origin, science pixels (0-based)")
        images = [fits.PrimaryHDU()]
        for name, plane in evidence.items():
            if np.asarray(plane).ndim == 2:
                images.append(fits.ImageHDU(np.asarray(plane, dtype=np.float32), header=sub_header, name=name))
        if len(images) > 1:
            fits.HDUList(images).writeto(cutouts / f"{number:06}.fits", overwrite=True)
    names = ["candidate_id", *(item.name for item in fields(Candidate))]
    with (output / "candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    table = Table(masked=True)
    for name in names:
        values = [row[name] for row in rows]
        numeric = all(v is None or isinstance(v, (int, float)) for v in values)
        if numeric:
            table[name] = MaskedColumn([v if v is not None else 0 for v in values],
                                       mask=[v is None for v in values],
                                       dtype="int64" if name == "candidate_id" else "float64")
        else:
            table[name] = MaskedColumn([str(v) if v is not None else "" for v in values],
                                       mask=[v is None for v in values])
    for name in ("ra", "dec"):
        if name in table.columns:
            table[name].unit = "deg"
    table.write(output / "candidates.vot", format="votable", overwrite=True)
    write_json(output / "candidates.json", {"pixel_origin": 0, "coordinates": "ICRS where available",
                                           "metadata": result.metadata, "candidates": rows,
                                           "agent_states": list(states)})
    from astropy.coordinates import Angle
    import astropy.units as u

    def review_value(value: Any) -> str:
        return "" if value is None else str(value)

    tns = {}
    for row in rows:
        if row.get("ra") is None or row.get("dec") is None:
            continue
        ra = Angle(row["ra"], unit=u.deg).to_string(unit=u.hourangle, sep=":", pad=True, precision=3)
        dec = Angle(row["dec"], unit=u.deg).to_string(sep=":", alwayssign=True, pad=True, precision=2)
        date = review_value(result.metadata.get("observation_time")).replace("T", " ")
        tns[str(len(tns))] = {
            "ra": {"value": ra, "error": "", "units": "arcsec"},
            "dec": {"value": dec, "error": "", "units": "arcsec"},
            "reporting_groupid": "", "data_source_groupid": "", "reporter": "",
            "at_type": "", "discovery_datetime": date, "non_detection": {},
            "photometry": {"0": {"obsdate": date, "flux": review_value(row.get("mag")),
                                "flux_error": review_value(row.get("mag_err")), "flux_unitid": "",
                                "filterid": "", "instrumentid": "",
                                "exptime": review_value(result.metadata.get("exposure_seconds"))}},
            "internal_ids": {"candidate": str(row["candidate_id"])},
        }
    write_json(output / "tns_review_draft.json", {"at_report": tns})
    report = ["# AstroScout candidate review", "", f"Method **{result.metadata.get('method', 'unknown')}**",
              f"Candidates **{len(rows)}**", "", "Measurements come from the supplied FITS pair. "
              "Review astrometry, photometry and independent follow-up before making a discovery claim.", "",
              "| ID | x | y | RA (deg) | Dec (deg) | Fit SNR |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        values = [row.get(key) for key in ("candidate_id", "x", "y", "ra", "dec", "snr")]
        report.append("| " + " | ".join(
            str(v) if isinstance(v, int) else f"{v:.6g}" if isinstance(v, float) else "" for v in values
        ) + " |")
    report += ["", "The TNS draft contains fields requiring manual completion, including fixed-source",
               "confirmation, reporting group, instrument and filter IDs, and last non-detection."]
    if states:
        report += ["", "## Evidence actions", ""]
        for state in states:
            actions = ", ".join(f"{action.name} ({action.status})" for action in state.actions) or "none"
            report.append(f"- ({state.x:.2f}, {state.y:.2f}) {actions}. {state.recommendation}")
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return output
