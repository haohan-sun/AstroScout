"""Optional remote catalog tools. Network and authentication failures propagate."""
from __future__ import annotations

import csv
import io
import math
from typing import Any

import requests

from .agent import Tool


def gaia_cone(ra: float, dec: float, radius_arcsec: float = 3.0, timeout: float = 15) -> list[dict[str, str]]:
    if not all(math.isfinite(v) for v in (ra, dec, radius_arcsec)):
        raise ValueError("Catalog coordinates and radius must be finite")
    if not 0 <= ra < 360 or not -90 <= dec <= 90 or not 0 < radius_arcsec <= 60:
        raise ValueError("Invalid ICRS coordinate or cone radius")
    point = f"POINT('ICRS', {ra:.9f}, {dec:.9f})"
    source = "POINT('ICRS', ra, dec)"
    query = f"""SELECT TOP 30 source_id, ra, dec, ref_epoch, pmra, pmdec, phot_g_mean_mag,
    phot_variable_flag, DISTANCE({source}, {point}) AS distance_deg
    FROM gaiadr3.gaia_source WHERE 1=CONTAINS({source},
    CIRCLE('ICRS', {ra:.9f}, {dec:.9f}, {radius_arcsec/3600:.10f}))
    ORDER BY distance_deg"""
    response = requests.get("https://gea.esac.esa.int/tap-server/tap/sync",
                            params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query},
                            timeout=timeout)
    response.raise_for_status()
    rows = csv.DictReader(io.StringIO(response.text))
    if rows.fieldnames is None or "source_id" not in rows.fieldnames:
        raise ValueError("Gaia TAP response has no source table")
    return list(rows)


def gaia_tool() -> Tool:
    def execute(result: Any, candidate: Any) -> dict[str, Any]:
        if candidate.ra is None or candidate.dec is None:
            raise ValueError("Candidate has no celestial WCS")
        return {"catalog": "Gaia DR3", "radius_arcsec": 3, "matches": gaia_cone(candidate.ra, candidate.dec),
                "coordinates": "catalog reference epoch", "interpretation": "positional association"}
    return Tool("query_gaia_dr3", 2, lambda state: 0.35, execute)
