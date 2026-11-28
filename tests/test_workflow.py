from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from astroscout.agent import Tool, analyze_candidate
from astroscout.benchmark import match_catalog
from astroscout.pipeline import Candidate, Result
from astroscout.reports import export_run


def test_budget_enforces_cost_and_records_failures() -> None:
    def error(*_: object) -> dict:
        raise ValueError("missing measurement")

    tools = (Tool("far", 5, lambda state: 1, error),
             Tool("valid", 1, lambda state: 0.5, lambda *args: {"independent_observation": True}),
             Tool("unavailable", 1, lambda state: 0.9, error))
    candidate = SimpleNamespace(x=7, y=8, snr=10, significance=10)
    state = analyze_candidate(None, candidate, budget=2, tools=tools)
    assert [(act.name, act.status) for act in state.actions] == [("unavailable", "error"), ("valid", "ok")]
    assert state.remaining_budget == 0
    assert len(analyze_candidate(None, candidate, strategy="none", tools=tools).actions) == 0


def test_matching_uses_only_one_proposal_per_source() -> None:
    truth = [SimpleNamespace(x=0, y=0), SimpleNamespace(x=10, y=10)]
    proposals = [SimpleNamespace(x=0.1, y=0, significance=8), SimpleNamespace(x=0.2, y=0, significance=7),
                 SimpleNamespace(x=10, y=10.2, significance=6)]
    stats = match_catalog(truth, proposals)
    assert stats["labels"] == [1, 0, 1]
    assert np.isclose(stats["ap"], 5/6)


def test_exports_preserve_candidate_and_cutout_wcs(tmp_path: Path) -> None:
    image = np.ones((50, 50), dtype=np.float32)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150, 34]
    wcs.wcs.crpix = [25, 25]
    wcs.wcs.cdelt = [-0.0003, 0.0003]
    ra, dec = wcs.pixel_to_world_values(20.2, 22.1)
    candidate = Candidate(x=20.2, y=22.1, ra=float(ra), dec=float(dec), snr=7, flux=14,
                          flux_err=2, mag=None, mag_err=None, psf_chi2=1,
                          position_error=.15, significance=8)
    result = Result(image, image, image, image, image, np.zeros(image.shape, dtype=bool), image,
                    wcs, [candidate], {"method": "zogy"})
    export_run(result, tmp_path)
    with fits.open(tmp_path / "evidence" / "000001.fits") as evidence:
        header = evidence["science"].header
        mapped = WCS(header).pixel_to_world_values(candidate.x-header["ORIGX"], candidate.y-header["ORIGY"])
        assert np.allclose(mapped, [ra, dec])
    table = Table.read(tmp_path / "candidates.vot")
    assert len(table) == 1 and table["mag"].mask[0]
    export_run(replace(result, candidates=[]), tmp_path / "empty")
    assert len(Table.read(tmp_path / "empty" / "candidates.vot")) == 0
