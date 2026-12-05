import sqlite3
from datetime import datetime,timezone
import json
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from astroscout.xmo_followup import frame_header
from astroscout.route_controller import Controller
from astroscout.integrated_runtime import cycle_run
from astroscout.unified_runtime import COST
from scripts.benchmark_evidence_revision import fixture

def test_time_sentinel_requires_corroboration(tmp_path):
    w=WCS(naxis=2);w.wcs.ctype=["RA---TAN","DEC--TAN"];w.wcs.crpix=[32,32];w.wcs.crval=[20,30];w.wcs.cdelt=[-.001,.001]
    h=w.to_header();h["DATE-OBS"]="2026-12-03T01:00:00";h["MJD-OBS"]=0.
    h["JD"]=Time(h["DATE-OBS"],scale="utc").jd
    p=tmp_path/"image.fits"
    fits.writeto(p,np.zeros((64,64)),h)
    assert not frame_header(p)["time_conflict"]
    del h["JD"];fits.writeto(p,np.zeros((64,64)),h,overwrite=True)
    assert frame_header(p)["time_conflict"]
    h["JD"]=2460000.;fits.writeto(p,np.zeros((64,64)),h,overwrite=True)
    assert frame_header(p)["time_conflict"]

def test_route_persistent_uncensored_history():
    db=sqlite3.connect(":memory:")
    c=Controller(db,1)
    for _ in range(3):
        c.observe("Gaia","unavailable",False,2.,False)
        c.observe("Gaia_VizieR","match",True,.2,False)
    c.observe("Gaia","budget_limit",False,.01,True)
    c=Controller(db,2)
    assert c.counts["Gaia"]==3 and c.counts["Gaia_VizieR"]==3
    assert c.order("Gaia",["gaia_dr3","irsa","vizier_gaia_dr3"],lambda x:x)==["vizier_gaia_dr3","irsa","gaia_dr3"]

def test_calibration_requests_full_trace(tmp_path):
    at=datetime(2026,12,3,tzinfo=timezone.utc)
    row,snap,results,v=fixture(100,at)
    seed=tmp_path/"seed.json"
    seed.write_text(json.dumps([{"survey":"rubin","oid":row["object_id"]}]))
    calls=[]
    def adapter(task,row,snapshot):
        calls.append(task)
        return {"state":"complete","snapshot":snap} if task=="sync" else results[task]
    r=cycle_run(tmp_path/"state",1,at=at.timestamp(),seed_files=[seed],public=False,adapter=adapter,
                budget=sum(COST.values()),targets=1,calibration=True)
    assert set(calls)==set(COST),r
    assert r["stages"]["scientific_learning"]["new_complete_traces"]==1,r["stages"]["scientific_learning"]
    assert r["outbox_count"]==0
