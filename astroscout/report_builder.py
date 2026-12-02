"""Prepare a TNS candidate discovery report from exact approved observations.

TNS auxiliary IDs and reporter identity must be operator-verified; no
instrument/filter/group/type IDs are guessed from survey names.
"""
from __future__ import annotations
import math
from . import candidate_review as policy

def build_report(row,result,config):
    if result.get("decision",{}).get("grade")!="S" or not result["decision"].get("report_allowed") or result.get("pending"):
        raise ValueError("scientific review is incomplete")
    if row["survey"].lower()!="rubin":
        raise ValueError("no admitted photometric report builder for this survey")
    from astropy.time import Time
    from .temporal_witness import canonical_rows
    from .tns_outbox import validate
    snap=result["snapshot"]
    good,conflicts=canonical_rows(snap["rows"])
    if conflicts:
        raise ValueError("inconsistent repeated exposure photometry")
    if not good:
        raise ValueError("no validated detection")
    first=good[0]
    pos=snap.get("position") or {}
    x,y=pos.get("ra_deg",pos.get("ra")),pos.get("dec_deg",pos.get("dec"))
    # Alert coordinate errors are in degrees; use maximum observed scatter and
    # reported errors, never report an invented precision.
    def error(k):
        e=[float(r["r:"+k]) for r in good if r.get("r:"+k) is not None]
        if not e or not all(math.isfinite(v) and v>0 for v in e):
            raise ValueError("missing astrometric uncertainty")
        return max(max(e)*3600,float(pos["max_offset_arcsec"]))
    def stamp(t):
        return Time(t,format="mjd",scale="tai").utc.iso
    def ids(band):
        m=config["filters"][band]
        return {"flux_unit":str(config["abmag_id"]),"filterid":str(m),"instrumentid":str(config["instrument_id"])}
    phot=[]
    # TNS accepts at most ten measurements; retain earliest and chronological spread.
    if len(good)>10:
        selected=[good[round(i*(len(good)-1)/9)] for i in range(10)]
    else:
        selected=good
    for r in selected:
        f,e=float(r["r:psfFlux"]),float(r["r:psfFluxErr"])
        if not math.isfinite(f) or not math.isfinite(e) or min(f,e)<=0:
            raise ValueError("invalid flux")
        phot.append({"obsdate":stamp(r["r:midpointMjdTai"]),"flux":format(31.4-2.5*math.log10(f),".5f"),
                     "flux_error":format(2.5/math.log(10)*e/f,".6f"),**ids(r["r:band"]),
                     "comments":"Rubin difference-image PSF photometry; public alert source "+str(r["r:diaSourceId"])})
    limits=result["checks"]["non_detection"].get("measured_limits",[])
    eligible=[r for r in limits if r["mjd_tai"]<first["r:midpointMjdTai"] and r["band"] in config["filters"]]
    if not eligible:
        raise ValueError("no verified prior measurement")
    non=max(eligible,key=lambda r:r["mjd_tai"])
    internal=row["object_id"]
    report={"at_report":{"0":{"ra":{"value":str(x),"error":str(error("raErr")),"units":"arcsec"},
        "dec":{"value":str(y),"error":str(error("decErr")),"units":"arcsec"},
        "reporting_groupid":str(config["reporting_group_id"]),
        "data_source_groupid":str(config["data_source_group_id"]),
        "reporter":config["reporter"],"at_type":str(config["candidate_type_id"]),
        "discovery_datetime":phot[0]["obsdate"],"internal_name":internal,
        "internal_ids":{"internal_name":internal},
        "remarks":"Candidate selected from public Rubin alert data; not spectroscopically classified.",
        "non_detection":{"obsdate":stamp(non["mjd_tai"]),"limiting_flux":str(non["limiting_ab"]),
                         **ids(non["band"]),"comments":"Measured 5-sigma difference-flux limit"},
        "photometry":{"photometry_group":{str(i):r for i,r in enumerate(phot)}}}}}
    validate(report)
    return report
