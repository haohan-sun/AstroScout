"""Controlled evidence-fault injection, not a real-sky discovery benchmark.

Usage: python -m scripts.benchmark_evidence_revision --output result.json
"""
from __future__ import annotations
import argparse
import copy
import json
import random
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
from pathlib import Path
from astroscout import candidate_review as policy
from astroscout.scientific_assessment import assess,_assess_base

NOW=datetime(2026,12,3,tzinfo=timezone.utc)
KINDS=("Difference","Science","Template")

def fixture(seed=0,now=NOW):
    rng=random.Random(seed)
    oid=str(171000000000000001+100*seed)
    row={"AS_alias":"AS-001","survey":"Rubin","object_id":oid,"folder":"AS-001_"+oid,
         "status":"followup_unresolved","external_TNS":""}
    ra,dec=rng.uniform(10,350),rng.uniform(-20,20)
    scale=rng.uniform(.8,1.5)
    rows=[{"r:diaObjectId":oid,"r:diaSourceId":str(int(oid)+i+1),
        "r:visit":2026120100001+i*100000,"r:midpointMjdTai":61370.+i,
        "r:band":"r","r:psfFlux":scale*(1000.+1000*i),"r:psfFluxErr":10.,
        "r:snr":scale*(100.+100*i),"r:reliability":.95,"r:ra":ra,"r:dec":dec} for i in range(2)]
    snapshot={"oid":oid,"rows":rows,"fetched_utc":now.isoformat(),
         "position":{"ra_deg":ra,"dec_deg":dec,"max_offset_arcsec":.1},
         "review":{"disposition":"review","independent_nights":2,"route":"extragalactic_candidate",
                   "strongest_evolution":{"band":"r","significance":8.,"delta_mag":.75,"n_nights":2}}}
    v=policy.source_version(rows,"Rubin")
    forced=[{"r:diaObjectId":oid,"r:diaForcedSourceId":str(int(oid)+10+i),
         "r:visit":2026112000001+i*100000,"r:midpointMjdTai":61360.+i,"r:band":"r",
         "r:psfFlux":0.,"r:psfFluxErr":10.,"r:ra":ra,"r:dec":dec} for i in range(3)]
    def task(state,**kw):return {"state":state,"version":v,"checked_utc":now.isoformat(),**kw}
    images=[{"source_id":x["r:diaSourceId"],"visit":str(x["r:visit"]),"night":x["r:visit"]//100000,
        "row_digest":policy.digest(x),"native_psf":True,"status":"point_source_supported",
        "astrometry_verified":True,"mask_verified":True,"triplet_complete":True,
        "triplet":{k:{"source_id":x["r:diaSourceId"],"oid":oid,"kind":k,
        "sha256":policy.digest([x["r:diaSourceId"],k])} for k in KINDS}} for x in rows]
    from astropy.time import Time
    official={"authority":"official_api","attempts":[{"provider":"tns_authenticated","state":"no_match",
              "query_ra_deg":ra,"query_dec_deg":dec,"radius_arcsec":10,"sha256":"b"*64,"results":[]}]}
    ephemerides=[{"state":"no_match","observer":"X05","epoch_jd":float(Time(x["r:midpointMjdTai"],
        format="mjd",scale="tai").utc.jd),"query_ra_deg":ra,"query_dec_deg":dec,
        "sha256":"c"*64,"results":[]} for x in rows]
    results={"sync":task("complete"),"tns":task("no_match",response=official),
        "minor_planet":task("complete",all_no_match=True,observer="X05",response=ephemerides),
        "broker_crosscheck":task("complete",response={"state":"complete",
        "shared_source_ids":[x["r:diaSourceId"] for x in rows],"compared_fields":6,
        "conflicts":[],"response_sha256":"a"*64}),
        "image":task("multi_night_point_source",response=images),
        "history":task("earlier_coverage",response=forced),
        "catalogs":task("complete",response={k:[{"state":"no_match"}] for k in ("vsx","gaia","simbad","milliquas")})}
    return row,snapshot,results,v

def inject(kind,snap,r):
    images=r["image"]["response"];history=r["history"]["response"]
    if kind=="clean":return
    if kind=="exact_repeat":
        history.append(copy.deepcopy(history[0]));images.append(copy.deepcopy(images[0]));return
    if kind=="catalog_conflict":
        r["catalogs"]["response"]["gaia"].append({"state":"match"});return
    if kind=="forced_conflict":
        history.append(dict(history[0],**{"r:psfFlux":100.}));return
    if kind=="image_wrong_row":
        images[1]["row_digest"]="b"*64;return
    if kind=="image_relabelled":
        images[1]["source_id"]="999999999999999999";return
    if kind=="duplicate_exposure_bytes":
        images[1]["triplet"]["Difference"]["sha256"]=images[0]["triplet"]["Difference"]["sha256"];return
    if kind=="broker_id_only":
        r["broker_crosscheck"]["response"].pop("compared_fields");return
    if kind=="broker_conflict":
        r["broker_crosscheck"]["response"]["conflicts"]=[{"source_id":images[0]["source_id"],"field":"psfFlux"}];return
    if kind=="registry_conflict":
        snap["mirror_state"]="match";return
    if kind=="stale_catalog":
        r["catalogs"]["checked_utc"]=(NOW-timedelta(hours=7)).isoformat();return
    if kind=="ephemeris_conflict":
        r["minor_planet"]["response"]=[{"state":"nearby_objects","epoch_jd":2461371.5,"observer":"X05"}];return
    if kind=="missing_triplet":
        del images[1]["triplet"]["Template"];return
    raise ValueError(kind)

CLEAN=("clean","exact_repeat")
FAULTS=("catalog_conflict","forced_conflict","image_wrong_row","image_relabelled",
        "duplicate_exposure_bytes","broker_id_only","broker_conflict","registry_conflict",
        "stale_catalog","ephemeris_conflict","missing_triplet")

def experiment(n=32):
    counts=defaultdict(Counter)
    for seed in range(n):
        for fault in CLEAN+FAULTS:
            row,snap,res,v=fixture(seed)
            inject(fault,snap,res)
            for name,fn in (("previous",_assess_base),("revision",assess)):
                a=fn(row,snap,res,v,now=NOW)
                d=policy.decide(row,snap,a,now=NOW)
                counts[fault][name]+=int(d["report_allowed"])
    return {"protocol":"deterministic synthetic controlled counterfactual evidence faults",
            "seeds":n,"cases":n*len(CLEAN+FAULTS),
            "valid_controls":n*len(CLEAN),"fault_cases":n*len(FAULTS),
            "admitted_by_case":dict(counts),
            "summary":{m:{"clean_admitted":sum(counts[k][m] for k in CLEAN),
                          "fault_admitted":sum(counts[k][m] for k in FAULTS)}
                       for m in ("previous","revision")},
            "limits":"Constructed faults and positive controls; not independent astrophysical labels, not real-sky precision or recall."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--seeds",type=int,default=32)
    a=p.parse_args()
    if not 1<=a.seeds<=1000:p.error("invalid seeds")
    r=experiment(a.seeds)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(r["summary"]));return 0

if __name__=="__main__":raise SystemExit(main())
