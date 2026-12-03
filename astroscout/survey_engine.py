"""Bounded multi-survey candidate search and follow-up.

No credentials are needed for public broker queries. A candidate is not a
discovery or an official TNS clearance. Raw identifiers are never floats.
"""
from __future__ import annotations
import argparse
import json
import math
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

import requests
from astropy.time import Time
from .transient_search import number, present, valid
from .transient_review import review_rubin, review_ztf, ztf_known_sso
from .data.scientific_lookup import tns_lookup, catalogs

FINK = "https://api.lsst.fink-portal.org/api/v1/"
ALERCE = "https://api.alerce.online/ztf/v1/"
MIRROR = "https://transients.fyi/api/objects/lookup"
TAGS = ("most_likely_sn", "sn_near_galaxy_candidate", "hostless_candidate",
        "extragalactic_new_candidate")
UTC = timezone.utc
INSPECTION_RETRY_STATES = {"unavailable","empty_response","observation_conflict"}
TNS_COMPLETED_STATES = {"match","no_match"}
CATALOG_COMPLETED_STATES = TNS_COMPLETED_STATES | {"outside_nominal_coverage"}
REQUIRED_PUBLIC_CATALOGS = frozenset(("gaia","simbad","vsx","ned","panstarrs"))

def identifier(value, survey):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("ID must be a string or exact integer")
    v = str(value)
    pattern = r"[0-9]{12,24}" if survey == "rubin" else r"ZTF[0-9]{2}[a-z]{7}" if survey == "ztf" else None
    if not pattern or not re.fullmatch(pattern, v):
        raise ValueError("invalid survey or object ID")
    return v

def request_json(method, url, *, params=None, payload=None):
    for attempt in range(2):
        try:
            r = requests.request(method, url, params=params, json=payload,
                                 timeout=(6, 18), headers={"Accept": "application/json"})
            r.raise_for_status()
            return r.json(parse_constant=lambda _: None)
        except (requests.RequestException, ValueError):
            if attempt:
                raise
            time.sleep(1)

def records(payload, field=None):
    if isinstance(payload, dict) and field:
        payload = payload.get(field)
    if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
        raise ValueError("unexpected response schema")
    return payload

def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    from .review_agent import json_native
    tmp.write_text(json.dumps(json_native(data), ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)

def discover_ztf(start, end, page_size, max_pages, query=request_json):
    """Page through recent objects without class or probability constraints."""
    ids, manifest = set(), []
    lo, hi = Time(start).mjd, Time(end).mjd
    seen_pages = {}
    for page in range(1, max_pages+1):
        try:
            data = query("GET", ALERCE+"objects/", params={
                "lastmjd":[lo,hi], "page":page, "page_size":page_size,
                "order_by":"lastmjd", "order_mode":"DESC"})
            rows = records(data, "items")
            current = set()
            returned = set()
            outside_window = 0
            for row in rows:
                oid = identifier(row["oid"], "ztf")
                mjd = number(row.get("lastmjd"))
                if mjd is None:
                    raise ValueError("missing lastmjd")
                returned.add(oid)
                if lo <= mjd <= hi:
                    current.add(oid)
                # Broker rounding at the exact edges should not strand a
                # window. A material scope mismatch cannot clear its cursor.
                elif mjd<lo-1e-6 or mjd>hi+1e-6:
                    outside_window+=1
            ids.update(current)
            state = "ok"
            signature = frozenset(returned)
            repeats_page = seen_pages.get(signature)
            if outside_window:
                state = "window_mismatch"
            elif signature and repeats_page is not None:
                state = "repeated_page"
            elif len(rows) >= page_size and page == max_pages:
                state = "budget_limit"
            receipt={"provider":"alerce", "page":page, "rows":len(rows), "state":state,
                     "in_window_objects":len(current),"outside_window_rows":outside_window}
            if state == "repeated_page":
                receipt["repeats_page"]=repeats_page
            manifest.append(receipt)
            if state != "ok" or len(rows) < page_size:
                break
            seen_pages[signature] = page
        except Exception as exc:
            manifest.append({"provider":"alerce", "page":page, "state":"unavailable",
                             "error_type":type(exc).__name__})
            break
    return ids, manifest

def discover_rubin(start, end, limit, tags=TAGS, query=request_json):
    """Tag-selected REST queries. Unfiltered exports can be ingested separately."""
    ids, manifest = set(), []
    lo,hi = Time(start).tai.mjd,Time(end).tai.mjd
    for tag in tags:
        try:
            rows=records(query("POST",FINK+"tags",payload={
                "tag":tag,"n":str(limit),"startdate":start.strftime("%Y-%m-%d %H:%M:%S"),
                "stopdate":end.strftime("%Y-%m-%d %H:%M:%S"),
                "columns":"r:diaObjectId,r:midpointMjdTai","output-format":"json"}))
            current=set()
            outside=0
            for row in rows:
                oid=identifier(row["r:diaObjectId"],"rubin")
                mjd=number(row.get("r:midpointMjdTai"))
                if mjd is None:
                    raise ValueError("missing alert epoch")
                if lo <= mjd <= hi:
                    current.add(oid)
                elif mjd < lo-1e-6 or mjd > hi+1e-6:
                    outside+=1
            ids.update(current)
            manifest.append({"provider":"fink","tag":tag,"rows":len(rows),"in_window_objects":len(current),
                             "outside_window_rows":outside,
                             "state":"window_mismatch" if outside else "budget_limit" if len(rows)>=limit else "ok"})
        except Exception as exc:
            manifest.append({"provider":"fink","tag":tag,"state":"unavailable",
                             "error_type":type(exc).__name__})
    return ids,manifest

def read_seed_file(path, *, attempts=None):
    """Read public object IDs and optionally restore follow-up scheduling counts."""
    raw=Path(path).read_text(encoding="utf-8-sig")
    rows=json.loads(raw) if raw.lstrip().startswith("[") else [json.loads(line) for line in raw.splitlines() if line.strip()]
    pairs=set()
    for row in records(rows):
        if "survey" in row:
            survey=str(row["survey"]).lower()
            oid=row["oid"]
        elif "r:diaObjectId" in row:
            survey,oid="rubin",row["r:diaObjectId"]
        elif "oid" in row:
            survey,oid="ztf",row["oid"]
        else:
            raise ValueError("unsupported seed schema")
        pair=(survey,identifier(oid,survey))
        pairs.add(pair)
        if attempts is not None and "verification_attempts" in row:
            saved=row["verification_attempts"]
            if not isinstance(saved,dict) or any(k not in ("tns","catalogs") or type(v) is not int or v<0
                                                  for k,v in saved.items()):
                raise ValueError("invalid verification attempt counts")
            counts=attempts.setdefault(pair,{})
            for task,count in saved.items():
                counts[task]=max(count,counts.get(task,0))
    return pairs

def ztf_quality(row):
    drb,rb,err,mag=(number(row.get(k)) for k in ("drb","rb","sigmapsf","magpsf"))
    return (str(row.get("isdiffpos")).lower() in {"1","true","t"}
            and drb is not None and drb>=.9 and rb is not None and rb>=.65
            and err is not None and 0<err<=.22 and mag is not None
            and number(row.get("mjd")) is not None
            and number(row.get("fid")) in {1,2,3}
            and not ztf_known_sso(row) and not present(row.get("dubious")))

class ObservationConflict(ValueError):
    def __init__(self,conflicts):
        super().__init__("inconsistent duplicate observation records")
        self.conflicts=conflicts

def duplicate_conflicts(rows,survey):
    """Identify incompatible science fields before quality-based deduplication.

    Missing fields are not contradictory values. Both original records are
    retained by the survey response when a contradiction is found.
    """
    from .candidate_review import digest
    keys=("r:visit","r:midpointMjdTai","r:band","r:psfFlux","r:psfFluxErr",
          "r:ra","r:dec","r:timeWithdrawnMjdTai") if survey=="rubin" else (
          "pid","mjd","fid","magpsf","sigmapsf","ra","dec","isdiffpos")
    sidkey="r:diaSourceId" if survey=="rubin" else "candid"
    exact_keys={"r:visit","pid","fid","r:band","isdiffpos"}
    versions={}
    faults=[]
    for r in rows:
        sid=str(r.get(sidkey))
        for prev in versions.get(sid,[]):
            fields=[]
            for k in keys:
                a,b=prev.get(k),r.get(k)
                if a is None or b is None:
                    if k=="r:timeWithdrawnMjdTai" and k in prev and k in r and a!=b:
                        fields.append(k)
                    continue
                if k in exact_keys:
                    if str(a)!=str(b):fields.append(k)
                else:
                    x,y=number(a),number(b)
                    if x is None or y is None or not math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-8):
                        fields.append(k)
            if fields:
                faults.append({"source_id":sid,"fields":fields,"row_digests":[digest(prev),digest(r)]})
                break
        if not faults or faults[-1]["source_id"]!=sid:
            # Keep a bounded set of nonidentical rows; never make an unbounded
            # comparison of repeated metadata variants.
            if len(versions.get(sid,[]))>=16:
                faults.append({"source_id":sid,"fields":["duplicate_variant_budget"],"row_digests":[]})
            elif r not in versions.get(sid,[]):
                versions.setdefault(sid,[]).append(r)
    return faults

def unique_rows(rows,survey,oid):
    unique={}
    id_key="r:diaSourceId" if survey=="rubin" else "candid"
    object_key="r:diaObjectId" if survey=="rubin" else "oid"
    qc=valid if survey=="rubin" else ztf_quality
    for row in rows:
        if object_key in row and identifier(row[object_key],survey)!=oid:
            raise ValueError("provider returned unrelated object")
        if survey=="rubin" and object_key not in row:
            raise ValueError("missing Rubin object ID")
        k=row.get(id_key)
        if isinstance(k,bool) or not isinstance(k,(int,str)) or not re.fullmatch(r"[0-9]+",str(k)):
            raise ValueError("missing or inexact source ID")
        if str(k) not in unique or (qc(row) and not qc(unique[str(k)])):
            unique[str(k)]=row
    faults=duplicate_conflicts(rows,survey)
    if faults:raise ObservationConflict(faults)
    return list(unique.values())

def position(rows,survey):
    ra,dec=("r:ra","r:dec") if survey=="rubin" else ("ra","dec")
    if not rows:
        return None
    xy=[(number(r.get(ra)),number(r.get(dec))) for r in rows]
    if any(a is None or b is None or not 0<=a<360 or not -90<=b<=90 for a,b in xy):
        return None
    a0=xy[0][0]
    a=(a0+median([(x-a0+180)%360-180 for x,y in xy]))%360
    b=median([y for x,y in xy])
    offsets=[math.hypot(((x-a+180)%360-180)*math.cos(math.radians(b)),y-b)*3600 for x,y in xy]
    return {"ra_deg":a,"dec_deg":b,"max_offset_arcsec":max(offsets),
            "rms_arcsec":math.sqrt(sum(x*x for x in offsets)/len(offsets))}

def historical_baseline(rows,cutoff):
    """Pre-window corrected positive detections only; not proof of quiescence."""
    by={}
    for r in rows:
        mag,err,mjd=(number(r.get(k)) for k in ("magpsf_corr","sigmapsf_corr","mjd"))
        fid=number(r.get("fid"))
        if not ztf_quality(r) or fid not in {1,2,3} or None in (mag,err,mjd) or not 0<err<=.22 or mjd>=cutoff:
            continue
        band={1:"g",2:"r",3:"i"}[int(fid)]
        night=math.floor(mjd-.5)
        by.setdefault(band,{}).setdefault(night,[]).append(mag)
    out={}
    for band,nights in by.items():
        values=[median(x) for x in nights.values()]
        if len(values)<10:
            continue
        m=median(values)
        out[band]={"n":len(values),"median":m,"scatter_mad":1.4826*median(abs(x-m) for x in values)}
    return out

def mirror_context(survey,oid,query):
    key=("lsst:" if survey=="rubin" else "ztf:")+oid
    try:
        data=query("GET",MIRROR,params={"ids":key})
        for item in records(data,"results"):
            obj=item.get("object")
            if item.get("key")==key and isinstance(obj,dict):
                return {"state":"match" if obj.get("tns_name") else "mirror_no_match_only",
                        "context":obj}
    except Exception:
        pass
    return {"state":"unavailable","context":{}}

def analyze(survey,oid,rows,context,cutoff_mjd,*,end_mjd=None):
    rows=unique_rows(rows,survey,oid)
    recent_cutoff=Time(cutoff_mjd,format="mjd",scale="utc").tai.mjd if survey=="rubin" else cutoff_mjd
    epoch_key="r:midpointMjdTai" if survey=="rubin" else "mjd"
    analysis_rows=rows
    if end_mjd is not None:
        end=Time(end_mjd,format="mjd",scale="utc").tai.mjd if survey=="rubin" else end_mjd
        analysis_rows=[r for r in rows if (epoch:=number(r.get(epoch_key))) is not None and epoch<=end]
    if survey=="rubin":
        good=[r for r in analysis_rows if valid(r)]
        review=review_rubin(analysis_rows,context)
        nights=len({int(r["r:visit"])//100000 for r in good})
        history={}
        event_nights=len({int(r["r:visit"])//100000 for r in good
                          if float(r["r:midpointMjdTai"])>=recent_cutoff})
    else:
        good=[r for r in analysis_rows if ztf_quality(r)]
        history=historical_baseline(good,cutoff_mjd)
        recent=[r for r in good if float(r["mjd"])>=cutoff_mjd]
        review=review_ztf(recent or good,history if recent else {},context)
        nights=len({math.floor(float(r["mjd"])-.5) for r in good})
        event_nights=len({math.floor(float(r["mjd"])-.5) for r in recent})
    pos=position(good,survey)
    if review["disposition"]=="known_report":
        state="known_report"
    elif not good:
        state="insufficient_quality"
    elif pos is None or pos["max_offset_arcsec"]>.8:
        state="astrometry_review"
    elif event_nights<2:
        state="followup_required"
    else:
        state="candidate_review"
    latest=max((number(r.get(epoch_key)) for r in good),default=None)
    return {"review":review,"quality_nights":nights,"event_nights":event_nights,"position":pos,"state":state,
            "latest_quality_mjd":latest,"recent_quality_detection":bool(latest is not None and latest>=recent_cutoff),
            "history":history,"official_tns":"not_checked",
            "minor_planet_ephemeris":"not_checked","rows":rows}

def inspect(survey,oid,cutoff_mjd,query=request_json,*,end_mjd=None):
    try:
        if survey=="rubin":
            rows=records(query("POST",FINK+"sources",payload={"diaObjectId":oid,"output-format":"json"}))
        else:
            rows=records(query("GET",ALERCE+"objects/"+oid+"/detections"),"detections")
        if not rows:
            return {"survey":survey,"oid":oid,"state":"empty_response"}
        mirror=mirror_context(survey,oid,query)
        ctx={**mirror["context"],"lookup_ok":mirror["state"]!="unavailable"}
        result=analyze(survey,oid,rows,ctx,cutoff_mjd,end_mjd=end_mjd)
        if mirror["state"]=="match":
            result["state"]="known_report"
        return {"survey":survey,"oid":oid,"mirror_state":mirror["state"],**result}
    except ObservationConflict as exc:
        return {"survey":survey,"oid":oid,"state":"observation_conflict",
                "conflicts":exc.conflicts,"rows":rows}
    except Exception as exc:
        return {"survey":survey,"oid":oid,"state":"unavailable","error_type":type(exc).__name__}


def verification_tasks(item,tns_limit=0,catalog_limit=0):
    candidate=item.get("state")=="candidate_review"
    eligible=candidate and bool(item.get("position"))
    out={}
    tns=item.get("official_tns")
    if isinstance(tns,dict):
        out["tns"]="complete" if tns.get("state") in TNS_COMPLETED_STATES else "retry"
    else:
        out["tns"]=("pending_budget" if eligible else "missing_position") if candidate and tns_limit else "disabled" if candidate else "not_applicable"
    cat=item.get("catalog_evidence")
    if isinstance(cat,dict) and cat:
        out["catalogs"]="complete" if REQUIRED_PUBLIC_CATALOGS<=cat.keys() and all(
            isinstance(cat[k],list) and any(isinstance(r,dict) and r.get("state") in CATALOG_COMPLETED_STATES and not r.get("truncated") for r in cat[k])
            for k in REQUIRED_PUBLIC_CATALOGS) else "retry"
    else:
        out["catalogs"]=("pending_budget" if eligible else "missing_position") if candidate and catalog_limit else "disabled" if candidate else "not_applicable"
    return out

def inspection_needs_retry(item,tns_limit=0,catalog_limit=0):
    return (item["state"] in INSPECTION_RETRY_STATES or item.get("mirror_state")=="unavailable"
            or any(v in ("retry","pending_budget","missing_position") for v in verification_tasks(item,tns_limit,catalog_limit).values()))


def coverage_receipt(channels, pairs, selected, results, tns_limit, catalog_limit):
    scheduled=set(selected)
    completed={(item["survey"],item["oid"]) for item in results}
    retry={(item["survey"],item["oid"]) for item in results if inspection_needs_retry(item,tns_limit,catalog_limit)}
    def targets(ids):
        return [{"survey":survey,"oid":oid} for survey,oid in sorted(ids)]
    return {
        "channels":channels,
        "deferred_targets":targets(pairs-scheduled),
        "pending_inspections":targets(scheduled-completed),
        "retry_targets":targets(retry),
        "inspection_states":dict(Counter(item["state"] for item in results)),
        "verification_tasks":[{"survey":item["survey"],"oid":item["oid"],**verification_tasks(item,tns_limit,catalog_limit)} for item in results],
        "mirror_unavailable":sum(item.get("mirror_state")=="unavailable" for item in results),
        "tns":{"state":"enabled" if tns_limit else "disabled","limit":tns_limit,
               "results":dict(Counter(item["official_tns"]["state"] for item in results
                                      if isinstance(item.get("official_tns"),dict)))},
        "catalogs":{"state":"enabled" if catalog_limit else "disabled","limit":catalog_limit,
                    "targets_attempted":sum("catalog_evidence" in item for item in results)},
    }

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hours",type=int,default=48)
    p.add_argument("--page-size",type=int,default=50)
    p.add_argument("--pages",type=int,default=2)
    p.add_argument("--rubin-limit",type=int,default=50)
    p.add_argument("--max-objects",type=int,default=200)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--seeds",type=Path,action="append",default=[])
    p.add_argument("--followup-only",action="store_true")
    p.add_argument("--tns-limit",type=int,default=3,help="Bounded TNS checks, with public web fallback when no bot credentials")
    p.add_argument("--catalog-limit",type=int,default=1,help="Bounded public catalog lookups for top candidates")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(argv)
    if a.output.exists() and (not a.output.is_dir() or any(a.output.iterdir())):
        p.error("output must be a new or empty directory")
    if not (1<=a.hours<=168 and 1<=a.page_size<=100 and 1<=a.pages<=20
            and 1<=a.rubin_limit<=1000 and 1<=a.max_objects<=2000 and 1<=a.workers<=8 and 0<=a.tns_limit<=10 and 0<=a.catalog_limit<=5):
        p.error("invalid survey budget")
    now=datetime.now(UTC)
    start=now-timedelta(hours=a.hours)
    attempts={}
    seeds=set().union(*(read_seed_file(x,attempts=attempts) for x in a.seeds))
    if a.followup_only and not seeds:
        p.error("--followup-only requires seeds")
    if len(seeds)>a.max_objects:
        p.error("seed count exceeds object budget")
    manifest=[]
    pairs=set(seeds)
    selected=[]
    ranked=[]
    a.output.mkdir(parents=True,exist_ok=True)

    def receipt(state, **extra):
        return {"run_utc":now.isoformat(),"window_start_utc":start.isoformat(),"window_end_utc":now.isoformat(),
                "requests":manifest,"objects_identified":len(pairs),"objects_selected":len(selected),
                "objects_inspected":len(ranked),"coverage_incomplete":True,"persistence_state":state,
                "automatic_submission":False,
                "coverage":coverage_receipt(manifest,pairs,selected,ranked,a.tns_limit,a.catalog_limit),**extra}

    path=a.output/"manifest.json"
    followup=a.output/"followup-seeds.json"

    def save_followup(manifest):
        scope=manifest["coverage"]
        rows=[]
        for target in scope["pending_inspections"]+scope["retry_targets"]+scope["deferred_targets"]:
            counts=attempts.get((target["survey"],target["oid"]))
            rows.append({**target,"verification_attempts":counts} if counts else target)
        dump(followup,rows)

    # Claim the run before outbound requests. Two schedulers cannot share a receipt.
    with path.open("x",encoding="utf-8") as stream:
        json.dump(receipt("in_progress",phase="discovery"),stream,indent=2,allow_nan=False)
    try:
        if not a.followup_only:
            rub,rm=discover_rubin(start,now,a.rubin_limit)
            manifest.extend(rm)
            pairs.update(("rubin",x) for x in rub)
            dump(path,receipt("in_progress",phase="discovery"))
            ztf,zm=discover_ztf(start,now,a.page_size,a.pages)
            manifest.extend(zm)
            pairs.update(("ztf",x) for x in ztf)
        # Give explicit targets first use of the budget and interleave surveys.
        queues={name:sorted(x for x in pairs-seeds if x[0]==name) for name in ("rubin","ztf")}
        from itertools import zip_longest
        balanced=[x for group in zip_longest(*queues.values()) for x in group if x is not None]
        selected=sorted(seeds)+balanced[:a.max_objects-len(seeds)]
        active=receipt("in_progress",phase="inspection")
        dump(path,active)
        save_followup(active)
        cutoff,end_mjd=Time(start).mjd,Time(now).mjd
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(inspect,survey,oid,cutoff,end_mjd=end_mjd) for survey,oid in selected]
            for future in as_completed(futures):
                result=future.result()
                rows=result.pop("rows",None)
                target=a.output/"targets"/result["survey"]/result["oid"]
                if rows is not None:
                    dump(target/"sources.json",rows)
                dump(target/"inspection.json",result)
                ranked.append(result)
        dump(path,receipt("in_progress",phase="verification"))
        ranked.sort(key=lambda x:(0 if x["state"]=="candidate_review" else 1,
                                  not x.get("recent_quality_detection",False),
                                  -x.get("review",{}).get("review_priority",0),x["oid"]))
        checked=0
        catalog_checked=0
        def persist_verification(item):
            item["verification_tasks"]=verification_tasks(item,a.tns_limit,a.catalog_limit)
            dump(a.output/"targets"/item["survey"]/item["oid"]/"inspection.json",item)
            active=receipt("in_progress",phase="verification")
            save_followup(active)
            dump(path,active)
        def verification_order(task):
            candidates=[item for item in ranked if item["state"]=="candidate_review" and item.get("position")]
            return sorted(candidates,key=lambda item:attempts.get((item["survey"],item["oid"]),{}).get(task,0))

        def reserve_verification(item,task):
            counts=attempts.setdefault((item["survey"],item["oid"]),{})
            counts[task]=counts.get(task,0)+1
            save_followup(receipt("in_progress",phase="verification"))

        for item in verification_order("tns")[:a.tns_limit]:
            pos=item["position"]
            if checked:
                time.sleep(7)
            reserve_verification(item,"tns")
            check=tns_lookup(pos["ra_deg"],pos["dec_deg"],mirror_state=item.get("mirror_state","unavailable"))
            item["official_tns"]=check
            checked+=1
            if check["state"] in {"match","mirror_match"}:
                item["state"]="tns_nearby_review"
            persist_verification(item)
        for item in verification_order("catalogs")[:a.catalog_limit]:
            pos=item["position"]
            reserve_verification(item,"catalogs")
            item["catalog_evidence"]=catalogs(pos["ra_deg"],pos["dec_deg"],extended=True)
            catalog_checked+=1
            persist_verification(item)
        for item in ranked:
            item["verification_tasks"]=verification_tasks(item,a.tns_limit,a.catalog_limit)
            dump(a.output/"targets"/item["survey"]/item["oid"]/"inspection.json",item)
        dump(a.output/"ranked.json",ranked)
        incomplete=(any(x["state"]!="ok" for x in manifest) or len(selected)<len(pairs)
                    or any(inspection_needs_retry(item,a.tns_limit,a.catalog_limit) for item in ranked))
        completed=receipt("complete",phase="complete",seeds=len(seeds),
             scope="public seed follow-up only" if a.followup_only else
                   "bounded Rubin tags, unclassified ZTF recent-object query, optional external seeds",
             official_tns_attempted=checked,catalog_attempted=catalog_checked)
        completed["coverage_incomplete"]=incomplete
        save_followup(completed)
        dump(path,completed)
    except BaseException as exc:
        lost=receipt("failed",error=type(exc).__name__)
        save_followup(lost)
        dump(path,lost)
        raise
    print("Objects inspected:",len(selected),"coverage incomplete:",incomplete)
    return 2 if incomplete else 0

if __name__=="__main__":
    raise SystemExit(main())
