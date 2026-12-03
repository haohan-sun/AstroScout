"""Bounded Rubin live ingestion and shadow ranking, never submits TNS reports."""
import argparse, hashlib, json, math, re
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
import requests
from astropy.time import Time
from astropy.coordinates import SkyCoord
from astroscout.bot_runtime import exclusive
from astroscout.review_agent import atomic
from astroscout.transient_search import start_time, valid, deduplicate, rank_candidate, present, withdrawn, number
from astroscout.transient_review import review_rubin, sort_key

BASE="https://api.lsst.fink-portal.org/api/v1/"
TAGS=("most_likely_sn","sn_near_galaxy_candidate","hostless_candidate","extragalactic_new_candidate")
COLS="r:diaObjectId,r:diaSourceId,r:visit,r:midpointMjdTai,r:band,r:ra,r:dec,r:snr,r:psfFlux,r:psfFluxErr,r:reliability,r:isNegative,r:isDipole,r:pixelFlags,r:psfFlux_flag,r:ssObjectId,r:templateFlux,r:timeWithdrawnMjdTai,f:xm_tns_fullname,f:xm_gaiadr3_DR3Name,f:xm_vsx_Type,f:xm_milliquas_type"
WATCH_FIELDS=COLS.split(",")
WATCH_BATCH=20
WATCH_MAX_IDS=1000
WATCH_MAX_PER_RUN=100


def public_rubin_id(value):
    return isinstance(value,str) and re.fullmatch(r"[1-9][0-9]{0,18}",value) and int(value)<2**63


def read_watch_list(path):
    if path.stat().st_size>64*1024:
        raise ValueError("watch list exceeds 64 KiB")
    ids=json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(ids,list) or len(ids)>WATCH_MAX_IDS or not all(map(public_rubin_id,ids)):
        raise ValueError(f"watch list must contain at most {WATCH_MAX_IDS} public Rubin object ID strings")
    return sorted(set(ids),key=int)


def watch_source_groups(rows, ids):
    """Bind each observation to one explicitly requested public object."""
    groups=defaultdict(list)
    allowed=set(ids)
    for row in rows:
        if not isinstance(row,dict):
            continue
        oid=str(row.get("r:diaObjectId"))
        sid=str(row.get("r:diaSourceId"))
        if oid not in allowed or not public_rubin_id(sid):
            continue
        withdraw=row.get("r:timeWithdrawnMjdTai")
        tai=number(withdraw)
        if present(withdraw) and (tai is None or type(withdraw) is bool):
            continue
        if (tai is None or tai<=0) and (number(row.get("r:midpointMjdTai")) or 0)<=0:
            continue
        clean={k:row[k] for k in WATCH_FIELDS if k in row and k!="r:timeWithdrawnMjdTai"}
        clean.update({"r:diaObjectId":oid,"r:diaSourceId":sid})
        if tai is not None and tai>0:
            clean["r:timeWithdrawnMjdTai"]=tai
        try:
            json.dumps(clean,allow_nan=False)
        except (TypeError,ValueError):
            continue
        groups[oid].append(clean)
    return groups


def watch_target(path, oid, rows, request_ok, now):
    result={"oid":oid,"status":"unavailable" if not request_ok else "no_rows","observed_rows":len(rows)}
    try:
        previous=json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if previous is not None:
            if not isinstance(previous,dict) or previous.get("oid")!=oid or not isinstance(previous.get("sources"),list):
                raise ValueError("invalid watch checkpoint")
            result.update(review=previous.get("review"),updated_utc=previous.get("updated_utc"),
                          last_change=previous.get("last_change"))
        if not rows:
            return result
        old_rows=previous["sources"] if previous is not None else []
        old={r["r:diaSourceId"]:r for r in old_rows}
        # A partial tombstone still identifies the withdrawn observation; retain
        # previously measured fields so a retraction remains reviewable.
        observed=[{**old.get(r["r:diaSourceId"],{}),**r} if withdrawn(r) else r for r in rows]
        combined=deduplicate(observed+old_rows)
        new={r["r:diaSourceId"]:r for r in combined}
        result["status"]="unchanged"
        if old==new:
            return result
        review=review_rubin(combined)
        added=list(new.keys()-old.keys())
        updated=[sid for sid in new.keys() & old.keys() if new[sid]!=old[sid]]
        removed=[sid for sid in added+updated if withdrawn(new[sid]) and not withdrawn(old.get(sid,{}))]
        review_keys=("disposition","duplicate_state","quality_detections","independent_nights","review_priority")
        ordered=[new[sid] for sid in sorted(new,key=int)]
        digest=hashlib.sha256(json.dumps(ordered,sort_keys=True,allow_nan=False).encode()).hexdigest()
        change={key+"_count":len(items) for key,items in
                (("added",added),("updated",updated),("withdrawn",removed))}
        change.update({key+"_source_ids":sorted(items,key=int)[:20] for key,items in
                       (("added",added),("updated",updated),("withdrawn",removed))})
        change.update(id=digest,before={k:previous["review"][k] for k in review_keys} if previous else None,
                      after={k:review[k] for k in review_keys})
        payload={"oid":oid,"updated_utc":now.isoformat(),"sources":ordered,
                 "review":review,"last_change":change}
        atomic(path,payload)
        result.update(status="changed",change=change,review=review,updated_utc=payload["updated_utc"],
                      last_change=change)
    except (OSError,ValueError,TypeError,KeyError,OverflowError,ZeroDivisionError) as error:
        result.update(status="state_error",error_type=type(error).__name__)
    return result


def run_watch(root, out, ids, limit, now, run):
    cursor=root/"rubin-watch-state.json"
    summary={"configured":len(ids),"attempted":0,"deferred":len(ids),"status_counts":{}}
    targets=[]
    if ids:
        try:
            with exclusive(root/"rubin-watch.lock"):
                last=json.loads(cursor.read_text(encoding="utf-8")).get("last_oid") if cursor.exists() else None
                if last is not None and not public_rubin_id(last):
                    raise ValueError("invalid watch cursor")
                index=bisect_right([int(oid) for oid in ids],int(last)) if last is not None else 0
                selected=(ids[index:]+ids[:index])[:limit]
                batches=[selected[i:i+WATCH_BATCH] for i in range(0,len(selected),WATCH_BATCH)]
                data=run([(f"watch_history_{i}","POST",BASE+"sources",
                           {"diaObjectId":",".join(batch),"columns":COLS,"output-format":"json"},list)
                          for i,batch in enumerate(batches)])
                for i,batch in enumerate(batches):
                    key=f"watch_history_{i}"
                    groups=watch_source_groups(data.get(key,[]),batch)
                    for oid in batch:
                        targets.append(watch_target(root/"rubin-watch"/(oid+".json"),oid,
                                                    groups[oid],key in data,now))
                summary.update(attempted=len(selected),deferred=len(ids)-len(selected),
                               status_counts=dict(Counter(target["status"] for target in targets)))
                atomic(cursor,{"last_oid":selected[-1],"last_poll_utc":now.isoformat()})
        except (OSError,ValueError,AttributeError,TypeError) as error:
            summary.update(state="unavailable",error_type=type(error).__name__)
    if "state" not in summary:
        incomplete=summary["deferred"] or any(k not in {"changed","unchanged"} for k in summary["status_counts"])
        summary["state"]="partial" if incomplete else "checked"
    atomic(out/"watch.json",{"run_utc":now.isoformat(),**summary,"targets":targets})
    return summary


def store_rubin_history(candidate, oid, rows, context, now):
    archive=candidate/"updates"
    previous=archive/"latest_rubin.json"
    with exclusive(archive/"rubin-history.lock"):
        if previous.exists():
            old=json.loads(previous.read_text(encoding="utf-8")).get("sources",[])
        else:
            old=[]
            for pattern in ("*_sources.raw","*_now_sources.json","all_sources.json"):
                for path in candidate.rglob(pattern):
                    try:
                        data=json.loads(path.read_text(encoding="utf-8-sig"))
                        if isinstance(data,list):old.extend(data)
                    except (OSError,ValueError):
                        pass
        old=[r for r in old if isinstance(r,dict) and str(r.get("r:diaObjectId"))==oid]
        combined=deduplicate(rows+old)
        atomic(previous,{"updated_utc":now.isoformat(),"sources":combined,
                         "review":review_rubin(combined,context)})
    # Apply saved withdrawal evidence to this run without introducing old active
    # exposures that were outside the live selection.
    source_ids={str(r["r:diaSourceId"]) for r in rows}
    return [r for r in combined if str(r["r:diaSourceId"]) in source_ids]


def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument("--hours",type=float,default=12)
    ap.add_argument("--limit",type=int,default=600)
    ap.add_argument("--root",type=Path,default=Path("outputs/live-survey"))
    ap.add_argument('--recovery-hours',type=float,default=0,help='Optional longer tag lookback, bounded by per-tag limit; not full archive coverage')
    ap.add_argument("--core-root",type=Path,default=Path("outputs/core-candidates"))
    ap.add_argument("--watch-list",type=Path,help="Optional JSON array of explicitly public Rubin object ID strings")
    ap.add_argument("--watch-limit",type=int,default=20,help="Maximum direct public watch targets per run (1..100)")
    ap.add_argument("--watch-only",action="store_true",help="Recheck the public watch list without tag discovery")
    args=ap.parse_args(argv)
    if not math.isfinite(args.hours) or args.hours<=0:ap.error("hours must be finite and positive")
    if not math.isfinite(args.recovery_hours) or args.recovery_hours<0:ap.error("recovery-hours must be finite and nonnegative")
    if not 1<=args.limit<=1000:ap.error("limit must be 1..1000")
    if not 1<=args.watch_limit<=WATCH_MAX_PER_RUN:ap.error("watch-limit must be 1..100")
    if args.watch_only and args.watch_list is None:ap.error("watch-only requires watch-list")
    watch_ids=None
    if args.watch_list is not None:
        try:
            watch_ids=read_watch_list(args.watch_list)
        except (OSError,ValueError) as error:
            ap.error(str(error))
    now=datetime.now(timezone.utc)
    out=args.root/("v2-live-"+now.strftime("%Y%m%dT%H%M%S%fZ"))
    out.mkdir(parents=True)
    manifest={"run_utc":now.isoformat(),"window_start_utc":start_time(now,args.hours),"requests":{}}
    def query(task):
        key,method,url,params,kind=task
        info={"ok":False,"rows":None}
        try:
            watch_request=key.startswith("watch_history_")
            response=requests.request(method,url,json=params if method=="POST" else None,
                                      params=params if method=="GET" else None,timeout=(6,15),
                                      **({"allow_redirects":False} if watch_request else {}))
            response.raise_for_status()
            if watch_request and not 200<=response.status_code<300:
                raise ValueError("unexpected watch response status")
            data=response.json()
            if not isinstance(data,kind):raise ValueError("unexpected response type")
            if kind is dict and not isinstance(data.get("results"),list):raise ValueError("missing lookup results")
            (out/(key+".json")).write_bytes(response.content)
            info.update(ok=True,rows=len(data if kind is list else data["results"]),
                        data_through=response.headers.get("X-Data-Through"))
            return key,data,info
        except (requests.RequestException,ValueError) as e:
            info["error"]=str(e)
            return key,None,info
    def run(tasks):
        with ThreadPoolExecutor(5) as ex: res=list(ex.map(query,tasks))
        for key,data,info in res: manifest["requests"][key]=info
        return {k:d for k,d,i in res if i["ok"]}
    if watch_ids is not None:
        manifest["watch"]=run_watch(args.root,out,watch_ids,args.watch_limit,now,run)
    lookback=max(args.hours,args.recovery_hours)
    manifest["retrieval_start_utc"]=start_time(now,lookback)
    tags={} if args.watch_only else run([(tag,"POST",BASE+"tags",dict(tag=tag,n=str(args.limit),startdate=manifest["retrieval_start_utc"],columns=COLS),list) for tag in TAGS])
    alerts=deduplicate([r for a in tags.values() for r in a])
    # Enforce the window locally; API timestamps are TAI MJD, input window is UTC.
    threshold=Time(now,scale="utc").tai.mjd-lookback/24
    fresh=[r for r in alerts if (number(r.get("r:midpointMjdTai")) or 0)>=threshold]
    ids=sorted({str(r["r:diaObjectId"]) for r in fresh if r.get("r:diaObjectId")})
    fresh_groups=defaultdict(list)
    for r in fresh:fresh_groups[str(r["r:diaObjectId"])].append(r)
    tasks=[]
    for i in range(0,len(ids),20):
        subset=ids[i:i+20]
        tasks.append((f"history_{i}","POST",BASE+"sources",{"diaObjectId":",".join(subset),"columns":COLS,"output-format":"json"},list))
        tasks.append((f"context_{i}","GET","https://transients.fyi/api/objects/lookup",{"ids":",".join("lsst:"+s for s in subset)},dict))
    data=run(tasks)
    histories=defaultdict(list); contexts={}
    for k,d in data.items():
        if k.startswith("history_"):
            for r in d:histories[str(r["r:diaObjectId"])].append(r)
        else:
            for x in d["results"]:
                obj=x.get("object")
                if isinstance(obj,dict):contexts[str(x["key"]).split(":")[-1]]={**obj,"lookup_ok":True}
    core={d.name.split("_")[-1]:d for d in args.core_root.glob("0*_Rubin_*") if d.is_dir()}
    ranked=[]; skipped=[]
    for oid in ids:
        rr=deduplicate(histories[oid]+fresh_groups[oid])
        ctx=dict(contexts.get(oid) or {})
        if oid in core:
            context_path=core[oid]/"review_context.json"
            if context_path.exists():
                ctx.update(json.loads(context_path.read_text(encoding="utf-8")))
            rr=store_rubin_history(core[oid],oid,rr,ctx,now)
        good=sorted([r for r in rr if valid(r)],key=lambda r:float(r["r:midpointMjdTai"]))
        if not good:
            reason="no_quality_detection_after_withdrawal" if any(withdrawn(r) for r in rr) else "no_quality_detection"
            skipped.append({"oid":oid,"reason":reason});continue
        coords=SkyCoord([float(r["r:ra"]) for r in good],[float(r["r:dec"]) for r in good],unit="deg")
        center=SkyCoord(median(coords.ra.deg),median(coords.dec.deg),unit="deg")
        scatter=float(max(coords.separation(center).arcsec))
        nights=len({int(r["r:visit"])//100000 for r in good})
        latest=float(good[-1]["r:midpointMjdTai"])
        age=latest-float(good[0]["r:midpointMjdTai"])
        peak=max(float(r["r:snr"]) for r in good)
        star=any(present(r.get("f:"+k)) for r in rr for k in ("xm_gaiadr3_DR3Name","xm_vsx_Type","xm_milliquas_type"))
        base=4*(nights>=2)+min(nights,6)*.8+min(peak,60)*.05-3*star+1.25*(age<14)
        result=rank_candidate(dict(oid=oid,score=base,raw=good),contexts.get(oid))
        result.update(ra=float(center.ra.deg),dec=float(center.dec.deg),nights=nights,detections=len(good),
                      peak_snr=peak,scatter_arcsec=scatter,history_returned=bool(histories[oid]),
                      age_days=age,latest_utc=Time(latest,format="mjd",scale="tai").utc.isot)
        # Preserve uncertain objects rather than silently discarding them.
        if scatter>.8:result["notes"].append("review_astrometric_scatter")
        if age>45:result["notes"].append("review_long_history")
        if star:result["notes"].append("review_catalog_counterpart")
        if not histories[oid]:result["notes"].append("history_missing")
        result["v3_review"]=review_rubin(rr,ctx)
        result["fresh_in_primary_window"]=bool(latest>=Time(now,scale="utc").tai.mjd-args.hours/24)
        ranked.append(result)
    ranked.sort(key=lambda x:sort_key(x["v3_review"]))
    for i,r in enumerate(ranked,1):r["rank"]=i
    manifest.update(unique_alerts=len(alerts),fresh_alerts=len(fresh),objects=len(ids),ranked=len(ranked),skipped=skipped,
                    histories_returned=sum(bool(histories[i]) for i in ids),contexts_returned=len(contexts),
                    saturated_tags=[k for k,v in tags.items() if len(v)>=args.limit],
                    latest_alert_utc=Time(max(float(r["r:midpointMjdTai"]) for r in fresh),format="mjd",scale="tai").utc.isot if fresh else None,
                    scope="explicit Rubin watch only; no official TNS check" if args.watch_only else
                    "tag-selected Rubin discovery; optional explicit watch reported separately; no official TNS check")
    (out/"ranked.json").write_text(json.dumps(ranked,indent=2),encoding="utf-8")
    queues=defaultdict(list)
    for r in ranked:
        if r["v3_review"]["disposition"]=="known_report":
            queues["known_report"].append(r)
            continue
        queues[r["v3_review"]["route"]].append(r)
        if r["v3_review"]["recovery_queue"]:queues["long_history_recovery"].append(r)
    (out/"review_queues.json").write_text(json.dumps(queues,indent=2),encoding="utf-8")
    manifest["ranking_version"]="v3_review"
    manifest["queue_counts"]={k:len(v) for k,v in queues.items()}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(str(out),json.dumps({k:v for k,v in manifest.items() if k not in ("requests","skipped")}),flush=True)
    print("requests",json.dumps(manifest["requests"]),flush=True)
    for r in ranked[:10]:print(r["rank"],r["oid"],round(r["v3_review"]["review_priority"],3),r["v3_review"]["route"],r["v3_review"]["duplicate_state"],r["nights"],flush=True)
if __name__=="__main__":main()

