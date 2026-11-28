"""Bounded Rubin live ingestion and shadow ranking, never submits TNS reports."""
import argparse, json, math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
import requests
from astropy.time import Time
from astropy.coordinates import SkyCoord
from astroscout.transient_search import start_time, valid, deduplicate, rank_candidate, present
from astroscout.transient_review import review_rubin, sort_key

BASE="https://api.lsst.fink-portal.org/api/v1/"
TAGS=("most_likely_sn","sn_near_galaxy_candidate","hostless_candidate","extragalactic_new_candidate")
COLS="r:diaObjectId,r:diaSourceId,r:visit,r:midpointMjdTai,r:band,r:ra,r:dec,r:snr,r:psfFlux,r:psfFluxErr,r:reliability,r:isNegative,r:isDipole,r:pixelFlags,r:psfFlux_flag,r:ssObjectId,r:templateFlux,f:xm_tns_fullname,f:xm_gaiadr3_DR3Name,f:xm_vsx_Type,f:xm_milliquas_type"
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--hours",type=float,default=12)
    ap.add_argument("--limit",type=int,default=600)
    ap.add_argument("--root",type=Path,default=Path("outputs/live-survey"))
    ap.add_argument('--recovery-hours',type=float,default=0,help='Optional longer tag lookback, bounded by per-tag limit; not full archive coverage')
    ap.add_argument("--core-root",type=Path,default=Path("outputs/core-candidates"))
    args=ap.parse_args()
    if args.recovery_hours<0:ap.error('recovery-hours must be nonnegative')
    if not 1<=args.limit<=1000:ap.error("limit must be 1..1000")
    now=datetime.now(timezone.utc)
    out=args.root/("v2-live-"+now.strftime("%Y%m%dT%H%M%S%fZ"))
    out.mkdir(parents=True)
    manifest={"run_utc":now.isoformat(),"window_start_utc":start_time(now,args.hours),"requests":{}}
    def query(task):
        key,method,url,params,kind=task
        info={"ok":False,"rows":None}
        try:
            response=requests.request(method,url,json=params if method=="POST" else None,
                                      params=params if method=="GET" else None,timeout=(6,15))
            response.raise_for_status()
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
    lookback=max(args.hours,args.recovery_hours)
    manifest["retrieval_start_utc"]=start_time(now,lookback)
    tags=run([(tag,"POST",BASE+"tags",dict(tag=tag,n=str(args.limit),startdate=manifest["retrieval_start_utc"],columns=COLS),list) for tag in TAGS])
    alerts=deduplicate([r for a in tags.values() for r in a])
    # Enforce the window locally; API timestamps are TAI MJD, input window is UTC.
    threshold=Time(now,scale="utc").tai.mjd-lookback/24
    fresh=[r for r in alerts if float(r.get("r:midpointMjdTai") or 0)>=threshold]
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
        good=sorted([r for r in rr if valid(r)],key=lambda r:r["r:midpointMjdTai"])
        if not good:
            skipped.append({"oid":oid,"reason":"no_quality_detection"});continue
        coords=SkyCoord([r["r:ra"] for r in good],[r["r:dec"] for r in good],unit="deg")
        center=SkyCoord(median(coords.ra.deg),median(coords.dec.deg),unit="deg")
        scatter=float(max(coords.separation(center).arcsec))
        nights=len({int(r["r:visit"])//100000 for r in good})
        age=good[-1]["r:midpointMjdTai"]-good[0]["r:midpointMjdTai"]
        peak=max(r["r:snr"] for r in good)
        star=any(present(r.get("f:"+k)) for r in rr for k in ("xm_gaiadr3_DR3Name","xm_vsx_Type","xm_milliquas_type"))
        base=4*(nights>=2)+min(nights,6)*.8+min(peak,60)*.05-3*star+1.25*(age<14)
        result=rank_candidate(dict(oid=oid,score=base,raw=good),contexts.get(oid))
        result.update(ra=float(center.ra.deg),dec=float(center.dec.deg),nights=nights,detections=len(good),
                      peak_snr=peak,scatter_arcsec=scatter,history_returned=bool(histories[oid]),
                      age_days=age,latest_utc=Time(good[-1]["r:midpointMjdTai"],format="mjd",scale="tai").utc.isot)
        # Preserve uncertain objects rather than silently discarding them.
        if scatter>.8:result["notes"].append("review_astrometric_scatter")
        if age>45:result["notes"].append("review_long_history")
        if star:result["notes"].append("review_catalog_counterpart")
        if not histories[oid]:result["notes"].append("history_missing")
        ctx=dict(contexts.get(oid) or {})
        if oid in core and (core[oid]/"review_context.json").exists():
            ctx.update(json.loads((core[oid]/"review_context.json").read_text(encoding="utf-8")))
        result["v3_review"]=review_rubin(rr,ctx)
        if oid in core:
            archive=core[oid]/"updates"
            archive.mkdir(exist_ok=True)
            # Keep one deduplicated latest object history plus its evaluation.
            # Global run snapshots remain immutable for reproducibility.
            previous=archive/"latest_rubin.json"
            old=[]
            if previous.exists():
                old=json.loads(previous.read_text(encoding="utf-8")).get("sources",[])
            else:
                files=list(core[oid].rglob("*_sources.raw"))+list(core[oid].rglob("*_now_sources.json"))+list(core[oid].rglob("all_sources.json"))
                for f in files:
                    try:
                        data=json.loads(f.read_text(encoding="utf-8-sig"))
                        if isinstance(data,list):old.extend(data)
                    except (OSError,ValueError):pass
            combined=deduplicate(rr+old)
            combined=[r for r in combined if str(r.get("r:diaObjectId"))==oid]
            payload={"updated_utc":now.isoformat(),"sources":combined,"review":review_rubin(combined,ctx)}
            tmp=archive/"latest_rubin.tmp"
            tmp.write_text(json.dumps(payload,indent=2),encoding="utf-8")
            tmp.replace(archive/"latest_rubin.json")
        result["fresh_in_primary_window"]=bool(good[-1]["r:midpointMjdTai"]>=Time(now,scale="utc").tai.mjd-args.hours/24)
        ranked.append(result)
    ranked.sort(key=lambda x:sort_key(x["v3_review"]))
    for i,r in enumerate(ranked,1):r["rank"]=i
    manifest.update(unique_alerts=len(alerts),fresh_alerts=len(fresh),objects=len(ids),ranked=len(ranked),skipped=skipped,
                    histories_returned=sum(bool(histories[i]) for i in ids),contexts_returned=len(contexts),
                    saturated_tags=[k for k,v in tags.items() if len(v)>=args.limit],
                    latest_alert_utc=Time(max(r["r:midpointMjdTai"] for r in fresh),format="mjd",scale="tai").utc.isot if fresh else None,
                    scope="tag-selected Rubin alerts only; not full survey coverage; no official TNS check")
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

