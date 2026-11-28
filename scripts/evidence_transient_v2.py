"""Evidence stage for a V2 live batch; preserves all unique FITS."""
import argparse, json, hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import requests
from astroscout.transient_search import valid, deduplicate
from astroscout.transient_evidence import inspect_fits, forced_history, combine_image_evidence

BASE="https://api.lsst.fink-portal.org/api/v1/"
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("batch",type=Path);ap.add_argument("--top",type=int,default=6)
    ap.add_argument("--include",nargs="*",default=[])
    args=ap.parse_args()
    out=args.batch/("evidence-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"));out.mkdir()
    root=args.batch.parent
    ranked=json.loads((args.batch/"ranked.json").read_text(encoding="utf-8-sig"))
    selected=[r for r in ranked if r["duplicate_state"]!="known_match"][:args.top]
    selected += [r for r in ranked if r["oid"] in args.include and r not in selected]
    histories=defaultdict(list);contexts={}
    for p in args.batch.glob("history_*.json"):
        for r in json.loads(p.read_text(encoding="utf-8-sig")):histories[str(r["r:diaObjectId"])].append(r)
    for p in args.batch.glob("context_*.json"):
        for x in json.loads(p.read_text(encoding="utf-8-sig")).get("results",[]):
            if isinstance(x.get("object"),dict):contexts[str(x["key"]).split(":")[-1]]=x["object"]
    cache={}
    for p in sorted(root.glob("artifact-check-*/*.fits")):cache[p.stem]=p
    for p in sorted(root.glob("v2-live-*/evidence-*/*.fits")):cache[p.stem]=p
    jobs=[]; first={}
    for c in selected:
        oid=c["oid"];rows=[r for r in deduplicate(histories[oid]) if valid(r)]
        if not rows:continue
        first[oid]=min(r["r:midpointMjdTai"] for r in rows)
        nights=defaultdict(list)
        for r in rows:nights[int(r["r:visit"])//100000].append(r)
        keys=sorted(nights)
        pick=list(dict.fromkeys([keys[0],keys[len(keys)//2],keys[-1]]))
        for k in pick:
            r=max(nights[k],key=lambda x:x["r:snr"])
            jobs.append((oid,k,r))
    def image(task):
        oid,night,r=task;sid=str(r["r:diaSourceId"])
        d=dict(oid=oid,source_id=sid,visit=r["r:visit"],night=night,band=r["r:band"],snr=r["r:snr"])
        try:
            p=cache.get(sid)
            if p is None:
                response=requests.post(BASE+"cutouts",json={"diaSourceId":sid,"kind":"Difference","output-format":"FITS"},timeout=(6,15))
                response.raise_for_status()
                if not response.content.startswith(b"SIMPLE"):raise ValueError("not FITS")
                p=out/(sid+".fits");p.write_bytes(response.content)
            return {**d,**inspect_fits(p),"file":str(p),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
        except Exception as e:return {**d,"status":"unavailable","error":str(e)}
    def forced(c):
        oid=c["oid"]
        try:
            r=requests.post(BASE+"fp",json={"diaObjectId":oid,"output-format":"json"},timeout=(6,15));r.raise_for_status()
            rows=r.json()
            if not isinstance(rows,list):raise ValueError("unexpected forced photometry")
            (out/(oid+"_forced.json")).write_bytes(r.content)
            return oid,forced_history(rows,first[oid])
        except Exception as e:return oid,{"status":"unavailable","error":str(e)}
    with ThreadPoolExecutor(5) as ex:
        imgs=list(ex.map(image,jobs))
        fp=dict(ex.map(forced,[c for c in selected if c["oid"] in first]))
    by=defaultdict(list)
    for x in imgs:by[x["oid"]].append(x)
    evidence=[]
    for c in selected:
        oid=c["oid"];im=combine_image_evidence(by[oid]);ctx=contexts.get(oid,{})
        host={k:ctx.get(k) for k in ("host_name","host_context","host_sep","host_z","host_pstar")}
        host["status"]="broker_host_candidate" if host["host_name"] else "unverified"
        f=fp.get(oid,{"status":"unavailable"})
        # Image support raises review priority; ambiguous or missing stamps never hard-veto.
        bonus=1.5 if im["state"]=="multi_night_point_source" else .5 if im["state"]=="point_source" else 0
        evidence.append(dict(**c,image_evidence=im,forced_history=f,host=host,evidence_priority=c["priority"]+bonus,
                             review_required=True))
    evidence.sort(key=lambda r:-r["evidence_priority"])
    (out/"image_checks.json").write_text(json.dumps(imgs,indent=2,allow_nan=False),encoding="utf-8")
    (out/"evidence_ranked.json").write_text(json.dumps(evidence,indent=2,allow_nan=False),encoding="utf-8")
    print("OUT",out,"objects",len(selected),"stamps",len(imgs),flush=True)
    for c in evidence:print(c["oid"],round(c["evidence_priority"],3),c["image_evidence"],c["forced_history"]["status"],c["host"]["status"],flush=True)
if __name__=="__main__":main()

