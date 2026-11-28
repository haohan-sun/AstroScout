"""Build ZTF early and retrospective evidence groups from verified snapshots."""
import argparse,collections,hashlib,json,math
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from scripts.collect_aea_real import CLASSES

ACTIONS=("reference_context","pretrigger_history","early_i","later_photometry")
def num(v):
    try:
        f=float(v)
        return f if math.isfinite(f) else np.nan
    except (ValueError,TypeError):return np.nan

def positive(r):
    return str(r.get("i:isdiffpos")).lower() in {"t","true","1"}
def quality(r):
    m,e,q=(num(r.get(k)) for k in ("i:magpsf","i:sigmapsf","i:drb"))
    return r.get("d:tag")=="valid" and positive(r) and np.isfinite(m) and 0<e<=.25 and (not np.isfinite(q) or q>=.5) and np.isfinite(num(r.get("i:jd")))

def phot(rows,band,t0):
    r=[x for x in rows if num(x.get("i:fid"))==band and quality(x)]
    if not r:return [0]+[np.nan]*10
    t=np.array([num(x["i:jd"])-t0 for x in r]);m=np.array([num(x["i:magpsf"]) for x in r]);e=np.array([num(x["i:sigmapsf"]) for x in r])
    span=np.ptp(t)
    slope=float(np.sum((t-t.mean())*(m-m.mean()))/np.sum((t-t.mean())**2)) if span>.2 else np.nan
    return [np.log1p(len(r)),np.log1p(span),np.median(m),m.min(),m.max(),m.std(),np.median(e),slope,m[np.argmin(t)],m[np.argmax(t)],np.median([num(x.get("i:diffmaglim")) for x in r])]

def limits(rows,band,t0):
    r=[x for x in rows if num(x.get("i:fid"))==band and x.get("d:tag")=="upperlim" and np.isfinite(num(x.get("i:diffmaglim")))]
    if not r:return [0,np.nan,np.nan,np.nan]
    t=np.array([num(x["i:jd"])-t0 for x in r]);m=np.array([num(x["i:diffmaglim"]) for x in r])
    return [np.log1p(len(r)),-t.max(),np.median(m),m[np.argmax(t)]]

def extract(rows):
    # Deduplicate physical exposure/filter; no object-level summaries or
    # classification products. A valid detection takes precedence over upper limits.
    unique={}
    for r in rows:
        t=num(r.get("i:jd"));b=num(r.get("i:fid"))
        if not np.isfinite(t) or b not in (1,2,3):continue
        key=(round(t,7),int(b))
        if key not in unique or quality(r):unique[key]=r
    rows=sorted(unique.values(),key=lambda x:num(x["i:jd"]))
    valid=[r for r in rows if quality(r) and num(r.get("i:fid")) in (1,2)]
    if not valid:return None
    first=valid[0];t0=num(first["i:jd"])
    early=[r for r in rows if t0<=num(r["i:jd"])<=t0+3]
    pre=[r for r in rows if t0-90<=num(r["i:jd"])<t0]
    later=[r for r in rows if t0+3<num(r["i:jd"])<=t0+30]
    # Reference context from first alert only, not current catalog state.
    refs=[]
    for k in ("distpsnr1","sgscore1","sgmag1","srmag1","simag1","szmag1","distnr","magnr"):
        v=num(first.get("i:"+k))
        if k.startswith("dist"):v=v if 0<=v<=60 else np.nan
        elif k=="sgscore1":v=v if 0<=v<=1 else np.nan
        else:v=v if 0<v<40 else np.nan
        refs.append(v)
    groups=[sum((phot(early,b,t0) for b in (1,2)),[]),refs,
            sum((phot(pre,b,t0)+limits(pre,b,t0) for b in (1,2,3)),[]),
            phot(early,3,t0),sum((phot(later,b,t0) for b in (1,2,3)),[])]
    x=np.array(sum(groups,[]),np.float32);edges=np.cumsum([0]+list(map(len,groups)))
    return x,list(zip(edges[:-1],edges[1:])),t0-2400000.5,{"first_candid":str(first.get("i:candid")),"ra":num(first.get("i:ra")),"dec":num(first.get("i:dec")),"early_detections":sum(quality(r) for r in early),"pre_limits":sum(r.get("d:tag")=="upperlim" for r in pre),"later_detections":sum(quality(r) for r in later)}

def temporal_qa(t0,year):
    dt=datetime.fromtimestamp((t0-40587)*86400,timezone.utc)
    if dt.year!=year:return "trigger_year_mismatch"
    if year in (2022,2023,2024,2025):
        cutoff=datetime(year+1,1,1,tzinfo=timezone.utc).timestamp()/86400+40587
        if t0+30>=cutoff:return "crosses_observation_split_boundary"
    return None

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("datasets/aea/ztf_bts_pilot"));a=p.parse_args()
    labels=json.loads((a.root/"labels.json").read_text());manifest=json.loads((a.root/"manifest.json").read_text())
    rows=collections.defaultdict(list);tags=collections.Counter()
    for f in sorted((a.root/"raw").glob("*.request.json")):
        m=json.loads(f.read_text())
        if m["status"]!="ok":continue
        raw=f.with_name(f.name.replace(".request.json",".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=m["sha256"]:raise ValueError("corrupt archive")
        for r in json.loads(raw):rows[r["i:objectId"]].append(r);tags[r["d:tag"]]+=1
    xs=[];ys=[];ids=[];years=[];ts=[];records=[];excluded=collections.Counter()
    for r in labels:
        if r["oid"] not in rows:excluded["no_alert_rows"]+=1;continue
        a0=extract(rows[r["oid"]])
        if a0 is None:excluded["no_quality_gr_trigger"]+=1;continue
        x,slices,t0,context=a0
        # Event-association QA only, NOT a model feature.
        if not -7<=r["bts_peak_mjd"]-t0<=120:excluded["ambiguous_event_association"]+=1;continue
        reason=temporal_qa(t0,r["year"])
        if reason:excluded[reason]+=1;continue
        xs.append(x);ys.append(CLASSES.index(r["label"]));ids.append(r["oid"]);years.append(r["year"]);ts.append(t0)
        records.append({**r,"trigger_mjd":t0,**context})
    np.savez_compressed(a.root/"groups.npz",x=np.array(xs),y=np.array(ys),ids=np.array(ids),years=np.array(years),trigger_mjd=np.array(ts),slices=np.array(slices))
    (a.root/"objects.json").write_text(json.dumps(records,indent=2,default=lambda x:x.item()))
    meta={"simulation":False,"objects":len(ids),"selected":len(labels),"rows":sum(tags.values()),"tags":dict(tags),"excluded":dict(excluded),"classes":dict(collections.Counter(CLASSES[i] for i in ys)),"years":dict(collections.Counter(map(str,years))),"class_year":{str(year):dict(collections.Counter(CLASSES[y] for y,yy in zip(ys,years) if yy==year)) for year in sorted(set(years))},"actions":ACTIONS,"groups":["initial_gr_3d",*ACTIONS],"slices":np.array(slices).tolist(),"source_sha256":manifest["bts_sha256"],"time_policy":"day 3 initial and early actions; later photometry only after day 30; past 90 days; actual trigger year must match label year and 30-day evidence cannot cross 2022/2023/2024/2025 split boundaries","label_note":"BTS published classification, not individual spectrum reinspection; peak used for association quality only, never input"}
    (a.root/"groups.json").write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)
if __name__=="__main__":main()
