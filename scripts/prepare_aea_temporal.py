"""Create a matched temporal representation for exactly the strict BTS cohort."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from scripts.prepare_aea_real import extract,quality,num
from astroscout.aea_temporal import temporal_features

def band(rows,t0,band,lo,hi,window):
    # Restrict evidence by observation time before computing any feature.
    selected=[r for r in rows if num(r.get("i:fid"))==band and lo<=num(r.get("i:jd"))-t0<=hi]
    dedup={}
    for r in selected:
        key=round(num(r["i:jd"]),7)
        if key not in dedup or quality(r):dedup[key]=r
    rr=list(dedup.values());a=[r for r in rr if quality(r)]
    lim=[[num(r["i:jd"])-t0,num(r.get("i:diffmaglim"))] for r in rr if r.get("d:tag")=="upperlim"]
    return temporal_features([num(r["i:jd"])-t0 for r in a],
        [num(r["i:magpsf"]) for r in a],[num(r["i:sigmapsf"]) for r in a],lim,window)

def transform(rows):
    a=extract(rows)
    if a is None:raise ValueError("cohort mismatch")
    x,s,t0,_=a;t0+=2400000.5
    ext=[np.concatenate([band(rows,t0,b,0,3,"early") for b in (1,2)]),
         np.empty(0,np.float32),
         np.concatenate([band(rows,t0,b,-90,-1e-8,"history") for b in (1,2,3)]),
         band(rows,t0,3,0,3,"early"),
         np.concatenate([band(rows,t0,b,3+1e-8,30,"later") for b in (1,2,3)])]
    groups=[np.concatenate([x[lo:hi],e]) for (lo,hi),e in zip(s,ext)]
    edges=np.cumsum([0]+list(map(len,groups)))
    return np.concatenate(groups),np.array(list(zip(edges[:-1],edges[1:])))

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("datasets/aea/ztf_bts_expanded"));a=p.parse_args()
    d=np.load(a.root/"groups.npz",allow_pickle=False);want=set(d["ids"]);by=collections.defaultdict(list)
    for f in sorted((a.root/"raw").glob("*.request.json")):
        m=json.loads(f.read_text())
        if m["status"]!="ok":continue
        raw=f.with_name(f.name.replace(".request.json",".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=m["sha256"]:raise ValueError("archive integrity failure")
        for r in json.loads(raw):
            if r["i:objectId"] in want:by[r["i:objectId"]].append(r)
    out=[]
    for oid in d["ids"]:
        x,s=transform(by[oid]);out.append(x)
    np.savez_compressed(a.root/"temporal_groups.npz",x=np.array(out),y=d["y"],ids=d["ids"],years=d["years"],trigger_mjd=d["trigger_mjd"],slices=s)
    print("temporal",len(out),len(out[0]),s.tolist(),flush=True)
if __name__=="__main__":main()
