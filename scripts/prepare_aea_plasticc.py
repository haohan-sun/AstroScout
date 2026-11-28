"""Prepare time-censored PLAsTiCC evidence groups from the official release."""
import argparse,csv,gzip,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from astroscout.aea import ACTIONS,CLASSES

LABELS={90:0,42:0,62:0,52:0,67:0,95:0,15:1,88:2,65:3,16:4,92:4,53:4,6:5,64:5}
MD5={"plasticc_train_lightcurves.csv.gz":"1aa1605908b5a6398bd46bf9120b6400","plasticc_train_metadata.csv.gz":"8c6b00fd503d6cf3d9a42bfb53046e0f"}

def band_features(a,band):
    a=a[a[:,1]==band]
    if not len(a):return [0]+[np.nan]*8
    t,f,e=a[:,0],a[:,2],a[:,3]
    signed=np.arcsinh(f/10)
    return [np.log1p(len(a)),np.log1p(np.ptp(t)),np.median(signed),np.max(signed),
            np.min(signed),np.std(signed),np.log1p(np.median(e)),
            np.median(f/e),np.mean(a[:,4])]

def extract(a,photoz,photozerr):
    a=np.asarray(a,dtype=float)
    a=a[np.isfinite(a).all(axis=1)&(a[:,3]>0)]
    # First positive detection in g/r defines the alert time; never use true_peakmjd.
    trigger=a[(a[:,4]>0)&(a[:,2]>0)&np.isin(a[:,1],[1,2])]
    if not len(trigger):return None
    t0=min(trigger[:,0]);t=a[:,0]-t0
    early=a[(t>=0)&(t<=3)]
    pre=a[t<0]
    late=a[(t>3)&(t<=30)]
    # Disjoint evidence groups, no measurements past day 30.
    groups=[sum((band_features(early,b) for b in [1,2]),[]),
            [photoz,photozerr],
            sum((band_features(pre,b) for b in range(6)),[]),
            sum((band_features(early,b) for b in [0,3,4,5]),[]),
            sum((band_features(late,b) for b in range(6)),[])]
    x=np.array(sum(groups,[]),np.float32)
    edges=np.cumsum([0]+list(map(len,groups)));slices=list(zip(edges[:-1],edges[1:]))
    return x,slices,t0

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("datasets/aea/plasticc"));p.add_argument("--output",type=Path,default=Path("datasets/aea/plasticc_groups.npz"));a=p.parse_args()
    for name,h in MD5.items():
        if hashlib.md5((a.root/name).read_bytes()).hexdigest()!=h:raise ValueError("checksum mismatch "+name)
    with gzip.open(a.root/"plasticc_train_metadata.csv.gz","rt") as f:meta={int(r["object_id"]):r for r in csv.DictReader(f)}
    rows=defaultdict(list)
    with gzip.open(a.root/"plasticc_train_lightcurves.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            rows[int(r["object_id"])].append([float(r[k]) for k in ("mjd","passband","flux","flux_err","detected_bool")])
    xs=[];ys=[];ids=[];ts=[];excluded=Counter()
    for oid,r in sorted(meta.items()):
        label=LABELS[int(r["target"])]
        z=float(r["hostgal_photoz"]);ze=float(r["hostgal_photoz_err"])
        if z<0:z=np.nan
        if ze<0:ze=np.nan
        if oid not in rows:excluded["missing_curve"]+=1;continue
        obj=extract(rows[oid],z,ze)
        if obj is None:excluded["no_positive_gr_trigger"]+=1;continue
        x,slices,t0=obj;xs.append(x);ys.append(label);ids.append(oid);ts.append(t0)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,x=np.array(xs),y=np.array(ys),ids=np.array(ids),trigger_mjd=np.array(ts),slices=np.array(slices))
    manifest={"source":"https://doi.org/10.5281/zenodo.2539456","simulation":True,"metadata_objects":len(meta),"objects":len(ids),"excluded":dict(excluded),"classes":dict(Counter(CLASSES[i] for i in ys)),"groups":["initial_gr_3d",*ACTIONS],"slices":np.array(slices).tolist(),"input_fields":["object_id","mjd","passband","flux","flux_err","detected_bool","hostgal_photoz","hostgal_photoz_err"],"label_mapping":LABELS,"cutoff_days":30,"costs":"experimental units; later photometry requires observation time"}
    a.output.with_suffix(".json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print(json.dumps(manifest),flush=True)
if __name__=="__main__":main()
