"""Positive/unlabeled replay ranking baseline, not a real-bogus classifier.

The sampled background is unlabeled. Evaluate recovery of recorded positives,
not astronomical precision. One observation per object, temporal split.
"""
from __future__ import annotations
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

FEATURES=("magpsf","sigmapsf","rb","drb","isdiffpos","fid")
MJD0=datetime(1858,11,17,tzinfo=timezone.utc)
def feature(row):
    values=[]
    for k in FEATURES:
        if k=="isdiffpos":
            v=1. if str(row.get(k)).lower() in ("1","t","true") else 0.
        else:
            try:
                v=float(row[k])
                if not np.isfinite(v):
                    return None
            except (KeyError,TypeError,ValueError):
                return None
        values.append(v)
    return values

def build(trace):
    labels=json.loads((trace/"labels.json").read_text(encoding="utf-8"))
    dates={r["oid"]:(datetime.fromisoformat(r["report_utc"])-MJD0).total_seconds()/86400
           for r in labels if r.get("type","").startswith("SN")}
    bg=set(json.loads((trace/"sampled-background.json").read_text(encoding="utf-8")))-dates.keys()
    first={}
    with (trace/"observations.csv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            oid=row["oid"]
            if oid not in dates and oid not in bg:
                continue
            t=float(row["mjd"])
            if oid in dates and t>=dates[oid]:
                continue
            x=feature(row)
            if x is not None and (oid not in first or t<first[oid][0]):
                first[oid]=(t,x)
    return sorted([(t,oid,x,int(oid in dates),dates.get(oid)) for oid,(t,x) in first.items()])

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))

def fit(rows):
    split=int(len(rows)*.7)
    test=rows[split:]
    cutoff=test[0][0]
    # Positive training labels must already be public before holdout starts.
    train=[r for r in rows[:split] if r[0]<cutoff and (r[4] is None or r[4]<cutoff)]
    if len({r[3] for r in train})<2 or len({r[3] for r in test})<2:
        raise ValueError("both classes required in both temporal partitions")
    x=np.asarray([r[2] for r in train],dtype=float)
    y=np.asarray([r[3] for r in train],dtype=float)
    mean=x.mean(0); std=np.maximum(x.std(0),1e-6)
    x=(x-mean)/std
    w=np.zeros(x.shape[1]); b=0.
    for _ in range(1000):
        err=sigmoid(x@w+b)-y
        w-=.03*(x.T@err/len(y)+.02*w)
        b-=.03*err.mean()
    scores=sigmoid((np.asarray([r[2] for r in test])-mean)/std@w+b)
    target=np.asarray([r[3] for r in test])
    a=scores[target==1]; c=scores[target==0]
    auc=float(((a[:,None]>c).sum()+.5*(a[:,None]==c).sum())/(len(a)*len(c)))
    top=np.argsort(-scores)[:max(1,len(test)//4)]
    return {"features":list(FEATURES),"mean":mean.tolist(),"scale":std.tolist(),"weights":w.tolist(),"bias":float(b),
            "scope":"ZTF recorded positive vs sampled unlabeled; not calibrated real-bogus",
            "train_objects":len(train),"test_objects":len(test),"train_recorded_positives":int(y.sum()),
            "test_recorded_positives":int(target.sum()),"proxy_auc":auc,
            "top_quartile_positive_recovery":float(target[top].sum()/target.sum()),
            "cutoff_mjd":cutoff,"excluded_late_training_labels":split-len(train)}

def predict(model,row):
    v=feature(row)
    if v is None or model["features"]!=list(FEATURES):
        return None
    return float(sigmoid((np.asarray(v)-model["mean"])/model["scale"]@np.asarray(model["weights"])+model["bias"]))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace",type=Path,default=Path("research/verification-replay/trace_rest"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(argv)
    model=fit(build(a.trace))
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(model,f,indent=2,allow_nan=False)
    print(json.dumps(model))
if __name__=="__main__":
    main()
