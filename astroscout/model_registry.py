"""Chronological model registry: immutable candidates, independent shadow admission.

No synthetic or pseudo labels can autonomously promote a model. The current
ZTF replay ranker is experimental; the scientific policy is model-independent.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from datetime import datetime,timezone
from pathlib import Path
from . import review_priority as rank
from .candidate_review import digest
from .review_agent import atomic,read

def hash_files(trace):
    names=("labels.json","observations.csv","sampled-background.json")
    manifest=read(trace/"manifest.json")
    hashes={name:hashlib.sha256((trace/name).read_bytes()).hexdigest() for name in names}
    for name,sha in manifest.get("files",{}).items():
        if name in hashes and hashes[name]!=sha:
            raise ValueError("frozen training trace checksum mismatch")
    return hashes

def train(trace,root):
    hashes=hash_files(trace)
    rows=rank.build(trace)
    model=rank.fit(rows)
    record={"type":"experimental_ztf_priority","model":model,"data_hashes":hashes,
            "scope":"positive vs sampled unlabeled; not astrophysical ground truth",
            "training_groups":[r[1] for r in rows],
            "trained_utc":datetime.now(timezone.utc).isoformat()}
    model_id=digest({"model":model,"data_hashes":hashes})
    target=root/"candidates"/(model_id+".json")
    if not target.exists():
        atomic(target,record)
    return model_id,record

def paired_shadow(candidate,champion,observations):
    """Prospective evaluation only. One row per object with independently
    confirmed labels, all predictions made before label release."""
    from .candidate_review import instant
    import numpy as np
    seen=set()
    output=[]
    for x in observations:
        group=x.get("oid")
        if not group or group in seen or group in candidate.get("training_groups",[]) or group in champion.get("training_groups",[]):
            raise ValueError("duplicate or training group in evaluation")
        if x.get("label_source")!="independent_confirmed" or type(x.get("label")) is not int or x["label"] not in (0,1):
            raise ValueError("independent binary labels required")
        observed=instant(x["prediction_utc"]); released=instant(x["label_available_utc"])
        if observed>=released or observed<instant(candidate["trained_utc"]) or observed<instant(champion["trained_utc"]):
            raise ValueError("nonprospective prediction")
        a,b=x["candidate_score"],x["champion_score"]
        if not all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in (a,b)):
            raise ValueError("invalid scores")
        seen.add(group)
        output.append((x["label"],a,b))
    y=np.asarray([r[0] for r in output])
    if len(y)<100 or sum(y==1)<30 or sum(y==0)<30:
        return {"admitted":False,"reason":"insufficient_independent_labels","n":len(y)}
    def auc(z):
        a=z[y==1]; b=z[y==0]
        return float(((a[:,None]>b).sum()+.5*(a[:,None]==b).sum())/(len(a)*len(b)))
    def rec(z):
        k=max(1,len(z)//4)
        order=np.argsort(-z,kind="stable")[:k]
        return float(y[order].sum()/y.sum())
    a=np.asarray([r[1] for r in output]); b=np.asarray([r[2] for r in output])
    ma,mb,ra,rb=auc(a),auc(b),rec(a),rec(b)
    # Paired stratified bootstrap confidence bound, frozen seed.
    rng=np.random.default_rng(20261203)
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    deltas=[]
    for _ in range(1000):
        pp=rng.choice(pos,len(pos),replace=True); nn=rng.choice(neg,len(neg),replace=True)
        def zauc(z):
            return float(((z[pp,None]>z[nn]).sum()+.5*(z[pp,None]==z[nn]).sum())/(len(pp)*len(nn)))
        deltas.append(zauc(a)-zauc(b))
    lower=float(np.quantile(deltas,.025))
    return {"admitted":bool(lower>0 and ra>=rb),"n":len(y),"positive":int(y.sum()),
            "candidate_auc":ma,"champion_auc":mb,"candidate_top_quartile_recall":ra,
            "champion_top_quartile_recall":rb,"auc_delta_lower_95":lower,
            "reason":"paired_shadow_gate"}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace",type=Path,default=Path("research/verification-replay/trace_rest"))
    p.add_argument("--models",type=Path,required=True)
    a=p.parse_args(argv)
    mid,r=train(a.trace,a.models)
    print(json.dumps({"candidate":mid,"model":r["model"],"production_promoted":False}))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
