"""Standalone learned independent-provider execution on a known archive target.

The caller supplies the archived day-3 feature set and matching first-alert
coordinates/candid. No external LLM or report submission is involved.
"""
import argparse,json
from pathlib import Path
import numpy as np
from astroscout.aea_external_policy import ExternalAEA
from astroscout.aea_external import ACTIONS,fetch_features
def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True);p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--object-id",required=True);p.add_argument("--seconds",type=float,default=15)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    d=np.load(a.cohort/"groups.npz",allow_pickle=False);ix=np.flatnonzero(d["ids"]==a.object_id)
    if len(ix)!=1 or not np.array_equal(d["slices"][:2],[[0,22],[22,30]]):raise ValueError("archive initial feature schema or object mismatch")
    objs=[r for r in json.loads((a.cohort/"objects.json").read_text()) if r["oid"]==a.object_id]
    if len(objs)!=1:raise ValueError("object context mismatch")
    obj=objs[0];paths=[a.prior/f"model-day3-{s}.npz" for s in (20261128,20261129,20261130)]
    model=ExternalAEA.load(a.checkpoint,paths);a.out.mkdir(parents=True,exist_ok=True)
    tools={k:(lambda k=k:fetch_features(a.out/"cache",k,obj)[0]) for k in ACTIONS}
    result=model.run(d["x"][ix[0],:30],tools,a.seconds)
    (a.out/"trace.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
