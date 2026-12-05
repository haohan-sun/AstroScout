"""Replay one time-held-out BTS object through actual feature-provider callbacks."""
import argparse,json
from pathlib import Path
import numpy as np
from astroscout.aea_real_runtime import RealModel
from astroscout.aea_runtime import EvidenceResult
def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--data",type=Path,required=True);p.add_argument("--splits",type=Path,required=True)
    p.add_argument("--test-index",type=int,default=0);p.add_argument("--budget",type=int,default=5)
    p.add_argument("--policy",choices=["conditional","aea","myopic","entropy"],default="conditional")
    p.add_argument("--expected-dir",type=Path);p.add_argument("--seed",type=int,default=20261128)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.expected_dir:
        from astroscout.aea_expected import ExpectedRuntime
        rt=ExpectedRuntime(a.checkpoint,a.expected_dir,a.seed)
        m=rt.model
    else:rt=None;m=RealModel.load(a.checkpoint,a.policy)
    d=np.load(a.data,allow_pickle=False)
    ids=np.load(a.splits,allow_pickle=False)["test"];oid=ids[a.test_index];idx=np.flatnonzero(d["ids"]==oid)
    if len(idx)!=1:raise ValueError("test object not uniquely present")
    if not np.array_equal(m.enc.slices,d["slices"][:m.n+1]):raise ValueError("checkpoint/data group mismatch")
    i=idx[0];x=d["x"][i];s=d["slices"]
    def get(j):
        lo,hi=s[j+1]
        return lambda:EvidenceResult("ok",x[lo:hi],provenance="archived Fink feature group")
    r=(rt or m).run(x[:s[0,1]],{k:get(j) for j,k in enumerate(m.actions)},a.budget)
    r.update(object_id=str(oid),true_class=m.classes[int(d["y"][i])],mode=f"day{3 if m.n==3 else 30}")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2),encoding="utf8")
    print("replay",r["mode"],r["advisory_class"],r["spent"],[x["action"] for x in r["actions"]])
if __name__=="__main__":main()
