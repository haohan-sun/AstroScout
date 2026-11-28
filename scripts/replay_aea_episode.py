"""Run a trained policy on one archived held-out PLAsTiCC object."""
import argparse,json
from pathlib import Path
import numpy as np
from astroscout.aea import ACTIONS,CLASSES
from astroscout.aea_runtime import AcquisitionModel,EvidenceResult

def main():
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("datasets/aea/plasticc_groups.npz"))
    p.add_argument("--budget",type=int,default=5);p.add_argument("--test-index",type=int,default=0)
    p.add_argument("--fail",choices=ACTIONS);p.add_argument("--early-only",action="store_true")
    a=p.parse_args()
    d=np.load(a.data);test=np.load(a.run/"splits.npz")["test"]
    oid=test[a.test_index];idx=np.flatnonzero(d["ids"]==oid)[0];x=d["x"][idx];slices=d["slices"]
    model=AcquisitionModel.load(a.run/"models.npz")
    def provider(j,name):
        def run():
            lo,hi=slices[j+1]
            if a.fail==name:return EvidenceResult("failed",detail="injected failure")
            return EvidenceResult("ok",x[lo:hi],provenance="PLAsTiCC archived evidence group")
        return run
    providers={name:provider(j,name) for j,name in enumerate(ACTIONS)}
    available=set(ACTIONS)-({"later_photometry"} if a.early_only else set())
    result=model.run(x[:slices[0,1]],providers,a.budget,available=available)
    result.update(object_id=int(oid),true_class=CLASSES[int(d["y"][idx])],early_only=a.early_only)
    f=a.run/f"episode-{a.test_index}.json";f.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
