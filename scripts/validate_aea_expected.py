"""Validate frozen AEA callback parity and provider failures on archived feature groups."""
import argparse,json
from pathlib import Path
import numpy as np
from astroscout.aea_expected import ExpectedRuntime
from astroscout.aea_runtime import EvidenceResult
from scripts.evaluate_aea_holdout import states,paired_bootstrap
from scripts.train_aea_real import metrics
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);ap.add_argument("--policy",type=Path,required=True);a=ap.parse_args()
    d=np.load(a.root/"datasets/aea/ztf_bts_holdout2025/temporal_groups.npz")
    runs=[];preds=[]
    for seed in (20261128,20261129,20261130):
        cp=a.root/"aea-variants/phase3-boost-temporal"/f"model-day30-{seed}.npz";rt=ExpectedRuntime(cp,a.policy,seed);m=rt.model
        p,_=states(m,d["x"],np.zeros((len(d["y"]),4),bool));ch=rt.choices["6"]
        static=p[ch["static_mask"]];sc=np.full(len(d["y"]),ch["static_cost"])
        if ch["selected"]=="adaptive":expected,spent=rt.bank[ch["policy"]].play(p,6,ch["margin"])
        else:expected,spent=static,sc
        preds.append((expected,static,spent,sc))
        sample=np.linspace(0,len(d["y"])-1,24,dtype=int)
        for i in sample:
            x=d["x"][i];calls=[]
            def get(j,fail=False):
                def f():
                    calls.append(j)
                    if fail and j==1:raise TimeoutError("controlled provider failure")
                    lo,hi=m.enc.slices[j+1];return EvidenceResult("ok",x[lo:hi],provenance="archived labelled feature group")
                return f
            initial=x[:m.enc.slices[0,1]]
            r=rt.run(initial,{k:get(j) for j,k in enumerate(m.actions)},6)
            assert r["spent"]==spent[i] and np.allclose(list(r["posterior"].values()),expected[i],atol=1e-5),r
            assert len(calls)==len(set(calls)) and not r["report_allowed"]
            calls.clear();r=rt.run(initial,{k:get(j,True) for j,k in enumerate(m.actions)},6)
            assert 0<=r["spent"]<=6 and len(calls)==len(set(calls)) and not r["report_allowed"]
            assert np.isfinite(list(r["posterior"].values())).all()
        # Full vectorized failure simulation, using the same policy scores.
        fail=np.random.default_rng(seed+101).random((len(d["y"]),4))<.25
        pf,_=states(m,d["x"],fail)
        if ch["selected"]=="adaptive":fp,fs=rt.bank[ch["policy"]].play(pf,6,ch["margin"])
        else:fp,fs=pf[ch["static_mask"]],sc
        runs.append({"seed":seed,"callback_cases":len(sample)*2,"failure_25pct":metrics(fp,d["y"],fs),"failure_static":metrics(pf[ch["static_mask"]],d["y"],sc)})
    delta=paired_bootstrap(np.array([x[0] for x in preds]),np.array([x[1] for x in preds]),d["y"],reps=2000)
    cost=np.mean(np.array([x[2]-x[3] for x in preds]),axis=0)
    rng=np.random.default_rng(3921);ci=np.quantile([cost[rng.integers(0,len(cost),len(cost))].mean() for _ in range(2000)],[.025,.975])
    report={"scope":"archived 2025 feature callbacks, injected timeout checks; no live survey collection or discovery claims","runs":runs,"paired_f1":delta,"mean_cost_delta":float(cost.mean()),"cost_delta_ci95":ci.tolist()}
    (a.policy/"runtime-validation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("RUNTIME",sum(r["callback_cases"] for r in runs),"paired",delta,"cost",report["mean_cost_delta"],report["cost_delta_ci95"],"failure",[(r["seed"],r["failure_25pct"]["macro_f1"],r["failure_static"]["macro_f1"]) for r in runs],flush=True)
if __name__=="__main__":main()
