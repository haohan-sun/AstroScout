"""Select AEA policy on 2023, assess historical 2024/2025 without test selection."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from astroscout.aea import COSTS
from astroscout.aea_real_runtime import RealModel
from astroscout.aea_expected import ExpectedPolicy
from scripts.evaluate_aea_holdout import states,play,paired_bootstrap
from scripts.train_aea_real import metrics,balanced
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    d=np.load(a.root/"datasets/aea/ztf_bts_expanded/temporal_groups.npz");t=np.load(a.root/"datasets/aea/ztf_bts_holdout2025/temporal_groups.npz")
    assert set(d["ids"]).isdisjoint(t["ids"])
    va=np.flatnonzero(d["years"]==2023);te=np.flatnonzero(d["years"]==2024);runs=[]
    for seed in (20261128,20261129,20261130):
        cp=a.root/"aea-variants/phase3-boost-temporal"/f"model-day30-{seed}.npz"
        model=RealModel.load(cp);spl=np.load(cp.parent/f"splits-{seed}.npz")
        po=np.flatnonzero(np.isin(d["ids"],spl["policy"]))
        assert len(po)==len(spl["policy"]) and (d["years"][po]<=2022).all()
        dim=len(model.enc.mean)
        P,_=states(model,d["x"][po,:dim],np.zeros((len(po),4),bool))
        V,_=states(model,d["x"][va,:dim],np.zeros((len(va),4),bool))
        # Keep a single object in one cross-fit fold. Failure scenarios are evaluated separately.
        bank={}
        for price in (.005,.02,.05):
            for reg in (.03,.2):
                q=ExpectedPolicy(price=price,reg=reg).fit(P,d["y"][po]);key=f"{price}-{reg}"
                q.save(a.out/f"policy-{seed}-{key}.npz");bank[key]=q
        def loss(p,y):return balanced(-np.log(np.maximum(p[np.arange(len(y)),y],1e-8)),y)
        choices={}
        for b in range(1,model.B+1):
            masks=[m for m in range(16) if sum(COSTS[j] for j in range(4) if m&(1<<j))<=b]
            mask=min(masks,key=lambda m:loss(V[m],d["y"][va]));cost=sum(COSTS[j] for j in range(4) if mask&(1<<j))
            sm=metrics(V[mask],d["y"][va],np.full(len(va),cost));opts=[]
            for key,q in bank.items():
                for margin in (0.,.03,.08):
                    pp,sp=q.play(V,b,margin);r=metrics(pp,d["y"][va],sp)
                    # Either validation accuracy/quality improvement with equal cost,
                    # or noninferior F1 and appreciable acquisition savings.
                    if r["macro_f1"]>=sm["macro_f1"]-.01 and r["mean_cost"]<=cost+.05 and r["balanced_logloss"]<=sm["balanced_logloss"]+.02:
                        improvement=(r["macro_f1"]-sm["macro_f1"])+.03*(cost-r["mean_cost"])
                        if improvement>.005:opts.append((improvement,key,margin,r))
            best=max(opts,key=lambda x:x[0]) if opts else None
            choices[str(b)]={"static_mask":mask,"static_cost":int(cost),"selected":"adaptive" if best else "static","policy":best[1] if best else None,"margin":best[2] if best else None,"validation_static":sm,"validation_adaptive":best[3] if best else None}
        selection=a.out/f"selection-{seed}.json"
        selection.write_text(json.dumps(choices,indent=2))
        sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        manifest={"checkpoint":sha(cp),"classifier":sha(cp.with_suffix(".classifier.json")),"selection":sha(selection),
                  "policies":{k:sha(a.out/f"policy-{seed}-{k}.npz") for k in bank}}
        (a.out/f"manifest-{seed}.json").write_text(json.dumps(manifest,indent=2))
        result={}
        for cohort,x,y in (("2024",d["x"][te],d["y"][te]),("2025",t["x"],t["y"])):
            P,Z=states(model,x[:,:dim],np.zeros((len(y),4),bool));rr={}
            for b in range(1,model.B+1):
                c=choices[str(b)];s=P[c["static_mask"]];sc=np.full(len(y),c["static_cost"])
                if c["selected"]=="adaptive":pp,sp=bank[c["policy"]].play(P,b,c["margin"])
                else:pp,sp=s,sc
                old,oc=play(P,Z,model,b,"conditional")
                rr[str(b)]={"selected":c["selected"],"new":metrics(pp,y,sp),"static":metrics(s,y,sc),"old":metrics(old,y,oc)}
                np.savez_compressed(a.out/f"pred-{seed}-{cohort}-{b}.npz",new=pp,static=s,old=old,spent=sp,truth=y)
            result[cohort]=rr
        runs.append({"seed":seed,"selection":choices,"results":result})
        print(seed,"selected",[(b,c["selected"]) for b,c in choices.items()],"B5",[(k,round(v["5"]["new"]["macro_f1"],4),round(v["5"]["new"]["mean_cost"],2)) for k,v in result.items()],flush=True)
    summary={}
    for cohort in ("2024","2025"):
        summary[cohort]={}
        for b in map(str,range(1,9)):
            summary[cohort][b]={k:{m:float(np.mean([r["results"][cohort][b][k][m] for r in runs])) for m in ("macro_f1","mean_cost","balanced_logloss")} for k in ("new","static","old")}
    (a.out/"metrics.json").write_text(json.dumps({"scope":"historical 2024/2025 evaluation; previously examined cohorts; policy fitted <=2022 and selection 2023 only","runs":runs,"summary":summary},indent=2,allow_nan=False))
    print("SUMMARY",json.dumps(summary),flush=True)
if __name__=="__main__":main()
