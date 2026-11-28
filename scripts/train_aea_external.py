"""Train external evidence residual and latency policy; 2025 test never fits models."""
import argparse,hashlib,itertools,json
from pathlib import Path
import numpy as np
from astroscout.aea_external_policy import (Prior,ExternalClassifier,ExternalAEA,fit_policies,get_states,replay,CLASSES,TICK_SECONDS)
from astroscout.aea_external import ACTIONS,fetch_features
from scripts.train_aea_real import metrics,balanced
from scripts.evaluate_aea_holdout import paired_bootstrap

def split(y,years,seed):
    rng=np.random.default_rng(seed);tr=[];po=[];va=[]
    for c in range(5):
        ix=rng.permutation(np.flatnonzero((years==2024)&(y==c)));n=len(ix)
        a=max(1,int(.55*n));b=min(n-1,max(a+1,int(.8*n)))
        tr.extend(ix[:a]);po.extend(ix[a:b]);va.extend(ix[b:])
    return tuple(np.array(i,int) for i in (tr,po,va,np.flatnonzero(years==2025)))
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,default=Path("datasets/aea/external_pilot"));p.add_argument("--prior",type=Path,default=Path("outputs/aea/phase3-stats"));p.add_argument("--out",type=Path,default=Path("outputs/aea/final-external"));p.add_argument("--skip-live",action="store_true");a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    d=np.load(a.data/"external.npz",allow_pickle=False);x,y,years,failed,seconds,slices=(d[k] for k in ("x","y","years","failed","seconds","slices"))
    if not np.isfinite(seconds).all() or (seconds<=0).any():raise ValueError("invalid recorded seconds")
    paths=[a.prior/f"model-day3-{s}.npz" for s in (20261128,20261129,20261130)]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    prot={"data_sha256":sha(a.data/"external.npz"),"prior_hashes":[sha(p) for p in paths],"seeds":[20261128,20261129,20261130],"training_year":2024,"test_year":2025,"budgets_seconds":[6,10,15,20,30],"cost_estimator":"p80 on 2024 development only, rounded up to 2s ticks","primary_budget_seconds":15,"primary_comparator":"static","scope":"retrospective separate-provider acquisition; observed request times; conditional policy based on estimated costs; soft wall-clock budget"}
    pp=a.out/"protocol.json";pp.write_text(json.dumps(prot,indent=2))
    prior=Prior(paths);probs=prior.predict(x[:,:30]);dev=np.flatnonzero(years==2024)
    costs=np.maximum(1,np.ceil(np.quantile(seconds[dev],.8,axis=0)/TICK_SECONDS)).astype(int)
    print("cost ticks",dict(zip(ACTIONS,map(int,costs))),flush=True)
    runs=[];preds={};spends={}
    for seed in prot["seeds"]:
        tr,po,va,te=split(y,years,seed)
        assert len(np.unique(np.concatenate([tr,po,va,te])))==len(y)
        def logloss(p,yy):return balanced(-np.log(np.maximum(p[np.arange(len(yy)),yy],1e-8)),yy)
        # Choose regularization on development only.
        def score(c):
            pv,_=get_states(c,x[va],failed[va],probs[va])
            return np.mean([logloss(p,y[va]) for p in pv])
        clf=min([ExternalClassifier.fit(x,failed,probs,y,tr,slices,r) for r in (.1,.3,1.)],key=score)
        ps,z=get_states(clf,x[po],failed[po],probs[po]);pol,n=fit_policies(z,ps,y[po],costs,seed)
        pv,zv=get_states(clf,x[va],failed[va],probs[va]);pt,zt=get_states(clf,x[te],failed[te],probs[te])
        orders=list(itertools.permutations(range(3)));out={}
        def evaluate(p,spent,masks,counts,yy,budget):
            return {**metrics(p,yy,spent),"overrun_rate":float(np.mean(spent>budget)),"actions":dict(zip(ACTIONS,map(int,counts))),"mean_queries":float(sum(counts)/len(yy))}
        for b in prot["budgets_seconds"]:
            def vloss(kind,order,subset=None):
                return logloss(replay(pv,zv,seconds[va],costs,b,kind,order=order,subset=subset)[0],y[va])
            order=min(orders,key=lambda o:vloss("fixed",o))
            # Strong static subset: select any estimated-affordable group set and order.
            combos=[(m,o) for m in range(8) if sum(costs[j]*TICK_SECONDS for j in range(3) if m&(1<<j))<=b for o in orders]
            subset,so=min(combos,key=lambda v:vloss("static",v[1],v[0]))
            rr={}
            for name in ("fixed","static","random","myopic","entropy","conditional"):
                p,s,m,c=replay(pt,zt,seconds[te],costs,b,name,policy=pol.get(name),order=so if name=="static" else order,subset=subset,seed=seed)
                rr[name]=evaluate(p,s,m,c,y[te],b)
                preds.setdefault((str(b),name),[]).append(p);spends.setdefault((str(b),name),[]).append(s)
            out[str(b)]=rr
        initial=metrics(pt[0],y[te],np.zeros(len(te)));full=metrics(pt[-1],y[te],seconds[te].sum(1))
        cp=a.out/f"external-{seed}.npz";ExternalAEA(prior,clf,pol["conditional"],costs).save(cp)
        np.savez_compressed(a.out/f"splits-{seed}.npz",train=d["ids"][tr],policy=d["ids"][po],validation=d["ids"][va],test=d["ids"][te])
        runs.append({"seed":seed,"splits":dict(zip(("classifier","policy","validation","test"),map(len,(tr,po,va,te)))),"policy_states":n,"initial":initial,"full":full,"budgets":out})
        print("seed",seed,"initial/full",round(initial["macro_f1"],3),round(full["macro_f1"],3),"15s",[(k,round(v["macro_f1"],3),round(v["mean_cost"],2)) for k,v in out["15"].items()],flush=True)
    report={"protocol_sha256":sha(pp),"actions":ACTIONS,"estimated_cost_seconds":dict(zip(ACTIONS,map(float,costs*TICK_SECONDS))),"test_classes":dict(zip(CLASSES,map(int,np.bincount(y[years==2025],minlength=5)))),"provider_success":dict(zip(ACTIONS,map(int,(~failed).sum(0)))),"objects":len(y),"runs":runs}
    ytest=y[np.flatnonzero(years==2025)]
    report["paired_bootstrap"]={}
    for b in map(str,prot["budgets_seconds"]):
        report["paired_bootstrap"][b]={}
        for k in ("static","fixed"):
            z=paired_bootstrap(np.array(preds[b,"conditional"]),np.array(preds[b,k]),ytest)
            costdelta=np.mean(np.array(spends[b,"conditional"])-np.array(spends[b,k]),axis=0)
            rng=np.random.default_rng(3921);groups=[np.flatnonzero(ytest==i) for i in range(5)]
            delta=[float(np.mean(costdelta[np.concatenate([rng.choice(g,len(g),replace=True) for g in groups if len(g)])])) for _ in range(500)]
            z["mean_seconds_difference"]=float(costdelta.mean());z["seconds_ci95"]=list(map(float,np.quantile(delta,[.025,.975])))
            report["paired_bootstrap"][b][k]=z
    (a.out/"metrics.json").write_text(json.dumps(report,indent=2))
    # Actual learned callback execution on a known development object, no reporting.
    if a.skip_live:return
    obj=json.loads((a.data/"objects.json").read_text())[0]
    model=ExternalAEA.load(a.out/"external-20261128.npz",paths)
    providers={k:(lambda k=k:fetch_features(a.out/"live_cache",k,obj)[0]) for k in ACTIONS}
    r=model.run(x[0,:30],providers,15.)
    (a.out/"live_trace.json").write_text(json.dumps(r,indent=2))
    print("LIVE",r["wall_seconds"],[(v["action"],v["status"]) for v in r["actions"]],flush=True)
if __name__=="__main__":main()
