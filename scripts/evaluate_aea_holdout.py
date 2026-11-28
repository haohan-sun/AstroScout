"""Frozen phase-3 checkpoint evaluation on a subsequent, disjoint BTS cohort.

Protocol and checkpoint hashes are written before inspecting the holdout metrics.
Fixed and static baselines are chosen using 2023 validation only. The
three seeds share test objects: average predictions/metrics by seed, and
bootstrap paired object-level differences, not independent seeds.
"""
import argparse,hashlib,itertools,json
from pathlib import Path
import numpy as np
from astroscout.aea import status_for,COSTS,entropy,softmax
from astroscout.aea_real_runtime import RealModel
from scripts.train_aea_real import metrics,allowed,balanced
from scripts.prepare_aea_real import ACTIONS

REPS={"stats":"groups.npz","temporal":"temporal_groups.npz","boost":"groups.npz","boost-temporal":"temporal_groups.npz"}
POLICIES=("fixed","static_subset","random","entropy","myopic","aea","conditional")
SEEDS=(20261128,20261129,20261130)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def states(model,x,fail):
    z=np.array([model.enc.transform(x,status_for(m,len(x),fail)) for m in range(1<<model.n)])
    raw=model.classifier(z.reshape(-1,z.shape[-1])).reshape(len(z),len(x),len(model.classes))
    return softmax(raw/model.temp),z
def play(p,z,model,budget,kind,order=None,mask=None,seed=0):
    N=p.shape[1];n=model.n;m=np.zeros(N,int);sp=np.zeros(N,int);active=np.ones(N,bool);rng=np.random.default_rng(seed)
    if kind=="static_subset":
        m[:]=mask;sp[:]=sum(int(COSTS[j]) for j in range(n) if mask&(1<<j))
    else:
        for _ in range(n):
            old=m.copy();rem=budget-sp
            for k in np.unique(old[active]):
                for b in np.unique(rem[active&(old==k)]):
                    ix=np.flatnonzero(active&(old==k)&(rem==b));aa=allowed(int(k),int(b),n)
                    if not aa:active[ix]=False;continue
                    if kind=="fixed":a=np.full(len(ix),next(j for j in order if j in aa))
                    elif kind=="random":a=rng.choice(aa,len(ix))
                    else:
                        inp=np.column_stack([z[k,ix],p[k,ix],entropy(p[k,ix]),np.full(len(ix),b/model.B,np.float32)])
                        q=model.policy.predict(inp);q[:,[j for j in range(4) if j not in aa]]=-np.inf
                        a=q.argmax(1);stop=q[np.arange(len(ix)),a]<=0
                        active[ix[stop]]=False;ix=ix[~stop];a=a[~stop]
                    for j in aa:
                        jj=ix[a==j];m[jj]|=1<<j;sp[jj]+=int(COSTS[j])
    assert np.all(sp<=budget)
    return p[m,np.arange(N)],sp

def paired_bootstrap(a,b,y,seed=3921,reps=500):
    # a,b are seed x object x class; same test draw for every seed and method.
    rng=np.random.default_rng(seed);preda=a.argmax(-1);predb=b.argmax(-1);C=a.shape[-1]
    def f1(pred,ix):
        yp=y[ix];pr=pred[:,ix]
        tp=np.array([((pr==c)&(yp==c)).sum(1) for c in range(C)])
        den=np.array([(pr==c).sum(1)+(yp==c).sum() for c in range(C)])
        return float((2*tp/np.maximum(den,1)).mean())
    ix0=np.arange(len(y));d=f1(preda,ix0)-f1(predb,ix0);vals=[]
    groups=[np.flatnonzero(y==c) for c in range(C)]
    for _ in range(reps):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups if len(g)])
        vals.append(f1(preda,ix)-f1(predb,ix))
    return {"difference":d,"ci95":[float(x) for x in np.quantile(vals,[.025,.975])],"resamples":reps}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--dev",type=Path,default=Path("datasets/aea/ztf_bts_expanded"));ap.add_argument("--test",type=Path,default=Path("datasets/aea/ztf_bts_holdout2025"));ap.add_argument("--root",type=Path,default=Path("outputs/aea"));ap.add_argument("--out",type=Path,default=Path("outputs/aea/final-holdout"));a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    dd=np.load(a.dev/"groups.npz");tt=np.load(a.test/"groups.npz")
    assert set(dd["ids"]).isdisjoint(tt["ids"]) and (tt["years"]==2025).all()
    # Verify against the entire selected catalog, not only retained development rows.
    old=json.loads((a.dev/"labels.json").read_text());new=json.loads((a.test/"labels.json").read_text())
    assert {r["oid"] for r in old}.isdisjoint(r["oid"] for r in new)
    assert {r["tns"] for r in old}.isdisjoint(r["tns"] for r in new)
    # The frozen checkpoints are copied by hash, never retrained on this cohort.
    hashes={}
    for rep in REPS:
        for mode in ("day3","day30"):
            for seed in SEEDS:
                p=a.root/f"phase3-{rep}"/f"model-{mode}-{seed}.npz";hashes[str(p)]=sha(p)
                if rep.startswith("boost"):q=p.with_suffix(".classifier.json");hashes[str(q)]=sha(q)
    protocol={"schema":"frozen-v0.4-holdout-v1","checkpoints":hashes,"test_data_sha256":{r:sha(a.test/f) for r,f in REPS.items()},"test_year":2025,"policies":POLICIES,"seeds":SEEDS,"primary_representation":"boost-temporal","primary_mode":"day30","primary_budget":5,"primary_failure_rate":0.0,"primary_comparator":"static_subset","bootstrap":"paired stratified objects, 500 draws; not seed independence","selection":"all existing representations, no retraining; baseline orders/subsets selected only on 2023 validation","scope":"retrospective alert-group replay, logical evidence costs, no real network latency"}
    pp=a.out/"protocol.json"
    if pp.exists() and json.loads(pp.read_text())!=json.loads(json.dumps(protocol)):raise ValueError("protocol differs from frozen file")
    pp.write_text(json.dumps(protocol,indent=2))
    result={"protocol_sha256":sha(pp),"test_objects":len(tt["y"]),"test_classes":dict(zip(("SN_Ia","SN_II","SN_Ibc","SLSN","TDE"),map(int,np.bincount(tt["y"],minlength=5)))),"results":{}}
    for rep,file in REPS.items():
        dev=np.load(a.dev/file);test=np.load(a.test/file);y=test["y"];val=np.flatnonzero(dev["years"]==2023)
        assert np.array_equal(test["ids"],tt["ids"])
        result["results"][rep]={}
        for mode,n in (("day3",3),("day30",4)):
            B=int(COSTS[:n].sum());budgets=range(1,B+1);N=len(y);preds={};spends={}
            for seed in SEEDS:
                cp=a.root/f"phase3-{rep}"/f"model-{mode}-{seed}.npz"
                m=RealModel.load(cp);dim=m.enc.slices[-1,1]
                pv,zv=states(m,dev["x"][val,:dim],np.zeros((len(val),4),bool));yv=dev["y"][val]
                orders={};masks={}
                def nll(pr):return balanced(-np.log(np.maximum(pr[np.arange(len(yv)),yv],1e-8)),yv)
                for b in budgets:
                    orders[b]=min(itertools.permutations(range(n)),key=lambda o:nll(play(pv,zv,m,b,"fixed",order=o)[0]))
                    masks[b]=min([k for k in range(1<<n) if sum(COSTS[j] for j in range(n) if k&(1<<j))<=b],key=lambda k:nll(pv[k]))
                models={k:RealModel.load(cp,k) for k in ("entropy","myopic","aea","conditional")}
                for rate in (0.,.25):
                    fail=np.random.default_rng(seed+101).random((N,4))<rate
                    ps,zs=states(m,test["x"][:,:dim],fail)
                    for b in budgets:
                        for k in POLICIES:
                            pr,sp=play(ps,zs,models.get(k,m),b,k,order=orders[b],mask=masks[b],seed=seed+9)
                            key=(str(rate),str(b),k);preds.setdefault(key,[]).append(pr);spends.setdefault(key,[]).append(sp)
                    for k,pr,cost in (("initial",ps[0],0),("full",ps[-1],B)):
                        key=(str(rate),k,k);preds.setdefault(key,[]).append(pr);spends.setdefault(key,[]).append(np.full(N,cost))
            out={}
            for (rate,b,k),p in preds.items():
                ss=spends[rate,b,k];mm=[metrics(v,y,s) for v,s in zip(p,ss)]
                v={name:{"mean":float(np.mean([r[name] for r in mm])),"std":float(np.std([r[name] for r in mm],ddof=1))} for name in ("macro_f1","accuracy","balanced_logloss","mean_cost","coverage_p80")}
                out.setdefault(rate,{}).setdefault(b,{})[k]=v
            for rate in ("0.0","0.25"):
                for b in map(str,budgets):
                    out[rate][b]["conditional_vs_static_bootstrap"]=paired_bootstrap(np.array(preds[rate,b,"conditional"]),np.array(preds[rate,b,"static_subset"]),y)
            result["results"][rep][mode]=out
            print(rep,mode,"full",round(out["0.0"]["full"]["full"]["macro_f1"]["mean"],4),"b5",[(k,round(out["0.0"]["5"][k]["macro_f1"]["mean"],4),round(out["0.0"]["5"][k]["mean_cost"]["mean"],3)) for k in POLICIES],flush=True)
    (a.out/"metrics.json").write_text(json.dumps(result,indent=2))
    print("COMPLETE",result["test_objects"],result["test_classes"],flush=True)
if __name__=="__main__":main()
