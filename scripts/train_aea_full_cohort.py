"""Re-evaluate adaptive logical evidence acquisition on the full 289-object 2025 cohort.
The 2025 cohort has already been reported; this is comparative retrospective analysis,
not a newly independent blind test. All fitting/selection uses 2020–2023 only.
"""
import argparse,json,hashlib,itertools
from pathlib import Path
import numpy as np
from astroscout.aea import COSTS,entropy
from astroscout.aea_real_runtime import RealModel
from scripts.evaluate_aea_holdout import states,play,paired_bootstrap
from scripts.train_aea_real import metrics,balanced
SEEDS=(20261128,20261129,20261130)
def features(p,z):return np.concatenate([z,p,entropy(p.reshape(-1,p.shape[-1])).reshape(*p.shape[:2],1)],axis=-1)
class Value:
    def fit(self,f,p,y,costs,price=.025,reg=.15):
        n=len(costs);M=1<<n;B=int(sum(costs));N=len(y)
        w=(np.bincount(y,minlength=5)+1.)**(-.5);w=w[y]/np.mean(w[y])
        reward=np.log(np.maximum(p[:,np.arange(N),y],1e-7))*w[None]+.25*(p.argmax(-1)==y[None])*w[None]
        V=np.zeros((M,B+1,N));self.models={}
        for m in reversed(range(M)):
            for b in range(B+1):
                V[m,b]=reward[m]
                for a in range(n):
                    if m&(1<<a) or costs[a]>b:continue
                    V[m,b]=np.maximum(V[m,b],V[m|(1<<a),b-costs[a]]-price*costs[a])
        for m in range(M):
            keys=[(b,a) for b in range(B+1) for a in range(n) if not m&(1<<a) and costs[a]<=b]
            if not keys:continue
            mu=f[m].mean(0);sd=f[m].std(0);sd[sd<1e-5]=1.
            X=np.clip((f[m]-mu)/sd,-6,6)
            Y=np.stack([V[m|(1<<a),b-costs[a]]-price*costs[a]-reward[m] for b,a in keys],1)
            intercept=Y.mean(0);Y-=intercept
            # Dual ridge. Per-state fit only observed features and future
            # outcomes of the training cohort, not of any test object.
            coef=X.T@np.linalg.solve(X@X.T+np.eye(N)*N*reg,Y)
            self.models[m]=(mu,sd,keys,intercept,coef)
        return self
    def play(self,f,p,costs,budget,margin=0):
        N=p.shape[1];m=np.zeros(N,int);b=np.full(N,budget,int);active=np.ones(N,bool)
        for _ in range(len(costs)):
            old=m.copy();oldb=b.copy()
            for mask in np.unique(old[active]):
                ix=np.flatnonzero(active&(old==mask))
                if mask not in self.models:active[ix]=False;continue
                mu,sd,keys,intercept,coef=self.models[mask]
                q=np.clip((f[mask,ix]-mu)/sd,-6,6)@coef+intercept
                for budget_left in np.unique(oldb[ix]):
                    ii=np.flatnonzero(oldb[ix]==budget_left);allowed=[j for j,(bb,a) in enumerate(keys) if bb==budget_left]
                    if not allowed:active[ix[ii]]=False;continue
                    mat=q[np.ix_(ii,allowed)];arg=mat.argmax(1);v=mat[np.arange(len(ii)),arg]
                    for a in range(len(costs)):
                        jj=ix[ii[(v>margin)&(np.array([keys[allowed[j]][1] for j in arg])==a)]]
                        m[jj]|=1<<a;b[jj]-=costs[a]
                    active[ix[ii[v<=margin]]]=False
        return p[m,np.arange(N)],budget-b
    def save(self,path):
        np.savez_compressed(path,**{f"m{m}_{k}":np.asarray(x) for m,params in self.models.items() for k,x in enumerate(params)})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a=a.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);root=a.root
    dp=root/"datasets/aea/ztf_bts_expanded/temporal_groups.npz";tp=root/"datasets/aea/ztf_bts_holdout2025/temporal_groups.npz"
    d=np.load(dp);t=np.load(tp);assert set(d["ids"]).isdisjoint(t["ids"]) and (t["years"]==2025).all()
    val=np.flatnonzero(d["years"]==2023);testy=t["y"];costs=COSTS[:4];B=int(costs.sum());runs=[];preds={}
    for seed in SEEDS:
        cp=root/"aea-variants/phase3-boost-temporal"/f"model-day30-{seed}.npz"
        ss=np.load(cp.parent/f"splits-{seed}.npz");po=np.flatnonzero(np.isin(d["ids"],ss["policy"]))
        assert len(po)==len(ss["policy"]) and set(po).isdisjoint(val) and (d["years"][po]<=2022).all()
        model=RealModel.load(cp);dim=model.enc.slices[-1,1]
        p,z=states(model,d["x"][:,:dim],np.zeros((len(d["y"]),4),bool))
        f=features(p,z);yv=d["y"][val]
        candidates={}
        for price in (.01,.025,.05):
            q=Value().fit(f[:,po],p[:,po],d["y"][po],costs,price=price)
            q.save(a.out/f"value-{seed}-{price}.npz")
            for margin in (0.,.05,.1):candidates[(price,margin)]=q
        selections={}
        def loss(pred,y):return float(balanced(-np.log(np.maximum(pred[np.arange(len(y)),y],1e-8)),y))
        for budget in range(1,B+1):
            masks=[m for m in range(16) if sum(costs[j] for j in range(4) if m&(1<<j))<=budget]
            mask=min(masks,key=lambda m:loss(p[m,val],yv))
            staticcost=sum(costs[j] for j in range(4) if mask&(1<<j));sv=p[mask,val];sm=metrics(sv,yv,np.full(len(val),staticcost))
            opts=[]
            for k,q in candidates.items():
                pp,sp=q.play(f[:,val],p[:,val],costs,budget,k[1]);m=metrics(pp,yv,sp)
                if m["macro_f1"]>=sm["macro_f1"] and m["mean_cost"]<=sm["mean_cost"]+.05:opts.append((loss(pp,yv),k,m))
            best=min(opts,key=lambda x:x[0]) if opts else None
            accept=best is not None and best[0]+.01<loss(sv,yv)
            selections[str(budget)]={"mask":mask,"static_validation":sm,"adaptive":list(best[1]) if accept else None,"adaptive_validation":best[2] if best else None}
        # Freeze selection before reading test features.
        (a.out/f"selection-{seed}.json").write_text(json.dumps(selections,indent=2,allow_nan=False))
        p,z=states(model,t["x"][:,:dim],np.zeros((len(testy),4),bool));f=features(p,z);rr={}
        for b in range(1,B+1):
            choice=selections[str(b)];mask=choice["mask"];sc=np.full(len(testy),sum(costs[j] for j in range(4) if mask&(1<<j)));sp=p[mask]
            if choice["adaptive"] is None:pp,ss=sp,sc;kind="static"
            else:k=tuple(choice["adaptive"]);pp,ss=candidates[k].play(f,p,costs,b,k[1]);kind="adaptive"
            old,oldcost=play(p,z,model,b,"conditional")
            rr[str(b)]={"selected":kind,"ours":metrics(pp,testy,ss),"static":metrics(sp,testy,sc),"previous_conditional":metrics(old,testy,oldcost)}
            for name,v in (("ours",pp),("static",sp),("previous",old)):preds.setdefault((b,name),[]).append(v)
            np.savez_compressed(a.out/f"predictions-{seed}-{b}.npz",ids=t["ids"],truth=testy,ours=pp,static=sp,previous=old,cost=ss,static_cost=sc)
        runs.append({"seed":seed,"checkpoint_sha256":sha(cp),"policy_n":len(po),"validation_n":len(val),"results":rr})
        print(seed,"B5",rr["5"],flush=True)
    summary={}
    for b in range(1,B+1):
        summary[str(b)]={k:float(np.mean([r["results"][str(b)][k]["macro_f1"] for r in runs])) for k in ("ours","static","previous_conditional")}
        summary[str(b)]["paired_vs_static"]=paired_bootstrap(np.asarray(preds[b,"ours"]),np.asarray(preds[b,"static"]),testy,reps=2000)
    (a.out/"metrics.json").write_text(json.dumps({"scope":"previously reported 2025 holdout; retrospective revision, no test-based selection","test_n":len(testy),"dev_sha256":sha(dp),"test_sha256":sha(tp),"runs":runs,"summary":summary},indent=2,allow_nan=False))
    print("SUMMARY",summary,flush=True)
if __name__=="__main__":main()
