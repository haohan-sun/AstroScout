"""Validation-selected robust AEA. Train on 2024 only, evaluate 2025 retrospectively.
The 2025 cohort was used in the previous study, so it is not a new blind test.
"""
import argparse,itertools,json,hashlib
from pathlib import Path
import numpy as np
from astroscout.aea_external_policy import ExternalAEA,get_states,replay
from scripts.train_aea_external import split
from scripts.train_aea_real import metrics
from astroscout.aea_external_policy import TICK_SECONDS

class RidgeValue:
    def __init__(self,penalty=.1):
        self.penalty=penalty;self.models={}
    def fit(self,z,p,y,seconds,costs):
        # Per-object backward induction for training targets only. Actual future
        # provider results never enter a runtime feature vector.
        N=len(y);B=int(sum(costs));w=(np.bincount(y,minlength=5)+1)**(-.5);w=w[y]/np.mean(w[y])
        loss=-np.log(np.maximum(p[:,np.arange(N),y],1e-7))*w[None]
        # The reward combines balanced probability quality and class-balanced
        # correctness. Its penalty is an acquisition price, not a claim risk.
        reward=-loss+.5*(p.argmax(-1)==y[None])*w[None]
        value=np.zeros((8,B+1,N))
        for m in range(7,-1,-1):
            for b in range(B+1):
                value[m,b]=reward[m]
                for a in range(3):
                    if m&(1<<a) or costs[a]>b:continue
                    next_b=np.maximum(0,b-np.ceil(seconds[:,a]/TICK_SECONDS).astype(int))
                    q=value[m|(1<<a),next_b,np.arange(N)]-self.penalty*seconds[:,a]/TICK_SECONDS
                    target=q-reward[m]
                    x=z[m];mu=x.mean(0);sd=x.std(0);sd[sd<1e-5]=1
                    X=np.c_[np.ones(N),np.clip((x-mu)/sd,-6,6)]
                    reg=np.eye(X.shape[1])*max(1,N*.1);reg[0,0]=.1
                    coef=np.linalg.solve(X.T@X+reg,X.T@target)
                    self.models[m,b,a]=(mu,sd,coef)
                    value[m,b]=np.maximum(value[m,b],q)
        return self
    def evaluate(self,z,p,seconds,costs,budget,margin=0.):
        pred=[];spent=[];masks=[]
        for i in range(len(seconds)):
            m=0;s=0.
            for _ in range(3):
                b=min(int(sum(costs)),max(0,int((budget-s)//TICK_SECONDS)))
                qs=[]
                for a in range(3):
                    if (m,b,a) not in self.models:continue
                    mu,sd,c=self.models[m,b,a]
                    q=float(np.r_[1.,np.clip((z[m,i]-mu)/sd,-6,6)]@c)
                    qs.append((q,a))
                if not qs:break
                q,a=max(qs)
                if q<=margin:break
                m|=1<<a;s+=seconds[i,a]
                if s>=budget:break
            pred.append(p[m,i]);spent.append(s);masks.append(m)
        return np.asarray(pred),np.asarray(spent),np.asarray(masks)
    def save(self,path):
        np.savez_compressed(path,**{f"q{m}_{b}_{a}_{j}":x for (m,b,a),params in self.models.items() for j,x in enumerate(params)})

def score(p,y,spent,b):
    r=metrics(p,y,spent)
    # Select on development only. F1 is the primary scientific classification
    # metric, followed by balanced probability loss and cost.
    return (r["macro_f1"],-float(np.mean(-np.log(np.maximum(p[np.arange(len(y)),y],1e-7)))),-float(np.mean(spent)))

def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a=a.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);root=a.root
    path=root/"bts-external/external.npz";d=np.load(path,allow_pickle=False)
    x,y,years,failed,seconds,slices=[d[k] for k in ("x","y","years","failed","seconds","slices")]
    ids=d["ids"];costs=np.maximum(1,np.ceil(np.quantile(seconds[years==2024],.8,axis=0)/TICK_SECONDS)).astype(int)
    prior=[root/"aea-variants/phase3-stats"/f"model-day3-{i}.npz" for i in (20261128,20261129,20261130)]
    budgets=[6,10,15,20,30];runs=[]
    for seed in (20261128,20261129,20261130):
        tr,po,va,te=split(y,years,seed)
        cp=root/"bts-external-model"/f"external-{seed}.npz";m=ExternalAEA.load(cp,prior)
        ss=np.load(root/"bts-external-model"/f"splits-{seed}.npz",allow_pickle=False)
        for key,index in (("train",tr),("policy",po),("validation",va),("test",te)):
            if set(ss[key].tolist())!=set(ids[index].tolist()):raise ValueError("stored split differs")
        # The original residual classifier is frozen, trained on tr only.
        # Train new value functions on po and choose variant with va only.
        p,z=get_states(m.classifier,x,failed,m.prior.predict(x[:,:30]))
        options={}
        for pen in (.01,.025,.05):
            q=RidgeValue(pen).fit(z[:,po],p[:,po],y[po],seconds[po],costs)
            q.save(a.out/f"ridge-{seed}-{pen}.npz")
            for margin in (0.,.05,.10):options[(pen,margin)]=q
        results={}
        for b in budgets:
            def static(index,subset,order):
                return replay(p[:,index],z[:,index],seconds[index],costs,b,"static",order=order,subset=subset)[:3]
            combos=[(mask,order) for mask in range(8) if sum(costs[j]*TICK_SECONDS for j in range(3) if mask&(1<<j))<=b for order in itertools.permutations(range(3))]
            def stat_score(c):
                pp,sp,_=static(va,*c);return score(pp,y[va],sp,b)
            best=max(combos,key=stat_score)
            def adaptive(index,k):
                q=options[k];return q.evaluate(z[:,index],p[:,index],seconds[index],costs,b,k[1])
            def ad_score(k):
                pp,sp,_=adaptive(va,k);return score(pp,y[va],sp,b)
            key=max(options,key=ad_score)
            # Conservative validation-based switch: require improvement in
            # held-out development macro F1 without increased mean cost.
            sp0,ss0,_=static(va,*best);ap0,as0,_=adaptive(va,key)
            st=metrics(sp0,y[va],ss0);ad=metrics(ap0,y[va],as0)
            selected="adaptive" if ad["macro_f1"]>st["macro_f1"]+.01 and as0.mean()<=ss0.mean()+.1 else "static"
            sp,sc,sm=static(te,*best);ap,ac,am=adaptive(te,key)
            pred,cost,masks=(ap,ac,am) if selected=="adaptive" else (sp,sc,sm)
            results[str(b)]={"selected":selected,"static_mask":best[0],"static_order":list(best[1]),"ridge_penalty":key[0],"margin":key[1],
                "validation_static":st,"validation_adaptive":ad,
                "test_static":metrics(sp,y[te],sc),"test_adaptive":metrics(ap,y[te],ac),"test_selected":metrics(pred,y[te],cost)}
            np.savez_compressed(a.out/f"predictions-{seed}-{b}.npz",ids=ids[te],y=y[te],selected=pred,static=sp,adaptive=ap,seconds=cost,masks=masks)
        runs.append({"seed":seed,"results":results})
        print(seed,[(b,results[str(b)]["selected"],round(results[str(b)]["test_selected"]["macro_f1"],4),round(results[str(b)]["test_static"]["macro_f1"],4)) for b in budgets],flush=True)
    report={"scope":"retrospective 2025 cohort previously used for comparison; no 2025 labels fitted or used to select variants; not a new independent test","data_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"cost_ticks":costs.tolist(),"test_count":int((years==2025).sum()),"runs":runs}
    (a.out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
