"""Cross-fitted expected-value AEA; policy never observes unacquired features."""
from pathlib import Path
import hashlib,json
import numpy as np
from .aea import COSTS,entropy,ACQUIRED,FAILED,softmax

def features(p):
    p=np.asarray(p,float)
    q=np.sort(p,axis=-1)
    return np.concatenate([p,p*p,q[...,-1:],q[...,-1:]-q[...,-2:-1],entropy(p)[...,None]],axis=-1)

class ExpectedPolicy:
    def __init__(self,costs=COSTS,price=.025,reg=.1):
        self.costs=np.asarray(costs,int);self.price=float(price);self.reg=float(reg);self.bank={}
        if not np.array_equal(self.costs,COSTS) or not np.isfinite([self.price,self.reg]).all() or self.price<0 or self.reg<=0:raise ValueError("invalid policy schema")
    def fit(self,p,y):
        # p: mask x training object x class, from frozen classifier on disjoint policy set.
        M,N,K=p.shape;B=int(self.costs.sum())
        if M!=1<<len(self.costs) or N<30 or len(y)!=N:raise ValueError("invalid policy cohort")
        f=features(p);w=(np.bincount(y,minlength=K)+1.)**(-.5);w=w[y]/w[y].mean()
        reward=(np.log(np.maximum(p[:,np.arange(N),y],1e-8))+.5*(p.argmax(-1)==y[None]))*w[None]
        # Cross-fit future expected value. Unlike per-object oracle targets,
        # maximize *estimated conditional* rewards at the next observed state.
        fold=np.arange(N)%3
        rng=np.random.default_rng(3921);rng.shuffle(fold)
        value=np.broadcast_to(reward[:,None,:],(M,B+1,N)).copy()
        for m in reversed(range(M)):
            X=f[m];mu=X.mean(0);sd=np.maximum(X.std(0),1e-5);X=np.c_[np.ones(N),np.clip((X-mu)/sd,-6,6)]
            keys=[(b,a) for b in range(1,B+1) for a,c in enumerate(self.costs) if not m&(1<<a) and c<=b]
            if not keys:continue
            Y=np.stack([value[m|(1<<a),b-self.costs[a]]-reward[m]-self.price*self.costs[a] for b,a in keys],axis=1)
            def fit(ix):
                A=X[ix];R=np.eye(A.shape[1])*self.reg*len(ix);R[0,0]=.01
                return np.linalg.solve(A.T@A+R,A.T@Y[ix])
            cross=np.zeros_like(Y)
            for k in range(3):
                tr=fold!=k;te=~tr;cross[te]=X[te]@fit(tr)
            self.bank[m]=(mu,sd,np.array(keys,int),fit(np.ones(N,bool)))
            for b in range(1,B+1):
                inds=[j for j,(bb,a) in enumerate(keys) if bb==b]
                if inds:value[m,b]=reward[m]+np.maximum(0,cross[:,inds].max(1))
        return self
    def scores(self,p,m,b):
        p=np.atleast_2d(p);out=np.full((len(p),len(self.costs)),-np.inf)
        if m in self.bank:
            mu,sd,keys,coef=self.bank[m];X=np.c_[np.ones(len(p)),np.clip((features(p)-mu)/sd,-6,6)]
            vals=X@coef
            for j,(bb,a) in enumerate(keys):
                if bb==b:out[:,a]=vals[:,j]
        return out
    def play(self,p,budget,margin=0.):
        N=p.shape[1];m=np.zeros(N,int);b=np.full(N,budget,int);active=np.ones(N,bool)
        for _ in self.costs:
            old=m.copy();oldb=b.copy()
            for mask in np.unique(old[active]):
                for rem in np.unique(oldb[active&(old==mask)]):
                    ix=np.flatnonzero(active&(old==mask)&(oldb==rem))
                    q=self.scores(p[mask,ix],mask,rem);a=q.argmax(1);ok=q[np.arange(len(ix)),a]>margin
                    active[ix[~ok]]=False
                    for j,c in enumerate(self.costs):
                        jj=ix[ok&(a==j)];m[jj]|=1<<j;b[jj]-=c
        assert (b>=0).all()
        return p[m,np.arange(N)],budget-b
    def save(self,path):
        np.savez_compressed(path,costs=self.costs,price=self.price,reg=self.reg,**{f"m{m}_{j}":x for m,v in self.bank.items() for j,x in enumerate(v)})
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as d:
            obj=cls(d["costs"],float(d["price"]),float(d["reg"]))
            for m in range(1<<len(obj.costs)):
                if f"m{m}_0" in d:
                    v=tuple(d[f"m{m}_{j}"] for j in range(4))
                    mu,sd,keys,coef=v
                    if not all(np.isfinite(x).all() for x in v) or mu.shape!=(13,) or sd.shape!=mu.shape or (sd<=0).any() or keys.ndim!=2 or keys.shape[1]!=2 or coef.shape!=(14,len(keys)):raise ValueError("invalid policy arrays")
                    expected={(b,a) for b in range(1,int(obj.costs.sum())+1) for a,c in enumerate(obj.costs) if not m&(1<<a) and c<=b}
                    if len(keys)!=len(expected) or {tuple(x) for x in keys}!=expected:raise ValueError("invalid policy actions")
                    obj.bank[m]=v
            if len(obj.bank)!=(1<<len(obj.costs))-1:raise ValueError("missing mask policy")
        return obj

def run(model,policy,initial,providers,budget,margin=0.,static_mask=None):
    from .aea_runtime import EvidenceResult
    if not np.isfinite(margin) or margin<0:raise ValueError("invalid margin")
    if type(budget) is not int or not 0<=budget<=model.B or not np.array_equal(model.costs,policy.costs):raise ValueError("budget/schema")
    if static_mask is not None and (type(static_mask) is not int or not 0<=static_mask<16 or sum(model.costs[j] for j in range(4) if static_mask&(1<<j))>budget):raise ValueError("invalid static mask")
    x=np.full(len(model.enc.mean),np.nan,np.float32);lo,hi=model.enc.slices[0]
    v=np.asarray(initial,np.float32)
    if v.shape!=(hi-lo,):raise ValueError("initial shape")
    x[lo:hi]=v;status=np.zeros(4,np.int8);mask=0;b=budget;trace=[]
    def posterior():return softmax(model.classifier(model.enc.transform(x[None],status[None]))/model.temp)[0]
    while True:
        p=posterior();eligible=[j for j,c in enumerate(model.costs) if c<=b and not mask&(1<<j) and model.actions[j] in providers]
        if not eligible:break
        if static_mask is not None:
            aa=[j for j in eligible if static_mask&(1<<j)]
            if not aa:break
            j=aa[0];value=None
        else:
            q=policy.scores(p,mask,b)[0];j=max(eligible,key=lambda a:q[a]);value=float(q[j])
            if not np.isfinite(value) or value<=margin:break
        name=model.actions[j];lo,hi=model.enc.slices[j+1];b-=int(model.costs[j]);mask|=1<<j
        try:
            r=providers[name]()
            if not isinstance(r,EvidenceResult) or r.status not in ("ok","no_coverage","failed"):raise ValueError("provider result")
            if r.status=="ok":
                a=np.asarray(r.values,np.float32)
                if a.shape!=(hi-lo,):raise ValueError("provider shape")
                x[lo:hi]=a
            status[j]=FAILED if r.status=="failed" else ACQUIRED
        except Exception as e:
            r=EvidenceResult("failed",detail=type(e).__name__);status[j]=FAILED
        trace.append({"action":name,"status":r.status,"cost":int(model.costs[j]),"remaining":b,"expected_gain":value,"provenance":r.provenance})
    p=posterior()
    return {"posterior":dict(zip(model.classes,map(float,p))),"advisory_class":model.classes[int(p.argmax())] if float(p.max())>=.8 else "DEFER",
            "budget":budget,"spent":budget-b,"remaining":b,"actions":trace,"report_allowed":False,
            "policy":"static" if static_mask is not None else "expected_value",
            "scope":"advisory class probabilities; scientific decisions remain independent"}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class ExpectedRuntime:
    """Load the validation-selected policy and immutable classifier by hash."""
    def __init__(self,checkpoint,folder,seed):
        from .aea_real_runtime import RealModel
        cp=Path(checkpoint);root=Path(folder)
        manifest=json.loads((root/f"manifest-{seed}.json").read_text(encoding="utf-8"))
        if manifest["checkpoint"]!=sha(cp) or manifest["classifier"]!=sha(cp.with_suffix(".classifier.json")):raise ValueError("classifier hash mismatch")
        selection=root/f"selection-{seed}.json"
        if sha(selection)!=manifest["selection"]:raise ValueError("selection hash mismatch")
        self.model=RealModel.load(cp);self.choices=json.loads(selection.read_text(encoding="utf-8"));self.bank={}
        for key,h in manifest["policies"].items():
            if key not in {f"{p}-{r}" for p in (.005,.02,.05) for r in (.03,.2)}:raise ValueError("policy name")
            path=root/f"policy-{seed}-{key}.npz"
            if sha(path)!=h:raise ValueError("policy hash mismatch")
            self.bank[key]=ExpectedPolicy.load(path)
        if len(self.bank)!=6:raise ValueError("missing policy bank")
    def run(self,initial,providers,budget):
        if type(budget) is not int or not 0<=budget<=self.model.B:raise ValueError("budget")
        if budget==0:return run(self.model,next(iter(self.bank.values())),initial,providers,0)
        c=self.choices[str(budget)]
        if c["selected"]=="adaptive":
            return run(self.model,self.bank[c["policy"]],initial,providers,budget,margin=c["margin"])
        if c["selected"]!="static":raise ValueError("unknown selected policy")
        return run(self.model,next(iter(self.bank.values())),initial,providers,budget,static_mask=c["static_mask"])
