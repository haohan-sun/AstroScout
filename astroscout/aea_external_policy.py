"""Learned, latency-aware acquisition of genuinely separate public providers."""
from __future__ import annotations
import math,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .aea import softmax,entropy,Encoder,MLP
from .aea_conditional import train_conditional,BudgetPolicy
from .aea_external import ACTIONS,SIZES
from .aea_real_runtime import RealModel
from .aea_runtime import EvidenceResult

TICK_SECONDS=2.
CLASSES=("SN_Ia","SN_II","SN_Ibc","SLSN","TDE")

class Prior:
    """Frozen pre-2024 day-3 model ensemble with first-alert reference context."""
    def __init__(self,paths):
        self.models=[RealModel.load(Path(p),"conditional") for p in paths]
        if any(m.n!=3 or m.enc.slices[1,1]!=30 for m in self.models):raise ValueError("prior schema")
    def predict(self,initial):
        a=np.asarray(initial,np.float32).reshape(-1,30);p=[]
        for m in self.models:
            x=np.full((len(a),len(m.enc.mean)),np.nan,np.float32);x[:,:30]=a
            s=np.zeros((len(a),4),np.int8);s[:,0]=1
            z=m.enc.transform(x,s);p.append(softmax(m.classifier(z)/m.temp))
        return np.mean(p,axis=0)

def mask_status(mask,failed):
    s=np.broadcast_to(((mask>>np.arange(3))&1).astype(np.int8),failed.shape)
    return np.where((s==1)&failed,2,s)

class ExternalClassifier:
    """Regularized log-probability residual. No acquired evidence => fixed prior."""
    def __init__(self,encoder,coef):
        self.encoder=encoder;self.coef=coef
    def encode(self,x,s):
        z=self.encoder.transform(x,s)
        # Remove initial raw features; the frozen prior already encodes them.
        d=x.shape[-1]
        return np.column_stack([z[:,30:d],z[:,d+30:2*d],z[:,2*d:]])
    def predict(self,x,s,prior):
        z=self.encode(x,s)
        return softmax(np.log(np.maximum(prior,1e-8))+z@self.coef),z
    @classmethod
    def fit(cls,x,failed,prior,y,train,slices,reg=.3):
        enc=Encoder(x,slices,train);D=2*(x.shape[1]-30)+6;obj=cls(enc,np.zeros((D,len(CLASSES))))
        zs=[];lp=[];ys=[]
        for m in range(8):
            zs.append(obj.encode(x[train],mask_status(m,failed[train])))
            lp.append(np.log(np.maximum(prior[train],1e-8)));ys.append(y[train])
        z=np.concatenate(zs).astype(float);l=np.concatenate(lp);t=np.concatenate(ys)
        w=(np.bincount(y[train],minlength=len(CLASSES))+1)**(-.5);w=w[t];w/=w.sum()
        def objective(v):
            c=v.reshape(D,-1);p=softmax(l+z@c);err=-np.log(np.maximum(p[np.arange(len(t)),t],1e-10))
            loss=np.dot(w,err)+.5*reg*np.sum(c*c)
            p[np.arange(len(t)),t]-=1
            return loss,(z.T@(p*w[:,None])+reg*c).ravel()
        opt=minimize(objective,obj.coef.ravel(),jac=True,method="L-BFGS-B",options={"maxiter":160})
        if not np.isfinite(opt.fun):raise ValueError("residual fit failure")
        obj.coef=opt.x.reshape(D,-1);return obj

def state_features(p,z):
    return np.concatenate([z,p,entropy(p)[...,None]],axis=-1).astype(np.float32)

def get_states(model,x,failed,prior):
    p=[];z=[]
    for m in range(8):
        pp,zz=model.predict(x,mask_status(m,failed),prior);p.append(pp);z.append(state_features(pp,zz))
    return np.asarray(p),np.asarray(z)

def fit_policies(states,ps,y,costs,seed=20261128):
    losses=-np.log(np.maximum(ps[:,np.arange(len(y)),y],1e-8))
    conditional,n=train_conditional(states[None],losses[None],costs,seed=seed,penalty=.025,epochs=12)
    # One-step NLL gain and entropy reduction, with same training data and masks.
    B=int(sum(costs));D=states.shape[-1];X=[];Y=[];E=[]
    for m in range(8):
        mc=sum(costs[j] for j in range(3) if m&(1<<j))
        for b in range(1,B-mc+1):
            aa=[j for j in range(3) if not m&(1<<j) and costs[j]<=b]
            if not aa:continue
            q=np.full((len(y),4),np.nan,np.float32);e=q.copy()
            for j in aa:
                k=m|(1<<j);q[:,j]=losses[m]-losses[k]-.025*costs[j];e[:,j]=entropy(ps[m])-entropy(ps[k])-.025*costs[j]
            X.append(np.column_stack([states[m],np.full(len(y),b/B,np.float32)]));Y.append(q);E.append(e)
    X=np.concatenate(X)
    one=MLP(D+1,4,24,seed+1).fit(X,np.concatenate(Y),epochs=20,batch=128,seed=seed+1)
    ent=MLP(D+1,4,24,seed+2).fit(X,np.concatenate(E),epochs=20,batch=128,seed=seed+2)
    return {"conditional":conditional,"myopic":one,"entropy":ent},n

def replay(ps,z,seconds,costs,budget,kind,policy=None,order=None,subset=None,seed=0):
    N=len(seconds);rng=np.random.default_rng(seed);pred=[];spent=[];masks=[];counts=np.zeros(3,int)
    for i in range(N):
        m=0;s=0.
        for _ in range(3):
            b=min(int(sum(costs)),max(0,int((budget-s)//TICK_SECONDS)))
            aa=[j for j in range(3) if not m&(1<<j) and costs[j]<=b]
            if kind=="static":aa=[j for j in aa if subset&(1<<j)]
            if not aa:break
            if kind in ("fixed","static"):j=next(j for j in order if j in aa)
            elif kind=="random":j=int(rng.choice(aa))
            else:
                f=np.r_[z[m,i],b/sum(costs)][None,:].astype(np.float32);q=policy.predict(f)[0]
                j=max(aa,key=lambda j:float(q[j]))
                if not np.isfinite(q[j]) or q[j]<=0:break
            s+=float(seconds[i,j]);m|=1<<j;counts[j]+=1
            if s>=budget:break
        pred.append(ps[m,i]);spent.append(s);masks.append(m)
    return np.array(pred),np.array(spent),np.array(masks),counts

class ExternalAEA:
    """Same fitted model drives actual provider callbacks and records wall time."""
    def __init__(self,prior,classifier,policy,costs):
        self.prior=prior;self.classifier=classifier;self.policy=policy;self.costs=np.array(costs,int)
    def run(self,initial,providers,budget_seconds,clock=time.perf_counter):
        if not np.isfinite(budget_seconds) or budget_seconds<0:raise ValueError("invalid budget")
        initial=np.asarray(initial,np.float32)
        if initial.shape!=(30,):raise ValueError("initial shape")
        x=np.r_[initial,np.full(sum(SIZES),np.nan)].astype(np.float32)[None,:]
        p0=self.prior.predict(initial);s=np.zeros((1,3),np.int8);trace=[];start=clock()
        for _ in range(3):
            p,z=self.classifier.predict(x,s,p0)
            b=min(int(self.costs.sum()),max(0,int((budget_seconds-(clock()-start))//TICK_SECONDS)))
            aa=[j for j,k in enumerate(ACTIONS) if s[0,j]==0 and self.costs[j]<=b and k in providers]
            if not aa:break
            f=np.column_stack([state_features(p,z),[b/self.costs.sum()]]).astype(np.float32)
            q=self.policy.predict(f)[0];j=max(aa,key=lambda j:float(q[j]))
            if not np.isfinite(q[j]) or q[j]<=0:break
            t=clock();k=ACTIONS[j]
            try:
                e=providers[k]()
                if not isinstance(e,EvidenceResult) or e.status not in {"ok","failed","no_coverage"}:raise ValueError("invalid provider")
                if e.status=="ok":
                    v=np.asarray(e.values,np.float32)
                    if v.shape!=(SIZES[j],):raise ValueError("provider shape")
                    lo,hi=self.classifier.encoder.slices[j+1];x[0,lo:hi]=v
            except Exception as ex:e=EvidenceResult("failed",detail=str(ex))
            s[0,j]=2 if e.status=="failed" else 1
            after,_=self.classifier.predict(x,s,p0)
            trace.append({"action":k,"status":e.status,"utility":float(q[j]),"wall_seconds":float(clock()-t),"before":dict(zip(CLASSES,map(float,p[0]))),"after":dict(zip(CLASSES,map(float,after[0]))),"detail":e.detail,"provenance":e.provenance})
            if clock()-start>=budget_seconds:break
        p,_=self.classifier.predict(x,s,p0);elapsed=float(clock()-start)
        return {"posterior":dict(zip(CLASSES,map(float,p[0]))),"advisory_class":CLASSES[int(p.argmax())] if p.max()>=.8 else "DEFER","wall_seconds":elapsed,"budget_seconds":budget_seconds,"overrun_seconds":max(0.,elapsed-budget_seconds),"actions":trace,"scope":"research advisory only; not a discovery report"}

    def save(self,path):
        c=self.classifier;enc=c.encoder
        np.savez_compressed(path,mean=enc.mean,scale=enc.scale,slices=enc.slices,coef=c.coef,costs=self.costs,
            **{f"policy_b{b}_{j}":v for b,m in self.policy.models.items() for j,v in enumerate(m.params)})
    @classmethod
    def load(cls,path,prior_paths):
        with np.load(path,allow_pickle=False) as a:
            enc=Encoder.__new__(Encoder);enc.mean=a["mean"];enc.scale=a["scale"];enc.slices=a["slices"]
            c=ExternalClassifier(enc,a["coef"]);costs=a["costs"];B=int(costs.sum());bank={}
            for b in range(1,B+1):
                p=[a[f"policy_b{b}_{j}"] for j in range(4)]
                m=MLP(p[0].shape[0],p[-1].shape[0],p[0].shape[1]);m.params=p;bank[b]=m
            return cls(Prior(prior_paths),c,BudgetPolicy(bank,B),costs)
