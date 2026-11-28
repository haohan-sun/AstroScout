"""Active evidence acquisition: masked state, learned utility and budgeted replay.

The policy never receives unacquired evidence. The classifier and policy are
trained on disjoint objects. Costs in this module are experimental units.
"""
from __future__ import annotations
import numpy as np

ACTIONS=("host_photoz","pretrigger_history","early_multiband","later_photometry")
COSTS=np.array([1,2,2,3],dtype=int)
CLASSES=("SN","TDE","AGN","FLARE","PERIODIC","OTHER")
UNQUERIED,ACQUIRED,FAILED=0,1,2

def softmax(x):
    z=x-x.max(axis=-1,keepdims=True)
    e=np.exp(z);return e/e.sum(axis=-1,keepdims=True)

def entropy(p):
    return -(p*np.log(np.maximum(p,1e-9))).sum(axis=-1)

class MLP:
    """Small NumPy MLP, Adam, deterministic seed; no external model service."""
    def __init__(self,n_in,n_out,hidden=64,seed=42):
        rng=np.random.default_rng(seed)
        self.params=[(rng.normal(size=(n_in,hidden))*np.sqrt(2/n_in)).astype("float32"),
                     np.zeros(hidden,np.float32),
                     (rng.normal(size=(hidden,n_out))*np.sqrt(2/hidden)).astype("float32"),
                     np.zeros(n_out,np.float32)]
    def predict(self,x):
        w,b,v,c=self.params
        return np.maximum(x@w+b,0)@v+c
    def fit(self,x,y,*,classification=False,weights=None,epochs=25,batch=512,lr=.002,seed=42,validation=None,patience=6):
        rng=np.random.default_rng(seed)
        m=[np.zeros_like(p) for p in self.params];v=[np.zeros_like(p) for p in self.params];step=0
        n=len(x)
        if weights is None:weights=np.ones(n,np.float32)
        best=float('inf');best_params=None;stale=0;self.validation_history=[]
        for _ in range(epochs):
            for i in np.array_split(rng.permutation(n),max(1,int(np.ceil(n/batch)))):
                a=x[i];t=y[i];sw=weights[i];sw=sw/max(sw.sum(),1e-9)
                w,b,u,c=self.params;pre=a@w+b;h=np.maximum(pre,0);o=h@u+c
                if classification:
                    delta=softmax(o);delta[np.arange(len(i)),t]-=1
                    delta*=sw[:,None]
                else:
                    # y may mask ineligible actions with NaN.
                    valid=np.isfinite(t);delta=np.where(valid,np.clip(o-np.nan_to_num(t),-2,2),0)*sw[:,None]
                dh=(delta@u.T)*(pre>0)
                grads=[a.T@dh,dh.sum(axis=0),h.T@delta,delta.sum(axis=0)]
                step+=1
                for j,(p,g) in enumerate(zip(self.params,grads)):
                    m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
                    if j in (0,2):p*=1-lr*1e-4
                    p-=lr*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
            if validation is not None:
                vx,vy,vw=validation
                prob=softmax(self.predict(vx))
                loss=float(np.average(-np.log(np.maximum(prob[np.arange(len(vy)),vy],1e-9)),weights=vw))
                self.validation_history.append(loss)
                if loss<best-1e-4:
                    best=loss;best_params=[p.copy() for p in self.params];stale=0
                else:
                    stale+=1
                    if stale>=patience:break
        if best_params is not None:self.params=best_params
        return self

class Encoder:
    """Train-only normalization. Hidden values are masked before model input."""
    def __init__(self,x,slices,train):
        self.slices=slices
        a=x[train]
        self.mean=np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0. for col in a.T])
        self.mean=np.nan_to_num(self.mean,nan=0).astype(np.float32)
        dev=np.abs(a-self.mean)
        self.scale=np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 1. for col in dev.T])*1.4826
        self.scale=np.where(np.isfinite(self.scale)&(self.scale>1e-5),self.scale,1).astype(np.float32)
    def transform(self,x,status):
        z=np.clip((x-self.mean)/self.scale,-12,12).astype(np.float32)
        known=np.isfinite(z)
        for i,(lo,hi) in enumerate(self.slices):
            if i:
                visible=(status[:,i-1]==ACQUIRED)[:,None]
                known[:,lo:hi]&=visible
        z=np.where(known,z,0)
        # Feature-level missingness + action state distinguish no coverage/failure/unqueried.
        flags=np.concatenate([(status==k).astype(np.float32) for k in (ACQUIRED,FAILED)],axis=1)
        return np.concatenate([z,known.astype(np.float32),flags],axis=1)

def status_for(mask,n,fail=None):
    s=np.broadcast_to(((mask>>np.arange(len(ACTIONS)))&1).astype(np.int8),(n,len(ACTIONS))).copy()
    if fail is not None:s=np.where((s==ACQUIRED)&fail,FAILED,s).astype(np.int8)
    return s

def eligible(mask,budget,costs=COSTS):
    return [i for i,c in enumerate(costs) if not mask&(1<<i) and c<=budget]

def counterfactual_targets(losses,budget,penalty=.025,costs=COSTS):
    """Hindsight utility supervision, available only on policy-training objects.

    Losses shape (2**A,N). Return per-mask, per-action targets for optimal
    *realized* future subset utility, an optimistic training target. No labels
    or future evidence are supplied to the policy at evaluation.
    """
    nmask,n=losses.shape
    val=np.zeros((budget+1,nmask,n),np.float32)
    q=np.full((budget+1,nmask,n,len(costs)),np.nan,np.float32)
    for b in range(1,budget+1):
        for m in range(nmask):
            for a in eligible(m,b,costs):
                k=m|(1<<a);c=int(costs[a])
                q[b,m,:,a]=losses[m]-losses[k]-penalty*c+val[b-c,k]
            if eligible(m,b,costs):
                val[b,m]=np.maximum(0,np.nanmax(q[b,m],axis=-1))
    return q

def choose_actions(mask,budget,values,costs=COSTS,stop=True):
    allowed=eligible(mask,budget,costs)
    if not allowed:return None
    a=max(allowed,key=lambda i:float(values[i]))
    if stop and values[a]<=0:return None
    return a

def risk_decision(p,threshold=.8):
    """Advisory class decision only, never a formal report."""
    j=int(np.argmax(p))
    return CLASSES[j] if float(p[j])>=threshold else "DEFER"
