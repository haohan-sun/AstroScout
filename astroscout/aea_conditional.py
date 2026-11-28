"""Cross-fitted conditional continuation for budgeted active evidence acquisition.

Instead of maximizing realized future label losses separately for each object,
learn continuation from observable next states. For each policy fold, targets
use a lower-budget bank trained exclusively on the opposite fold's objects.
All failure scenarios for an object remain in the same fold.
"""
from __future__ import annotations
import numpy as np
from .aea import MLP

def allowed(mask,budget,costs):
    return [a for a,c in enumerate(costs) if c<=budget and not mask&(1<<a)]

class BudgetPolicy:
    def __init__(self,models,max_budget):
        self.models=models;self.max_budget=max_budget
    def predict(self,x):
        x=np.asarray(x,np.float32)
        b=np.rint(x[:,-1]*self.max_budget).astype(int)
        out=np.full((len(x),4),-np.inf,np.float32)
        for k in np.unique(b):
            if int(k) in self.models:
                ix=np.flatnonzero(b==k);out[ix]=self.models[int(k)].predict(x[ix])
        return out

def train_conditional(states,losses,costs,seed=0,penalty=.025,epochs=16):
    """states: [scenario, subset, object, features] excluding normalized budget.
    losses: [scenario, subset, object] true-class NLL, policy-train only.
    """
    states=np.asarray(states,np.float32);losses=np.asarray(losses,np.float32)
    costs=np.asarray(costs,int);B=int(costs.sum())
    ns,nm,N,D=states.shape
    if nm!=1<<len(costs) or losses.shape!=(ns,nm,N) or N<4 or np.any(costs<=0):
        raise ValueError("invalid conditional training arrays")
    rng=np.random.default_rng(seed);perm=rng.permutation(N)
    folds=np.array_split(perm,2)
    maskcost=[sum(c for i,c in enumerate(costs) if m&(1<<i)) for m in range(nm)]
    def inp(m,ix,b):
        f=states[:,m,ix,:].reshape(-1,D)
        return np.column_stack([f,np.full(len(f),b/B,np.float32)]).astype(np.float32)
    def targets(ix,b,bank):
        zz=[];yy=[]
        for m in range(nm):
            if b+maskcost[m]>B:continue
            aa=allowed(m,b,costs)
            if not aa:continue
            x=inp(m,ix,b);q=np.full((len(x),4),np.nan,np.float32)
            for a in aa:
                k=m|(1<<a);c=int(costs[a]);left=b-c
                gain=(losses[:,m,ix]-losses[:,k,ix]).reshape(-1)-penalty*c
                future=allowed(k,left,costs)
                if future and left in bank:
                    pred=bank[left].predict(inp(k,ix,left))
                    gain+=np.maximum(0,pred[:,future].max(axis=1))
                q[:,a]=gain
            zz.append(x);yy.append(q)
        if not zz:return np.empty((0,D+1),np.float32),np.empty((0,4),np.float32)
        return np.concatenate(zz),np.concatenate(yy)
    def fit(x,q,b,s):
        m=MLP(D+1,4,40,s+b)
        if not len(x):
            for v in m.params:v.fill(0)
            return m
        return m.fit(x,q,epochs=epochs,batch=256,seed=s+b)
    # Build independent lower-budget banks on each fold, with no other fold's
    # labels or evidence in fitting. They are used only for held-out targets.
    banks=[]
    for j,ix in enumerate(folds):
        bank={}
        for b in range(1,B+1):
            x,q=targets(ix,b,bank);bank[b]=fit(x,q,b,seed+100*(j+1))
        banks.append(bank)
    final={};count=0
    for b in range(1,B+1):
        a,qa=targets(folds[0],b,banks[1]);z,qz=targets(folds[1],b,banks[0])
        x=np.concatenate([a,z]);q=np.concatenate([qa,qz]);count+=len(x)
        final[b]=fit(x,q,b,seed+300)
    return BudgetPolicy(final,B),count
