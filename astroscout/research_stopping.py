"""Causal, cost-sensitive stopping using backward fitted value functions.

Actions are class 0, class 1, defer, acquire next prefix. Training uses
completed development histories, but inference at stage j accesses only
probabilities through j. Costs count distinct prior flux measurements.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def state(probs,costs,j):
    p=np.asarray(probs,dtype=float);c=np.asarray(costs,dtype=float)
    if p.ndim!=2 or c.shape!=p.shape or not 0<=j<p.shape[1]:raise ValueError("shape mismatch")
    # Only currently visible score history and consumed count. Future cost
    # increment is deliberately not a feature.
    q=p[:,:j+1]
    return np.column_stack((q,c[:,j]/64.))

class StopPolicy:
    def __init__(self,price=.002,defer=.18):
        if not 0<=price<=1 or not 0<defer<.5:raise ValueError("invalid loss")
        self.price=price;self.defer=defer
    def fit(self,probs,costs,y):
        p=np.asarray(probs,dtype=float);c=np.asarray(costs,dtype=float);y=np.asarray(y,dtype=int)
        if p.shape!=c.shape or len(y)!=len(p) or p.ndim!=2 or np.any(np.diff(c,axis=1)<0) or set(y)!={0,1}:
            raise ValueError("invalid training cohort")
        # Split calibration for class risk outside this fit. The same 2019
        # fitting cohort can be used for all backward stages; later calibration
        # provides an independent temporal check on resulting policies.
        w=np.where(y==0,.5/np.mean(y==0),.5/np.mean(y==1))
        self.stop=[];self.cont=[]
        next_loss=None
        for j in reversed(range(p.shape[1])):
            x=state(p,c,j)
            classifier=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
            classifier.fit(x,y,logisticregression__sample_weight=w)
            prob=classifier.predict_proba(x)[:,1]
            losses=np.column_stack((prob,1-prob,np.full(len(y),self.defer)))
            reg=None
            if next_loss is not None:
                target=next_loss+self.price*(c[:,j+1]-c[:,j])
                reg=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=7,min_samples_leaf=30,l2_regularization=2.,random_state=23)
                reg.fit(x,target,sample_weight=w)
                losses=np.column_stack((losses,np.clip(reg.predict(x),0,1+self.price*64)))
            chosen=np.argmin(losses,axis=1)
            next_loss=np.where(chosen==0,y,np.where(chosen==1,1-y,self.defer)).astype(float)
            if reg is not None:
                next_loss=np.where(chosen==3,target,next_loss)
            self.stop.insert(0,classifier);self.cont.insert(0,reg)
        return self
    def predict(self,probs,costs,margin=0.):
        if not 0<=margin<.5:raise ValueError("invalid margin")
        p=np.asarray(probs,dtype=float);c=np.asarray(costs,dtype=float)
        if p.shape!=c.shape or p.shape[1]!=len(self.stop):raise ValueError("shape mismatch")
        decision=np.full(len(p),-1,dtype=int);used=np.zeros(len(p));active=np.ones(len(p),dtype=bool)
        for j,(classifier,reg) in enumerate(zip(self.stop,self.cont)):
            ix=np.flatnonzero(active)
            if not len(ix):break
            x=state(p[ix],c[ix],j);pr=classifier.predict_proba(x)[:,1]
            loss=np.column_stack((pr,1-pr,np.full(len(ix),self.defer)))
            loss[pr>=.5-margin,0]=np.inf;loss[pr<=.5+margin,1]=np.inf
            if reg is not None:loss=np.column_stack((loss,np.clip(reg.predict(x),0,1+self.price*64)))
            choice=np.argmin(loss,axis=1)
            used[ix]=c[ix,j]
            stop=choice!=3
            decision[ix[stop]]=np.where(choice[stop]==2,-1,choice[stop])
            active[ix[stop]]=False
        return decision,used
