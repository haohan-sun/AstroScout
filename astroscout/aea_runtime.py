"""Independent, callback-driven acquisition runtime for trained AEA models.

The current checkpoint is a PLAsTiCC simulation model. Live providers must
supply compatible features and time-valid evidence; do not use it for
unsupervised external discovery reports.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Mapping
from pathlib import Path
import numpy as np
from .aea import (ACTIONS,CLASSES,COSTS,UNQUERIED,ACQUIRED,FAILED,Encoder,MLP,
                  softmax,entropy,risk_decision)

@dataclass(frozen=True)
class EvidenceResult:
    status: str                  # ok, no_coverage, failed
    values: np.ndarray | None = None
    provenance: str = ""
    detail: str = ""

class AcquisitionModel:
    def __init__(self,encoder,classifier,policy,temperature):
        self.encoder=encoder;self.classifier=classifier;self.policy=policy
        self.temperature=float(temperature)
        if not np.isfinite(self.temperature) or self.temperature<=0:raise ValueError("invalid temperature")
    @classmethod
    def load(cls,path:Path,policy_name="policy"):
        if policy_name not in {"policy","myopic","entropy_policy"}:raise ValueError("unknown policy")
        with np.load(path,allow_pickle=False) as a:
            enc=Encoder.__new__(Encoder)
            enc.mean=a["mean"];enc.scale=a["scale"];enc.slices=a["slices"]
            if len(enc.slices)!=len(ACTIONS)+1 or enc.slices[0,0]!=0 or enc.slices[-1,1]!=len(enc.mean):raise ValueError("incompatible group schema")
            if enc.scale.shape!=enc.mean.shape or np.any(enc.scale<=0) or not np.isfinite(enc.scale).all():raise ValueError("invalid normalization")
            def load_mlp(name,nout,nin):
                w,b,v,c=[a[f"{name}_{i}"] for i in range(4)]
                if w.shape[0]!=nin or b.shape!=(w.shape[1],) or v.shape!=(w.shape[1],nout) or c.shape!=(nout,) or not all(np.isfinite(q).all() for q in (w,b,v,c)):
                    raise ValueError("incompatible model shapes")
                m=MLP(nin,nout,w.shape[1]);m.params=[w,b,v,c];return m
            nin=2*len(enc.mean)+2*len(ACTIONS)
            return cls(enc,load_mlp("classifier",len(CLASSES),nin),load_mlp(policy_name,len(ACTIONS),nin+len(CLASSES)+2),a["temperature"])
    def state(self,x,status,budget):
        z=self.encoder.transform(x[None],status[None]);p=softmax(self.classifier.predict(z)/self.temperature)
        q=self.policy.predict(np.concatenate([z,p,entropy(p)[:,None],np.array([[budget/int(COSTS.sum())]],np.float32)],axis=1))
        return p[0],q[0]
    def run(self,initial,providers:Mapping[str,Callable[[],EvidenceResult]],budget:int,*,available=None,threshold=.8):
        if not isinstance(budget,int) or not 0<=budget<=int(COSTS.sum()):raise ValueError("budget outside trained range")
        x=np.full(len(self.encoder.mean),np.nan,np.float32)
        lo,hi=self.encoder.slices[0]
        initial=np.asarray(initial,dtype=np.float32)
        if initial.shape!=(hi-lo,):raise ValueError("invalid initial feature shape")
        x[lo:hi]=initial
        status=np.full(len(ACTIONS),UNQUERIED,dtype=np.int8)
        allowed=set(ACTIONS) if available is None else set(available)
        initial_budget=budget;trace=[];stop="no_eligible_action"
        p,q=self.state(x,status,budget)
        prior=dict(zip(CLASSES,map(float,p)))
        while True:
            p,q=self.state(x,status,budget)
            eligible=[j for j,a in enumerate(ACTIONS) if a in providers and a in allowed and status[j]==UNQUERIED and COSTS[j]<=budget]
            if not eligible:break
            j=max(eligible,key=lambda j:float(q[j]))
            if q[j]<=0:stop="nonpositive_predicted_utility";break
            name=ACTIONS[j];budget-=int(COSTS[j]);lo,hi=self.encoder.slices[j+1]
            try:
                result=providers[name]()
                if result.status not in {"ok","no_coverage","failed"}:raise ValueError("invalid provider status")
                if result.status=="ok":
                    v=np.asarray(result.values,dtype=np.float32)
                    if v.shape!=(hi-lo,):raise ValueError("invalid evidence feature shape")
                    x[lo:hi]=v
                status[j]=FAILED if result.status=="failed" else ACQUIRED
            except Exception as exc:
                result=EvidenceResult("failed",detail=type(exc).__name__+": "+str(exc))
                status[j]=FAILED
            p2,_=self.state(x,status,budget)
            trace.append({"action":name,"status":result.status,"cost":int(COSTS[j]),"remaining":budget,
                          "predicted_utility":float(q[j]),"provenance":result.provenance,"detail":result.detail,
                          "before":dict(zip(CLASSES,map(float,p))),"after":dict(zip(CLASSES,map(float,p2)))})
        p,_=self.state(x,status,budget)
        return {"initial_posterior":prior,"posterior":dict(zip(CLASSES,map(float,p))),
                "advisory_class":risk_decision(p,threshold),"budget":initial_budget,"spent":initial_budget-budget,
                "remaining":budget,"stop_reason":stop,"actions":trace,
                "unavailable_actions":[a for a in ACTIONS if a not in available] if available is not None else [],
                "model_scope":"simulation-trained research prototype; no external reporting"}
