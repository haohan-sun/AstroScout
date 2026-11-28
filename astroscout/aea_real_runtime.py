"""Standalone replay of trained real-data AEA models.

Only acquired feature groups reach the classifier and policy. The action
schema is validated against the checkpoint, and day-3 checkpoints cannot
request day-30 observations. The output is advisory, never a report.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .aea import Encoder,MLP,COSTS,softmax,entropy,ACQUIRED,FAILED
from .aea_conditional import BudgetPolicy,allowed
from .aea_runtime import EvidenceResult

class RealModel:
    @classmethod
    def load(cls,path,policy="conditional"):
        path=Path(path)
        if policy not in {"conditional","aea","myopic","entropy"}:raise ValueError("unknown policy")
        self=cls()
        with np.load(path,allow_pickle=False) as a:
            self.classes=tuple(map(str,a["classes"]));self.actions=tuple(map(str,a["actions"]))
            self.n=len(self.actions);self.costs=COSTS[:self.n].copy()
            if self.actions!=("reference_context","pretrigger_history","early_i","later_photometry")[:self.n] or self.n not in (3,4):
                raise ValueError("invalid checkpoint action schema")
            self.B=int(self.costs.sum());self.temp=float(a["temp"])
            if not np.isfinite(self.temp) or self.temp<=0:raise ValueError("bad temperature")
            enc=Encoder.__new__(Encoder);enc.mean=a["mean"];enc.scale=a["scale"];enc.slices=a["slices"]
            if enc.slices.shape!=(self.n+1,2) or enc.slices[0,0]!=0 or enc.slices[-1,1]!=len(enc.mean) or enc.scale.shape!=enc.mean.shape or np.any(enc.scale<=0):
                raise ValueError("invalid feature schema")
            self.enc=enc
            nin=2*len(enc.mean)+8
            def mlp(prefix,ni,no):
                w,b,v,c=[a[f"{prefix}_{j}"] for j in range(4)]
                if w.shape[0]!=ni or b.shape!=(w.shape[1],) or v.shape!=(w.shape[1],no) or c.shape!=(no,) or not all(np.isfinite(p).all() for p in (w,b,v,c)):
                    raise ValueError("bad model shape")
                m=MLP(ni,no,w.shape[1]);m.params=[w,b,v,c];return m
            if "classifier_0" in a:self.classifier=mlp("classifier",nin,len(self.classes)).predict
            else:
                from xgboost import XGBClassifier
                m=XGBClassifier();m.load_model(str(path.with_suffix(".classifier.json")))
                self.classifier=lambda x:m.predict(x,output_margin=True)
            ni=nin+len(self.classes)+2
            self.policy=BudgetPolicy({b:mlp(f"conditional_b{b}",ni,4) for b in range(1,self.B+1)},self.B) if policy=="conditional" else mlp(policy,ni,4)
        return self

    def state(self,x,status,b):
        z=self.enc.transform(x[None,:],status[None,:])
        p=softmax(self.classifier(z)/self.temp)
        q=self.policy.predict(np.column_stack([z,p,entropy(p),np.full(len(z),b/self.B,np.float32)]))
        return p[0],q[0]

    def run(self,initial,providers,budget,threshold=.8):
        if not isinstance(budget,int) or not 0<=budget<=self.B:raise ValueError("invalid budget")
        if not 0<threshold<=1:raise ValueError("invalid threshold")
        x=np.full(len(self.enc.mean),np.nan,np.float32);lo,hi=self.enc.slices[0]
        v=np.asarray(initial,np.float32)
        if v.shape!=(hi-lo,):raise ValueError("initial feature mismatch")
        x[lo:hi]=v;status=np.zeros(4,np.int8);mask=0;b=budget;trace=[]
        p0,_=self.state(x,status,b)
        stop="no_eligible_action"
        while True:
            p,q=self.state(x,status,b)
            aa=[j for j in allowed(mask,b,self.costs) if self.actions[j] in providers]
            if not aa:break
            j=max(aa,key=lambda k:float(q[k]))
            if not np.isfinite(q[j]) or q[j]<=0:stop="nonpositive_utility";break
            action=self.actions[j];lo,hi=self.enc.slices[j+1];b-=int(self.costs[j]);mask|=1<<j
            try:
                r=providers[action]()
                if not isinstance(r,EvidenceResult) or r.status not in {"ok","no_coverage","failed"}:raise ValueError("invalid evidence result")
                if r.status=="ok":
                    v=np.asarray(r.values,np.float32)
                    if v.shape!=(hi-lo,):raise ValueError("invalid evidence shape")
                    x[lo:hi]=v
                status[j]=FAILED if r.status=="failed" else ACQUIRED
            except Exception as e:
                r=EvidenceResult("failed",detail=type(e).__name__+": "+str(e));status[j]=FAILED
            after,_=self.state(x,status,b)
            trace.append({"action":action,"status":r.status,"cost":int(self.costs[j]),"remaining":b,"predicted_utility":float(q[j]),"before":dict(zip(self.classes,map(float,p))),"after":dict(zip(self.classes,map(float,after))),"detail":r.detail,"provenance":r.provenance})
        p,_=self.state(x,status,b)
        return {"initial":dict(zip(self.classes,map(float,p0))),"posterior":dict(zip(self.classes,map(float,p))),
                "advisory_class":self.classes[int(p.argmax())] if float(p.max())>=threshold else "DEFER",
                "budget":budget,"spent":budget-b,"remaining":b,"stop_reason":stop,"actions":trace,
                "scope":"real BTS research checkpoint; advisory, not a discovery report"}
