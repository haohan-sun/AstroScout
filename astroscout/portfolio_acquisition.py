"""Shared-budget allocation of verified-claim acquisition (research).

Independent candidate scenario models; no cross-target posterior updating.
The separable envelope commits budget quotas, then solves each local CASA
tree. One-step recourse evaluates reallocating all unspent tokens after the
next reply. Actual scientific decisions remain outside this planner.
"""
from functools import lru_cache
import math
from .acquisition import TASKS,BITS,mask
from .scientific_acquisition import CertificatePlanner

class Portfolio:
    def __init__(self,model,*,max_targets=12,max_budget=64):
        if not isinstance(model,CertificatePlanner):raise ValueError("CASA model required")
        if not 1<=max_targets<=24 or not 1<=max_budget<=100:raise ValueError("invalid limits")
        self.model=model;self.max_targets=max_targets;self.max_budget=max_budget
        self._allocate=lru_cache(maxsize=20000)(self._allocate_impl)
        self._exact=lru_cache(maxsize=50000)(self._exact_impl)
    def state(self,observed,available,*,terminal=False,actual_utility=0.):
        if any(t not in BITS or not isinstance(v,str) for t,v in observed.items()):
            raise ValueError("invalid observed tokens")
        if not math.isfinite(actual_utility) or not 0<=actual_utility<=1:raise ValueError("invalid actual utility")
        m=self.model;s=m.all
        for t,v in observed.items():s&=m.partition.get((t,v),0)
        seen=mask(observed);a=mask(available)&~seen
        # Freeze an unsupported target rather than extrapolate probabilities.
        if terminal or not s:return (0,seen,0,float(actual_utility))
        return (s,seen,a,0.)
    def value(self,state,b):
        s,seen,a,fixed=state
        if not s:return fixed,None
        return self.model._solve(s,seen,a,b)
    def action_values(self,state,b):
        if not state[0]:return {}
        return {t:-self.model.price*self.model.costs[t]+sum(p*self.value(nxt,b-self.model.costs[t])[0] for p,nxt in self.outcomes(state,t))
                for t in TASKS if state[2]&BITS[t] and self.model.costs[t]<=b}
    def outcomes(self,state,t):
        s,seen,a,_=state;bit=BITS[t]
        if not s or not a&bit:raise ValueError("unavailable action")
        den=self.model._mass(s)
        for group in self.model.groups[t]:
            sub=s&group
            if sub:yield self.model._mass(sub)/den,(sub,seen|bit,a^bit,0.)
    def _allocate_impl(self,states,budget):
        # Multiple-choice knapsack: exact best independent quotas, including 0.
        if not states:return 0.,()
        best=-math.inf;allocation=None
        for q in range(budget+1):
            v,_=self.value(states[0],q)
            tail,qs=self._allocate(states[1:],budget-q)
            if v+tail>best+1e-12:best,allocation=v+tail,(q,*qs)
        return best,allocation
    def _exact_impl(self,states,budget):
        best=sum(self.value(st,0)[0] for st in states);action=None
        for i,st in enumerate(states):
            for t in TASKS:
                c=self.model.costs[t]
                if c>budget or not st[2]&BITS[t]:continue
                v=-self.model.price*c
                for prob,nxt in self.outcomes(st,t):
                    v+=prob*self._exact(states[:i]+(nxt,)+states[i+1:],budget-c)[0]
                if v>best+1e-12:best,action=v,(i,t)
        return best,action
    def allocate(self,states,budget):
        states=tuple(states)
        if not 1<=len(states)<=self.max_targets or type(budget) is not int or not 0<=budget<=self.max_budget:raise ValueError("portfolio bound")
        return self._allocate(states,budget)
    def choose(self,states,budget,method="recourse"):
        states=tuple(states);envelope,quotas=self.allocate(states,budget)
        base=sum(self.value(st,0)[0] for st in states)
        if method=="exact":
            if len(states)>3 or budget>12:raise ValueError("exact reference restricted to tiny portfolios")
            val,action=self._exact(states,budget)
        elif method=="reallocate":
            val=envelope;action=None
            for i,(st,q) in enumerate(zip(states,quotas)):
                _,t=self.value(st,q)
                if t is not None:action=(i,t);break
        elif method in ("recourse","greedy"):
            val=base;action=None;best_gain=0.
            for i,st in enumerate(states):
                for t in TASKS:
                    c=self.model.costs[t]
                    if c>budget or not st[2]&BITS[t]:continue
                    if method=="recourse":
                        v=-self.model.price*c+sum(p*self._allocate(states[:i]+(nxt,)+states[i+1:],budget-c)[0] for p,nxt in self.outcomes(st,t))
                        if v>val+1e-12:val,action=v,(i,t)
                    else:
                        v=-self.model.price*c+sum(p*self.value(nxt,0)[0] for p,nxt in self.outcomes(st,t))-self.value(st,0)[0]
                        gain=v/c
                        if gain>best_gain+1e-12:best_gain,action=gain,(i,t);val=base+v
        else:raise ValueError("unknown portfolio policy")
        return {"action":action,"model_value":val,"separable_value":envelope,"quotas":quotas,"stop_value":base,"report_allowed":False}
