"""Finite joint-model scientific decision planning (research only).

A scenario contains a hypothesis label and one outcome per evidence action.
The model may represent correlated evidence, negative measurements and
unavailable replies. An unavailable reply is not a scientific negative.
No decision from this module authorizes a report.
"""
from functools import lru_cache
from itertools import product
import math
import numpy as np

class ScientificValue:
    def __init__(self,weights,costs,loss,*,required=None,unavailable=None,price=.03):
        # weights[h, context, outcome_a, outcome_b, ...]
        w=np.asarray(weights,float);L=np.asarray(loss,float)
        self.costs=tuple(costs);self.n=len(self.costs)
        if not 1<=self.n<=6 or w.ndim!=self.n+2 or w.size>200000 or not np.isfinite(w).all() or np.any(w<0) or w.sum()<=0:
            raise ValueError("invalid finite model")
        if any(type(c) is not int or not 1<=c<=100 for c in costs):raise ValueError("invalid cost")
        if L.ndim!=2 or L.shape[1]!=w.shape[0] or not np.isfinite(L).all() or np.any(L<0):raise ValueError("invalid loss")
        if not math.isfinite(price) or price<0:raise ValueError("invalid price")
        if not math.isfinite(float(w.sum())):raise ValueError("invalid model mass")
        self.w=w/w.sum();self.loss=L.copy();self.price=price
        self.w.setflags(write=False);self.loss.setflags(write=False)
        self.required={d:frozenset(v) for d,v in (required or {}).items()}
        self.unavailable={a:frozenset(v) for a,v in (unavailable or {}).items()}
        if any(not 0<=d<len(L) or any(not 0<=a<self.n for a in ts) for d,ts in self.required.items()):raise ValueError("invalid prerequisites")
        if any(not 0<=a<self.n or any(not 0<=v<w.shape[a+2] for v in vs) for a,vs in self.unavailable.items()):raise ValueError("invalid unavailable outcomes")
        self._conditional=lru_cache(maxsize=20000)(self._conditional_impl)
        self._solve=lru_cache(maxsize=50000)(self._solve_impl)
    def state(self,context,observed=None):
        if type(context) is not int or not 0<=context<self.w.shape[1]:raise ValueError("invalid context")
        observed=observed or {}
        if any(type(a) is not int or not 0<=a<self.n or type(v) is not int or not 0<=v<self.w.shape[a+2] for a,v in observed.items()):raise ValueError("invalid evidence")
        state=tuple(observed.get(a,-1) for a in range(self.n))
        if self._conditional(context,state)[0]<=0:raise ValueError("unsupported evidence state")
        return state
    def _conditional_impl(self,context,state):
        index=(slice(None),context,*[slice(None) if v<0 else v for v in state])
        w=self.w[index];mass=float(w.sum())
        p=w.reshape(self.w.shape[0],-1).sum(axis=1)/mass if mass else np.zeros(self.w.shape[0])
        return mass,p
    def terminal(self,context,state):
        _,p=self._conditional(context,state)
        if not p.sum():raise ValueError("unsupported state")
        feasible=[d for d in range(len(self.loss)) if all(state[a]>=0 and state[a] not in self.unavailable.get(a,()) for a in self.required.get(d,()))]
        if not feasible:raise ValueError("no safe terminal decision")
        d=min(feasible,key=lambda d:(float(self.loss[d]@p),d))
        return float(self.loss[d]@p),d
    def outcomes(self,context,state,a):
        den=self._conditional(context,state)[0]
        for v in range(self.w.shape[2+a]):
            nxt=state[:a]+(v,)+state[a+1:];m=self._conditional(context,nxt)[0]
            if m>0:yield m/den,nxt
    def _solve_impl(self,context,state,budget,allowed):
        best,d=self.terminal(context,state);action=None
        for a,c in enumerate(self.costs):
            if state[a]>=0 or not allowed&(1<<a) or c>budget:continue
            value=self.price*c+sum(p*self._solve(context,nxt,budget-c,allowed)[0] for p,nxt in self.outcomes(context,state,a))
            if value<best-1e-12:best,action=value,a
        return best,action,d
    def choose(self,context,observed,budget,*,method="exact",allowed=None):
        if type(budget) is not int or budget<0:raise ValueError("invalid budget")
        state=self.state(context,observed)
        permitted=tuple(range(self.n)) if allowed is None else tuple(allowed)
        if any(type(a) is not int or not 0<=a<self.n for a in permitted):
            raise ValueError("invalid allowed action")
        mask=sum(1<<a for a in set(permitted))
        risk,d=self.terminal(context,state);a=None
        if method=="exact":value,a,d=self._solve(context,state,budget,mask)
        elif method in ("myopic","entropy","completion"):
            best=0.;value=risk
            def entropy(p):return -sum(float(x)*math.log(float(x)) for x in p if x>0)
            e=entropy(self._conditional(context,state)[1])
            for k,c in enumerate(self.costs):
                if state[k]>=0 or not mask&(1<<k) or c>budget:continue
                outcomes=list(self.outcomes(context,state,k))
                if method=="myopic":gain=risk-sum(p*self.terminal(context,t)[0] for p,t in outcomes)-self.price*c
                elif method=="entropy":gain=(e-sum(p*entropy(self._conditional(context,t)[1]) for p,t in outcomes))/c
                else:gain=sum(p for p,t in outcomes if t[k] not in self.unavailable.get(k,()))/c
                if gain>best+1e-12:best,a=gain,k
        else:raise ValueError("unknown method")
        return {"action":a,"terminal_decision":d,"stop_risk":risk,"model_value":value,"posterior":self._conditional(context,state)[1].tolist(),"report_allowed":False}
