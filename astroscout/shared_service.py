"""Causal shared service-health and scientific acquisition (research).
Route availability is operational evidence, never a scientific observation.
A failed transport consumes budget but leaves the candidate evidence unchanged.
"""
import math
from dataclasses import dataclass,field
from .acquisition import TASKS,BITS

@dataclass
class Health:
    p_up:float=.85
    tick:int=0
    alpha:float=8.5
    beta:float=1.5
    failures:int=0
    blocked_until:int=0
    mixture_up:list=field(default_factory=lambda:[.85]*4)
    mixture_weights:list=field(default_factory=lambda:[.25]*4)

# Broad fixed transition grid; not selected using evaluation labels.
TRANSITIONS=((.02,.05),(.05,.10),(.10,.30),(.25,.60))

class ServiceHealth:
    def __init__(self,mode="hmm",*,recover=.15,fail=.035,up_success=.96,down_success=.08):
        if mode not in ("hmm","mixture","beta","breaker","static"):raise ValueError("mode")
        if not all(math.isfinite(x) and 0<x<1 for x in (recover,fail,up_success,down_success)) or up_success<=down_success:raise ValueError("transition")
        self.mode=mode;self.recover=recover;self.fail=fail;self.up_success=up_success;self.down_success=down_success
        self.health={};self.seen=set()
    def _at(self,key,tick):
        if type(tick) is not int or tick<0:raise ValueError("tick")
        h=self.health.setdefault(key,Health())
        if tick<h.tick:raise ValueError("noncausal tick")
        dt=tick-h.tick
        stationary=self.recover/(self.recover+self.fail)
        h.p_up=stationary+(h.p_up-stationary)*(1-self.fail-self.recover)**dt
        # discounted ATO-style beta estimates shrink to prior during idle time
        d=.93**dt;h.alpha=8.5+(h.alpha-8.5)*d;h.beta=1.5+(h.beta-1.5)*d
        for i,(f,r) in enumerate(TRANSITIONS):
            stationary=r/(f+r)
            h.mixture_up[i]=stationary+(h.mixture_up[i]-stationary)*(1-f-r)**dt
        h.tick=tick
        return h
    def probability(self,key,tick):
        h=self._at(key,tick)
        if self.mode=="hmm":return self.up_success*h.p_up+self.down_success*(1-h.p_up)
        if self.mode=="mixture":
            up=sum(w*p for w,p in zip(h.mixture_weights,h.mixture_up))
            return self.up_success*up+self.down_success*(1-up)
        if self.mode=="beta":return h.alpha/(h.alpha+h.beta)
        if self.mode=="breaker":
            if tick<h.blocked_until:return 0.
            return .45 if h.failures>=2 else .85
        return .85
    def observe(self,key,tick,success,receipt,*,censored=False):
        if type(success) is not bool or not isinstance(receipt,str) or not receipt:raise ValueError("receipt")
        if receipt in self.seen:return False
        h=self._at(key,tick);self.seen.add(receipt)
        if censored:return False
        a=self.up_success if success else 1-self.up_success
        b=self.down_success if success else 1-self.down_success
        h.p_up=h.p_up*a/(h.p_up*a+(1-h.p_up)*b)
        likelihood=[a*p+b*(1-p) for p in h.mixture_up]
        h.mixture_up=[a*p/z for p,z in zip(h.mixture_up,likelihood)]
        # Small mixing floor prevents irreversible collapse of a regime.
        weights=[w*z for w,z in zip(h.mixture_weights,likelihood)]
        total=sum(weights)
        h.mixture_weights=[.99*w/total+.01/len(weights) for w in weights]
        h.alpha+=int(success);h.beta+=int(not success)
        h.failures=0 if success else h.failures+1
        if success:h.blocked_until=tick
        elif h.failures>=2:h.blocked_until=tick+4
        return True

@dataclass(frozen=True)
class Route:
    task:str
    name:str
    cost:int
    def __post_init__(self):
        if self.task not in BITS or not self.name or type(self.cost) is not int or self.cost<1:raise ValueError("route")

class ServicePlanner:
    def __init__(self,portfolio,routes,health,*,shared=True,max_attempts=2):
        self.portfolio=portfolio;self.health=health;self.routes=tuple(routes);self.shared=shared
        if not 1<=max_attempts<=4:raise ValueError("attempt limit")
        self.max_attempts=max_attempts
        if len({(r.task,r.name) for r in self.routes})!=len(self.routes):raise ValueError("duplicate route")
    def key(self,i,r):return r.name if self.shared else (i,r.name)
    def choose(self,states,budget,tick,attempts):
        p=self.portfolio;states=tuple(states)
        # Exhausted tasks cannot appear in the continuation envelope.
        states=tuple((st[0],st[1],st[2]&~sum(BITS[t] for t in TASKS if attempts.get((i,t),0)>=self.max_attempts),st[3]) for i,st in enumerate(states))
        p.allocate(states,budget) # enforce bounds
        stop=sum(p.value(st,0)[0] for st in states)
        # Reuse separable envelope: transport failure leaves evidence
        # unchanged. The optimistic continuation ignores future outages,
        # and retry counters are enforced at each executed action.
        best=stop;choice=None
        for i,st in enumerate(states):
            for r in self.routes:
                if r.cost>budget or not st[2]&BITS[r.task] or attempts.get((i,r.task),0)>=self.max_attempts:continue
                prob=self.health.probability(self.key(i,r),tick)
                if prob<=0:continue
                remaining=budget-r.cost
                good=sum(q*p.allocate(states[:i]+(nxt,)+states[i+1:],remaining)[0] for q,nxt in p.outcomes(st,r.task))
                failed=st
                if attempts.get((i,r.task),0)+1>=self.max_attempts:
                    failed=(st[0],st[1],st[2]&~BITS[r.task],st[3])
                bad=p.allocate(states[:i]+(failed,)+states[i+1:],remaining)[0]
                val=prob*good+(1-prob)*bad-p.model.price*r.cost
                if val>best+1e-12:best,choice=val,(i,r)
        return choice,{"expected_value":best,"stop_value":stop,"report_allowed":False}
