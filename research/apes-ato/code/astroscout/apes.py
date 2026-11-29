"""Deterministic backlog-aware scheduling. The scheduler never sees future arrivals,
provider failures or evaluation labels. All priorities refer to currently observed data.
"""
from dataclasses import dataclass
from math import inf

@dataclass
class Target:
    oid: str
    priority: float=1.0
    first: float=0.0
    last_attempt: float|None=None
    last_success: float|None=None
    attempted_version: int=-1
    version: int=0
    failures: int=0
    retry_at: float=0.0
    pending: list=None
    service_count: int=0
    virtual_finish: float=0.0
    def __post_init__(self):
        if self.pending is None: self.pending=[]
    def age(self,t): return t-self.first if self.last_attempt is None else t-self.last_attempt
    def changed(self): return self.attempted_version!=self.version
    def eligible(self,t,tr,backoff=True):
        return (not backoff or self.retry_at<=t) and (self.last_attempt is None or self.pending or self.failures or self.age(t)>=tr)
    def attempt(self,t,success,backoff=True):
        self.last_attempt=t; self.attempted_version=self.version; self.service_count+=1
        if success:
            self.last_success=t; self.failures=0; self.retry_at=t
        else:
            self.failures+=1; self.retry_at=t+min(12,2**min(self.failures,4)) if backoff else t


def select(targets,t,B,tr=12,to=24,policy='apes',cadence=2,variant='count'):
    """Return ordered target objects; callers enforce actual wall-clock/call costs.
    APES reserves background capacity only after eligible new-event backlog is
    served. Priority rewards batchable observations, with aging tie-breaks.
    WFQ is equal packet size weighted virtual-finish scheduling, MaxWeight
    is a backlog*age priority, not a neural or oracle baseline.
    """
    if B<=0:return []
    if policy=='round_robin':
        # Oldest last attempt, ID tie break; fixed population reduces to RR.
        return sorted(targets,key=lambda x:(x.last_attempt if x.last_attempt is not None else -inf,x.oid))[:B]
    backoff=policy!='event_only'
    ready=[x for x in targets if x.eligible(t,tr,backoff)]
    def age(x):return x.age(t) if x.last_attempt is not None else inf
    def pr(x):return max(0,x.priority/(1+abs(x.priority)))
    def n(x):return len(x.pending)
    def changed(x):return x.changed()
    def oldest(x):return t-x.pending[0] if x.pending else 0
    if policy in ('event_only','event_backoff'):
        return sorted(ready,key=lambda x:(-int(changed(x)),-pr(x),-age(x),x.oid))[:B]
    if policy=='pes':
        # Original PES counts the initial unverified version as pending.
        def p(x):return bool(x.pending) or x.last_success is None
        rank=sorted(ready,key=lambda x:(-int(p(x)),-int(changed(x)),-min(age(x)/to,2),-pr(x),x.oid))
        tick=int(t//cadence); quota=((tick+1)*B)//8-(tick*B)//8
        fair=sorted([x for x in ready if x.last_attempt is None or age(x)>=to],key=lambda x:(-age(x),-pr(x),x.oid))[:quota]
        return (fair+[x for x in rank if x not in fair])[:B]
    if policy=='wfq':
        # Equal service quanta, positive scientific weights; virtual finish
        # tags updated only on service. Clamp dormant tags to active virtual time.
        if not ready:return []
        v=min(x.virtual_finish for x in ready)
        return sorted(ready,key=lambda x:(max(v,x.virtual_finish)+1/(1+pr(x)),x.oid))[:B]
    if policy=='maxweight':
        return sorted(ready,key=lambda x:(-n(x)*(1+min(oldest(x)/to,4)),-min(age(x)/to,4),-pr(x),x.oid))[:B]
    if policy not in ('apes','guard36','guard48','guard_proactive48','guard_proactive50','guard_proactive60'):raise ValueError(policy)
    foreground=[x for x in ready if x.pending]
    background=[x for x in ready if not x.pending]
    if variant=='count':
        key=lambda x:(-n(x),-int(changed(x)),-min(oldest(x)/to,2),-pr(x),x.oid)
    elif variant=='recent':
        key=lambda x:(-sum(t-a<=to for a in x.pending),-n(x),-int(changed(x)),-oldest(x),-pr(x),x.oid)
    elif variant=='age':
        key=lambda x:(-n(x)*(1+.25*min(oldest(x)/to,2)),-int(changed(x)),-pr(x),x.oid)
    elif variant=='event':
        key=lambda x:(-int(changed(x)),-n(x),-oldest(x),-pr(x),x.oid)
    else:raise ValueError(variant)
    rank=sorted(foreground,key=key)
    # Q(t)=min(B, #eligible foreground); no reserved slot may displace it.
    # When slack exists, serve oldest background candidates (overdue first).
    bg=sorted(background,key=lambda x:(-int(age(x)>=to),-age(x),-pr(x),x.oid))
    if policy.startswith('guard'):
        deadline=int(policy[-2:])
        # Predict one cadence ahead; actual elapsed age, not infinite unseen age.
        due=sorted((x for x in ready if x.age(t)>=deadline-cadence),key=lambda x:(-x.age(t),x.oid))
        if policy.startswith('guard_proactive'):
            # Demand-bound approximation: prioritize old objects when the
            # count approaching deadline cannot fit future service capacity.
            ordered=sorted(ready,key=lambda x:(-x.age(t),x.oid))
            quota=0
            for j,x in enumerate(ordered,1):
                remaining=max(0,int((deadline-x.age(t))//cadence))
                quota=max(quota,j-B*remaining)
            quota=max(0,min(B,quota))
            guard=ordered[:quota]
        else:guard=due[:1]
        return (guard+[x for x in rank+bg if x not in guard])[:B]
    return (rank+bg)[:B]
