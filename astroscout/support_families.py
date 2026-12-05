"""Bounded exact support families using the original scientific assessor.

Task-level support conditions are evaluated on one versioned snapshot.
The same algorithm also handles bounded item-level evidence alternatives.
Sufficiency means reproducing the current claim state on that subset;
it is not a monotonic logical guarantee under arbitrary new observations.
"""
from collections import defaultdict
from itertools import combinations
from copy import deepcopy
from datetime import datetime, timezone

def support_families(atoms, evaluate):
    atoms=tuple(atoms)
    if len(atoms)>12 or len(set(atoms))!=len(atoms):raise ValueError("bounded unique evidence atoms required")
    n=len(atoms)
    states={}
    for i in range(1<<n):
        subset=tuple(a for j,a in enumerate(atoms) if i>>j&1)
        states[i]=evaluate(subset)
    full=(1<<n)-1
    target=states[full]
    supports={}
    for k,v in target.items():
        sufficient=[i for i,d in states.items() if d.get(k)==v]
        minimal=[]
        for i in sorted(sufficient,key=lambda m:(m.bit_count(),m)):
            if not any(m&i==m for m in minimal):minimal.append(i)
        # Report nonmonotonicity explicitly: a matching subset can have
        # a superset within the current full evidence that changes state.
        sufficient_set=set(sufficient)
        nonmonotone=any(i&j==i and j not in sufficient_set for i in minimal for j in states)
        fam=[tuple(a for p,a in enumerate(atoms) if i>>p&1) for i in minimal]
        necessary=set(atoms)
        for f in fam:necessary.intersection_update(f)
        supports[k]={"state":v,"minimal_supports":[list(f) for f in fam],
                     "necessary_atoms":sorted(necessary),"single_removal_sensitive":[a for p,a in enumerate(atoms) if states[full^(1<<p)].get(k)!=v],
                     "nonmonotone":nonmonotone}
    return {"atoms":list(atoms),"subsets":len(states),"claims":supports}

def task_supports(row,snapshot,results,version,now=None):
    from astroscout.evidence_graph import audit
    from astroscout.scientific_assessment import _assess_base
    from astroscout.temporal_witness import canonical_rows
    now=now or datetime.now(timezone.utc)
    graph,clean=audit(row,snapshot,results,version,now)
    validated=snapshot
    if graph.get("temporal_witness") is not None:
        rows,_=canonical_rows(snapshot.get("rows",[]))
        validated=dict(snapshot,rows=rows,review=dict(snapshot.get("review") or {}),
                       strongest_evolution=graph["temporal_witness"]["strongest_evolution"])
    tasks=sorted(k for k in clean if k!="sync")
    def evaluate(subset):
        r={k:clean[k] for k in subset}
        if "sync" in clean:r["sync"]=clean["sync"]
        return {k:v["state"] for k,v in _assess_base(row,validated,r,version,now)["checks"].items()}
    return support_families(tasks,evaluate)

def image_supports(row,snapshot,results,version,now=None):
    """Enumerate actual, admissible image receipts while fixing other tasks.
    The original audit is re-run after every subset, so broken provenance is
    never rescued by a support-family calculation."""
    from astroscout.evidence_graph import audit
    from astroscout.scientific_assessment import _assess_base
    from astroscout.temporal_witness import canonical_rows
    now=now or datetime.now(timezone.utc)
    _,clean=audit(row,snapshot,results,version,now)
    frames=clean.get("image",{}).get("response",[])
    if not frames or len(frames)>12:raise ValueError("bounded admitted image receipt set required")
    atoms=[str(x["source_id"]) for x in frames]
    if len(atoms)!=len(set(atoms)):raise ValueError("duplicate evidence atoms")
    def evaluate(subset):
        r=deepcopy(clean);r["image"]["response"]=[x for x in frames if str(x["source_id"]) in subset]
        graph,c=audit(row,snapshot,r,version,now)
        validated=snapshot
        if graph.get("temporal_witness") is not None:
            rows,_=canonical_rows(snapshot.get("rows",[]))
            validated=dict(snapshot,rows=rows,review=dict(snapshot.get("review") or {}),
                strongest_evolution=graph["temporal_witness"]["strongest_evolution"])
        return {k:v["state"] for k,v in _assess_base(row,validated,c,version,now)["checks"].items()}
    return support_families(atoms,evaluate)

def restore_priority(families,available,blocked,yields):
    """Marginal expected support availability under independent repair yields.
    Diagnostic ranking only; every actual claim is still re-assessed.
    Evaluate the complete union of alternatives, never count alternatives
    as independent when they share evidence."""
    tasks=tuple(sorted(set(blocked)));available=set(available)
    if len(tasks)>12:raise ValueError("bounded repair actions required")
    def value(fixed=None,exclude=None):
        rem=[t for t in tasks if t not in (fixed,exclude)]
        total=0.
        for i in range(1<<len(rem)):
            state=set(available);prob=1.
            if fixed is not None:state.add(fixed)
            for j,t in enumerate(rem):
                p=float(yields.get(t,.5))
                if not 0<=p<=1:raise ValueError("invalid repair probability")
                if i>>j&1:state.add(t);prob*=p
                else:prob*=1-p
            total+=prob*sum(any(set(x)<=state for x in f["minimal_supports"]) for f in families.values())
        return total
    return {t:float(yields.get(t,.5))*(value(fixed=t)-value(exclude=t)) for t in tasks}
