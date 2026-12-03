"""Learn conflict-repair yield from version-matched observed retries.

The target is task resolution, not object class, report success or scientific
truth. One trial per object/version/task/fault prevents retry-count inflation.
"""
from collections import defaultdict
from .candidate_review import instant

def observations(previous,current):
    if not previous or not current or not current.get("version") or previous.get("version")!=current["version"]:
        return []
    old={x["task"]:x for x in previous.get("nodes",[])}
    new={x["task"]:x for x in current.get("nodes",[])}
    blocked=set(current.get("retry_tasks",[]))
    from .review_agent import complete
    out=[]
    for issue in previous.get("issues",[]):
        task,code=issue["task"],issue["code"]
        a,b=old.get(task,{}),new.get(task,{})
        try:
            changed=(a.get("digest")!=b.get("digest") and
                     instant(b["checked_utc"])>instant(a["checked_utc"]))
        except (ValueError,TypeError,AttributeError,KeyError):
            changed=False
        if changed:
            out.append({"version":current["version"],"task":task,"code":code,
                        "success":int(task not in blocked and b.get("admissible") is True and complete(b))})
    return list({(x["task"],x["code"]):x for x in out}.values())

def plan(order,graph,stats,prior_claims=None):
    """Conflict-aware ordering; retain all permitted tasks and sync first."""
    if not graph:return list(order)
    faults=defaultdict(set)
    for i in graph.get("issues",[]):faults[i["task"]].add(i["code"])
    necessary=defaultdict(int)
    claims={c["claim"]:c for c in (prior_claims or []) if "claim" in c}
    claims.update({c["claim"]:c for c in graph.get("claims",[]) if "claim" in c})
    for c in claims.values():
        for t in c.get("necessary_tasks",[]):necessary[t]+=1
    def key(task):
        if task=="sync":return (-2,0,0)
        if task not in faults:return (0,0,order.index(task))
        estimates=[]
        for code in faults[task]:
            n,k=stats.get((task,code),(0,0))
            # Beta(1,1) smoothing; very small histories remain neutral.
            estimates.append((k+1)/(n+2) if n>=3 else .5)
        score=max(estimates,default=.5)*max(1,necessary[task])
        return (-1,-score,order.index(task))
    return sorted(order,key=key)
