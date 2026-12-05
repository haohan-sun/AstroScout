"""Bounded cross-domain mission allocation. Logical units, not wall time."""
import math
from .candidate_review import digest

def allocate(total,alerts,images,alert_enabled=True,image_enabled=True):
    if type(total) is not int or not 3<=total<=128:raise ValueError("mission budget")
    if any(type(x) is not int or x<0 for x in (alerts,images)):raise ValueError("demand")
    if not alert_enabled and not image_enabled:return {"alerts":0,"images":0,"unused":total}
    if alert_enabled and not image_enabled:
        a=min(total,64);return {"alerts":a,"images":0,"unused":total-a}
    if image_enabled and not alert_enabled:return {"alerts":0,"images":total,"unused":0}
    if total<5:raise ValueError("joint mission needs at least five units")
    # Reserve minimum executable work in each enabled domain, then distribute
    # remaining units by concave queue pressure. Prevent a large image queue
    # from starving public alert discovery.
    wa=1+math.sqrt(min(alerts,64));wi=1+math.sqrt(min(images,64))
    a=min(64,3+round((total-5)*wa/(wa+wi)))
    return {"alerts":a,"images":total-a,"unused":0}

def plan(db,total,alert_enabled,image_enabled):
    rows=dict(db.execute("SELECT survey,count(*) FROM integration_candidates GROUP BY survey"))
    a=sum(rows.get(k,0) for k in ("rubin","ztf"))
    i=sum(rows.get(k,0) for k in ("xmo","c2","c3","ccor1","ccor2"))
    allocation=allocate(total,a,i,alert_enabled,image_enabled)
    r={"state":"planned","policy":"bounded_queue_pressure_v1","budget":total,"allocation":allocation,
       "prior_queue_counts":rows,"enabled":{"alerts":alert_enabled,"images":image_enabled},
       "scope":"logical acquisition/review units; shared HTTP cap separately; not an optimality claim"}
    return dict(r,digest=digest(r))
