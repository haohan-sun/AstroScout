"""Bounded public candidate review queues; no classifier or TNS report submission."""
import math
def num(x,default=None):
    try:
        v=float(x)
        return v if math.isfinite(v) else default
    except (ValueError,TypeError):return default
def key(r):return (str(r["survey"]),str(r["object_id"]))
def eligible(r,cutoff_mjd):
    if r.get("is_sso") or r.get("class_bucket")=="sso" or r.get("tns_name"):return False
    last=num(r.get("last_mjd"));first=num(r.get("first_mjd"));mag=num(r.get("last_mag"))
    return last is not None and first is not None and first<=last<=cutoff_mjd and mag is not None and 5<mag<35
def score(r):
    """Fixed interpretable prioritization, without learned class probabilities."""
    nights=max(0,num(r.get("n_nights"),0));visits=max(0,num(r.get("n_sources"),0))
    rel=num(r.get("reliability_max"),0)
    span=max(0,num(r.get("last_mjd"),0)-num(r.get("first_mjd"),0))
    trend=num(r.get("trend_14d"));rise=num(r.get("rise_rate"))
    # trend and rise in magnitudes/day: negative is brightening. One-night
    # events receive no multi-night trend bonus. Missing metadata adds no bonus.
    trend=trend if trend is not None else rise
    change=min(2,max(0,-trend)*min(span,7)) if trend is not None and nights>=2 else 0
    return (2*min(max(rel,0),1)+1.6*(nights>=2)+.6*min(nights,5)+.25*math.log1p(min(visits,30))
            +change+1.0*(span<=7)-.5*(span>30))
def policy_score(r,policy):
    if policy=="evidence":return score(r)
    if policy=="brightness":return -num(r.get("last_mag"),99)
    if policy=="recency":return num(r.get("last_mjd"),0)
    if policy=="repeat":return num(r.get("n_nights"),0)+.001*min(num(r.get("n_sources"),0),999)
    if policy=="broker_sn":
        return (num(r.get("class_score"),0) if str(r.get("class_bucket","")).lower()=="sn_candidate" or "sn" in str(r.get("class_label","")).lower() else 0)
    raise ValueError("unknown policy")
def review_queue(rows,cutoff_mjd,budget,reviewed,policy="evidence"):
    if budget<0:raise ValueError("invalid budget")
    by={}
    for r in rows:
        if not eligible(r,cutoff_mjd) or key(r) in reviewed:continue
        k=key(r)
        if k not in by or num(r.get("last_mjd"),0)>num(by[k].get("last_mjd"),0):by[k]=r
    return sorted(by.values(),key=lambda r:(-policy_score(r,policy),key(r)))[:budget]
