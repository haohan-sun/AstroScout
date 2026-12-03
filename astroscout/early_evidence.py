"""Anchor-conditioned photometric onset diagnostic.

Compare zero prior difference flux against persistent anchor-level difference
flux. A likelihood contrast under stated assumptions, not a class probability,
a discovery score, or calibrated evidence of novelty.
"""
import math
from collections import defaultdict
import numpy as np
from scipy.special import log_ndtr,logsumexp,ndtr,ndtri
from .evidence_graph import exact,sha
from .candidate_review import digest

def finite(x):
    try:return not isinstance(x,bool) and math.isfinite(float(x))
    except (TypeError,ValueError,OverflowError):return False

def score(anchor,err,prior,systematic=.05):
    """Prior rows: (signed flux or censor limit, sigma, is_censored).

    Marginalize common uncertain anchor amplitude under a nonnegative flat
    amplitude prior and Gaussian anchor measurement. Censoring assumes
    two-sided threshold selection; actual alert completeness can differ.
    """
    if not finite(anchor) or not finite(err) or not 0<float(err)<float(anchor) or not 0<=systematic<=.5:
        raise ValueError("invalid anchor")
    if not prior:return None
    a=float(anchor);e=math.hypot(float(err),systematic*a)
    # Equal posterior mass quadrature on the truncated normal; normalized units.
    q=ndtr(-a/e);grid=np.maximum(0.,1+e/a*ndtri(q+(1-q)*(np.arange(128)+.5)/128))
    def ll(mu):
        ans=np.zeros_like(mu,dtype=float)
        for y,s,c in prior:
            if not finite(y) or not finite(s) or float(s)<=0 or type(c) is not bool or (c and y<=0):
                raise ValueError("invalid prior photometry")
            y,s=float(y)/a,float(s)/a
            s=math.hypot(s,systematic)
            if c:
                # log P(-limit < Y < limit); stable for positive mu.
                hi=log_ndtr((y-mu)/s);lo=log_ndtr((-y-mu)/s)
                ans+=hi+np.log(-np.expm1(np.minimum(lo-hi,-np.finfo(float).eps)))
            else:ans+=-.5*((y-mu)/s)**2-math.log(s)
        return ans
    zero=float(ll(np.array([0.]))[0])
    alternatives={str(f):float(logsumexp(ll(f*grid))-math.log(len(grid))) for f in (.1,.2,.5,1.)}
    persistent=alternatives["1.0"]
    if not all(math.isfinite(x) for x in [zero,*alternatives.values()]):
        raise ValueError("nonfinite model contrast")
    return {"log_likelihood_ratio":zero-persistent,
            "alternative_contrasts":{k:zero-v for k,v in alternatives.items()},
            "prior_count":len(prior),
            "censored_count":sum(c for _,_,c in prior),
            "scope":"anchor-conditioned model contrast; not calibrated class probability"}

def diagnostic(row,snapshot,clean,max_nights=16):
    """Only graph-admissible evidence; one prior measurement per night/filter."""
    survey=row["survey"].lower();oid=str(row["object_id"]);rows=snapshot.get("rows",[])
    if clean.get("sync",{}).get("state")!="complete":return {"state":"unavailable","reason":"sync_not_admissible"}
    from .transient_search import valid,present
    from .ztf_witness import quality
    if survey=="rubin":
        good=[r for r in rows if valid(r) and str(r.get("r:diaObjectId"))==oid and exact(r.get("r:visit")) and exact(r.get("r:diaSourceId")) and not present(r.get("r:timeWithdrawnMjdTai"))]
        if not good:return {"state":"unavailable","reason":"no_anchor"}
        anchor=min(good,key=lambda r:(float(r["r:midpointMjdTai"]),exact(r["r:diaSourceId"])))
        t=float(anchor["r:midpointMjdTai"]);a=float(anchor["r:psfFlux"]);e=float(anchor["r:psfFluxErr"])
        band=anchor["r:band"];aid=exact(anchor["r:diaSourceId"])
        pos=snapshot.get("position") or {};ra=pos.get("ra_deg");dec=pos.get("dec_deg")
        priors=[]
        for r in clean.get("history",{}).get("response",[]):
            if not isinstance(r,dict) or str(r.get("r:diaObjectId"))!=oid or r.get("r:band")!=band or r.get("r:timeWithdrawnMjdTai") is not None or present(r.get("r:psfFlux_flag")):continue
            sid=exact(r.get("r:diaForcedSourceId"));visit=exact(r.get("r:visit"))
            x,y,ft,flux,s=(r.get("r:"+k) for k in ("ra","dec","midpointMjdTai","psfFlux","psfFluxErr"))
            if not sid or not visit or not all(finite(v) for v in (x,y,ft,flux,s,ra,dec)):continue
            x,y,ft,flux,s=map(float,(x,y,ft,flux,s))
            if not (0<t-ft<=30 and s>0 and int(visit)//100000!=int(anchor["r:visit"])//100000):continue
            if math.hypot(((x-float(ra)+180)%360-180)*math.cos(math.radians(float(dec))),y-float(dec))*3600>.8:continue
            priors.append((str(int(visit)//100000),sid,flux,s,False))
    elif survey=="ztf":
        good=[r for r in rows if quality(r)]
        if not good:return {"state":"unavailable","reason":"no_anchor"}
        anchor=min(good,key=lambda r:(float(r["mjd"]),exact(r["candid"])))
        aid=exact(anchor["candid"]);t=float(anchor["mjd"])+2400000.5;band=exact(anchor["fid"])
        a=1.;e=math.log(10)/2.5*float(anchor["sigmapsf"])
        priors=[]
        # Only use the original packet for the actual earliest quality anchor.
        # Later packets may contain history that was not available at that time.
        for frame in clean.get("image",{}).get("response",[]):
            if not isinstance(frame,dict) or exact(frame.get("source_id"))!=aid or frame.get("row_digest")!=digest(anchor) or frame.get("packet_identity_verified") is not True or not sha(frame.get("packet_sha256")):continue
            for r in frame.get("previous_limits",[]):
                if exact(r.get("fid"))!=band or not exact(r.get("pid")) or not finite(r.get("jd")) or not finite(r.get("limiting_ab")):continue
                jd=float(r["jd"]);mag=float(r["limiting_ab"])
                if not (0<t-jd<=30 and 10<mag<30 and math.floor(jd)!=math.floor(t)):continue
                lim=10**(-.4*(mag-float(anchor["magpsf"])))
                priors.append((str(math.floor(jd)),exact(r["pid"]),lim,lim/5,True))
    else:return {"state":"unavailable","reason":"unsupported_survey"}
    # The comparison is not a claim that the source was historically inactive.
    # Prior positive detections omitted by the anchor quality filter remain a warning.
    prior_rows=sum(finite(r.get("mjd")) and float(r["mjd"])+2400000.5<t for r in rows) if survey=="ztf" else sum(finite(r.get("r:midpointMjdTai")) and float(r["r:midpointMjdTai"])<t for r in rows)
    # Duplicate physical observations must not inflate support. Conflicting
    # representations of the same ID block this diagnostic rather than average.
    seen={};nights={}
    for v in priors:
        if v[1] in seen and seen[v[1]]!=v:return {"state":"unavailable","reason":"conflicting_prior_identity"}
        seen[v[1]]=v
        if v[0] not in nights or (v[3],v[1])<(nights[v[0]][3],nights[v[0]][1]):nights[v[0]]=v
    selected=sorted(nights.values(),key=lambda v:int(v[0]))[-max_nights:]
    if not selected:return {"state":"unavailable","reason":"no_eligible_prior_coverage","anchor_id":aid}
    if not 0<e<a:return {"state":"unavailable","reason":"invalid_anchor_uncertainty"}
    data=[(v[2],v[3],v[4]) for v in selected]
    try:
        models=[score(a,e,data,sys) for sys in (.05,.1,.2)]
    except (ArithmeticError,ValueError):
        return {"state":"unavailable","reason":"invalid_model_inputs","anchor_id":aid}
    contrasts=[x["log_likelihood_ratio"] for x in models]
    return {"state":"diagnostic","anchor_id":aid,"band":band,"prior_nights":len(nights),
            "used_nights":len(selected),"earlier_alert_rows_not_modeled":prior_rows,"prior_ids":[v[1] for v in selected],
            "log_likelihood_ratio":contrasts[0],"alternative_contrasts":models[0]["alternative_contrasts"],
            "systematic_sensitivity":dict(zip(("0.05","0.10","0.20"),contrasts)),
            "scope":"zero versus persistent difference flux, no class or report permission"}
