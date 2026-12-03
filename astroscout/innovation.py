"""Causal predictive contrast: stochastic prior activity versus positive innovation.

Not a supernova posterior. All variability parameters are fit to observations
strictly before the anchor. The optional trigger correction conditions on a
known one-sided flux threshold, not the full survey selection function.
"""
import math
import numpy as np
from scipy.special import logsumexp,log_ndtr

TAUS=(3.,30.,180.,1000.)
AMPLITUDES=(.5,2.,8.,32.,128.)
SHIFTS=np.array([2.,5.,10.,20.,50.,100.,300.,1000.])

def nightly(rows):
    """One finite signed measurement per UTC-noon bin, selected by uncertainty."""
    best={}
    for t,y,e in rows:
        t,y,e=map(float,(t,y,e))
        if not all(map(math.isfinite,(t,y,e))) or e<=0:continue
        n=math.floor(t)  # JD integer boundary is noon UTC
        if n not in best or (e,t,y)<(best[n][2],best[n][0],best[n][1]):
            best[n]=(t,y,e)
    return sorted(best.values())

def predictive(prior,t,err,correlated=True):
    """Diffuse constant offset + stationary OU process, exact Kalman updates.

    Condition on the first datum with an improper flat intercept prior;
    each grid model shares this initialization. Normalize by prior-only
    median noise, use a fixed grid and uniform prior over grid entries.
    """
    x=np.asarray(prior,dtype=float)
    if x.ndim!=2 or x.shape[1]!=3 or len(x)<6 or not np.all(np.isfinite(x)) or np.any(x[:,2]<=0):
        raise ValueError("at least six valid prior observations required")
    if np.any(np.diff(x[:,0])<=0) or not np.isfinite(t) or t<=x[-1,0] or not np.isfinite(err) or err<=0:
        raise ValueError("strict causal ordering required")
    scale=float(np.median(x[:,2]))
    y=x[:,1]/scale;e=x[:,2]/scale
    # Null with no stochastic process and multiple independent noise floors.
    grid=[(30.,0.,j) for j in (0.,1.,4.,16.)]
    if correlated:
        grid.extend((tau,a,j) for tau in TAUS for a in AMPLITUDES for j in (0.,1.))
    tau,amp,jitter=np.asarray(grid).T
    v=amp**2
    mb=np.full(len(grid),y[0]);mx=np.zeros(len(grid))
    pb=v+e[0]**2+jitter**2;px=v.copy();cross=-v.copy()
    logw=np.full(len(grid),-math.log(len(grid)))
    last=x[0,0]
    for ti,yi,ei in zip(x[1:,0],y[1:],e[1:]):
        phi=np.exp(-(ti-last)/tau)
        mx*=phi;cross*=phi;px=phi**2*px+v*(1-phi**2)
        c0=pb+cross;c1=px+cross
        var=np.maximum(c0+c1+ei**2+jitter**2,1e-12)
        delta=yi-mb-mx
        logw+=-.5*(np.log(2*np.pi*var)+delta**2/var)
        mb+=c0/var*delta;mx+=c1/var*delta
        pb=np.maximum(pb-c0**2/var,0.);px=np.maximum(px-c1**2/var,0.)
        cross-=c0*c1/var
        last=ti
    phi=np.exp(-(t-last)/tau)
    mx*=phi;cross*=phi;px=phi**2*px+v*(1-phi**2)
    variance=np.maximum(pb+px+2*cross+(err/scale)**2+jitter**2,1e-12)
    logw-=logsumexp(logw)
    return scale,mb+mx,variance,logw

def contrast(prior,anchor,threshold=None,correlated=True):
    """Return predictive log-ratio, optionally conditional on anchor > threshold."""
    t,y,e=map(float,anchor)
    if not math.isfinite(y) or (threshold is not None and (not math.isfinite(threshold) or y<=threshold)):
        raise ValueError("invalid anchor or trigger")
    scale,mu,var,w=predictive(prior,t,e,correlated=correlated)
    yy=y/scale
    def density(m,v):
        return -.5*(np.log(2*np.pi*v)+(yy-m)**2/v)
    null=float(logsumexp(w+density(mu,var)))
    alt_mu=mu[:,None]+SHIFTS[None,:]
    alt=float(logsumexp(w[:,None]+density(alt_mu,var[:,None]))-math.log(len(SHIFTS)))
    raw=alt-null
    conditional=None
    if threshold is not None:
        th=threshold/scale
        n_tail=float(logsumexp(w+log_ndtr((mu-th)/np.sqrt(var))))
        a_tail=float(logsumexp(w[:,None]+log_ndtr((alt_mu-th)/np.sqrt(var[:,None])))-math.log(len(SHIFTS)))
        conditional=raw+n_tail-a_tail
    mean=float(np.sum(np.exp(w)*mu));variance=float(np.sum(np.exp(w)*(var+(mu-mean)**2)))
    if not all(math.isfinite(z) for z in (raw,mean,variance)) or (conditional is not None and not math.isfinite(conditional)):
        raise ValueError("nonfinite model")
    return {"log_predictive_ratio":raw,"trigger_conditioned_ratio":conditional,
            "predictive_z":float((yy-mean)/math.sqrt(variance)),
            "predictive_mean":mean*scale,"predictive_sigma":math.sqrt(variance)*scale,
            "prior_n":len(prior),"scope":"positive innovation versus stationary variability, not object classification"}

def diagnostic(row,snapshot,clean):
    """Rubin-only signed-photometry diagnostic; no new egress or reporting."""
    from .evidence_graph import exact
    from .transient_search import valid,present
    if row.get("survey","").lower()!="rubin":return {"state":"unavailable","reason":"signed_history_required"}
    if clean.get("sync",{}).get("state")!="complete" or "history" not in clean:
        return {"state":"unavailable","reason":"missing_admissible_history"}
    oid=str(row["object_id"])
    good=[r for r in snapshot.get("rows",[]) if valid(r) and str(r.get("r:diaObjectId"))==oid
          and exact(r.get("r:diaSourceId")) and exact(r.get("r:visit")) and r.get("r:timeWithdrawnMjdTai") is None]
    if not good:return {"state":"unavailable","reason":"no_anchor"}
    a=min(good,key=lambda r:(float(r["r:midpointMjdTai"]),exact(r["r:diaSourceId"])))
    t,y,e=map(float,(a["r:midpointMjdTai"],a["r:psfFlux"],a["r:psfFluxErr"]))
    pos=snapshot.get("position") or {};prior=[];ids={};visits={}
    for r in clean["history"].get("response",[]):
        if not isinstance(r,dict) or str(r.get("r:diaObjectId"))!=oid or r.get("r:band")!=a["r:band"] or r.get("r:timeWithdrawnMjdTai") is not None or present(r.get("r:psfFlux_flag")):continue
        sid=exact(r.get("r:diaForcedSourceId"));visit=exact(r.get("r:visit"))
        if not sid or not visit:continue
        try:
            ft,f,s,x,z,ra,dec=map(float,(r["r:midpointMjdTai"],r["r:psfFlux"],r["r:psfFluxErr"],r["r:ra"],r["r:dec"],pos["ra_deg"],pos["dec_deg"]))
            if not all(map(math.isfinite,(ft,f,s,x,z,ra,dec))) or not (0<t-ft<=365 and s>0 and 0<=x<360 and -90<=z<=90):continue
            if int(visit)//100000==int(a["r:visit"])//100000:continue
            if math.hypot(((x-ra+180)%360-180)*math.cos(math.radians(dec)),z-dec)*3600>.8:continue
        except (KeyError,ValueError,TypeError,OverflowError):continue
        v=(ft,f,s)
        if sid in ids and ids[sid]!=v:return {"state":"unavailable","reason":"conflicting_prior_identity"}
        ids[sid]=v
        if visit in visits and visits[visit]!=v:return {"state":"unavailable","reason":"conflicting_prior_visit"}
        visits[visit]=v
    # MJD noon bins require +0.5; retain original observation times afterwards.
    prior=[(ft-.5,f,s) for ft,f,s in visits.values() if math.floor(ft-.5)!=math.floor(t-.5)]
    prior=nightly(prior)[-64:]
    if len(prior)<6 or prior[-1][0]-prior[0][0]<20:
        return {"state":"unavailable","reason":"insufficient_signed_history","prior_nights":len(prior)}
    try:
        out=contrast(prior,(t-.5,y,e))
    except (ValueError,ArithmeticError):
        return {"state":"unavailable","reason":"invalid_predictive_model"}
    return dict(out,state="diagnostic",anchor_id=exact(a["r:diaSourceId"]),band=a["r:band"])
