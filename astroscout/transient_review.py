"""Survey-independent review priorities, not calibrated classification probabilities.

Keep detection quality, physical routing and public-report status separate.
Do not equate a catalog counterpart or old object ID with a reported transient.
"""
from __future__ import annotations
from collections import defaultdict
from math import log10, hypot, cos, radians
from datetime import datetime, timezone
from statistics import median
from .transient_search import deduplicate, evolution, valid, number, present, duplicate_state

def _flag(r, name):
    return present(r.get(name))

def _pos_scatter(rows):
    xy=[(number(r.get("r:ra")),number(r.get("r:dec"))) for r in rows]
    xy=[(a,b) for a,b in xy if a is not None and b is not None]
    if len(xy)<2:return None
    # Local tangent plane, with RA wrap.
    a0=xy[0][0]; aa=[(a-a0+180)%360-180 for a,b in xy]
    b0=median(b for a,b in xy); am=median(aa)
    return median(hypot((a-am)*cos(radians(b0)),b-b0)*3600 for a,(_,b) in zip(aa,xy))

def _route(context, rows):
    c=context or {}
    morphology=str(c.get("counterpart_type","")).upper()
    sep=number(c.get("counterpart_sep_arcsec"))
    label=str(c.get("class_label","")).lower()
    # Only significant/confirmed stellar astrometry establishes a stellar route.
    if c.get("stellar_confirmed"):return "stellar_activity"
    if morphology in {"SER","REX","EXP","DEV"} and sep is not None and sep<=.5:
        return "nuclear_transient"
    if morphology=="PSF" and sep is not None and sep<=.5:
        return "unresolved_counterpart"
    if any(_flag(r,"f:xm_gaiadr3_DR3Name") for r in rows) or "variable" in label or "periodic" in label:
        return "counterpart_review"
    if "agn" in label or any(_flag(r,"f:xm_milliquas_type") for r in rows):
        return "nuclear_review"
    return "extragalactic_candidate"

def current_official_state(context, now=None, max_age_hours=6):
    """A stored no-match is not a current clearance; a known report persists."""
    state=context.get("official_tns")
    if state=="match":return state
    if state!="no_match":return None
    checked=context.get("official_tns_checked_utc")
    try:
        t=datetime.fromisoformat(str(checked).replace("Z","+00:00"))
        now=now or datetime.now(timezone.utc)
        age=(now-t).total_seconds()/3600
        return state if 0<=age<=max_age_hours else None
    except (TypeError,ValueError):return None

def review_rubin(rows, context=None):
    c=context or {}
    unique=deduplicate(rows)
    good=sorted([r for r in unique if valid(r)],key=lambda r:float(r["r:midpointMjdTai"]))
    ev=evolution(good)
    visits={str(r["r:visit"]) for r in good}
    nights={int(r["r:visit"])//100000 for r in good}
    age=float(good[-1]["r:midpointMjdTai"])-float(good[0]["r:midpointMjdTai"]) if good else 0
    peak=max((float(r["r:snr"]) for r in good),default=0.)
    scatter=_pos_scatter(good)
    bright=min((31.4-2.5*log10(float(r["r:psfFlux"])) for r in good),default=None)
    # Both growing and declining same-band transients deserve review.
    trend=max(ev["trends"],key=lambda t:abs(t["significance"]),default=None)
    trend_bonus=0. if trend is None else min(3.,1.5*abs(trend["delta_mag"]))*min(1.,abs(trend["significance"])/5.)
    quality=(3. if len(nights)>=2 else 0.)+min(len(nights),6)*.7+min(len(visits),10)*.12+min(peak,40)*.045
    if scatter is not None and scatter>.8:quality-=2.
    duplicate=duplicate_state(official=current_official_state(c),mirror="match" if c.get("tns_name") else "no_match" if c.get("lookup_ok") else None,
        alert_match=any(_flag(r,"f:xm_tns_fullname") for r in unique))
    route=_route(c,unique)
    # Age and absolute brightness are not disqualifiers. Separate recovery queue
    # for old multi-night objects; still require explicit catalog verification.
    recovery=len(nights)>=2 and age>=6 and duplicate!="known_match"
    history=c.get("history") or {}
    notes=[]
    if history.get("prior_activity") is True:notes.append("historical_activity_confirmed")
    if history.get("prior_activity") is not True and history.get("coverage_complete") is not True:notes.append("historical_coverage_incomplete")
    if not ev["trends"]:notes.append("same_band_trend_missing")
    if duplicate!="official_no_public_match":notes.append("official_tns_recheck_required")
    if scatter is not None and scatter>.8:notes.append("astrometry_review")
    if not good:notes.append("no_quality_detection")
    return dict(route=route,review_priority=round(max(0.,quality+trend_bonus),5),recovery_queue=recovery,
        quality_detections=len(good),independent_visits=len(visits),independent_nights=len(nights),
        age_days=age,peak_snr=peak,brightest_difference_mag=bright,median_scatter_arcsec=scatter,
        strongest_evolution=trend,duplicate_state=duplicate,review_notes=notes,
        disposition="known_report" if duplicate=="known_match" else "review" if good else "insufficient_quality")

def ztf_known_sso(row):
    """ZTF uses negative sentinel IDs for absent solar-system matches."""
    value=row.get("ssnamenr")
    return (present(value) and str(value).strip().lower() not in {"-999","-999.0","-99","-99.0"}) or present(row.get("known_sso"))

def review_ztf(detections, history=None, context=None):
    """Stellar anomaly evaluation with measured total-light baseline.

    Historical median and robust scatter must be per band, not across filters.
    Cross-band alerts cannot establish a decay rate. Missing history is unknown.
    """
    history=history or {};c=context or {}
    seen=set();good=[];changes=[]
    for r in detections:
        key=str(r.get("candid") or "")
        if not key or key in seen:continue
        seen.add(key)
        if str(r.get("isdiffpos")).lower() not in {"1","true","t"}:continue
        if ztf_known_sso(r):continue
        drb=number(r.get("drb"));dm=number(r.get("magpsf"));de=number(r.get("sigmapsf"))
        if drb is None or drb<.9 or dm is None or de is None or not 0<de<=.22:continue
        good.append(r)
        band={1:"g",2:"r",3:"i"}.get(int(r.get("fid",0)))
        h=history.get(band,{})
        total=number(r.get("magpsf_corr"));err=number(r.get("sigmapsf_corr"))
        med=number(h.get("median"));scatter=number(h.get("scatter_mad"))
        if None in (total,err,med,scatter) or err<=0 or scatter<0 or (number(h.get("n")) or 0)<10:continue
        delta=med-total; scale=hypot(hypot(scatter,err),.05)
        changes.append(dict(band=band,candid=key,total_mag=total,baseline_mag=med,
            delta_mag=delta,flux_ratio=10**(.4*delta),robust_excess=delta/scale,n_history=h["n"]))
    best=max(changes,key=lambda x:x["robust_excess"],default=None)
    bands={int(r.get("fid",0)) for r in good}
    by_band=defaultdict(set)
    for r in good:by_band[int(r.get("fid",0))].add(str(r.get("pid") or r["candid"]))
    same_band=any(len(v)>=2 for v in by_band.values())
    strong=bool(best and best["delta_mag"]>=.5 and best["robust_excess"]>=5)
    route="stellar_activity" if c.get("stellar_confirmed") else "point_source_review"
    duplicate=duplicate_state(official=current_official_state(c),mirror="match" if c.get("tns_name") else None)
    known_variable=bool(c.get("vsx_match"))
    score=min(len(good),4)*.8+(3. if strong else 0.)+(2. if c.get("stellar_confirmed") else 0.)
    if best:score+=min(3.,max(0.,best["delta_mag"])*2)
    return dict(route=route,review_priority=round(score,5),quality_detections=len(good),bands=sorted(bands),
        same_band_followup=same_band,baseline_changes=changes,strong_baseline_anomaly=strong,
        duplicate_state=duplicate,known_variable=known_variable,review_notes=([] if best else ["historical_baseline_missing"])+([] if same_band else ["same_band_followup_required"]),
        disposition="known_report" if duplicate=="known_match" else "review_known_variable_activity" if known_variable and strong else "review" if good else "insufficient_quality")

def sort_key(result):
    return (result["disposition"]=="known_report",result["disposition"]=="insufficient_quality",-result["review_priority"])
