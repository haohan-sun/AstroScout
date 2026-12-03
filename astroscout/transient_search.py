"""Evidence-driven Rubin candidate ranking. Scores are priorities, not probabilities."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from math import hypot, isfinite, log10, sqrt
from statistics import mean

def utc_now():
    return datetime.now(timezone.utc)

def start_time(now=None, hours=24):
    now = now or utc_now()
    if now.tzinfo is None or hours <= 0:
        raise ValueError("timezone-aware timestamp and positive window required")
    return (now.astimezone(timezone.utc)-timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")

def number(x):
    try:
        n=float(x)
        return n if isfinite(n) else None
    except (ValueError,TypeError,OverflowError):
        return None

def present(x):
    return x is not None and str(x).strip().lower() not in ("","none","nan","fail","0","false","null")

def withdrawn(r):
    return present(r.get("r:timeWithdrawnMjdTai"))

def valid(r):
    f,e,s,q=(number(r.get("r:"+k)) for k in ("psfFlux","psfFluxErr","snr","reliability"))
    return (f is not None and e is not None and s is not None and q is not None
            and f>0 and e>0 and s>=6 and q>.68 and not withdrawn(r)
            and not any(present(r.get("r:"+k)) for k in ("psfFlux_flag","pixelFlags","isNegative","isDipole","ssObjectId"))
            and number(r.get("r:midpointMjdTai")) is not None
            and number(r.get("r:visit")) is not None and present(r.get("r:band")))

def deduplicate(rows):
    # Preserve exact integer/string IDs; never convert alert IDs to float.
    unique={}
    for r in rows:
        k=r.get("r:diaSourceId")
        if type(k) not in (int,str) or not str(k).isdigit():
            continue
        k=str(k)
        if (k not in unique or withdrawn(r)
                or (not withdrawn(unique[k]) and valid(r) and not valid(unique[k]))):
            unique[k]=r
    return list(unique.values())

def nightly_photometry(rows, systematic_fraction=.05):
    """Inverse variance average in flux, with a configurable systematic floor."""
    if not 0 <= systematic_fraction < 1:
        raise ValueError("invalid systematic fraction")
    groups=defaultdict(list)
    for r in deduplicate(rows):
        if valid(r):
            key=(str(r["r:band"]),int(r["r:visit"])//100000)
            groups[key].append((float(r["r:psfFlux"]),float(r["r:psfFluxErr"]),float(r["r:midpointMjdTai"])))
    out=[]
    for (band,night),a in sorted(groups.items()):
        weights=[1/e**2 for f,e,t in a]
        f=sum(x[0]*w for x,w in zip(a,weights))/sum(weights)
        e=hypot(1/sqrt(sum(weights)),systematic_fraction*f)
        out.append(dict(band=band,night=night,mjd_tai=mean(x[2] for x in a),flux_njy=f,error_njy=e,
                        mag_ab=31.4-2.5*log10(f),mag_error=1.085736*e/f,n=len(a)))
    return out

def evolution(rows, systematic_fraction=.05):
    nightly=nightly_photometry(rows,systematic_fraction)
    by_band=defaultdict(list)
    for r in nightly:
        by_band[r["band"]].append(r)
    trends=[]
    for band,a in sorted(by_band.items()):
        a.sort(key=lambda x:x["mjd_tai"])
        if len(a)<2: continue
        first,last=a[0],a[-1]
        dt=last["mjd_tai"]-first["mjd_tai"]
        if dt<.5: continue
        delta=first["mag_ab"]-last["mag_ab"]
        err=hypot(first["mag_error"],last["mag_error"])
        trends.append(dict(band=band,delta_mag=delta,significance=delta/err,days=dt,
                           n_nights=len(a),rate_mag_per_day=delta/dt))
    best=max(trends,key=lambda x:x["significance"],default=None)
    # Positive rise is an evidence bonus, not a necessary condition for a transient.
    bonus=0. if best is None else min(3.,max(0.,best["delta_mag"])*1.5)*min(1.,max(0.,best["significance"])/5.)
    return dict(nightly=nightly,trends=trends,best_rise=best,rise_bonus=bonus)

def duplicate_state(*, official=None, mirror=None, alert_match=False):
    """Separate unavailable queries from negative results. Never infer official clearance."""
    if alert_match or official=="match" or mirror=="match":
        return "known_match"
    if official=="no_match":
        return "official_no_public_match"
    if mirror=="no_match":
        return "mirror_no_match_only"
    return "unverified"

def rank_candidate(candidate, context=None):
    context=context or {}
    ev=evolution(candidate["raw"])
    base=float(candidate["score"])
    label=context.get("class_label")
    # External classification is an advisory flag, not a truth label or score.
    notes=[]
    if label and str(label).lower() in ("periodic","agn","variable","variable_star"):
        notes.append("review_historical_variability")
    if ev["best_rise"] is None:
        notes.append("missing_same_band_baseline")
    notes.append("pre_discovery_nondetection_unverified")
    notes.append("host_association_unverified")
    mirror=("match" if context.get("tns_name") else "no_match" if context.get("lookup_ok") else None)
    state=duplicate_state(mirror=mirror,alert_match=any(present(r.get("f:xm_tns_fullname")) for r in candidate["raw"]))
    if state!="known_match":
        notes.append("official_tns_check_required")
    return dict(oid=str(candidate["oid"]),base_score=base,priority=base+ev["rise_bonus"],
                duplicate_state=state,external_class=label,notes=notes,**ev)

