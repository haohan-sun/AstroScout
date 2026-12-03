"""Version-bound scientific assessment, conservative and inspectable.

Evidence for source reality, history and event identity is distinct from
source classification. No counterpart absence, broker score or LLM vote
by itself establishes a reportable event.
"""
from __future__ import annotations
import math
import re
from datetime import datetime,timezone
from . import candidate_review as policy

UTC=timezone.utc

def finite(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def tns_identity(oid,official):
    """Require a literal exact survey internal name in an official object record."""
    names=set()
    for item in official:
        if not isinstance(item,dict):
            continue
        name=str(item.get("objname",""))
        raw=item.get("internal_names",item.get("internal_name",[]))
        if isinstance(raw,str):
            raw=re.split(r"[\s,;]+",raw)
        if isinstance(raw,list) and oid in raw and policy.TNS_NAME.fullmatch(name):
            # A coordinate-cone query established the candidate set; still
            # require exact object name, rather than positional similarity.
            names.add(name)
    return next(iter(names)) if len(names)==1 else None

def official_tns_identity(oid,detail,snapshot,now):
    """Read the actual authenticated cone-search receipt, not a top-level
    object list. A positional match alone never establishes event identity."""
    if not isinstance(detail,dict) or detail.get("authority")!="official_api":return None
    attempts=detail.get("attempts",[])
    if not isinstance(attempts,list):return None
    pos=(snapshot.get("review") or {}).get("position") or snapshot.get("position") or {}
    ra,dec=pos.get("ra_deg",pos.get("ra")),pos.get("dec_deg",pos.get("dec"))
    rows=[]
    for a in attempts:
        if not isinstance(a,dict) or a.get("provider")!="tns_authenticated":continue
        if a.get("state")=="no_match":return None
        if a.get("state")!="match":continue
        try:
            if not (all(finite(z) for z in (ra,dec,a.get("query_ra_deg"),a.get("query_dec_deg"),a.get("radius_arcsec")))
                and abs(a["query_ra_deg"]-ra)<=1e-9 and abs(a["query_dec_deg"]-dec)<=1e-9
                and 10<=a["radius_arcsec"]<=60 and re.fullmatch(r"[0-9a-f]{64}",str(a.get("sha256","")))
                and 0<=(now-policy.instant(a["checked_utc"])).total_seconds()<=600
                and isinstance(a.get("results"),list) and a["results"]):return None
        except (KeyError,TypeError,ValueError,AttributeError):return None
        rows.extend(a["results"])
    return tns_identity(oid,rows)

def _assess_base(row,snapshot,results,version,now=None):
    now=now or datetime.now(UTC)
    oid=row["object_id"]
    checks={}
    notes=[]
    candidates={"supernova":"possible","nova":"possible","variable":"unresolved",
                "agn":"unresolved","moving_object":"unresolved","artifact":"unresolved"}
    def item(task):
        x=results.get(task,{})
        return x if x.get("version")==version else {}
    def add(key,task,state,provider,**extra):
        x=item(task)
        checks[key]={"state":state,"oid":oid,"version":version,"provider":provider,
            "reference":"persistent/attempt/"+task,"response_sha256":policy.digest(x),
            "checked_utc":x["checked_utc"],**extra}
    if not version or item("sync").get("state")!="complete":
        return {"checks":checks,"hypotheses":candidates,"notes":["no_fresh_sync"]}
    tns=item("tns")
    t=tns.get("response",{})
    authority=t.get("authority")
    if authority in ("official_api","official_public_web"):
        if tns.get("state")=="no_match":
            add("tns","tns","no_match",authority)
        elif tns.get("state")=="match" and authority=="official_api":
            name=official_tns_identity(oid,t,snapshot,now)
            if name:
                add("tns","tns","same_event",authority,identity_verified=True,tns_name=name)
    minor=item("minor_planet")
    if minor.get("state")=="complete" and minor.get("all_no_match") is True:
        add("minor_planet","minor_planet","no_match_verified","skybot")
        candidates["moving_object"]="no_match_at_checked_epochs"
    image=item("image")
    frames=image.get("response",[])
    # Native PSF + verified sky position + documented mask interpretation.
    valid=[x for x in frames if x.get("status")=="point_source_supported"
           and x.get("astrometry_verified") is True and x.get("mask_verified") is True
           and x.get("triplet_complete") is True
           and not x.get("gaussian_proxy") and x.get("night") is not None]
    if len({x["night"] for x in valid})>=2 and len({x.get("source_id") for x in valid})>=2:
        add("image","image","point_source_verified","native_psf_wcs_mask")
        candidates["artifact"]="disfavored_by_independent_images"
    else:
        notes.append("native_image_validation_incomplete")
    hist=item("history")
    history=hist.get("summary",{})
    measured=[]
    if row["survey"].lower()=="rubin":
        from .transient_search import valid
        good=[r for r in snapshot.get("rows",[]) if valid(r)]
        first=min((r["r:midpointMjdTai"] for r in good),default=None)
        pos=snapshot.get("position") or {}
        ra,dec=pos.get("ra_deg",pos.get("ra")),pos.get("dec_deg",pos.get("dec"))
        seen=set()
        for r in hist.get("response",[]):
            if not isinstance(r,dict) or str(r.get("r:diaObjectId"))!=oid or r.get("r:timeWithdrawnMjdTai") is not None:
                continue
            sid=r.get("r:diaForcedSourceId")
            visit=r.get("r:visit")
            if isinstance(sid,bool) or not isinstance(sid,(str,int)) or not str(sid).isdigit() or not isinstance(visit,int) or str(sid) in seen:
                continue
            t,f,e,x,y=(r.get("r:"+k) for k in ("midpointMjdTai","psfFlux","psfFluxErr","ra","dec"))
            if not all(finite(v) for v in (t,f,e,x,y,ra,dec,first)) or e<=0 or not t<first or not r.get("r:band"):
                continue
            sep=math.hypot(((x-ra+180)%360-180)*math.cos(math.radians(dec)),y-dec)*3600
            if sep>.8 or r.get("r:psfFlux_flag") is True:
                continue
            seen.add(str(sid))
            measured.append({"source_id":str(sid),"visit":visit,"mjd_tai":t,"band":r["r:band"],
                             "snr":f/e,"limiting_ab":31.4-2.5*math.log10(5*e)})
        quiet=[x for x in measured if abs(x["snr"])<3]
        signal=[x for x in measured if abs(x["snr"])>=5]
        # A measured limit can establish coverage, never absence outside the measured epochs.
        if quiet:
            add("non_detection","history","verified","fink_forced_photometry",
                measured_limits=quiet)
        if signal:
            notes.append("earlier_signal_requires_interpretation")
        # Conservative reportable-transient *candidate* rule. Independent visits,
        # same-band significant evolution and multiple genuinely deep prior limits.
        trend=(snapshot.get("review") or {}).get("strongest_evolution") or {}
        band=trend.get("band")
        first_band=next((r for r in sorted(good,key=lambda x:x["r:midpointMjdTai"]) if r.get("r:band")==band),None)
        depth=[]
        if first_band:
            bright=31.4-2.5*math.log10(float(first_band["r:psfFlux"]))
            depth=[x for x in quiet if x["band"]==band and x["limiting_ab"]>=bright+.5
                   and 0<first-x["mjd_tai"]<=180]
        if ("image" in checks and not signal and len({x["visit"]//100000 for x in depth})>=3
            and finite(trend.get("significance")) and abs(trend["significance"])>=5
            and finite(trend.get("delta_mag")) and abs(trend["delta_mag"])>=.5
            and (trend.get("n_nights") or 0)>=2):
            add("history","history","event_verified","measured_pre_event_limits_and_evolution",
                supporting_limits=depth,trend=trend)
    cats=item("catalogs")
    response=cats.get("response",{})
    def state(name,want):
        from .data.scientific_lookup import milliquas_snapshot_negative
        return any((x.get("state")==want and not x.get("truncated")) or
                   (name=="milliquas" and want=="no_match" and milliquas_snapshot_negative(x))
                   for x in response.get(name,[]))
    if any(x.get("state")=="snapshot_no_match_only" for x in response.get("milliquas",[])):
        notes.append("milliquas_v8_membership_only_not_current_agn_exclusion")
    for name in ("vsx","gaia","simbad","milliquas"):
        if state(name,"match"):
            notes.append(name+"_counterpart_requires_identity_analysis")
    # A narrow candidate route, not classification. Reject automatic clearance
    # when catalog coverage or plausible variable/AGN counterpart is unresolved.
    # Other routes (novae, nuclear transients) remain follow-up candidates.
    if ("history" in checks and "image" in checks and "minor_planet" in checks
        and item("broker_crosscheck").get("state")=="complete"
        and cats.get("state")=="complete"
        and all(state(name,"no_match") for name in ("vsx","gaia","simbad","milliquas"))
        and (snapshot.get("review") or {}).get("route")=="extragalactic_candidate"):
        add("identity","catalogs","reportable_event","conservative_extragalactic_candidate_policy")
        candidates["supernova"]="transient_candidate_not_classified"
    if "history" not in checks:
        notes.append("event_history_not_established")
    if "identity" not in checks:
        notes.append("event_reportability_not_established")
    return {"checks":checks,"hypotheses":candidates,"notes":notes}


def assess(row,snapshot,results,version,now=None):
    from .evidence_graph import audit,annotate
    now=now or datetime.now(UTC)
    graph,clean=audit(row,snapshot,results,version,now)
    validated_snapshot=snapshot
    if graph.get("temporal_witness") is not None:
        from .temporal_witness import canonical_rows
        rows,_=canonical_rows(snapshot.get("rows",[]))
        validated_snapshot=dict(snapshot,rows=rows,review=dict(snapshot.get("review") or {},
            strongest_evolution=graph["temporal_witness"]["strongest_evolution"]))
    result=_assess_base(row,validated_snapshot,clean,version,now)
    result["evidence_graph"]=annotate(graph,result["checks"],lambda task:
        _assess_base(row,validated_snapshot,{k:v for k,v in clean.items() if k!=task},version,now)["checks"])
    from .early_evidence import diagnostic
    result["early_evidence"]=diagnostic(row,snapshot,clean)
    from .innovation import diagnostic as innovation_diagnostic
    result["predictive_innovation"]=innovation_diagnostic(row,snapshot,clean)
    return result
