"""Versioned evidence dependency and contradiction audit for scientific claims.

Deterministic validation of observed provenance, not a posterior probability.
Broker copies, derived images and alert photometry share an exposure root.
Unresolved conflicts invalidate affected tasks; they never imply a negative.
"""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime, timezone
import math
import re
from . import candidate_review as policy

SCHEMA="astroscout-evidence-revision-v1"
TTL={"sync":86400,"tns":600,"catalogs":21600,"image":86400,
     "broker_crosscheck":86400,"history":86400,"minor_planet":86400}
HEX=re.compile(r"[0-9a-f]{64}")

def exact(value):
    return str(value) if type(value) in (int,str) and str(value).isdigit() else None

def finite(value):
    return type(value) in (float,int) and math.isfinite(value)

def issue(task,code,identity=None):
    out={"task":task,"code":code}
    if identity is not None:out["identity"]=str(identity)
    return out

def same(a,b,tol):
    return finite(a) and finite(b) and abs(a-b)<=tol

def sha(value):
    return isinstance(value,str) and HEX.fullmatch(value) is not None

def records(x):
    return [v for v in x if isinstance(v,dict)] if isinstance(x,list) else []

def audit(row,snapshot,results,version,now=None):
    now=now or datetime.now(timezone.utc)
    survey=row["survey"].lower();oid=row["object_id"]
    nodes=[];issues=[];clean={}
    roots=defaultdict(set)
    if not version:
        return {"schema":SCHEMA,"version":None,"nodes":[],"roots":[],"issues":[],"retry_tasks":[]},{}
    sidkey="r:diaSourceId" if survey=="rubin" else "candid"
    raw_rows=records(snapshot.get("rows",[]))
    # Do not let dictionary construction erase contradictions at an exact
    # observation identity. Recheck persisted snapshots, not only ingestion.
    from .survey_engine import duplicate_conflicts
    identifiable=[x for x in raw_rows if exact(x.get(sidkey)) is not None]
    for conflict in duplicate_conflicts(identifiable,survey):
        issues.append(issue("sync","conflicting_snapshot_source",conflict["source_id"]))
    object_key="r:diaObjectId" if survey=="rubin" else "oid"
    for x in identifiable:
        if (survey=="rubin" or object_key in x) and str(x.get(object_key))!=str(oid):
            issues.append(issue("sync","snapshot_object_mismatch",x.get(sidkey)))
    try:
        if len(raw_rows)!=len(snapshot.get("rows",[])) or policy.source_version(raw_rows,row["survey"])!=version:
            issues.append(issue("sync","snapshot_version_mismatch"))
    except (ValueError,TypeError,AttributeError):
        issues.append(issue("sync","snapshot_version_mismatch"))
    rows={exact(x.get(sidkey)):x for x in identifiable}
    def root(kind,identity,task):
        name=kind+":"+str(identity)
        roots[name].add(task)
        return name
    def exposure(x):
        # One exposure even if multiple brokers, stamps or difference products repeat it.
        if survey=="rubin":
            return exact(x.get("r:visit"))
        return exact(x.get("pid"))
    def phot_root(x):
        e=exposure(x)
        return survey+":exposure",e
    for x in rows.values():
        kind,e=phot_root(x)
        if e is not None:root(kind,e,"sync")
    for task in sorted(TTL):
        item=results.get(task)
        if not isinstance(item,dict):continue
        try:
            age=(now-policy.instant(item["checked_utc"])).total_seconds()
            valid=item.get("version")==version and 0<=age<=TTL[task]
        except (TypeError,ValueError,KeyError,AttributeError):
            valid=False
        node={"task":task,"state":item.get("state"),"digest":policy.digest(item),
              "checked_utc":item.get("checked_utc"),"admissible":bool(valid)}
        nodes.append(node)
        if valid:clean[task]=item
        else:issues.append(issue(task,"expired_or_wrong_version"))
    def current(task):
        return clean.get(task,{})
    def reject(task,code,identity=None):
        issues.append(issue(task,code,identity))
    temporal=None
    ztf_temporal=None
    if survey=="rubin":
        from .temporal_witness import witness,trend_pass
        temporal=witness(list(rows.values()))
        for c in temporal["conflicts"]:
            reject("sync",c["code"],c.get("visit"))
        reported=(snapshot.get("review") or {}).get("strongest_evolution")
        if isinstance(reported,dict) and all(finite(reported.get(k)) for k in ("significance","delta_mag","n_nights")):
            if trend_pass(reported) and not temporal["trend_threshold_pass"]:
                reject("sync","derived_evolution_not_supported_by_distinct_visits")
    elif survey=="ztf":
        from .ztf_witness import witness as ztf_witness
        ztf_temporal=ztf_witness(list(rows.values()))
    # Images: exact source row, visit, physical observing night and original hashes.
    # A native point-source claim needs provenance; a Gaussian proxy never passes this route.
    img=current("image");frames=records(img.get("response"))
    supported=[]
    image_hashes=defaultdict(set);source_hashes=defaultdict(set)
    for f in frames:
        sid=exact(f.get("source_id"))
        if sid not in rows:
            reject("image","image_source_not_in_snapshot",sid);continue
        r=rows[sid]
        kind,e=phot_root(r)
        if e is not None:root(kind,e,"image")
        if survey!="rubin" or f.get("gaussian_proxy"):continue
        if not (f.get("status")=="point_source_supported" and f.get("astrometry_verified") is True
                and f.get("mask_verified") is True and f.get("triplet_complete") is True):
            continue
        from .transient_search import valid
        if not valid(r):
            reject("image","source_not_quality_eligible",sid);continue
        visit=exact(r.get("r:visit"))
        if visit is None or exact(f.get("visit"))!=visit or f.get("night")!=int(visit)//100000 or f.get("row_digest")!=policy.digest(r):
            reject("image","image_observation_binding_mismatch",sid);continue
        if f.get("native_psf") is not True:
            reject("image","native_psf_not_attested",sid);continue
        triplet=f.get("triplet")
        if not isinstance(triplet,dict) or not all(
            isinstance(triplet.get(k),dict) and sha(triplet[k].get("sha256"))
            and exact(triplet[k].get("source_id"))==sid and triplet[k].get("oid")==oid
            and triplet[k].get("kind")==k for k in ("Difference","Science","Template")):
            reject("image","missing_exact_triplet_provenance",sid);continue
        hashes=[triplet[k]["sha256"] for k in ("Difference","Science","Template")]
        if len(set(hashes))!=3:
            reject("image","identical_distinct_image_products",sid);continue
        source_hashes[sid].add(hashes[0]);image_hashes[hashes[0]].add(visit)
        supported.append(f)
    for sid,hs in source_hashes.items():
        if len(hs)>1:reject("image","conflicting_difference_product",sid)
    for h,visits in image_hashes.items():
        if len(visits)>1:reject("image","same_difference_bytes_distinct_exposures",h)
    # Forced photometry must be unambiguous under an exact source ID.
    hist=current("history")
    if survey=="rubin":
        forced=defaultdict(set)
        by_visit=defaultdict(list)
        for f in records(hist.get("response")):
            sid=exact(f.get("r:diaForcedSourceId"));visit=exact(f.get("r:visit"))
            if sid is None or str(f.get("r:diaObjectId"))!=oid:continue
            if visit is not None:root("rubin:exposure",visit,"history")
            # Compare science-bearing fields, not broker-specific metadata.
            fields={k:f.get(k) for k in ("r:visit","r:midpointMjdTai","r:band","r:psfFlux",
                       "r:psfFluxErr","r:ra","r:dec","r:psfFlux_flag","r:timeWithdrawnMjdTai")}
            forced[sid].add(policy.digest(fields))
            if visit is not None and f.get("r:timeWithdrawnMjdTai") is None:
                by_visit[visit].append(f)
        for visit,fs in by_visit.items():
            a=fs[0]
            for b in fs[1:]:
                af,ae,bf,be=(a.get("r:psfFlux"),a.get("r:psfFluxErr"),b.get("r:psfFlux"),b.get("r:psfFluxErr"))
                if (a.get("r:band")!=b.get("r:band") or not same(a.get("r:midpointMjdTai"),b.get("r:midpointMjdTai"),1e-5) or
                    (all(finite(z) for z in (af,ae,bf,be)) and ae>0 and be>0 and
                     abs(af-bf)>5*math.hypot(math.hypot(ae,be),.05*max(abs(af),abs(bf))))):
                    reject("history","inconsistent_forced_same_visit",visit);break
        for sid,values in forced.items():
            if len(values)>1:reject("history","conflicting_forced_source",sid)
    # One catalogue's incompatible cone results cannot clear a counterpart.
    cat=current("catalogs")
    if isinstance(cat.get("response"),dict):
        for name,attempts in sorted(cat["response"].items()):
            states={x.get("state") for x in records(attempts) if not x.get("truncated")}
            pos=(snapshot.get("review") or {}).get("position") or snapshot.get("position") or {}
            ra,dec=pos.get("ra_deg",pos.get("ra")),pos.get("dec_deg",pos.get("dec"))
            for a in records(attempts):
                if a.get("query_schema")=="catalogue-cone-v1" and a.get("state") in ("match","no_match","snapshot_no_match_only"):
                    if not (same(a.get("query_ra_deg"),ra,1e-9) and same(a.get("query_dec_deg"),dec,1e-9)
                            and same(a.get("radius_arcsec"),5.,1e-9)):
                        reject("catalogs","catalogue_query_binding_mismatch",name)
            if name=="milliquas":
                from .data.scientific_lookup import milliquas_snapshot_negative
                if any(milliquas_snapshot_negative(a) for a in records(attempts)):
                    states.add("no_match")
            if "match" in states or "no_match" in states:root("catalogue",name,"catalogs")
            if {"match","no_match"}<=states:reject("catalogs","conflicting_catalogue_cone",name)
    # A secondary broker must compare the actual photometry, not just repeat IDs.
    bro=current("broker_crosscheck")
    if survey=="rubin" and isinstance(bro.get("response"),dict) and bro["response"].get("conflicts"):
        reject("broker_crosscheck","broker_photometry_conflict")
    if survey=="rubin" and bro.get("state")=="complete":
        data=bro.get("response")
        if (not isinstance(data,dict) or data.get("state")!="complete" or data.get("conflicts")
            or not isinstance(data.get("shared_source_ids"),list) or
            any(exact(x) is None for x in data["shared_source_ids"]) or
            set(map(str,data["shared_source_ids"]))!=set(rows)
            or data.get("compared_fields",0)!=3*len(rows) or not sha(data.get("response_sha256"))):
            reject("broker_crosscheck","unproven_independent_broker_comparison")
        else:
            for r in rows.values():
                kind,e=phot_root(r)
                if e is not None:root(kind,e,"broker_crosscheck")
    if survey=="ztf" and isinstance(bro.get("response"),list):
        for b in records(bro["response"]):
            sid=exact(b.get("i:candid",b.get("candid")));r=rows.get(sid)
            if r is None:continue
            kind,e=phot_root(r)
            if e is not None:root(kind,e,"broker_crosscheck")
            for a,k,tol in (("magpsf","i:magpsf",.02),("sigmapsf","i:sigmapsf",.02)):
                if k in b and a in r and not same(r[a],b[k],tol):
                    reject("broker_crosscheck","broker_photometry_conflict",sid+":"+a)
    # Registry mirrors are not independent reports.
    tns=current("tns")
    if tns:
        root("registry","TNS","tns")
        detail=tns.get("response",{})
        if isinstance(detail,dict) and tns.get("state")=="no_match" and detail.get("authority") in ("official_api","official_public_web"):
            provider="tns_authenticated" if detail["authority"]=="official_api" else "tns_public_web"
            pos=(snapshot.get("review") or {}).get("position") or snapshot.get("position") or {}
            ra,dec=pos.get("ra_deg",pos.get("ra")),pos.get("dec_deg",pos.get("dec"))
            if not any(a.get("provider")==provider and a.get("state")=="no_match" and a.get("results")==[]
                       and sha(a.get("sha256")) and same(a.get("query_ra_deg"),ra,1e-9)
                       and same(a.get("query_dec_deg"),dec,1e-9)
                       and finite(a.get("radius_arcsec")) and a["radius_arcsec"]>=10
                       for a in records(detail.get("attempts"))):
                reject("tns","unbound_official_negative")
        if isinstance(detail,dict) and detail.get("authority")=="conflicting_evidence":
            reject("tns","registry_conflicting_authorities")
        if snapshot.get("mirror_state") in ("match","mirror_match"):
            root("registry","TNS","sync")
            if tns.get("state")=="no_match":
                reject("tns","registry_mirror_conflict")
    minor=current("minor_planet")
    if minor:
        for r in records(minor.get("response")):
            if r.get("epoch_jd") is not None:root("ephemeris",str(r.get("observer"))+":"+str(r["epoch_jd"]),"minor_planet")
        if minor.get("all_no_match") is True:
            replies=records(minor.get("response"))
            from .epoch_cache import TTL_SECONDS
            def fresh_epoch(r):
                # Legacy/synthetic non-cache replies lack this field; live cache
                # responses carry their original provider timestamps.
                if "cache_reused" not in r:
                    return True
                try:
                    age=(now-policy.instant(r["checked_utc"])).total_seconds()
                    return 0<=age<=TTL_SECONDS
                except (KeyError,TypeError,ValueError,AttributeError):
                    return False
            if not replies or any(not fresh_epoch(r) or r.get("state")!="no_match" or r.get("results")!=[] or
                not sha(r.get("sha256")) or r.get("observer")!=minor.get("observer") for r in replies):
                reject("minor_planet","ephemeris_summary_conflicts_with_results")
            if survey=="rubin":
                from astropy.time import Time
                from .transient_search import valid
                observer=minor.get("observer")
                for r in rows.values():
                    if not valid(r):continue
                    jd=float(Time(float(r["r:midpointMjdTai"]),format="mjd",scale="tai").utc.jd)
                    if not (isinstance(observer,str) and re.fullmatch(r"[A-Za-z0-9]{3}",observer)
                        and any(same(z.get("epoch_jd"),jd,1e-7) and
                                same(z.get("query_ra_deg"),r.get("r:ra"),1e-9) and
                                same(z.get("query_dec_deg"),r.get("r:dec"),1e-9)
                                for z in replies)):
                        reject("minor_planet","missing_exact_epoch_clearance",r.get(sidkey))
    blocked={x["task"] for x in issues}
    for k in blocked:clean.pop(k,None)
    # Invalidation of derived claims is handled by recomputing the base assessment.
    for n in nodes:
        if n["task"] in blocked:n["admissible"]=False
    graph={"schema":SCHEMA,"version":version,"nodes":nodes,
           "roots":[{"identity":k,"views":sorted(v),"physical_exposure_count":1 if ":exposure:" in k else None}
                    for k,v in sorted(roots.items())],
           "issues":sorted(issues,key=lambda x:(x["task"],x["code"],x.get("identity",""))),
           "retry_tasks":sorted(blocked),
           "temporal_witness":temporal,"ztf_temporal_witness":ztf_temporal,
           "scope":"root identity groups, not statistically independent votes or probabilities"}
    return graph,clean

def annotate(graph,checks,assessor):
    """Counterfactual sensitivity of each current claim to removal of a task."""
    effects=defaultdict(list)
    for n in graph["nodes"]:
        if not n["admissible"]:continue
        task=n["task"]
        reduced=assessor(task)
        for k,c in checks.items():
            if reduced.get(k,{}).get("state")!=c.get("state"):
                effects[k].append(task)
    graph["claims"]=[{"claim":k,"state":c["state"],"necessary_tasks":sorted(effects[k]),
                      "evidence_digest":c["response_sha256"]} for k,c in sorted(checks.items())]
    graph["digest"]=policy.digest(graph)
    return graph

def revision(previous,current):
    old={x["claim"]:x for x in (previous or {}).get("claims",[])}
    new={x["claim"]:x for x in (current or {}).get("claims",[])}
    changed=(previous or {}).get("version")!=(current or {}).get("version")
    return {"prior_graph":(previous or {}).get("digest"),"current_graph":(current or {}).get("digest"),
            "observation_version_changed":changed,
            "added":sorted(set(new)-set(old)),
            "withdrawn":[{"claim":k,"prior_state":old[k]["state"],"reason":"observation_version_changed" if changed else "support_no_longer_admissible"}
                         for k in sorted(set(old)-set(new))],
            "revised":[k for k in sorted(set(old)&set(new)) if old[k]!=new[k]],
            "unresolved_tasks":(current or {}).get("retry_tasks",[])}
