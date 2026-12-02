"""Exposure-level temporal witnesses and counterfactual stability.

Measurements sharing a visit are never inverse-variance combined as if
independent. A sensitivity diagnostic is not an astrophysical probability.
"""
from __future__ import annotations
from collections import defaultdict
from math import hypot,isfinite
from .evidence_graph import exact
from .transient_search import valid,evolution

def canonical_rows(rows):
    """Return one deterministic, quality-selected measurement per Rubin visit."""
    by=defaultdict(list)
    conflicts=[]
    for r in rows:
        if not valid(r):continue
        visit=exact(r.get("r:visit"))
        sid=exact(r.get("r:diaSourceId"))
        if visit is None or sid is None:
            conflicts.append({"code":"inexact_photometric_identity","visit":visit});continue
        by[visit].append(r)
    selected=[]
    for visit,rs in sorted(by.items()):
        # Prefer the lowest uncertainty, break ties by exact source identifier.
        rs.sort(key=lambda r:(float(r["r:psfFluxErr"]),exact(r["r:diaSourceId"])))
        a=rs[0]
        for b in rs[1:]:
            if (a["r:band"]!=b["r:band"] or
                abs(float(a["r:midpointMjdTai"])-float(b["r:midpointMjdTai"]))>1e-5 or
                abs(float(a["r:psfFlux"])-float(b["r:psfFlux"]))>
                5*hypot(hypot(float(a["r:psfFluxErr"]),float(b["r:psfFluxErr"])),
                        .05*max(abs(float(a["r:psfFlux"])),abs(float(b["r:psfFlux"]))))):
                conflicts.append({"code":"inconsistent_same_visit_photometry","visit":visit})
                break
        selected.append(a)
    return sorted(selected,key=lambda r:(float(r["r:midpointMjdTai"]),exact(r["r:diaSourceId"]))),conflicts

def trend_pass(t):
    return bool(t and abs(t["significance"])>=5 and abs(t["delta_mag"])>=.5 and t["n_nights"]>=2)

def witness(rows,max_counterfactual_nights=16):
    chosen,conflicts=canonical_rows(rows)
    trends=evolution(chosen)["trends"]
    best=max(trends,key=lambda t:abs(t["significance"]),default=None)
    nights=sorted({int(r["r:visit"])//100000 for r in chosen})
    if len(nights)>max_counterfactual_nights:
        test=[nights[round(i*(len(nights)-1)/(max_counterfactual_nights-1))]
              for i in range(max_counterfactual_nights)]
    else:test=nights
    cf=[]
    for night in test:
        ts=evolution([r for r in chosen if int(r["r:visit"])//100000!=night])["trends"]
        t=next((x for x in ts if best and x["band"]==best["band"]),None)
        survives=trend_pass(t) and t["delta_mag"]*best["delta_mag"]>0
        cf.append({"removed_night":night,"trend":t,"survives":bool(survives)})
    return {"canonical_source_ids":[exact(r["r:diaSourceId"]) for r in chosen],
            "input_rows":len(rows),"unique_quality_visits":len(chosen),"quality_nights":len(nights),
            "conflicts":conflicts,"strongest_evolution":best,"trend_threshold_pass":trend_pass(best),
            "leave_night_out":cf,"tested_all_nights":len(test)==len(nights),
            "surviving_perturbations":sum(x["survives"] for x in cf),
            "scope":"visit-deduplicated same-band evidence; sensitivity diagnostic, not confidence or classification"}
