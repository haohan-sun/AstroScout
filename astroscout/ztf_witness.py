"""Conservative ZTF same-band magnitude-change witness, not classification.

Select one quality measurement per band/UTC noon bin, then account for
pair selection with a Bonferroni correction. Distinct nights are not
claimed to establish independent detector systematics.
"""
import math
from collections import defaultdict
from .evidence_graph import exact
from .transient_review import ztf_known_sso

def quality(r):
    try:
        return (exact(r.get("candid")) is not None
                and str(r.get("isdiffpos")).lower() in ("1","true","t")
                and not ztf_known_sso(r)
                and all(not isinstance(r[k],bool) and math.isfinite(float(r[k])) for k in ("mjd","magpsf","sigmapsf","drb"))
                and 0<float(r["sigmapsf"])<=.22 and float(r["drb"])>=.9
                and exact(r["fid"]) in ("1","2","3"))
    except (ValueError,KeyError,TypeError,OverflowError):return False

def night_rows(rows):
    by=defaultdict(list)
    for r in rows:
        if quality(r):
            by[(int(r["fid"]),math.floor(float(r["mjd"])-.5))].append(r)
    # Select by reported uncertainty (not magnitude), then exact ID.
    return {k:min(v,key=lambda r:(float(r["sigmapsf"]),exact(r["candid"]))) for k,v in by.items()}

def compare(chosen,systematic=.05):
    pairs=[]
    bands=defaultdict(list)
    for (fid,night),r in chosen.items():bands[fid].append((night,r))
    for fid,rs in bands.items():
        rs.sort(key=lambda x:x[0])
        for i,(n,a) in enumerate(rs):
            for nn,b in rs[i+1:]:
                delta=float(b["magpsf"])-float(a["magpsf"])
                scale=math.hypot(math.hypot(float(a["sigmapsf"]),float(b["sigmapsf"])),systematic)
                z=abs(delta)/scale
                pairs.append({"fid":fid,"night_a":n,"night_b":nn,
                    "candid_a":exact(a["candid"]),"candid_b":exact(b["candid"]),
                    "delta_mag":delta,"z":z,"p_uncorrected":math.erfc(z/math.sqrt(2))})
    if not pairs:return None,0
    best=min(pairs,key=lambda r:(r["p_uncorrected"],-r["z"],r["fid"],r["night_a"],r["night_b"]))
    return dict(best,p_adjusted=min(1.,best["p_uncorrected"]*len(pairs))),len(pairs)

def passed(best):
    return bool(best and abs(best["delta_mag"])>=.5 and best["p_adjusted"]<=math.erfc(5/math.sqrt(2)))

def witness(rows,max_nights=64):
    if type(max_nights) is not int or not 2<=max_nights<=256:raise ValueError("invalid witness budget")
    from .survey_engine import duplicate_conflicts
    faults=duplicate_conflicts(rows,"ztf")
    selected=night_rows(rows)
    nights=sorted({k[1] for k in selected})
    # Bound quadratic comparisons deterministically, record incomplete coverage.
    if len(nights)>max_nights:
        sample={nights[round(i*(len(nights)-1)/(max_nights-1))] for i in range(max_nights)}
    else:sample=set(nights)
    tested={k:r for k,r in selected.items() if k[1] in sample}
    best,n=compare(tested)
    cf=[]
    # Full pairwise recomputation for small samples; bound diagnostic work.
    for night in sorted(sample) if len(sample)<=16 else []:
        x,_=compare({k:r for k,r in tested.items() if k[1]!=night})
        cf.append({"removed_night":night,"survives":bool(passed(x) and best and
                   x["fid"]==best["fid"] and x["delta_mag"]*best["delta_mag"]>0)})
    return {"input_rows":len(rows),"quality_nights":len(nights),"selected_band_nights":len(selected),
            "tested_nights":len(sample),"pair_count":n,"strongest":best,
            "trend_threshold_pass":not faults and passed(best),"conflicts":faults,
            "coverage_complete":len(sample)==len(nights),"leave_night_out":cf,
            "scope":"positive difference magnitudes, same filter, approximate UTC noon bins; Gaussian error heuristic with 0.05 mag floor, not astrophysical confidence"}
