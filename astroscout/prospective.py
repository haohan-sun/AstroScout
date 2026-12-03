"""Prospective paired scientific decision audit with missing-label bounds.

The unit is the first review attempt per registered public-survey object in a
predeclared window, not an alert or a repeated review. No label is inferred
from the agent, TNS report status, missing data, or lack of a follow-up.
Bounds describe the observed finite cohort, not a future-population guarantee.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import random
import sqlite3
from datetime import datetime,timezone
from pathlib import Path
from . import candidate_review as policy

SCHEMA="astroscout-prospective-v1"
def fingerprint():
    root=Path(__file__).parent
    return policy.digest({p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(root.rglob("*.py")) if p.is_file()})

def configure(store,spec,now=None):
    now=now or datetime.now(timezone.utc)
    if set(spec)!={"study_id","start_utc","end_utc"} or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",spec["study_id"]):
        raise ValueError("invalid preregistration specification")
    start,end=policy.instant(spec["start_utc"]),policy.instant(spec["end_utc"])
    if end<=start:raise ValueError("invalid study window")
    normalized={"schema":SCHEMA,"study_id":spec["study_id"],"start_utc":start.isoformat(),
                "end_utc":end.isoformat(),"code_fingerprint":fingerprint(),
                "unit":"first recorded live review attempt per eligible registered public-survey object",
                "reference_endpoint":"independent adjudication of reportability at decision cutoff",
                "comparator":"preceding scientific assessment without evidence revision; same retrieved evidence"}
    with store.db:
        active=store.getmeta("prospective_study")
        if active and active!=spec["study_id"]:
            other=store.db.execute("SELECT spec FROM prospective_studies WHERE id=?",(active,)).fetchone()
            if other is None or policy.instant(json.loads(other[0])["end_utc"])>now:
                raise ValueError("another prospective study is active")
        old=store.db.execute("SELECT spec FROM prospective_studies WHERE id=?",(spec["study_id"],)).fetchone()
        if old:
            if now>=end:raise ValueError("closed study cannot be reactivated")
            original=json.loads(old[0])
            if any(original[k]!=v for k,v in normalized.items()):
                raise ValueError("preregistered study cannot be changed")
        else:
            if now>start:raise ValueError("study must be registered before its start")
            active=store.getmeta("prospective_study")
            if active:
                old=store.db.execute("SELECT spec FROM prospective_studies WHERE id=?",(active,)).fetchone()
                if old and policy.instant(json.loads(old[0])["end_utc"])>now:
                    raise ValueError("another prospective study is active")
            normalized["registered_utc"]=now.isoformat()
            store.db.execute("INSERT INTO prospective_studies(id,spec) VALUES (?,?)",
                             (spec["study_id"],json.dumps(normalized,sort_keys=True)))
            store.setmeta("prospective_error",None)
        store.setmeta("prospective_study",spec["study_id"])
    return spec["study_id"]

def active_spec(store):
    active=store.getmeta("prospective_study")
    if not active:return None
    r=store.db.execute("SELECT spec FROM prospective_studies WHERE id=?",(active,)).fetchone()
    if not r:raise ValueError("missing preregistration")
    return json.loads(r[0])

def record(store,alias,result,at,*,runtime_error=None):
    # Called inside the transaction that commits review state. Never publishes.
    spec=active_spec(store)
    if not spec or store.getmeta("prospective_error"):return False
    now=datetime.fromtimestamp(at,timezone.utc)
    if not policy.instant(spec["start_utc"])<=now<policy.instant(spec["end_utc"]):return
    if spec["code_fingerprint"]!=fingerprint():
        store.setmeta("prospective_error","code_fingerprint_changed")
        store.setmeta("prospective_error:"+spec["study_id"],"code_fingerprint_changed")
        return False
    target=store.db.execute("SELECT oid,survey,row_json FROM targets WHERE alias=?",(alias,)).fetchone()
    row=json.loads(target["row_json"])
    survey=target["survey"].lower()
    if survey not in ("rubin","ztf") or row.get("status") in ("externally_reported","excluded","rejected","confirmed_excluded"):
        return
    if store.db.execute("SELECT 1 FROM prospective_decisions WHERE study_id=? AND oid=?",
                        (spec["study_id"],target["oid"])).fetchone():return
    from .scientific_assessment import _assess_base
    result=result or {}
    snapshot=result.get("snapshot",{})
    results=result.get("results",{})
    version=result.get("version")
    baseline=False
    reason="runtime_failure" if runtime_error else "no_valid_snapshot" if not version else None
    if version and not runtime_error:
        try:
            old=_assess_base(row,snapshot,results,version,now=now)
            baseline=policy.decide(row,snapshot,old,now=now)["report_allowed"] is True
        except (ValueError,KeyError,TypeError,AttributeError,ArithmeticError):
            reason="comparator_unavailable"
    current=not runtime_error and result.get("decision",{}).get("report_allowed") is True
    payload={"schema":SCHEMA,"study_id":spec["study_id"],"oid":target["oid"],"survey":survey,
             "decision_utc":now.isoformat(),"code_fingerprint":spec["code_fingerprint"],
             "version":version,"current_admit":bool(current),"baseline_admit":bool(baseline),
             "comparator_available":reason!="comparator_unavailable","comparator_reason":reason,
             "runtime_error":runtime_error,"pending":result.get("pending",[]),
             "graph_digest":(result.get("assessment") or {}).get("evidence_graph",{}).get("digest"),
             "evidence":{"row":row,"snapshot":snapshot,"results":results,"decision":result.get("decision")}}
    first=store.db.execute("SELECT first_seen FROM inbox WHERE lower(survey)=? AND oid=?",(survey,target["oid"])).fetchall()
    if len(first)==1 and first[0][0]<=at:
        payload["local_inbox_first_seen_utc"]=datetime.fromtimestamp(first[0][0],timezone.utc).isoformat()
    else:
        payload["local_inbox_first_seen_utc"]=None
    h=policy.digest(payload)
    store.db.execute("INSERT INTO prospective_decisions(study_id,oid,digest,payload) VALUES (?,?,?,?)",
                     (spec["study_id"],target["oid"],h,json.dumps(payload,sort_keys=True,allow_nan=False)))
    return True

def read_decisions(db,study_id):
    spec=db.execute("SELECT spec FROM prospective_studies WHERE id=?",(study_id,)).fetchone()
    if not spec:raise ValueError("unknown study")
    spec=json.loads(spec[0])
    rows=[]
    for oid,h,raw in db.execute("SELECT oid,digest,payload FROM prospective_decisions WHERE study_id=? ORDER BY oid",(study_id,)):
        d=json.loads(raw)
        if (policy.digest(d)!=h or d["study_id"]!=study_id or d["code_fingerprint"]!=spec["code_fingerprint"]
            or d["oid"]!=oid or not policy.instant(spec["start_utc"])<=policy.instant(d["decision_utc"])<policy.instant(spec["end_utc"])):
            raise ValueError("invalid decision integrity")
        rows.append(dict(d,decision_id=h))
    return spec,rows

def label_map(rows,labels):
    known={r["decision_id"]:r for r in rows};out={}
    for x in labels:
        ident=x.get("decision_id")
        if ident not in known or ident in out:
            raise ValueError("unknown or duplicate adjudication")
        if (type(x.get("label")) is not int or x["label"] not in (0,1)
            or x.get("source")!="independent_adjudication" or x.get("blinded") is not True
            or not isinstance(x.get("evidence_ref"),str) or not x["evidence_ref"].strip()
            or policy.instant(x["adjudicated_utc"])<=policy.instant(known[ident]["decision_utc"])):
            raise ValueError("independent blinded post-decision adjudication required")
        out[ident]=x["label"]
    return out

def frac(x,n):
    return x/n if n else None

def bounds(rows,labels):
    """Sharp finite-cohort bounds under arbitrary missing binary labels."""
    n=len(rows);out={}
    for key in ("current_admit","baseline_admit"):
        # Do not silently count unavailable comparator as a negative decision.
        subset=[r for r in rows if key=="current_admit" or r["comparator_available"]]
        accepted=[r for r in subset if r[key]]
        deferred=[r for r in subset if not r[key]]
        ap=sum(labels.get(r["decision_id"])==1 for r in accepted)
        an=sum(labels.get(r["decision_id"])==0 for r in accepted)
        au=len(accepted)-ap-an
        dp=sum(labels.get(r["decision_id"])==1 for r in deferred)
        dn=sum(labels.get(r["decision_id"])==0 for r in deferred)
        du=len(deferred)-dp-dn
        out[key]={"n":len(subset),"accepted":len(accepted),"coverage":frac(len(accepted),len(subset)),
                  "accepted_labeled":ap+an,"deferred_labeled":dp+dn,
                  "false_clearance_bounds":[frac(an,len(accepted)),frac(an+au,len(accepted))],
                  "deferred_positive_fraction_bounds":[frac(dp,len(deferred)),frac(dp+du,len(deferred))],
                  "recall_bounds":[frac(ap,ap+dp+du),frac(ap+au,ap+au+dp)]}
        # When one extreme contains zero positives but positive completions
        # exist, optimize only over completions with a defined denominator.
        if ap+dp+du==0 and au:out[key]["recall_bounds"][0]=1.0
        if ap+au+dp==0 and du:out[key]["recall_bounds"][1]=0.0
    paired=[r for r in rows if r["comparator_available"]]
    lower=upper=0;unknown_disagreements=disagreements=0
    for r in paired:
        a,b=int(r["current_admit"]),int(r["baseline_admit"])
        y=labels.get(r["decision_id"])
        if a!=b:
            disagreements+=1
            if y is None:
                lower-=1;upper+=1;unknown_disagreements+=1
            else:
                delta=int(a!=y)-int(b!=y);lower+=delta;upper+=delta
    out["paired_binary_decision_error_difference"]={"n":len(paired),"disagreements":disagreements,
        "unadjudicated_disagreements":unknown_disagreements,
        "current_minus_baseline_bounds":[frac(lower,len(paired)),frac(upper,len(paired))]}
    return {"cohort_n":n,"adjudicated_n":sum(r["decision_id"] in labels for r in rows),
            "runtime_failures":sum(bool(r.get("runtime_error")) for r in rows),
            "policies":out,"scope":"finite observed registered-target cohort; not a future risk guarantee or astrophysical classification"}

def audit_priority(rows,labels,budget,seed):
    """Maximize guaranteed contraction of paired finite-cohort error bounds.

    Every previously unadjudicated disagreement reduces interval width by
    exactly 2/N if independently adjudicated. Agreement labels contribute
    zero to this particular interval. Do not use the selected subset as a
    representative population sample.
    """
    if type(budget) is not int or budget<0:raise ValueError("invalid audit budget")
    rng=random.Random(seed)
    eligible=[r for r in rows if r["decision_id"] not in labels]
    rng.shuffle(eligible)
    eligible.sort(key=lambda r:not (r["comparator_available"] and r["current_admit"]!=r["baseline_admit"]))
    chosen=eligible[:budget]
    rng.shuffle(chosen)
    return chosen


def coverage_audit(db,spec,rows):
    """Separate inbox coverage from enrolled review coverage, never infer labels."""
    from collections import Counter
    from statistics import median
    start=policy.instant(spec["start_utc"]).timestamp()
    end=policy.instant(spec["end_utc"]).timestamp()
    enrolled={(r["survey"].lower(),r["oid"]):r for r in rows}
    inbox=db.execute("SELECT lower(survey),oid,first_seen,state FROM inbox WHERE first_seen>=? AND first_seen<?",(start,end)).fetchall()
    public=[r for r in inbox if r[0] in ("rubin","ztf")]
    per={}
    for survey in ("rubin","ztf"):
        subset=[r for r in public if r[0]==survey]
        matched=[r for r in subset if (survey,r[1]) in enrolled]
        states=Counter(r[3] for r in subset)
        delays=[]
        for _,oid,seen,_ in matched:
            d=enrolled[(survey,oid)]
            recorded=d.get("local_inbox_first_seen_utc")
            if recorded is not None and abs(policy.instant(recorded).timestamp()-seen)<.001:
                delay=policy.instant(d["decision_utc"]).timestamp()-seen
                if delay>=0:delays.append(delay)
        per[survey]={"local_inbox_objects":len(subset),"enrolled_from_inbox":len(matched),
            "not_enrolled_from_inbox":len(subset)-len(matched),
            "inbox_states_at_evaluation":dict(states),
            "recorded_delay_n":len(delays),"median_local_queue_to_decision_seconds":median(delays) if delays else None}
    scans=db.execute("SELECT provider,state,count(*) FROM scans WHERE end>? AND start<? GROUP BY provider,state",(start,end)).fetchall()
    return {"survey":per,"scan_windows_overlapping_study":[{"provider":p,"state":s,"count":n} for p,s,n in scans],
            "scope":"local discovered inbox and recorded reviews; not all provider alerts; local first-seen is not broker arrival; inbox states reflect evaluation time, not historic cutoff"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state",required=True,type=Path)
    p.add_argument("--study-id",required=True)
    p.add_argument("--labels",type=Path)
    p.add_argument("--blind-audit",action="store_true")
    p.add_argument("--audit-budget",type=int,help="Optional blinded disagreement-priority label allocation")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(argv)
    db=sqlite3.connect((a.state/"state.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)
    try:
        spec,rows=read_decisions(db,a.study_id)
        err=db.execute("SELECT value FROM meta WHERE key=?",("prospective_error:"+a.study_id,)).fetchone()
        status=json.loads(err[0]) if err else None
        coverage=coverage_audit(db,spec,rows)
    finally:db.close()
    raw=json.loads(a.labels.read_text(encoding="utf-8")) if a.labels else []
    labels=label_map(rows,raw)
    if a.blind_audit:
        # Do not expose model decisions or grades to an adjudicator.
        pool=[r for r in rows if r["decision_id"] not in labels]
        if a.audit_budget is not None:
            pool=audit_priority(rows,labels,a.audit_budget,policy.digest(spec))
        output=[{k:r[k] for k in ("decision_id","oid","survey","decision_utc","version")} for r in pool]
    else:
        if a.audit_budget is not None:p.error("audit budget requires --blind-audit")
        output={"study":spec,"study_error":status,"evaluation":bounds(rows,labels),"coverage_audit":coverage}
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(output,f,indent=2,allow_nan=False)
    return 0
if __name__=="__main__":raise SystemExit(main())
