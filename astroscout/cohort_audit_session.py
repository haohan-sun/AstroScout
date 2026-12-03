"""Offline prospective-cohort audit protocol. No report authorization.

Keep the frozen private state and every immutable journal version.
The operator must not choose seeds after seeing labels or restart to shop
for certificates. Hashes detect accidental edits, not malicious operators.
"""
import argparse,json,secrets,sqlite3
from datetime import datetime,timezone
from pathlib import Path
from . import candidate_review as policy
from .prospective import read_decisions,label_map
from .cohort_audit import Audit,UniformAudit
from .targeted_audit import TargetedAudit

POLICIES=("current","baseline")

def write_new(path,payload):
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(payload,f,indent=2,sort_keys=True,allow_nan=False)

def frozen(db,study_id,now=None,design='targeted'):
    if design not in ('targeted','uniform','stratified'):raise ValueError('invalid design')
    spec,rows=read_decisions(db,study_id)
    now=now or datetime.now(timezone.utc)
    if now<policy.instant(spec["end_utc"]):raise ValueError("study window not closed")
    err=db.execute("SELECT value FROM meta WHERE key=?",("prospective_error:"+study_id,)).fetchone()
    if err and json.loads(err[0]):raise ValueError("study integrity error")
    eligible=[r for r in rows if r["comparator_available"]]
    # Restrict paired comparison to the exact same fixed cohort.
    data=[{"id":r["decision_id"],"oid":r["oid"],"survey":r["survey"],"decision_utc":r["decision_utc"],
        "decisions":{"current":1 if r["current_admit"] else -1,"baseline":1 if r["baseline_admit"] else -1}}
        for r in eligible]
    if not data:raise ValueError("empty paired cohort")
    base={"schema":"astroscout-cohort-audit-v1","study":spec,"rows":data,"excluded_comparator_unavailable":len(rows)-len(data),
          "policies":list(POLICIES),"alpha":.05,"risk_target":.1,"design":design}
    seed=secrets.randbits(128)
    base["seed"]=seed
    return {"frozen":base,"digest":policy.digest(base),"seed":seed,"journal":[],"pending":None}

def replay(session):
    base=session["frozen"]
    if policy.digest(base)!=session["digest"] or base["schema"]!="astroscout-cohort-audit-v1":
        raise ValueError("frozen cohort digest mismatch")
    if "seed" in base and session["seed"]!=base["seed"]:raise ValueError("seed mismatch")
    design=base.get("design","stratified")
    if design not in ("stratified","uniform","targeted"):raise ValueError("unknown design")
    cls={"uniform":UniformAudit,"stratified":Audit,"targeted":TargetedAudit}[design]
    a=cls(base["rows"],base["policies"],session["seed"],base["alpha"])
    def check(batch):
        ids=a.next_batch(batch["budget"],batch["mode"])
        if not ids or ids!=batch["ids"]:raise ValueError("audit order mismatch")
    for batch in session["journal"]:
        check(batch)
        verified=validated_labels(base,a.pending,batch["adjudication_records"])
        if verified!=batch["labels"]:raise ValueError("journal labels mismatch")
        a.submit(verified)
    if session["pending"] is not None:check(session["pending"])
    return a

def request(session,budget,mode=None):
    a=replay(session)
    mode=mode or ("targeted" if isinstance(a,TargetedAudit) else "uniform" if isinstance(a,UniformAudit) else "width")
    ids=a.next_batch(budget,mode)
    if not ids:return []
    session["pending"]={"budget":budget,"mode":mode,"ids":ids}
    rows={r["id"]:r for r in session["frozen"]["rows"]}
    return [{k:rows[i][k] for k in ("id","oid","survey","decision_utc")} for i in ids]

def validated_labels(base,pending,records):
    if pending is None:raise ValueError("no pending audit")
    rows={r["id"]:r for r in base["rows"]}
    labels={}
    for x in records:
        i=x.get("decision_id")
        if i not in pending or i in labels:raise ValueError("unexpected or duplicate audit response")
        if x.get("label") is None:
            if x.get("status")!="unresolved":raise ValueError("explicit unresolved status required")
            labels[i]=None
        else:
            # Reuse the existing prospective adjudication attestation contract.
            labels.update(label_map([dict(rows[i],decision_id=i)],[x]))
    return labels

def resolve(session,records):
    a=replay(session)
    labels=validated_labels(session["frozen"],a.pending,records)
    a.submit(labels)
    session["journal"].append(dict(session["pending"],labels=labels,adjudication_records=records))
    session["pending"]=None
    return a.risk()

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    f=sub.add_parser("freeze");f.add_argument("--state",type=Path,required=True);f.add_argument("--study-id",required=True)
    f.add_argument("--output",type=Path,required=True)
    f.add_argument("--design",choices=("targeted","uniform","stratified"),default="targeted")
    r=sub.add_parser("request");r.add_argument("--session",type=Path,required=True);r.add_argument("--budget",type=int,required=True)
    r.add_argument("--output",type=Path,required=True);r.add_argument("--blind-output",type=Path,required=True)
    a=sub.add_parser("resolve");a.add_argument("--session",type=Path,required=True);a.add_argument("--labels",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True);a.add_argument("--certificate",type=Path,required=True)
    args=p.parse_args()
    if args.cmd=="freeze":
        with sqlite3.connect((args.state/"state.sqlite3").resolve().as_uri()+"?mode=ro",uri=True) as db:
            write_new(args.output,frozen(db,args.study_id,design=args.design))
        return
    session=json.loads(args.session.read_text(encoding="utf-8"))
    if args.cmd=="request":
        if args.output.resolve()==args.blind_output.resolve() or args.output.exists() or args.blind_output.exists():raise ValueError("output exists")
        ids=request(session,args.budget)
        if not ids:raise ValueError("no affordable remaining scheduled look")
        write_new(args.output,session);write_new(args.blind_output,ids)
    else:
        if args.output.resolve()==args.certificate.resolve() or args.output.exists() or args.certificate.exists():raise ValueError("output exists")
        result=resolve(session,json.loads(args.labels.read_text(encoding="utf-8")))
        # No authorization; the certificate only describes this frozen cohort.
        write_new(args.output,session)
        write_new(args.certificate,{"cohort_digest":session["digest"],"journal_digest":policy.digest(session["journal"]),
            "risk":result,"scope":"fixed paired cohort; independent uniformly randomized audit order; no future or reporting guarantee"})
if __name__=="__main__":main()
