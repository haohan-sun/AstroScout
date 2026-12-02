"""TNS 2.0 durable single-event submission queue.

Sandbox and production are strictly separated. A transport timeout after POST
is an unknown outcome: never blindly resend. Production requires explicit
payload approval, independent sandbox acceptance, fresh scientific readiness
and a final authenticated cone search. Daemon never calls send by itself.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import re
from datetime import datetime,timezone,timedelta
from pathlib import Path
from . import candidate_review as policy
from .bot_runtime import Store,exclusive,dumps,now

HOSTS={"sandbox":"https://sandbox.wis-tns.org","production":"https://www.wis-tns.org"}
BLOCK={0,1,2,3,4,5,6,7,10,20,21,22}
ID=re.compile(r"[0-9]{4}[A-Za-z]+")
INTERNAL=re.compile(r"[A-Za-z0-9_#|-]{1,30}")

def number(x):
    if isinstance(x,bool):
        raise ValueError("boolean is not a number")
    n=float(x)
    if not math.isfinite(n):
        raise ValueError("nonfinite value")
    return n

def positive_id(x):
    return not isinstance(x,bool) and re.fullmatch(r"[1-9]\d*",str(x)) is not None

def date(s):
    # Our builder uses UTC ISO, not fractional civil days.
    v=datetime.fromisoformat(str(s).replace("Z","+00:00"))
    return v.replace(tzinfo=timezone.utc) if v.tzinfo is None else v.astimezone(timezone.utc)

def validate(payload):
    if set(payload)!={"at_report"} or set(payload["at_report"])!={"0"}:
        raise ValueError("exactly one discovery report required")
    p=payload["at_report"]["0"]
    ra,dec=number(p["ra"]["value"]),number(p["dec"]["value"])
    if not 0<=ra<360 or not -90<=dec<=90:
        raise ValueError("invalid coordinates")
    for k in ("ra","dec"):
        if p[k].get("units")!="arcsec" or number(p[k]["error"])<=0:
            raise ValueError("explicit positive astrometric uncertainty required")
    for k in ("reporting_groupid","data_source_groupid","at_type"):
        if not positive_id(p[k]):
            raise ValueError("verified numeric TNS IDs required")
    if not p.get("reporter","").strip() or not INTERNAL.fullmatch(p["internal_name"]):
        raise ValueError("invalid reporter/internal name")
    ids=p.get("internal_ids",{})
    if ids!={"internal_name":p["internal_name"]}:
        raise ValueError("internal_ids must echo the report identity")
    discovery=date(p["discovery_datetime"])
    phot=p["photometry"]["photometry_group"]
    if not 1<=len(phot)<=10 or set(phot)!={str(i) for i in range(len(phot))}:
        raise ValueError("photometry must have contiguous indices")
    for x in phot.values():
        if date(x["obsdate"])<discovery or number(x["flux_error"])<=0:
            raise ValueError("invalid detection photometry")
        number(x["flux"])
        for k in ("flux_unit","filterid","instrumentid"):
            if not positive_id(x[k]):
                raise ValueError("invalid photometry IDs")
    if date(phot["0"]["obsdate"])!=discovery:
        raise ValueError("first observation must be the discovery")
    n=p["non_detection"]
    if not n.get("obsdate") or date(n["obsdate"])>=discovery:
        raise ValueError("verified earlier non-detection required by local policy")
    number(n["limiting_flux"])
    for k in ("flux_unit","filterid","instrumentid"):
        if not positive_id(n[k]):
            raise ValueError("invalid non-detection IDs")
    return p

def fresh_ready(store,alias,version):
    row=store.db.execute("SELECT * FROM targets WHERE alias=?",(alias,)).fetchone()
    if not row or not row["latest_json"]:
        raise ValueError("unknown/unreviewed target")
    latest=json.loads(row["latest_json"])
    snapshot=latest.get("snapshot",{})
    if latest.get("review_in_progress"):
        raise ValueError("review in progress")
    if latest.get("version")!=version or not version:
        raise ValueError("source version changed")
    original=json.loads(row["row_json"])
    # Recompute from current evidence, never trust an old grade or pending list.
    from .review_agent import TASKS,complete
    results=latest.get("results",{})
    if not all(complete(results.get(task,{})) for task in TASKS):
        raise ValueError("required retrieval tasks are incomplete")
    from .scientific_assessment import assess
    at=datetime.now(timezone.utc)
    assessment=assess(original,snapshot,latest.get("results",{}),version,now=at)
    if assessment["evidence_graph"]["retry_tasks"]:
        raise ValueError("unresolved evidence dependency conflict")
    decision=policy.decide(original,snapshot,assessment,now=at)
    if decision.get("version")!=version or decision.get("grade")!="S" or not decision["report_allowed"] or latest.get("pending"):
        raise ValueError("scientific gate not satisfied")
    return latest

def queue(store,mode,alias,version,payload):
    p=validate(payload)
    if mode not in HOSTS or not policy.ALIAS.fullmatch(alias):
        raise ValueError("invalid mode/alias")
    if mode=="production":
        latest=fresh_ready(store,alias,version)
        if p["internal_name"] not in (alias,latest["oid"]):
            raise ValueError("wrong internal identity")
        # Bind the submitted fields to the exact prepared data. No arbitrary editing.
        prepared=latest.get("report_payload")
        if not prepared or policy.digest(prepared)!=policy.digest(payload):
            raise ValueError("payload not bound to verified observations")
    key=mode+":"+alias
    sha=policy.digest(payload)
    with store.db:
        existing=store.db.execute("SELECT * FROM outbox WHERE event=?",(key,)).fetchone()
        if existing:
            if existing["digest"]!=sha or existing["version"]!=version:
                raise ValueError("existing event cannot be overwritten")
            return key
        store.db.execute("INSERT INTO outbox(event,version,digest,payload,state,updated) VALUES (?,?,?,?,?,?)",
                         (key,version,sha,dumps(payload),"queued",now()))
    return key

def client(mode,action,data,*,post=None,env=None):
    if mode not in HOSTS or action not in ("set/bulk-report","get/bulk-report-reply"):
        raise ValueError("unknown TNS endpoint")
    env=os.environ if env is None else env
    key,name,ident=(env.get(k) for k in ("TNS_API_KEY","TNS_BOT_NAME","TNS_BOT_ID"))
    if not key or not name or not positive_id(ident):
        raise ValueError("TNS credentials unavailable")
    if post is None:
        import requests
        post=requests.post
    marker="tns_marker"+json.dumps({"tns_id":int(ident),"type":"bot","name":name})
    r=post(HOSTS[mode]+"/api/"+action,headers={"User-Agent":marker},
           data={"api_key":key,**data},timeout=(6,25),allow_redirects=False)
    if r.status_code not in (200,201,400,401,403,404,429):
        raise ValueError("unrecognized HTTP status")
    out=r.json()
    if not isinstance(out,dict) or "id_code" not in out:
        raise ValueError("invalid TNS reply")
    # Never persist any echoed credential.
    if key in dumps(out):
        raise ValueError("secret in server response")
    return out

def change(store,key,state,response=None,remote_id=None):
    with store.db:
        store.db.execute("UPDATE outbox SET state=?,response=?,remote_id=COALESCE(?,remote_id),updated=? WHERE event=?",
                         (state,dumps(response) if response is not None else None,remote_id,now(),key))

def send(store,event,approval,*,transport=client,duplicate=None):
    r=store.db.execute("SELECT * FROM outbox WHERE event=?",(event,)).fetchone()
    if not r or r["state"]!="queued":
        raise ValueError("only queued events can send")
    if approval!=r["digest"]:
        raise ValueError("payload digest approval required")
    mode,alias=event.split(":",1)
    payload=json.loads(r["payload"])
    p=validate(payload)
    if policy.digest(payload)!=r["digest"]:
        raise ValueError("queue integrity mismatch")
    if mode=="production":
        if os.environ.get("ASTROSCOUT_ENABLE_PRODUCTION_TNS")!="YES":
            raise ValueError("production disabled")
        latest=fresh_ready(store,alias,r["version"])
        if policy.digest(latest.get("report_payload"))!=r["digest"]:
            raise ValueError("prepared payload changed")
        # Sandbox must have accepted this exact payload/identity/version.
        prior=store.db.execute("SELECT * FROM outbox WHERE event=?",("sandbox:"+alias,)).fetchone()
        if not prior or prior["state"]!="sandbox_confirmed" or prior["digest"]!=r["digest"] or prior["version"]!=r["version"]:
            raise ValueError("matching sandbox acceptance required")
        if duplicate is None:
            from .data.tns import cone_search
            duplicate=cone_search
        check=duplicate(number(p["ra"]["value"]),number(p["dec"]["value"]),10)
        if check.get("state")!="no_match":
            raise ValueError("final authenticated TNS duplicate check did not clear")
    # A real transport requires the durable lease, not just a local SQLite file.
    if transport is client and store.allocation_checkpoint is None:
        raise ValueError("submission requires a verified durable checkpoint lease")
    # Commit pre-send intent before any network side effect.
    with store.db:
        cursor=store.db.execute("UPDATE outbox SET state='sending',updated=? WHERE event=? AND state='queued'",(now(),event))
        if cursor.rowcount!=1:
            raise ValueError("outbox claim lost")
    if store.allocation_checkpoint:
        store.allocation_checkpoint()
    try:
        response=transport(mode,"set/bulk-report",{"data":dumps(payload)})
        rid=(response.get("data") or {}).get("report_id")
        if str(response.get("id_code")) in ("200","201") and positive_id(rid):
            change(store,event,"awaiting_reply",response,str(rid))
        else:
            # A returned rejection may be definitive, but unknown outcomes must not retry.
            change(store,event,"needs_reconciliation",response)
    except Exception as e:
        change(store,event,"needs_reconciliation",{"error":type(e).__name__})
    if store.allocation_checkpoint:
        store.allocation_checkpoint()
    return store.db.execute("SELECT state FROM outbox WHERE event=?",(event,)).fetchone()[0]

def messages(value):
    if isinstance(value,dict):
        if "message_id" in value:
            yield value
        for x in value.values():
            yield from messages(x)
    elif isinstance(value,list):
        for x in value:
            yield from messages(x)

def parse_feedback(reply,internal):
    if str(reply.get("id_code"))=="404":
        return "pending",None
    if str(reply.get("id_code"))!="200":
        return "needs_reconciliation",None
    feedback=(reply.get("data") or {}).get("feedback")
    if isinstance(feedback,dict):
        feedback=feedback.get("at_report")
    if not isinstance(feedback,list) or len(feedback)!=1 or not isinstance(feedback[0],dict):
        return "needs_reconciliation",None
    item=feedback[0]
    if item.get("internal_ids",{}).get("internal_name")!=internal:
        return "needs_reconciliation",None
    entries=list(messages(item))
    ids={str(x["message_id"]) for x in entries}
    if ids & {str(x) for x in BLOCK}:
        return "rejected",None
    created=[x["objname"] for x in entries if str(x["message_id"])=="100" and ID.fullmatch(str(x.get("objname","")))]
    existing=[x["objname"] for x in entries if str(x["message_id"])=="101" and ID.fullmatch(str(x.get("objname","")))]
    if len(created)==1 and not existing and "103" in ids:
        return "confirmed",created[0]
    if len(existing)==1 and not created:
        return "existing_event_review",existing[0]
    return "needs_reconciliation",None

def poll(store,event,*,transport=client):
    r=store.db.execute("SELECT * FROM outbox WHERE event=?",(event,)).fetchone()
    if not r or r["state"]!="awaiting_reply" or not r["remote_id"]:
        raise ValueError("no known report receipt to poll")
    mode,alias=event.split(":",1)
    p=validate(json.loads(r["payload"]))
    try:
        response=transport(mode,"get/bulk-report-reply",{"report_id":r["remote_id"]})
        state,name=parse_feedback(response,p["internal_name"])
        if state=="pending":
            return "awaiting_reply"
        if state=="confirmed":
            state=mode+"_confirmed"
        change(store,event,state,{"reply":response,"tns_name":name})
        return state
    except Exception:
        # Polling known receipt is safe to retry later, unlike POST submission.
        return "awaiting_reply"

def recover(store):
    # A crash between sending intent and response persistence is ambiguous.
    with store.db:
        store.db.execute("UPDATE outbox SET state='needs_reconciliation',updated=? WHERE state='sending'",(now(),))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state",required=True,type=Path)
    p.add_argument("--checkpoint-dir",type=Path)
    p.add_argument("--archive",type=Path)
    cmd=p.add_subparsers(dest="command",required=True)
    q=cmd.add_parser("queue")
    q.add_argument("--mode",choices=HOSTS,required=True)
    q.add_argument("--alias",required=True)
    q.add_argument("--version",required=True)
    q.add_argument("--payload",type=Path,required=True)
    a=cmd.add_parser("send")
    a.add_argument("--event",required=True)
    a.add_argument("--approve-sha256",required=True)
    b=cmd.add_parser("poll")
    b.add_argument("--event",required=True)
    cmd.add_parser("status")
    args=p.parse_args(argv)
    if args.command!="status" and (not args.checkpoint_dir or not args.archive):
        p.error("outbox mutation requires verified durable checkpoint and canonical archive")
    import contextlib
    with contextlib.ExitStack() as stack:
        if args.checkpoint_dir:
            stack.enter_context(exclusive(args.checkpoint_dir/"writer.lock"))
        stack.enter_context(exclusive(args.state/"runtime.lock"))
        store=Store(args.state)
        try:
            advance=None
            if args.command!="status":
                from .checkpoints import bind
                advance=bind(store,args.checkpoint_dir,args.archive)
                recover(store)
                advance()
            if args.command=="queue":
                payload=json.loads(args.payload.read_text(encoding="utf-8"))
                event=queue(store,args.mode,args.alias,args.version,payload)
                advance()
                print(dumps({"event":event,"digest":policy.digest(payload)}))
            elif args.command=="send":
                print(send(store,args.event,args.approve_sha256))
            elif args.command=="poll":
                result=poll(store,args.event)
                advance()
                print(result)
            else:
                print(dumps([dict(x) for x in store.db.execute("SELECT event,version,digest,state,remote_id,updated FROM outbox")]))
        finally:
            store.close()
    return 0

if __name__=="__main__":
    raise SystemExit(main())
