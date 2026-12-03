"""Controlled 30-day time-advanced integration replay, not a live survey.
Actual SQLite Store, persistent dispatcher and scientific assessment.
All task replies are constructed fixtures. No private data or network.
"""
import argparse,copy,json,tempfile,time
from datetime import datetime,timezone
from pathlib import Path
from collections import Counter
from astroscout.bot_runtime import Store
from astroscout.unified_runtime import UnifiedRuntime,load
from astroscout.scientific_acquisition import CertificatePlanner,extract_scenario,evidence_state
from astroscout.portfolio_acquisition import Portfolio
from astroscout.review_agent import version
from scripts.benchmark_scientific_acquisition import episode
from scripts.benchmark_evidence_revision import fixture
from astroscout.candidate_review import digest

START=datetime(2026,12,3,tzinfo=timezone.utc).timestamp()
CYCLES=144
def utc(t):return datetime.fromtimestamp(t,timezone.utc)
def run():
    training=[extract_scenario(*episode(i,"in_distribution",utc(START)),utc(START)) for i in range(10000,10128)]
    report={}
    for method in ("oldest","rolling"):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);store=Store(root);u=UnifiedRuntime(store)
            p=Portfolio(CertificatePlanner(training,price=.01));p.training_digest=digest(training)
            cases={};served=set();last={};gaps=[];records=[];n=0
            counts=Counter();started=time.monotonic()
            def add(count,at):
                nonlocal n
                with store.db:
                    for _ in range(count):
                        n+=1;row,s,r,v=fixture(70000+n,utc(at))
                        alias=f"AS-{n:03d}"
                        row=dict(row,AS_alias=alias,folder=alias+"_"+row["object_id"])
                        store._register(row,"archive",0.)
                        cases[alias]=(row,at);last[alias]=at
            add(12,START)
            for c in range(CYCLES):
                at=START+18000*c
                if c and c%12==0:add(2,at)
                # Same exogenous replies per target, cycle, task for both
                # policies. Outage windows and new versions are predeclared.
                def observation(row):
                    i=int(row["AS_alias"][3:])
                    epoch=1 if c>=72 and i%3==0 else 0
                    _,snap,res,v=episode(70000+i,"in_distribution",utc(at))
                    # episode uses the same object identity as fixture.
                    # A changed original exposure requires all old evidence
                    # to be refreshed. Use a version-changing extra row field
                    # that does not change the underlying physical flux.
                    if epoch:
                        # change a genuine source row flux, then rebuild
                        # image row identity and each version-bound reply.
                        snap["rows"][0]["r:psfFlux"]+=1.
                        v=version(row,snap)
                        for t,reply in res.items():
                            reply["version"]=v
                            if t=="sync":continue
                        for im in res.get("image",{}).get("response",[]) or []:
                            if isinstance(im,dict) and im.get("source_id")==snap["rows"][0]["r:diaSourceId"]:
                                im["row_digest"]=digest(snap["rows"][0])
                    return snap,res,v
                def adapter(task,row,snap):
                    if c%24 in (8,9) and task in ("sync","history"):
                        return {"state":"rate_limited"}
                    new,replies,_=observation(row)
                    if task=="sync":return {"state":"complete","snapshot":new}
                    return copy.deepcopy(replies[task])
                # Simulate loss of process between reservation and receipt,
                # then reopen the actual database. No request is reissued.
                cycle=int(at//1800)
                if c%17==0:
                    u.open(cycle,24,6,at,policy_name=method)
                    x=u.members(cycle)[0]
                    rid=u.reserve(cycle,x["alias"],"sync",at,expected_version=x["version"])
                    assert rid is not None
                    counts["injected_interruptions"]+=1
                    store.close();store=Store(root);u=UnifiedRuntime(store)
                r=u.run(cycle,24,6,adapter,at=at,policy_name=method,models={"rubin":p})
                counts["interrupted"]+=r["interrupted"]
                counts["cycles"]+=1
                counts["tokens"]+=24-r["remaining"]
                counts["budget_violations"]+=int(r["remaining"]<0)
                rows=store.db.execute("SELECT * FROM unified_requests WHERE cycle=?",(cycle,)).fetchall()
                counts["reservations"]+=len(rows)
                counts["non_sync"]+=sum(x["task"]!="sync" for x in rows)
                counts["rolling_actions"]+=sum(x["selection"]=="rolling_claim_quota" for x in r["trace"])
                counts["fair_actions"]+=sum(x["selection"]=="fair_first_attempt" for x in r["trace"])
                counts["sync_failed"]+=sum(x["task"]=="sync" and x["state"]=="complete" and x["health"]==0 for x in rows)
                for alias in {x["alias"] for x in rows}:
                    gaps.append((at-last[alias])/3600);last[alias]=at;served.add(alias)
                # Confirm same-cycle restart cannot spend the budget again.
                if c%19==0:
                    before=u.remaining(cycle)
                    store.close();store=Store(root);u=UnifiedRuntime(store)
                    again=u.run(cycle,24,6,adapter,at=at,policy_name=method,models={"rubin":p})
                    counts["restart_extra_requests"]+=len(again["trace"])
                    assert again["remaining"]==before
                findings=terminal=wrong=0
                for x in u.members(cycle):
                    a=load(x["claim"],None)
                    if x["sync_cycle"]!=cycle:
                        assert a is None or x["last_service"]<at
                        continue
                    if not a:continue
                    assert a["report_allowed"] is False
                    row=cases[x["alias"]][0];snap,res,v=observation(row)
                    ref=evidence_state(row,snap,res,v,utc(at))
                    terminal+=int(a["terminal"] is not None and a["terminal"]==ref["terminal"])
                    wrong+=int(a["terminal"] is not None and a["terminal"]!=ref["terminal"])
                    findings+=len(set(a["findings"])&set(ref["findings"]))
                    counts["unsupported_findings"]+=len(set(a["findings"])-set(ref["findings"]))
                counts["terminal_cycle_outcomes"]+=terminal;counts["wrong_terminal"]+=wrong
                counts["supported_findings"]+=findings
                records.append({"cycle":c,"remaining":r["remaining"],"requests":len(rows),"terminal":terminal,"findings":findings})
            counts["targets"]=len(cases);counts["served_targets"]=len(served)
            counts["max_service_gap_hours"]=max(gaps,default=0)
            counts["max_unserved_tail_hours"]=max((START+18000*(CYCLES-1)-v)/3600 for v in last.values())
            counts["outbox_rows"]=store.db.execute("SELECT count(*) FROM outbox").fetchone()[0]
            counts["nondefault_grades"]=store.db.execute("SELECT count(*) FROM targets WHERE grade!='unreviewed'").fetchone()[0]
            counts["elapsed_seconds"]=time.monotonic()-started
            assert counts["budget_violations"]==counts["wrong_terminal"]==counts["unsupported_findings"]==counts["outbox_rows"]==counts["nondefault_grades"]==counts["restart_extra_requests"]==0
            assert counts["interrupted"]==counts["injected_interruptions"]
            report[method]={"metrics":dict(counts),"cycles":records}
            store.close()
            print(method,dict(counts),flush=True)
    return {"cycles":CYCLES,"period_hours":5,"simulated_span_hours":CYCLES*5,
            "scope":"Controlled time-advanced replay, synthetic arrivals and replies, 24 logical tokens per selected cycle, not real elapsed availability, actual network costs or independent sky truth.",
            "methods":report}
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    r=run()
    with a.output.open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
