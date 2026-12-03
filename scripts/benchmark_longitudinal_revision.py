"""Controlled longitudinal review, using the actual review agent.
Compare full refresh with persistent repair on the same task replies.
No calls to external providers; no astrophysical labels are manufactured.
"""
import argparse,copy,json,tempfile
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
from astroscout import candidate_review as policy
from astroscout.review_agent import review_one,TASKS
from astroscout.scientific_assessment import assess
from scripts.benchmark_evidence_revision import fixture,inject,FAULTS

def experiment(n=16):
    totals={};examples=[]
    # Each episode: initial evidence, an observed contradictory reply in the
    # stored evidence, then an independent repair response. Equal information.
    cases=("catalog_conflict","forced_conflict","image_wrong_row","broker_conflict","missing_triplet","ephemeris_conflict")
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d)
        for seed in range(n):
            for fault in cases:
                now=datetime.now(timezone.utc)
                row,snap,clean,v=fixture(seed,now)
                def adapter(task,row,snapshot):
                    if task=="sync":return {"state":"complete","snapshot":copy.deepcopy(snap)}
                    return copy.deepcopy(clean[task])
                initial=review_one(row,folder,adapter,rounds=1)
                if not initial["decision"]["report_allowed"]:raise ValueError("clean control not admitted")
                damaged=copy.deepcopy(initial)
                inject(fault,damaged["snapshot"],damaged["results"])
                damaged["assessment"]=assess(row,damaged["snapshot"],damaged["results"],v)
                gate=policy.decide(row,damaged["snapshot"],damaged["assessment"],now=datetime.now(timezone.utc))
                if gate["report_allowed"]:raise ValueError("fault escaped")
                # Repair can either succeed or remain contradicted.
                for repairable in (True,False):
                    def reply(task,row,snapshot):
                        if task=="sync":return {"state":"complete","snapshot":copy.deepcopy(snap)}
                        source=clean if repairable else damaged["results"]
                        return copy.deepcopy(source[task])
                    cache_only=copy.deepcopy(damaged)
                    # Keep the same cache and final scientific gate, but remove
                    # the previous graph's retry/dependency information.
                    cache_only.pop("assessment",None)
                    for name,prior in (("full_refresh",None),("cache_without_repair_plan",cache_only),("persistent_revision",damaged)):
                        out=review_one(row,folder,reply,prior=prior,rounds=1)
                        a=totals.setdefault(name,Counter())
                        a["episodes"]+=1;a["task_attempts"]+=len(out["attempts"])
                        a["correct_gate"]+=int(out["decision"]["report_allowed"]==repairable)
                        a["repaired_controls"]+=int(repairable and out["decision"]["report_allowed"])
                        a["unresolved_blocked"]+=int(not repairable and not out["decision"]["report_allowed"])
                        a["missed_recovery"]+=int(repairable and not out["decision"]["report_allowed"])
                        if seed==0:examples.append({"fault":fault,"repairable":repairable,"method":name,"tasks":[v["task"] for v in out["attempts"]],"allowed":out["decision"]["report_allowed"],"retry_tasks":out["assessment"]["evidence_graph"]["retry_tasks"]})
    return {"seeds":n,"faults":list(cases),"methods":{k:dict(v) for k,v in totals.items()},"examples":examples,
            "scope":"Controlled repeated verification using production review_one, simulated task replies and deterministic fault injection; costs are task attempts, not network or real sky error rates."}
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--seeds",type=int,default=16);a=p.parse_args()
    r=experiment(a.seeds)
    with a.output.open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False)
    print(r["methods"],flush=True)
if __name__=="__main__":main()
