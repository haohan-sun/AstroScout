"""Controlled scheduling stress test; synthetic workload, not astronomical discovery accuracy.

All policies see identical arrivals and outage masks for each seed. No policy
can see future events or outcomes. Target-bundle budgets are matched; the
metric is verification coverage of observed events, not classification.
"""
from __future__ import annotations
import argparse,json,random,statistics,hashlib
from datetime import datetime,timedelta,timezone
from pathlib import Path
from astroscout.evidence_scheduler import plan,update_state

START=datetime(2026,1,1,tzinfo=timezone.utc)
STEPS=84
STEP_HOURS=2
BUDGET=2
POLICIES=("round_robin","priority_only","age_only","event_only","adaptive_v1","adaptive")
SCENARIOS=("sparse","bursty","outage","overload")
SEEDS=tuple(range(200,230))

def workload(seed,scenario):
    rng=random.Random(seed)
    n=48 if scenario=="overload" else 24
    priority=[rng.uniform(.1,5) for _ in range(n)]
    # Priorities are intentionally independent of the acquisition outcomes.
    arrival=[]
    failure=[]
    for t in range(STEPS):
        a=[]
        f=[]
        for i in range(n):
            p=.035
            if scenario=="bursty":
                p=.25 if (t//7+i//6)%5==0 else .015
            if scenario=="overload":p=.08
            a.append(rng.random()<p)
            outage=scenario=="outage" and (16<=t<23 or 48<=t<55)
            f.append(outage or rng.random()<.08)
        arrival.append(a)
        failure.append(f)
    return priority,arrival,failure

def simulate(trace,policy):
    priority,arrival,failure=trace
    n=len(priority)
    ids=[str(i).zfill(3) for i in range(n)]
    versions=[0]*n
    states=[{} for _ in ids]
    pending=[[] for _ in ids]
    successes=[-1]*n
    attempts=[-1]*n
    events=[]
    queries=failed=idle=stale=0
    for t in range(STEPS):
        now=START+timedelta(hours=t*STEP_HOURS)
        for i in range(n):
            if arrival[t][i]:
                versions[i]+=1
                # Include all arrivals, including the right-censored end.
                event={"arrived":t,"verified":None}
                events.append(event)
                pending[i].append(event)
        jobs=[{"oid":ids[i],"version":str(versions[i]),"priority":priority[i],"state":states[i]} for i in range(n)]
        if policy=="round_robin":
            selected=[(t*BUDGET+j)%n for j in range(BUDGET)]
        elif policy=="priority_only":
            selected=sorted(range(n),key=lambda i:(-priority[i],ids[i]))[:BUDGET]
        else:
            selected=[int(x["oid"]) for x in plan(jobs,BUDGET,now,mode=policy)["selected"]]
        for i in selected:
            queries+=1
            attempts[i]=t
            if not pending[i]:idle+=1
            if failure[t][i]:
                failed+=1
                checks={"official_tns":{"state":"unverified"}}
            else:
                checks={"official_tns":{"state":"no_match","authority":"official_public_web"}}
                successes[i]=t
                for event in pending[i]:event["verified"]=t
                pending[i].clear()
            states[i]=update_state(states[i],checks,str(versions[i]),now)
        stale+=sum(bool(pending[i]) for i in range(n))
    # 12-hour verification rate uses only arrivals with full 12-hour follow-up.
    evaluable=[e for e in events if e["arrived"]+6<STEPS]
    verified=[e for e in evaluable if e["verified"] is not None and e["verified"]-e["arrived"]<=6]
    # Censored latency clipped at 12 h: never exclude unresolved events.
    restricted=[min(6,(e["verified"]-e["arrived"]) if e["verified"] is not None else 6)*STEP_HOURS for e in evaluable]
    return {"events":len(evaluable),"verified_12h":len(verified),"coverage_12h":len(verified)/max(1,len(evaluable)),
            "restricted_latency_hours":statistics.mean(restricted) if restricted else 0,
            "queries":queries,"failed_queries":failed,"queries_without_pending_event":idle,
            "pending_target_hours":stale*STEP_HOURS,"never_verified":sum(x<0 for x in successes)}

def run():
    results={}
    raw=[]
    for scenario in SCENARIOS:
        data={p:[] for p in POLICIES}
        for seed in SEEDS:
            trace=workload(seed,scenario)
            for policy in POLICIES:
                row=simulate(trace,policy)
                data[policy].append(row)
                raw.append({"scenario":scenario,"seed":seed,"policy":policy,**row})
        results[scenario]={p:{k:statistics.mean(r[k] for r in rows) for k in rows[0]} for p,rows in data.items()}
    # Paired seed bootstrap, independently by scenario. Report all comparisons.
    rng=random.Random(7001)
    comparisons={}
    for scenario in SCENARIOS:
        comparisons[scenario]={}
        for baseline in POLICIES[:-1]:
            ar=[r for r in raw if r["scenario"]==scenario and r["policy"]=="adaptive"]
            br=[r for r in raw if r["scenario"]==scenario and r["policy"]==baseline]
            d=[a["coverage_12h"]-b["coverage_12h"] for a,b in zip(ar,br)]
            boot=sorted(statistics.mean(rng.choices(d,k=len(d))) for _ in range(2000))
            comparisons[scenario][baseline]={"delta_coverage_12h":statistics.mean(d),
                "paired_seed_bootstrap_95":[boot[50],boot[1949]]}
    return {"scope":"synthetic scheduling stress test; not real discovery performance",
        "protocol":{"seeds":list(SEEDS),"steps":STEPS,"step_hours":STEP_HOURS,"budget":BUDGET,
                    "scenarios":list(SCENARIOS),"policies":list(POLICIES),
                    "primary":"coverage within 12 hours","bootstrap_samples":2000,
                    "development_seeds":[100,129],"holdout_seeds":[200,229],
                    "fairness_quota":"1/8 target-bundle slots"},
        "aggregate":results,"paired_comparisons":comparisons,"per_seed":raw}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=run()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    for scenario,rows in result["aggregate"].items():
        print(scenario)
        for name,r in rows.items():
            print(name,"coverage_12h",round(r["coverage_12h"],4),
                  "latency_h",round(r["restricted_latency_hours"],3),
                  "queries",round(r["queries"],2),"pending_target_h",round(r["pending_target_hours"],2))
    print("result_sha256",hashlib.sha256(a.output.read_bytes()).hexdigest())
if __name__=="__main__":main()
