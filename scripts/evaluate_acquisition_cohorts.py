"""Evaluate budgeted acquisition on durably recorded full first-round outcomes.

This is an offline retrieval-utility evaluation, not astrophysical precision.
Only the earliest complete cohort per registered object is included. Train
and test are chronologically separated and disjoint by object.
"""
import argparse
import json
import sqlite3
from pathlib import Path
from collections import Counter
from astroscout.acquisition import TASKS,BITS,Planner,fit_cohorts,model_selection
from scripts.benchmark_acquisition import BUDGETS,evaluation
from astroscout.robust_acquisition import build,recent

def read_cohorts(db,survey):
    rows=db.execute(
        "SELECT c.alias,t.oid,c.time,c.mask FROM acquisition_cohorts c JOIN targets t ON t.alias=c.alias "
        "WHERE lower(t.survey)=? ORDER BY c.time,c.alias,c.version",(survey.lower(),)).fetchall()
    seen=set();cohorts=[]
    for alias,oid,at,outcome in rows:
        if oid in seen:continue
        seen.add(oid)
        cohorts.append((float(at),int(outcome)))
    return cohorts

def evaluate(cohorts,min_train=30,min_test=10):
    n=len(cohorts)
    if n<min_train+min_test:
        return {"state":"insufficient_cohorts","cohorts":n,"minimum_train":min_train,"minimum_test":min_test}
    cohorts=sorted(cohorts,key=lambda x:x[0])
    split=min(max(min_train,int(.7*n)),n-min_test)
    cutoff=cohorts[split-1][0]
    train=[m for t,m in cohorts if t<=cutoff]
    test=[m for t,m in cohorts if t>cutoff]
    if len(train)<min_train or len(test)<min_test:
        return {"state":"insufficient_time_separation","cohorts":n,"train":len(train),"test":len(test)}
    p,w=fit_cohorts(train)
    sp,sw,meta=model_selection(train)
    independent=Planner(p);joint=Planner(p,scenarios=w);selected=Planner(sp,scenarios=sw)
    models={"fixed":(independent,"fixed"),"cheap":(independent,"cheap"),
            "greedy":(independent,"greedy"),"success_cost":(independent,"success_cost"),
            "independent_exact":(independent,"exact"),"joint_greedy":(joint,"greedy"),
            "joint_exact":(joint,"exact"),"selected_exact":(selected,"exact"),
            "robust":(build(train)[0],"exact"),"recent_selected":(recent(train),"exact")}
    histogram=Counter(test)
    truth=[histogram[m]/len(test) for m in range(64)]
    metrics={}
    for budget in BUDGETS:
        metrics[str(budget)]={}
        for name,(planner,method) in models.items():
            utility,cost,full=evaluation(planner,method,truth,budget)
            metrics[str(budget)][name]={"mean_utility":utility,"mean_cost_tokens":cost,
                "full_resolution_fraction":full}
    return {"state":"evaluated","cohorts":n,"train":len(train),"test":len(test),
            "cutoff_unix":cutoff,"selection":meta,"metrics":metrics,
            "scope":"chronological full-first-round retrieval cohort, offline replay; not all alerts, scientific accuracy, prospective operation, or actual latency"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("--survey",choices=("rubin","ztf"),required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    path=a.state/"state.sqlite3"
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
        result=evaluate(read_cohorts(db,a.survey))
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(result["state"],result.get("cohorts"))
if __name__=="__main__":main()
