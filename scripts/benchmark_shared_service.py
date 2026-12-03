"""Controlled shared transport replay; actual claim assessment, simulated routes.
Each policy sees only its own past request outcomes. Common exogenous
route trajectories and keyed Bernoulli draws, not common future knowledge.
"""
import argparse,copy,json,time
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import numpy as np
from astroscout.acquisition import TASKS,COSTS
from astroscout.scientific_acquisition import CertificatePlanner,evidence_state,extract_scenario
from astroscout.portfolio_acquisition import Portfolio
from astroscout.shared_service import Route,ServiceHealth,ServicePlanner
from scripts.benchmark_scientific_acquisition import episode

METHODS={"static":("static",True),"independent_hmm":("hmm",False),
         "shared_breaker":("breaker",True),"shared_beta":("beta",True),"shared_hmm":("hmm",True),"shared_mixture":("mixture",True)}
def run(n=32,start_seed=41000):
    now=datetime.now(timezone.utc)
    model=CertificatePlanner([extract_scenario(*episode(seed,"in_distribution",now),now) for seed in range(10000,10128)],price=.01)
    p=Portfolio(model)
    routes=[Route(t,t+":"+r,COSTS[t]+extra) for t in TASKS for r,extra in (("primary",0),("alternate",1))]
    index={r.name:i for i,r in enumerate(routes)}
    out={}
    for regime in ("ordinary","persistent_outages","rapid_recovery"):
        for budget in (24,36):
            metrics={m:Counter() for m in METHODS};paired=[]
            for j in range(n):
                rows=[episode(start_seed+4*j+i,"in_distribution",now) for i in range(4)]
                refs=[evidence_state(row,s,r,v,now) for row,s,r,v in rows]
                rng=np.random.default_rng(92000+start_seed-41000+j)
                # Different persistence regimes. Fixed before seeing outcomes.
                init,fail,rec={"ordinary":(.90,.035,.15),"persistent_outages":(.55,.07,.07),"rapid_recovery":(.65,.15,.50)}[regime]
                up=np.zeros((budget+1,len(routes)),bool);up[0]=rng.random(len(routes))<init
                for tick in range(1,len(up)):
                    up[tick]=np.where(up[tick-1],rng.random(len(routes))>=fail,rng.random(len(routes))<rec)
                # Keyed by tick, target and route. No policy may inspect these.
                draws=rng.random((budget+1,4,len(routes)))
                initial=[{t:copy.deepcopy(r[t]) for t in ("sync",*(() if i%2==0 else ("history","image","catalogs","broker_crosscheck","minor_planet")))}
                         for i,(row,s,r,v) in enumerate(rows)]
                record={}
                for name,(mode,shared) in METHODS.items():
                    start=time.monotonic()
                    health=ServiceHealth(mode);planner=ServicePlanner(p,routes,health,shared=shared)
                    e=copy.deepcopy(initial);attempts={};used=0;tick=0;trace=[];spent=[0]*4
                    def state():
                        actual=[evidence_state(row,s,x,v,now) for (row,s,r,v),x in zip(rows,e)]
                        st=tuple(p.state(a["tokens"],[t for t in TASKS if t not in x],terminal=a["terminal"] is not None,
                                         actual_utility=1. if a["terminal"] else .125*len(a["findings"])) for a,x in zip(actual,e))
                        return actual,st
                    actual,st=state();failed=0;repeat_failed=0;last_failure=set()
                    while used<budget:
                        choice,_=planner.choose(st,budget-used,tick,attempts)
                        if choice is None:break
                        i,r=choice;k=index[r.name]
                        assert r.cost<=budget-used and r.task not in e[i] and attempts.get((i,r.task),0)<2 and not actual[i]["terminal"]
                        prob=health.probability(planner.key(i,r),tick)
                        ok=bool(draws[tick,i,k]<(.96 if up[tick,k] else .08))
                        health.observe(planner.key(i,r),tick,ok,f"{tick}:{i}:{r.name}")
                        used+=r.cost;spent[i]+=r.cost;attempts[i,r.task]=attempts.get((i,r.task),0)+1
                        if ok:
                            e[i][r.task]=copy.deepcopy(rows[i][2][r.task]);last_failure.discard(r.name)
                        else:
                            failed+=1;repeat_failed+=int(r.name in last_failure);last_failure.add(r.name)
                        trace.append([tick,i,r.name,r.cost,ok,prob]);tick+=1
                        actual,st=state()
                    terminal=wrong=unsupported=missed=0;utility=0.
                    brier=sum((float(v[4])-v[5])**2 for v in trace)
                    for a,ref in zip(actual,refs):
                        good=a["terminal"] is not None and a["terminal"]==ref["terminal"]
                        terminal+=good;wrong+=a["terminal"] is not None and not good
                        f=set(a["findings"])&set(ref["findings"]);unsupported+=len(set(a["findings"])-f)
                        utility+=1. if good else .125*len(f)
                        missed+=ref["terminal"] is not None and not good
                    net=utility-.01*used
                    metrics[name].update(cost=used,attempts=tick,failed=failed,repeated_failed=repeat_failed,terminal=terminal,
                        wrong=wrong,unsupported=unsupported,missed=missed,utility=utility,net=net,brier_sum=brier,untouched=sum(x==0 for x in spent),compute_seconds=time.monotonic()-start)
                    record[name]={"net":net,"terminal":terminal,"failed":failed,"cost":used,"trace":trace}
                paired.append(record)
            intervals={}
            rng=np.random.default_rng(20261203)
            for base in ("shared_hmm","shared_mixture"):
                for other in METHODS:
                    if other==base:continue
                    d=np.array([x[base]["net"]-x[other]["net"] for x in paired])
                    intervals[base+"_minus_"+other]={"mean":float(d.mean()),"descriptive_95":np.quantile(rng.choice(d,(2000,n)).mean(axis=1),[.025,.975]).tolist()}
            out.setdefault(regime,{})[str(budget)]={"metrics":{k:dict(v) for k,v in metrics.items()},"paired":paired,"paired_differences":intervals}
            print(regime,budget,[(k,round(v["net"]/n,4),v["terminal"],v["failed"],v["cost"]) for k,v in metrics.items()],flush=True)
    return {"train":[10000,10127],"test":[start_seed,start_seed+4*n-1],"batches":n,"targets_per_batch":4,"price":.01,"results":out,
            "scope":"Constructed provider reply fixtures with simulated redundant routes and shared Markov transport outages. Same snapshots/caches, actual evidence_state. No live ATO routes or astronomical ground truth. Independent route models, fixed tick per request, no wall-clock or fairness guarantee."}
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);p.add_argument("--batches",type=int,default=32);p.add_argument("--start-seed",type=int,default=43000);a=p.parse_args()
    if not 1<=a.batches<=64:raise ValueError("batch bound")
    r=run(a.batches,a.start_seed)
    with a.output.open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
