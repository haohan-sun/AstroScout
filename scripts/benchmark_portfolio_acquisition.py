"""Paired shared-budget experiment with the real scientific assessment gate.

Controlled provider traces, fixed synchronized snapshots, and explicit
cached evidence. No real request costs, astronomical truth or live claims.
All methods receive identical candidate states and reply streams.
"""
import argparse,copy,json,time
import numpy as np
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from astroscout.acquisition import TASKS,COSTS
from astroscout.apes import Target,select
from astroscout.scientific_acquisition import CertificatePlanner,evidence_state,extract_scenario
from astroscout.portfolio_acquisition import Portfolio
from scripts.benchmark_scientific_acquisition import episode

METHODS=("apes_local","static_quota","reallocate","greedy","recourse")
BUDGETS=(12,24)
def run(batches=8):
    now=datetime.now(timezone.utc)
    model=CertificatePlanner([extract_scenario(*episode(seed,"in_distribution",now),now)
                              for seed in range(10000,10128)],price=.01)
    p=Portfolio(model)
    out={}
    for regime in ("in_distribution","shift"):
        for budget in BUDGETS:
            metrics={m:Counter() for m in METHODS};pairs=[]
            for batch in range(batches):
                rows=[episode(30000+batch*4+j,regime,now) for j in range(4)]
                refs=[evidence_state(row,s,r,v,now) for row,s,r,v in rows]
                initial=[{t:copy.deepcopy(r[t]) for t in ("sync",*(() if j%2==0 else ("history","image","catalogs","broker_crosscheck","minor_planet")))}
                         for j,(row,s,r,v) in enumerate(rows)]
                # fixture sync is present; use the fixed synchronized snapshot.
                targets=[Target(str(j),first=0.,pending=list(range(1+(j%3)))) for j in range(4)]
                rank=[int(x.oid) for x in select(targets,10,4,policy="apes")]
                rank.extend(j for j in range(4) if j not in rank)
                record={}
                for method in METHODS:
                    started=time.monotonic()
                    evidence=copy.deepcopy(initial);used=0;trace=[];spent=[0]*4
                    def states():
                        actual=[evidence_state(row,s,e,v,now) for (row,s,r,v),e in zip(rows,evidence)]
                        def util(a):return 1. if a["terminal"] else .125*len(a["findings"])
                        return actual,tuple(p.state(a["tokens"],[t for t in TASKS if t not in e],
                                       terminal=a["terminal"] is not None,actual_utility=util(a))
                                       for a,e in zip(actual,evidence))
                    actual,st=states()
                    _,quota=p.allocate(st,budget)
                    while used<budget:
                        remain=budget-used;action=None
                        if method in ("apes_local","static_quota"):
                            for j in rank:
                                b=remain if method=="apes_local" else min(remain,quota[j]-spent[j])
                                if b<0:raise AssertionError("negative quota")
                                _,t=p.value(st[j],b)
                                if t is not None:action=(j,t);break
                        else:action=p.choose(st,remain,method)["action"]
                        if action is None:break
                        j,t=action;c=COSTS[t]
                        if c>remain or t in evidence[j] or actual[j]["terminal"]:raise AssertionError("invalid acquisition")
                        evidence[j][t]=copy.deepcopy(rows[j][2][t]);used+=c;spent[j]+=c;trace.append([j,t])
                        actual,st=states()
                    nterm=0;wrong=0;findings=0;unsupported=0;utility=0.;missed=0
                    for a,ref,state in zip(actual,refs,st):
                        ok=a["terminal"] is not None and a["terminal"]==ref["terminal"]
                        bad=a["terminal"] is not None and a["terminal"]!=ref["terminal"]
                        f=set(a["findings"])&set(ref["findings"])
                        nterm+=ok;wrong+=bad;findings+=len(f);unsupported+=len(set(a["findings"])-f)
                        utility+=1. if ok else .125*len(f)
                        missed+=int(ref["terminal"] is not None and not ok)
                    net=utility-.01*used
                    m=metrics[method];m.update(batches=1,targets=4,cost=used,terminals=nterm,false_terminals=wrong,
                       supported_findings=findings,unsupported_findings=unsupported,utility=utility,net_utility=net,missed=missed,
                       compute_seconds=time.monotonic()-started,untouched=sum(x==0 for x in spent))
                    record[method]={"net":net,"cost":used,"terminal":nterm,"actions":trace}
                pairs.append(record)
            rng=np.random.default_rng(20261203)
            intervals={}
            for a,b in (("reallocate","apes_local"),("reallocate","static_quota"),("recourse","reallocate"),("reallocate","greedy")):
                d=np.array([x[a]["net"]-x[b]["net"] for x in pairs])
                draws=rng.choice(d,size=(2000,len(d)),replace=True).mean(axis=1)
                intervals[a+"_minus_"+b]={"mean":float(d.mean()),"descriptive_95":np.quantile(draws,[.025,.975]).tolist()}
            out.setdefault(regime,{})[str(budget)]={"methods":{k:dict(v) for k,v in metrics.items()},"paired_batches":pairs,"paired_net_utility_differences":intervals}
            print(regime,budget,[(k,round(v["net_utility"]/batches,4),v["terminals"],v["cost"],round(v["compute_seconds"],2)) for k,v in metrics.items()],flush=True)
    return {"train_seeds":[10000,10127],"batch_seeds":[30000,30000+4*batches-1],"batches_per_regime":batches,
            "targets_per_batch":4,"budgets":list(BUDGETS),"price":.01,"results":out,
            "scope":"Controlled shared-budget replay using actual evidence_state, fixed synchronized snapshots. All costs are tokens excluding initial synchronization. APES is target-order baseline, ATO not executed. Independence across target scenario models is a planning assumption."}
def main():
    a=argparse.ArgumentParser();a.add_argument("--output",type=Path,required=True);a.add_argument("--batches",type=int,default=8);v=a.parse_args()
    if not 1<=v.batches<=64:raise ValueError("bounded batch count")
    r=run(v.batches)
    with v.output.open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
