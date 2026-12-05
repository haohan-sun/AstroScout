"""CASA cold-start evaluation with randomly censored controlled training traces."""
import argparse,json,random,math
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from scripts.benchmark_scientific_acquisition import episode
from astroscout.acquisition import TASKS,COSTS
from astroscout.casa_cold_start import ColdStart
from astroscout.scientific_acquisition import SUPPORT,evidence_state,extract_scenario,CertificatePlanner
from astroscout.review_agent import complete
from astroscout.evidence_graph import audit
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    now=datetime.now(timezone.utc);rng=random.Random(801);stats={t:[0,0] for t in TASKS};claims={c:[0,0] for c in SUPPORT};full=[]
    for seed in range(10000,10128):
        row,s,r,v=episode(seed,"in_distribution",now)
        full.append(extract_scenario(row,s,r,v,now))
        chosen=rng.sample(list(TASKS),rng.randint(1,4))
        sub={"sync":r["sync"],**{t:r[t] for t in chosen}}
        _,clean=audit(row,s,sub,v,now)
        for t in chosen:stats[t][0]+=1;stats[t][1]+=int(complete(r[t]))
        for c,ts in SUPPORT.items():
            if all(t in clean and complete(clean[t]) for t in ("sync",*ts)):
                z=evidence_state(row,s,{t:sub[t] for t in ("sync",*ts)},v,now)
                claims[c][0]+=1;claims[c][1]+=int(c in z["findings"] or c==z["terminal"])
    cold=ColdStart(stats,claims);neutral=ColdStart({});emp=CertificatePlanner(full)
    report={}
    for regime in ("in_distribution","shift"):
        report[regime]={}
        for budget in (8,16,22):
            totals={k:Counter() for k in ("cheap_first","cold_prior","partial_casa","full_casa")}
            for seed in range(20000,20064):
                row,s,r,v=episode(seed,regime,now);truth=evidence_state(row,s,r,v,now)
                for name,M in (("cheap_first",None),("cold_prior",neutral),("partial_casa",cold),("full_casa",emp)):
                    got={"sync":r["sync"]};left=budget
                    while left:
                        actual=evidence_state(row,s,got,v,now)
                        if actual["terminal"]:break
                        avail=[t for t in TASKS if t not in got and COSTS[t]<=left]
                        if not avail:break
                        if name=="cheap_first":t=max(avail,key=lambda t:(cold.p[t]/COSTS[t],-TASKS.index(t)))
                        elif name=="full_casa":
                            observed={t:z for t,z in actual["tokens"].items() if z!="unavailable"}
                            t,_=M.choose(observed,avail,left)
                            if t not in avail:t=max(avail,key=lambda t:cold.p[t]/COSTS[t])
                        else:
                            _,clean=audit(row,s,got,v,now)
                            observed={t:"resolved" for t in TASKS if complete(clean.get(t,{}))}
                            _,t=M.value(M.state(observed,avail),left)
                            if t not in avail:break
                        left-=COSTS[t];got[t]=r[t]
                    actual=evidence_state(row,s,got,v,now)
                    term=actual["terminal"];good=bool(term and term==truth["terminal"])
                    false=bool(term and term!=truth["terminal"])
                    findings=set(actual["findings"])&set(truth["findings"])
                    unsupported=set(actual["findings"])-findings
                    assert 0<=left<=budget and not false and not unsupported,(name,seed,actual,truth)
                    utility=1. if good else .125*len(findings)
                    n=totals[name];n["cost"]+=budget-left;n["utility"]+=utility;n["net"]+=utility-.01*(budget-left);n["terminal"]+=int(good);n["false_terminal"]+=int(false);n["unsupported"]+=len(unsupported);n["findings"]+=len(findings)
            report[regime][str(budget)]={k:dict(v,mean_net=v["net"]/64) for k,v in totals.items()}
            print(regime,budget,[(k,round(v["net"]/64,4),v["terminal"],v["cost"]) for k,v in totals.items()],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({"scope":"controlled response replay, disjoint seeds; 128 censored training traces, 64 tests per regime; not live discovery","task_counts":stats,"claim_counts":claims,"results":report},indent=2))
if __name__=="__main__":main()
