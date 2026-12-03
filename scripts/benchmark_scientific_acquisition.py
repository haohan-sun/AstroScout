"""Matched active verification using controlled provider responses.

The actual review agent and scientific gate are executed, not proxy labels.
A separate full trace cohort fits each planner. The test inputs are held-out
constructed response regimes, not an independent astronomical population.
"""
import argparse,copy,json,math,random,tempfile
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
from astroscout.acquisition import TASKS,COSTS,mask
from astroscout.review_agent import review_one,complete
from astroscout.scientific_acquisition import CertificatePlanner,evidence_state,extract_scenario,claim_utility
from scripts.benchmark_evidence_revision import fixture

METHODS=("fixed","success_cost","retrieval_exact","claim_greedy","claim_open_loop","claim_adaptive")
BUDGETS=(8,16,22)
PRICE=.01

def episode(seed,regime,now):
    rng=random.Random(seed)
    row,snap,r,v=fixture(seed%100000,now)
    # Predefined, not selected on the measured outcomes. The profiles specify
    # possible response semantics, not actual astrophysical object classes.
    kind=rng.choices(("new","known","persistent","image_ambiguous","moving"),weights=(4,2,2,1,1))[0]
    service=rng.choices(("normal","archive_outage","registry_outage","image_outage"),weights=(7,1,1,1) if regime=="in_distribution" else (3,3,2,2))[0]
    if kind=="known":
        r["tns"].update(state="match",response={"authority":"official_api","attempts":[{
            "provider":"tns_authenticated","state":"match","checked_utc":now.isoformat(),
            "query_ra_deg":snap["position"]["ra_deg"],"query_dec_deg":snap["position"]["dec_deg"],
            "radius_arcsec":10,"sha256":"d"*64,
            "results":[{"objname":"AT 2026abc","internal_names":[row["object_id"]]}]}]})
    if kind=="persistent":
        r["history"]["response"][0]["r:psfFlux"]=300.
        r["catalogs"]["response"]["gaia"]=[{"state":"match"}]
    if kind=="image_ambiguous":
        r["image"].update(state="unverified_or_ambiguous",response=[])
    if kind=="moving":
        r["minor_planet"].update(state="nearby_objects",all_no_match=False,response=[])
    # Correlated availability regimes are sampled independently of class.
    for t in TASKS:
        failure=.06
        if service=="archive_outage" and t in ("history","catalogs","broker_crosscheck"):failure=.70
        if service=="registry_outage" and t in ("tns","minor_planet"):failure=.80
        if service=="image_outage" and t in ("image","history"):failure=.80
        if rng.random()<failure:
            r[t]={"state":"unavailable","checked_utc":now.isoformat(),"version":v}
    return row,snap,r,v

def run(ntrain=128,ntest=64):
    now=datetime.now(timezone.utc)
    scenarios=[];masks=[]
    for seed in range(10000,10000+ntrain):
        row,s,r,v=episode(seed,"in_distribution",now)
        a=extract_scenario(row,s,r,v,now)
        scenarios.append(a)
        masks.append(mask(t for t in TASKS if complete(r[t])))
    model=CertificatePlanner(scenarios,price=PRICE)
    out={}
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d)
        for regime in ("in_distribution","shift"):
            for budget in BUDGETS:
                metrics=defaultdict(Counter)
                for seed in range(20000,20000+ntest):
                    now=datetime.now(timezone.utc)
                    row,s,r,v=episode(seed,regime,now)
                    ref=evidence_state(row,s,r,v,now)
                    def adapter(t,row,snapshot):
                        return {"state":"complete","snapshot":copy.deepcopy(s)} if t=="sync" else copy.deepcopy(r[t])
                    # Evaluate both initial and partially investigated objects
                    # without selecting cached tasks using future outcomes.
                    cache_tasks=() if seed%2==0 else ("history","image","catalogs","broker_crosscheck","minor_planet")
                    prior={"snapshot":s,"results":{t:r[t] for t in cache_tasks}}
                    for name in METHODS:
                        kw={}
                        if name.startswith("claim_"):
                            kw={"certificate_model":model,"acquisition_method":name.removeprefix("claim_")}
                        else:kw={"acquisition_method":"exact" if name=="retrieval_exact" else name}
                        x=review_one(row,folder,adapter,prior=prior,rounds=1,acquisition_budget=budget,
                                     acquisition_cohorts=masks,stop_on_certificate=True,**kw)
                        actual=evidence_state(row,x["snapshot"],x["results"],v,datetime.now(timezone.utc))
                        spent=budget-x["acquisition"]["remaining"]
                        # Score only claims that are consistent with the full
                        # attempted trace. The planner cannot certify itself.
                        term=actual["terminal"]
                        correct_terminal=term is not None and term==ref["terminal"]
                        false_terminal=term is not None and term!=ref["terminal"]
                        findings=set(actual["findings"])&set(ref["findings"])
                        utility=1. if correct_terminal else .125*len(findings)
                        m=metrics[name]
                        m["episodes"]+=1;m["cost"]+=spent
                        m["utility"]+=utility;m["net_utility"]+=utility-PRICE*spent
                        m["terminal"]+=int(correct_terminal);m["false_terminal"]+=int(false_terminal)
                        m["available_terminal"]+=int(ref["terminal"] is not None)
                        m["supported_findings"]+=len(findings)
                        m["unsupported_findings"]+=len(set(actual["findings"])-findings)
                        m["fallbacks"]+=sum(t.get("fallback")=="retrieval_planner" for t in x["acquisition"]["trace"])
                        m["prepare"]+=int(correct_terminal and term=="prepare_report")
                        m["known"]+=int(correct_terminal and term=="known_event")
                        if spent>budget:raise AssertionError("budget violation")
                        if x["decision"]["report_allowed"]!=(term=="prepare_report"):raise AssertionError("gate mismatch")
                result={}
                for name,m in metrics.items():
                    result[name]=dict(m)
                    for k in ("cost","utility","net_utility"):
                        result[name]["mean_"+k]=m[k]/ntest
                out.setdefault(regime,{})[str(budget)]=result
                print(regime,budget,[(k,round(v["mean_net_utility"],4),v["terminal"],v["cost"]) for k,v in result.items()],flush=True)
    return {"protocol":"paired controlled provider replies; actual review_one and full-trace reference, no external queries",
            "train":ntrain,"test_per_regime":ntest,"train_seeds":[10000,10000+ntrain-1],"test_seeds":[20000,20000+ntest-1],
            "training_scenario_counts":[{"tokens":list(t),"certificates":list(c),"count":n} for (t,c),n in zip(model.rows,model.weights)],
            "price":PRICE,"budgets":BUDGETS,"methods":METHODS,"results":out,
            "scope":"controlled response regimes; task token costs, not provider timings; partial findings are narrow rule-backed claims, not truth labels; no prospective result"}
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    p.add_argument("--train",type=int,default=128);p.add_argument("--test",type=int,default=64);a=p.parse_args()
    if not 16<=a.train<=1000 or not 16<=a.test<=500:raise ValueError("invalid size")
    r=run(a.train,a.test)
    with a.output.open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
