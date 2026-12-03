"""Held-out joint-outcome planning benchmark; synthetic, not astronomical labels."""
import argparse,json,math,random,statistics
from pathlib import Path
from collections import defaultdict
from astroscout.acquisition import TASKS,BITS,COSTS,Planner,fit_cohorts,mask,model_selection

METHODS=("fixed","cheap","greedy","success_cost","independent_exact","joint_greedy","joint_exact","selected_exact","oracle_joint")
BUDGETS=(4,8,12,16,22)

def mixture(components):
    # Enumerate true outcomes exactly; no test sampling variance.
    return [sum(w*math.prod(p if m&(1<<i) else 1-p for i,p in enumerate(ps))
                for w,ps in components) for m in range(64)]

def rollout(planner,scenario,budget,method):
    obs={};resolved=set();spent=0
    while True:
        task,_=planner.choose(resolved,TASKS,budget-spent,method,observed=obs)
        if task is None:break
        obs[task]=bool(scenario&BITS[task]);spent+=planner.costs[task]
        if obs[task]:resolved.add(task)
    return planner.utility(mask(resolved)),spent,int(len(resolved)==len(TASKS))

def evaluation(planner,method,truth,budget):
    r=[rollout(planner,m,budget,method) for m in range(64)]
    return [sum(w*x[i] for w,x in zip(truth,r)) for i in range(3)]

def compare(train,truth):
    p,weights=fit_cohorts(train)
    independent=Planner(p);joint=Planner(p,scenarios=weights)
    sp,sw,_=model_selection(train)
    selected=Planner(sp,scenarios=sw)
    op={t:sum(w for m,w in enumerate(truth) if m&BITS[t]) for t in TASKS}
    oracle=Planner(op,scenarios=[max(1e-15,w) for w in truth])
    models={"fixed":(independent,"fixed"),"cheap":(independent,"cheap"),
            "greedy":(independent,"greedy"),"success_cost":(independent,"success_cost"),
            "independent_exact":(independent,"exact"),"joint_greedy":(joint,"greedy"),
            "joint_exact":(joint,"exact"),"selected_exact":(selected,"exact"),"oracle_joint":(oracle,"exact")}
    return {str(b):{name:evaluation(model,method,truth,b) for name,(model,method) in models.items()} for b in BUDGETS}

def simulation(seeds=12,train_n=128):
    independent=mixture([(1.,(.75,.6,.7,.65,.8,.55))])
    common=mixture([(.65,(.95,.9,.92,.9,.9,.85)),(.35,(.15,.1,.08,.1,.2,.1))])
    # Contrasting service regimes: a cheap probe informs costly downstream availability.
    regimes=mixture([(.5,(.92,.85,.9,.92,.12,.2)),(.5,(.15,.2,.18,.12,.93,.88))])
    settings={"independent":(independent,independent),"common_outage":(common,common),
              "complementary_regimes":(regimes,regimes),"distribution_shift":(regimes,common)}
    out={}
    for setting,(train_dist,truth) in settings.items():
        aggregate=defaultdict(list)
        for seed in range(seeds):
            rng=random.Random(seed)
            train=rng.choices(range(64),weights=train_dist,k=train_n)
            result=compare(train,truth)
            for budget,methods in result.items():
                for name,v in methods.items():aggregate[(budget,name)].append(v)
        out[setting]={str(b):{m:{"mean_utility":statistics.mean(x[0] for x in aggregate[(str(b),m)]),
                                 "mean_cost":statistics.mean(x[1] for x in aggregate[(str(b),m)]),
                                 "full_resolution_probability":statistics.mean(x[2] for x in aggregate[(str(b),m)])}
                              for m in METHODS} for b in BUDGETS}
    return {"protocol":"independent training seeds; held-out exact expectation over 64 simulated outcome masks",
            "training_cohorts_per_seed":train_n,"seeds":seeds,"budgets":BUDGETS,"methods":METHODS,
            "settings":out,"scope":"constructed retrieval outcome distributions and fixed utility/cost tokens; no scientific labels, measured latency, or real-world effectiveness claim"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",type=int,default=12);p.add_argument("--train",type=int,default=128)
    a=p.parse_args()
    if not 1<=a.seeds<=100 or not 30<=a.train<=10000:p.error("invalid experiment size")
    result=simulation(a.seeds,a.train)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    for k,v in result["settings"].items():
        print(k, json.dumps({m:round(x["mean_utility"],4) for m,x in v["12"].items()}))
if __name__=="__main__":main()
