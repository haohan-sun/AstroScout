"""Prequential synthetic distribution-shift stress test.

All methods see only full outcome cohorts from earlier blocks. Exact
expectations use the synthetic test distribution only for scoring.
"""
import argparse,json,random,statistics
from pathlib import Path
from astroscout.acquisition import Planner,fit_cohorts,model_selection
from astroscout.robust_acquisition import build,recent
from scripts.benchmark_acquisition import mixture,evaluation

def experiment(seeds=12):
    stable=mixture([(1.,(.75,.6,.7,.65,.8,.55))])
    common=mixture([(.65,(.95,.9,.92,.9,.9,.85)),(.35,(.15,.1,.08,.1,.2,.1))])
    complementary=mixture([(.5,(.92,.85,.9,.92,.12,.2)),(.5,(.15,.2,.18,.12,.93,.88))])
    # Include an unseen reversal and recurring shifts, not only the fitted regimes.
    reverse=mixture([(.7,(.2,.8,.1,.1,.95,.85)),(.3,(.85,.1,.9,.9,.1,.1))])
    regimes=[("stable",stable),("complementary",complementary),("common",common),
             ("common_repeated",common),("reverse",reverse),("return",complementary)]
    budgets=(8,12,16)
    records={}
    for seed in range(seeds):
        rng=random.Random(seed)
        history=rng.choices(range(64),weights=stable,k=128)
        for name,truth in regimes:
            p,w,_=model_selection(history)
            models={"global_selected":Planner(p,scenarios=w),
                    "global_independent":Planner(p),"recent_selected":recent(history),
                    "robust":build(history)[0]}
            # Score before observing the block. Only then append full outcomes.
            for b in budgets:
                for method,planner in models.items():
                    u,c,f=evaluation(planner,"exact",truth,b)
                    records.setdefault((name,b,method),[]).append(u)
            history.extend(rng.choices(range(64),weights=truth,k=32))
    out={name:{str(b):{method:statistics.mean(records[(name,b,method)])
                        for method in models} for b in budgets} for name,_ in regimes}
    summary={str(b):{m:{"mean_across_blocks":statistics.mean(out[n][str(b)][m] for n,_ in regimes),
                         "worst_block_mean":min(out[n][str(b)][m] for n,_ in regimes)}
                     for m in models} for b in budgets}
    return {"protocol":"12 seeded prequential streams, 128 warmup cohorts, 6 blocks of 32 new full observations, scoring before block update",
            "seeds":seeds,"warmup":128,"block_size":32,"blocks":out,"summary":summary,
            "scope":"synthetic outcome distributions, heuristic utility, fixed cost tokens; not a real-sky benchmark"}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seeds",type=int,default=12)
    a=p.parse_args()
    if not 1<=a.seeds<=100:p.error("invalid seeds")
    r=experiment(a.seeds)
    a.output.write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(r["summary"],indent=2))
if __name__=="__main__":main()
