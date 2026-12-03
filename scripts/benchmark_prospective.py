"""Controlled simulation of selective label availability and audit allocation."""
import argparse,json,random,statistics
from pathlib import Path
from astroscout.prospective import bounds,audit_priority

def run(seeds=500,n=200,budget=20):
    stats={"initial_width":[],"random_width":[],"disagreement_width":[],
           "naive_false_clearance_absolute_error":[]}
    violations=0
    for seed in range(seeds):
        rng=random.Random(seed)
        rows=[];truth={};observed={}
        for i in range(n):
            ident=str(i)
            y=int(rng.random()<.35)
            # Deliberately constructed policies; not actual agent performance.
            b=rng.random() < (.85 if y else .3)
            a=b if rng.random()<.8 else (not b)
            rows.append({"decision_id":ident,"current_admit":a,"baseline_admit":b,"comparator_available":True})
            truth[ident]=y
            # Follow-up disproportionately available for positives and admissions.
            if rng.random()<(.7 if y and (a or b) else .08):
                observed[ident]=y
        def summary(labels):
            return bounds(rows,labels)["policies"]
        def interval(labels):
            return summary(labels)["paired_binary_decision_error_difference"]["current_minus_baseline_bounds"]
        def width(x):return x[1]-x[0]
        real=interval(truth)[0]
        base=interval(observed)
        if not base[0]-1e-12<=real<=base[1]+1e-12:violations+=1
        stats["initial_width"].append(width(base))
        remaining=[r for r in rows if r["decision_id"] not in observed]
        random_subset=rng.sample(remaining,min(budget,len(remaining)))
        prioritized=audit_priority(rows,observed,budget,seed)
        for name,selected in (("random_width",random_subset),("disagreement_width",prioritized)):
            labels=dict(observed,**{r["decision_id"]:truth[r["decision_id"]] for r in selected})
            x=interval(labels)
            stats[name].append(width(x))
            if not x[0]-1e-12<=real<=x[1]+1e-12:violations+=1
        accepted=[r["decision_id"] for r in rows if r["current_admit"]]
        known=[observed[k] for k in accepted if k in observed]
        if accepted and known:
            naive=1-statistics.mean(known)
            actual=1-statistics.mean(truth[k] for k in accepted)
            stats["naive_false_clearance_absolute_error"].append(abs(naive-actual))
    means={k:statistics.mean(v) for k,v in stats.items()}
    return {"seeds":seeds,"objects_per_seed":n,"additional_adjudications":budget,
            "mean":means,"paired_interval_containment_violations":violations,
            "relative_width_reduction_vs_random":1-means["disagreement_width"]/means["random_width"],
            "scope":"synthetic binary decisions and selective labels; not astrophysical accuracy or performance of the real agent"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    out=run()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out))
if __name__=="__main__":main()
