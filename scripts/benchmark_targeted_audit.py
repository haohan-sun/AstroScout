import argparse,json,hashlib,statistics
from pathlib import Path
from astroscout.targeted_audit import TargetedAudit
from astroscout.cohort_audit import interval
from scripts.benchmark_cohort_audit import predictions,POLICIES
def run(rows,y):
    import random
    result={}
    budgets=(40,80,160,320,480,709)
    positives={p:[r["id"] for r in rows if r["decisions"][p]==1] for p in POLICIES}
    truth={p:sum(y[i]==0 for i in ids)/len(ids) if ids else None for p,ids in positives.items()}
    for mode in ("targeted","uniform"):
        records={str(b):[] for b in budgets}
        violations=0
        for seed in range(20):
            a=TargetedAudit(rows,POLICIES,seed)
            order=sorted(y);random.Random(seed).shuffle(order)
            for b in budgets:
                if mode=="targeted":
                    while ids:=a.next_batch(b-len(a.labels)):
                        a.submit({i:y[i] for i in ids})
                    r=a.risk();used=len(a.labels)
                    upper={p:v["false_clearance_upper"] for p,v in r.items()}
                else:
                    selected=set(order[:b]);used=b
                    upper={}
                    for p,ids in positives.items():
                        sub=[i for i in ids if i in selected]
                        upper[p]=interval(len(ids),len(sub),sum(y[i]==0 for i in sub),.05/(2*len(POLICIES)*len(budgets)))[1]/len(ids) if ids else None
                violations+=sum(upper[p] is not None and upper[p]+1e-12<truth[p] for p in POLICIES)
                valid=[p for p in POLICIES if upper[p] is not None and upper[p]<=.1]
                records[str(b)].append((used,max((len(positives[p])/len(rows) for p in valid),default=0.),upper))
        result[mode]={"violations":violations,"budgets":{b:{"mean_used":statistics.mean(x[0] for x in v),"certified_fraction":statistics.mean(x[1]>0 for x in v),"mean_positive_coverage":statistics.mean(x[1] for x in v),"mean_upper":{p:statistics.mean(x[2][p] for x in v) if truth[p] is not None else None for p in POLICIES}} for b,v in records.items()}}
    return {"cohort":len(rows),"actual_false_clearance":truth,"positive_counts":{p:len(v) for p,v in positives.items()},"methods":result,"scope":"existing observed catalogue class labels, not actual reportability; randomized retrospective audit only"}
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",type=Path,required=True);p.add_argument("--reference",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    ref=json.loads(a.reference.read_text());raw=a.cache.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ref["cache_sha256"]:raise ValueError("cache mismatch")
    rows,y=predictions(json.loads(raw),ref["result"]);r=run(rows,y)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");print(json.dumps(r))
if __name__=="__main__":main()
