"""Replay randomized current-cohort audit using frozen predictions and known labels.

This is a design-based audit simulation on real retrospective photometry;
catalogue class is NOT independent reportability adjudication.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from astroscout.cohort_audit import Audit,UniformAudit,uniform_class_upper
from astroscout.research_stopping import StopPolicy,state
from scripts.benchmark_value_stopping import spatial_audit,model,POLICY_START
from scripts.benchmark_sequential_innovation import CAL_START,CUTOFF,decisions

POLICIES=("rich_learned","physical_learned","rich_fixed12","physical_conservative")
BUDGETS=(40,80,160,320,480,709)
RISK=.1

def predictions(rows,reference):
    rows,_=spatial_audit(rows)
    t=np.asarray([r["anchor_jd"] for r in rows]);y=np.asarray([r["label"] for r in rows])
    c=np.asarray([r["costs"] for r in rows]);x=np.asarray([r["features"] for r in rows]);rich=np.asarray([r["rich"] for r in rows])
    fit=t<POLICY_START;dev=(t>=POLICY_START)&(t<CAL_START);test=t>=CUTOFF
    x=np.sign(x)*np.log1p(np.abs(x));rich=np.sign(rich)*np.log1p(np.abs(rich))
    pred={}
    for mode,xx in (("rich",np.concatenate([x[:,:,:6],rich],axis=2)),("rich_physical",np.concatenate([x,rich],axis=2))):
        p=np.column_stack([model(xx[:,j],y,fit) for j in range(4)])
        selected=reference["models"][mode]["calibration_selected"]
        if not selected.startswith("learned_"):raise ValueError("reference policy changed")
        stop=StopPolicy(price=float(selected.split("_")[1])).fit(p[dev],c[dev],y[dev])
        margin=reference["models"][mode]["policies"][selected]["margin"]
        pred["rich_learned" if mode=="rich" else "physical_learned"]=stop.predict(p[test],c[test],margin)[0]
        if mode=="rich":
            rec=StopPolicy(price=0.).fit(p[dev],c[dev],y[dev])
            pp=np.column_stack([m.predict_proba(state(p,c,j))[:,1] for j,m in enumerate(rec.stop)])
            margin=reference["models"][mode]["policies"]["recalibrated_fixed12"]["margin"]
            pred["rich_fixed12"]=decisions(pp[test],c[test],"fixed12",margin)[0]
        else:
            margin=reference["models"][mode]["policies"]["fixed12"]["margin"]
            pred["physical_conservative"]=decisions(p[test],c[test],"fixed12",margin)[0]
    ids=[r["oid"] for r,m in zip(rows,test) if m]
    return [{"id":i,"decisions":{p:int(pred[p][j]) for p in POLICIES}} for j,i in enumerate(ids)],dict(zip(ids,map(int,y[test])))

def actual(rows,truth):
    out={}
    for p in POLICIES:
        d=np.array([r["decisions"][p] for r in rows]);y=np.array([truth[r["id"]] for r in rows])
        out[p]={"coverage":float(np.mean(d>=0)),"class0":float(np.mean(d[y==0]==1)),"class1":float(np.mean(d[y==1]==0))}
    return out

def simulate(rows,truth,seeds=20):
    import statistics
    target=actual(rows,truth);results={};violations=0
    for mode in ("proportional","width"):
        stats={str(b):[] for b in BUDGETS}
        for seed in range(seeds):
            a=Audit(rows,POLICIES,seed)
            for budget in BUDGETS:
                while True:
                    ids=a.next_batch(budget-len(a.labels),mode)
                    if not ids:break
                    a.submit({i:truth[i] for i in ids})
                r=a.risk()
                for p,v in r.items():
                    if v["wrong_admission_class0_upper"]+1e-12<target[p]["class0"] or v["wrong_admission_class1_upper"]+1e-12<target[p]["class1"]:violations+=1
                certified=[p for p,v in r.items() if max(v["wrong_admission_class0_upper"],v["wrong_admission_class1_upper"])<=RISK]
                chosen=max(certified,key=lambda p:r[p]["coverage"]) if certified else None
                stats[str(budget)].append({"used":len(a.labels),"certified":len(certified),"chosen":chosen,
                    "coverage":r[chosen]["coverage"] if chosen else 0.,
                    "class0_bound":r["rich_learned"]["wrong_admission_class0_upper"]})
        results[mode]={b:{"mean_audits":statistics.mean(x["used"] for x in vs),
             "any_certified_fraction":statistics.mean(x["certified"]>0 for x in vs),
             "mean_certified_coverage":statistics.mean(x["coverage"] for x in vs),
             "mean_rich_learned_class0_upper":statistics.mean(x["class0_bound"] for x in vs),
             "selected_counts":{p:sum(x["chosen"]==p for x in vs) for p in (*POLICIES,None)}} for b,vs in stats.items()}
    stats={str(b):[] for b in BUDGETS}
    for seed in range(seeds):
        a=UniformAudit(rows,POLICIES,seed)
        for budget in BUDGETS:
            while ids:=a.next_batch(budget-len(a.labels)):
                a.submit({i:truth[i] for i in ids})
            r=a.risk()
            for p,v in r.items():
                if v["wrong_admission_class0_upper"]+1e-12<target[p]["class0"] or v["wrong_admission_class1_upper"]+1e-12<target[p]["class1"]:violations+=1
            certified=[p for p,v in r.items() if max(v["wrong_admission_class0_upper"],v["wrong_admission_class1_upper"])<=RISK]
            chosen=max(certified,key=lambda p:r[p]["coverage"]) if certified else None
            stats[str(budget)].append({"used":len(a.labels),"certified":len(certified),"chosen":chosen,
              "coverage":r[chosen]["coverage"] if chosen else 0.,
              "class0_bound":r["rich_learned"]["wrong_admission_class0_upper"]})
    results["uniform_direct"]={b:{"mean_audits":statistics.mean(x["used"] for x in vs),
             "any_certified_fraction":statistics.mean(x["certified"]>0 for x in vs),
             "mean_certified_coverage":statistics.mean(x["coverage"] for x in vs),
             "mean_rich_learned_class0_upper":statistics.mean(x["class0_bound"] for x in vs),
             "selected_counts":{p:sum(x["chosen"]==p for x in vs) for p in (*POLICIES,None)}} for b,vs in stats.items()}
    return {"cohort":len(rows),"strata":len(Audit(rows,POLICIES,0).groups),"seeds":seeds,"risk_target":RISK,
            "actual":target,"methods":results,"simultaneous_class_bound_violations":violations,
            "scope":"randomized audit simulation of fixed observed retrospective cohort, not new independent test or reportability labels; repeated seeds not independent sky samples"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    reference=json.loads(a.reference.read_text(encoding="utf-8"))
    raw=a.cache.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=reference["cache_sha256"]:raise ValueError("cache mismatch")
    rows,y=predictions(json.loads(raw),reference["result"])
    result=simulate(rows,y)
    result["reference_sha256"]=hashlib.sha256(a.reference.read_bytes()).hexdigest()
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()
