"""Matched diagnostic selection on the observed retrospective ZTF cohort.

The three tasks are computations on the same six historical nights, not
independent telescope observations or actual paid provider calls. Logical
cost tokens are predeclared. No test labels enter training or selection.
"""
import argparse,hashlib,json
from itertools import combinations
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from astroscout.scientific_value import ScientificValue
from scripts.benchmark_value_stopping import spatial_audit,POLICY_START,CAL_START,CUTOFF

COST=(1,2,3)
LOSS=np.array([[0.,1.],[2.,0.],[.25,.25]])
PRICES=(.01,.03,.06)
BUDGET=6
def fit_model(x,y,fit):
    m=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=2.,random_state=47,class_weight="balanced")
    m.fit(x[fit],y[fit])
    return m.predict_proba(x)[:,1]
def bins(q,fit):
    edges=np.quantile(q[fit],[.25,.5,.75])
    return np.searchsorted(edges,q,side="right"),edges.tolist()
def balanced_mean(a,y):
    return float(np.mean([a[y==k].mean() for k in (0,1)]))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,required=True);p.add_argument("--reference",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    raw=a.cache.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    if digest!=json.loads(a.reference.read_text())["cache_sha256"]:raise ValueError("cache mismatch")
    rows,audit=spatial_audit(json.loads(raw))
    t=np.array([r["anchor_jd"] for r in rows]);y=np.array([r["label"] for r in rows]);x=np.array([r["features"][0] for r in rows]);rich=np.array([r["rich"][0] for r in rows])
    fit=t<POLICY_START;model=(t>=POLICY_START)&(t<CAL_START);cal=(t>=CAL_START)&(t<CUTOFF);test=t>=CUTOFF
    transform=lambda x:np.sign(x)*np.log1p(abs(x))
    # No old onset-integral feature (index 6); use independent/OU diagnostics.
    groups=[x[:,3:6],rich,x[:,7:12]]
    context,edge=bins(x[:,0],fit)
    zs=[];edges=[]
    for g in groups:
        z,e=bins(fit_model(transform(g),y,fit),fit);zs.append(z);edges.append(e)
    z=np.column_stack(zs)
    # Estimate joint evidence and label distribution on the 2019 partition.
    # 16 pseudo-observations/class/context use an independent conditional
    # product as a smoothing prior. Preserve real dependencies in counts.
    w=np.zeros((2,4,4,4,4));np.add.at(w,(y[model],context[model],*z[model].T),1.)
    for h in (0,1):
        for c in range(4):
            v=w[h,c];m=[v.sum(axis=tuple(j for j in range(3) if j!=k))+1 for k in range(3)]
            u=[q/q.sum() for q in m]
            v+=16*np.einsum("i,j,k->ijk",*u)
        w[h]/=w[h].sum()*2
    subsets=[s for k in range(4) for s in combinations(range(3),k)]
    results={}
    for price in PRICES:
        planner=ScientificValue(w,COST,LOSS,price=price)
        def run(mask,method,subset=None):
            d=[];c=[];actions=[]
            for ix in np.flatnonzero(mask):
                obs={};remaining=BUDGET;seq=[]
                if subset is not None:
                    for k in subset:obs[k]=int(z[ix,k]);remaining-=COST[k];seq.append(k)
                else:
                    while True:
                        r=planner.choose(int(context[ix]),obs,remaining,method=method)
                        k=r["action"]
                        if k is None:break
                        obs[k]=int(z[ix,k]);remaining-=COST[k];seq.append(k)
                d.append(planner.choose(int(context[ix]),obs,0)["terminal_decision"]);c.append(BUDGET-remaining);actions.append(seq)
            d=np.array(d);c=np.array(c);yy=y[mask];err=LOSS[d,yy];total=err+price*c
            return {"balanced_total_loss":balanced_mean(total,yy),"balanced_science_loss":balanced_mean(err,yy),"mean_tokens":float(c.mean()),"balanced_tokens":balanced_mean(c,yy),
                    "coverage":float(np.mean(d!=2)),"wrong_positive":int(np.sum((d==1)&(yy==0))),"wrong_negative":int(np.sum((d==0)&(yy==1))),
                    "positive_count":int(np.sum(d==1)),"correct_count":int(np.sum(d==yy)),"action_counts":[sum(k in seq for seq in actions) for k in range(3)]},total
        fixed=[(run(cal,"fixed",s)[0],s) for s in subsets]
        best=min(fixed,key=lambda v:(v[0]["balanced_total_loss"],sum(COST[k] for k in v[1]),v[1]))[1]
        methods={};losses={}
        for name,sub in [("exact",None),("myopic",None),("entropy",None),("completion",None),("best_fixed",best),("all",(0,1,2)),("stop",())]:
            metrics,l=run(test,name,sub);methods[name]=metrics;losses[name]=l
        rng=np.random.default_rng(20261203);yt=y[test];indices=[np.flatnonzero(yt==k) for k in (0,1)]
        delta=losses["exact"]-losses["best_fixed"]
        boot=[np.mean([delta[rng.choice(i,len(i))].mean() for i in indices]) for _ in range(1000)]
        results[str(price)]={"methods":methods,"selected_fixed_subset":list(best),"fixed_calibration":[{"subset":list(s),"metrics":m} for m,s in fixed],
                             "exact_minus_fixed_descriptive_ci":np.quantile(boot,[.025,.975]).tolist()}
        print(price,best,[(k,round(v["balanced_total_loss"],4),round(v["mean_tokens"],3),round(v["coverage"],3)) for k,v in methods.items()],flush=True)
    r={"cache_sha256":digest,"spatial_audit":audit,"splits":{k:np.bincount(y[m],minlength=2).tolist() for k,m in (("fit",fit),("joint_model",model),("calibration",cal),("test",test))},
       "costs":list(COST),"loss":LOSS.tolist(),"budget":BUDGET,"context_edges":edge,"diagnostic_edges":edges,
       "tasks":["simple history","rich statistics","independent and OU predictive diagnostics"],"results":results,
       "scope":"Previously observed temporal development cohort. Diagnostic computations on shared six-night history; costs are assumed tokens, not measured requests. Class-balanced risk with specified loss; no scientific reportability or future calibration claim."}
    with a.output.open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
