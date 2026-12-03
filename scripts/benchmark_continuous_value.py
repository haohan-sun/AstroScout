"""Continuous, cost-sensitive evidence routing with chronological calibration.

Fit subset classifiers in 2018, calibrate probabilities on 2019, fit
backward continuation values on the first half of 2020, select comparators
on the second half of 2020. Evaluate the previously observed 2021+ cohort.
Diagnostic costs are logical computation tokens, not measured network cost.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from scripts.benchmark_scientific_value import COST,LOSS,PRICES,balanced_mean
from scripts.benchmark_value_stopping import spatial_audit,POLICY_START,CAL_START,CUTOFF

def weights(y):
    return np.array([len(y)/(2*np.sum(y==k)) for k in y])
def features(x,groups,mask):
    return np.concatenate([x,*[g for j,g in enumerate(groups) if mask&(1<<j)]],axis=1)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,required=True);p.add_argument("--reference",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    raw=a.cache.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    if digest!=json.loads(a.reference.read_text())["cache_sha256"]:raise ValueError("cache mismatch")
    rows,audit=spatial_audit(json.loads(raw))
    t=np.array([r["anchor_jd"] for r in rows]);y=np.array([r["label"] for r in rows])
    x=np.array([r["features"][0] for r in rows]);rich=np.array([r["rich"][0] for r in rows])
    transform=lambda x:np.sign(x)*np.log1p(abs(x))
    base=transform(x[:,:1]);groups=[transform(x[:,3:6]),transform(rich),transform(x[:,7:12])]
    fit=t<POLICY_START;cal=(t>=POLICY_START)&(t<CAL_START)
    learn=(t>=CAL_START)&(t<2459031.5);select=(t>=2459031.5)&(t<CUTOFF);test=t>=CUTOFF
    split={k:np.bincount(y[m],minlength=2).tolist() for k,m in (("fit",fit),("calibrate",cal),("learn",learn),("select",select),("test",test))}
    if min(min(v) for v in split.values())<15:raise ValueError("insufficient split support")
    feats={};prob={};risk={};decision={}
    for m in range(8):
        f=features(base,groups,m);feats[m]=f
        model=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=2.,random_state=47,class_weight="balanced")
        model.fit(f[fit],y[fit])
        q=np.clip(model.predict_proba(f)[:,1],1e-6,1-1e-6)
        logit=np.log(q/(1-q)).reshape(-1,1)
        calibrator=LogisticRegression(C=1.,class_weight="balanced",random_state=47).fit(logit[cal],y[cal])
        prob[m]=calibrator.predict_proba(logit)[:,1]
        r=np.column_stack((prob[m],2*(1-prob[m]),np.full(len(y),.25)))
        decision[m]=r.argmin(axis=1);risk[m]=r.min(axis=1)
    results={}
    for price in PRICES:
        # Fit expected *realized* future cost using only learning split.
        # Model sees features in current subset, never the next task outcome.
        # Cross-stage in-sample continuation targets may overfit; selection is
        # independent and comparison includes every fixed subset and defer.
        value={};action={}
        for m in sorted(range(8),key=lambda m:-m.bit_count()):
            r=risk[m].copy();act=np.full(len(y),-1,dtype=int);v=LOSS[decision[m],y].copy()
            for k,c in enumerate(COST):
                if m&(1<<k):continue
                nxt=m|(1<<k)
                target=price*c+value[nxt][learn]
                f=np.column_stack((feats[m],prob[m]))
                reg=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=7,min_samples_leaf=35,l2_regularization=4.,random_state=47)
                reg.fit(f[learn],target,sample_weight=weights(y[learn]))
                pred=np.clip(reg.predict(f),0,2+price*sum(COST))
                take=pred<r-1e-12
                r[take]=pred[take];act[take]=k
                v[take]=price*c+value[nxt][take]
            value[m]=v;action[m]=act
        def run(mask,method):
            ids=np.flatnonzero(mask);d=[];cost=[]
            for i in ids:
                if method=="defer":d.append(2);cost.append(0);continue
                if method=="learned":
                    m=0
                    while action[m][i]>=0:m|=1<<int(action[m][i])
                else:m=int(method[6:])
                d.append(decision[m][i]);cost.append(sum(c for k,c in enumerate(COST) if m&(1<<k)))
            d=np.array(d);c=np.array(cost);yy=y[ids];e=LOSS[d,yy];tot=e+price*c
            return {"balanced_total_loss":balanced_mean(tot,yy),"balanced_science_loss":balanced_mean(e,yy),"mean_tokens":float(c.mean()),"coverage":float(np.mean(d!=2)),
                    "correct_count":int(np.sum(d==yy)),"wrong_positive":int(np.sum((d==1)&(yy==0))),"wrong_negative":int(np.sum((d==0)&(yy==1)))},tot
        fixed=["fixed_"+str(m) for m in range(8)]+["defer"]
        selection={k:run(select,k)[0] for k in [*fixed,"learned"]}
        best=min(fixed,key=lambda k:selection[k]["balanced_total_loss"])
        selected=min([best,"learned"],key=lambda k:selection[k]["balanced_total_loss"])
        metrics={};loss={}
        for k,method in (("learned","learned"),("best_fixed",best),("validation_selected",selected),("all","fixed_7"),("defer","defer")):
            metrics[k],loss[k]=run(test,method)
        yt=y[test];indices=[np.flatnonzero(yt==k) for k in (0,1)];delta=loss["learned"]-loss["best_fixed"];rng=np.random.default_rng(20261203)
        boot=[np.mean([delta[rng.choice(i,len(i))].mean() for i in indices]) for _ in range(1000)]
        results[str(price)]={"methods":metrics,"selected_fixed":best,"selected_policy":selected,"selection":selection,"learned_minus_fixed_descriptive_ci":np.quantile(boot,[.025,.975]).tolist()}
        print(price,best,selected,[(k,round(v["balanced_total_loss"],4),round(v["mean_tokens"],3),round(v["coverage"],3)) for k,v in metrics.items()],flush=True)
    r={"cache_sha256":digest,"splits":split,"costs":list(COST),"loss":LOSS.tolist(),"results":results,"scope":"Exploratory continuous diagnostic selection on previously observed ZTF development cohort. Same six-night data, logical costs. No new test set or production authorization."}
    with a.output.open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
