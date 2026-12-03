"""Development-cohort strong feature baselines, with paired bootstrap.
All classifiers fit the same 2018 objects; no tuning on the observed test.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.benchmark_value_stopping import spatial_audit,POLICY_START,CAL_START,CUTOFF

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--reference",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    raw=a.cache.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    ref=json.loads(a.reference.read_text(encoding="utf-8"))
    if digest!=ref["cache_sha256"]:raise ValueError("cache mismatch")
    rows,audit=spatial_audit(json.loads(raw))
    t=np.array([r["anchor_jd"] for r in rows]);y=np.array([r["label"] for r in rows])
    x=np.array([r["features"] for r in rows]);rich=np.array([r["rich"] for r in rows])
    x=np.sign(x)*np.log1p(np.abs(x));rich=np.sign(rich)*np.log1p(np.abs(rich))
    fit=t<POLICY_START;test=t>=CUTOFF;yt=y[test]
    rng=np.random.default_rng(20261203);neg=np.flatnonzero(yt==0);pos=np.flatnonzero(yt==1)
    boot=[np.r_[rng.choice(neg,len(neg)),rng.choice(pos,len(pos))] for _ in range(1000)]
    results={}
    for j,n in enumerate((6,12,24,64)):
        modes={"metadata":x[:,j,[1,2]],"basic":x[:,j,:6],"rich":np.concatenate([x[:,j,:6],rich[:,j]],axis=1),"rich_physical":np.concatenate([x[:,j],rich[:,j]],axis=1)}
        results[str(n)]={}
        for name,factory in (
            ("logistic",lambda:make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight="balanced",max_iter=2000,random_state=47))),
            ("random_forest",lambda:RandomForestClassifier(n_estimators=300,min_samples_leaf=5,max_features="sqrt",class_weight="balanced",n_jobs=4,random_state=47)),
            ("hist_gradient_boosting",lambda:HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=2.,random_state=47,class_weight="balanced"))):
            preds={};metrics={}
            for mode,xx in modes.items():
                m=factory();start=time.monotonic();m.fit(xx[fit],y[fit]);q=m.predict_proba(xx[test])[:,1];preds[mode]=q
                metrics[mode]={"auc":roc_auc_score(yt,q),"ap":average_precision_score(yt,q),"fit_predict_seconds":time.monotonic()-start}
            d=np.array([roc_auc_score(yt[i],preds["rich_physical"][i])-roc_auc_score(yt[i],preds["rich"][i]) for i in boot])
            metrics["physical_minus_rich_auc"]={"point":metrics["rich_physical"]["auc"]-metrics["rich"]["auc"],"descriptive_bootstrap_95":np.quantile(d,[.025,.975]).tolist()}
            results[str(n)][name]=metrics
            print(n,name,[(k,round(v["auc"],4)) for k,v in metrics.items() if "auc" in v],flush=True)
    result={"cache_sha256":digest,"spatial_audit":audit,"fit_counts":np.bincount(y[fit]).tolist(),"test_counts":np.bincount(yt).tolist(),"results":results,"scope":"Observed development cohort; fixed feature sets and training split, no test tuning; descriptive stratified paired bootstrap; no published checkpoint comparison"}
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
if __name__=="__main__":main()
