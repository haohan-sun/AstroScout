"""Temporal holdout for risk-controlled repeated review of nuclear candidates."""
from __future__ import annotations
import argparse,collections,hashlib,json,math
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier,IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from astroscout.discovery_rank import FEATURES,WINDOWS,clean,good,sign,n,jd,trajectory_features,TrajectoryRisk,empirical_tail
from scripts.train_ztf_priority import scale_fit,transform

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def year(t):return datetime.fromtimestamp((t-2440587.5)*86400,timezone.utc).year
def load(root):
    protocol=json.loads((root/"protocol.json").read_text());rows=collections.defaultdict(list)
    for f in sorted((root/"raw").glob("*.request.json")):
        m=json.loads(f.read_text())
        if m["status"]!="ok":continue
        p=f.with_name(f.name.replace(".request.json",".json"))
        if sha(p)!=m["sha256"]:raise ValueError("corrupt response")
        for r in json.loads(p.read_text()):rows[r["i:objectId"]].append(r)
    X=[];Y=[];meta=[];ex=collections.Counter()
    for o in protocol["labels"]:
        rr=rows[o["oid"]]
        if not rr:ex["missing"]+=1;continue
        a=clean(rr,float("inf"))
        valid=[r for r in a if good(r) and sign(r)==1 and n(r,"fid") in (1,2)]
        if not valid:ex["no_trigger"]+=1;continue
        t=jd(valid[0])
        if year(t)!=o["year"] or year(t+14)!=o["year"]:ex["boundary_or_year"]+=1;continue
        # Require positional agreement with the catalog (not class or future lightcurve).
        ra,dec=n(valid[0],"ra"),n(valid[0],"dec")
        sep=3600*np.hypot(((ra-o["ra"]+180)%360-180)*np.cos(np.deg2rad(dec)),dec-o["dec"])
        if not np.isfinite(sep) or sep>2:ex["position_mismatch"]+=1;continue
        v=[trajectory_features(a,t,t+h) for h in WINDOWS]
        if any(x is None for x in v):ex["feature_failure"]+=1;continue
        X.append(v);Y.append(o["label"]);meta.append({"oid":o["oid"],"year":o["year"],"label":o["label"],"catalog_class":o["catalog_class"],"trigger_jd":t})
    if not X:raise ValueError("no data")
    print("QA",dict(ex),"retained",dict(collections.Counter((m["year"],m["label"]) for m in meta)),flush=True)
    return np.array(X),np.array(Y,int),meta,dict(ex)
def fit_boost(x,y):
    med,sc=scale_fit(x);z=transform(x,med,sc)
    model=GradientBoostingClassifier(n_estimators=80,max_depth=2,min_samples_leaf=10,learning_rate=.05,random_state=391).fit(z,y)
    p=float(model.init_.class_prior_[1]);d={"median":med.tolist(),"scale":sc.tolist(),"intercept":float(np.log(p/(1-p))),"learning_rate":model.learning_rate,"trees":[]}
    for e in model.estimators_.ravel():
        t=e.tree_;d["trees"].append({"left":t.children_left.tolist(),"right":t.children_right.tolist(),"feature":t.feature.tolist(),"threshold":t.threshold.tolist(),"value":t.value.ravel().tolist()})
    return model,med,sc,d
def predict(m,x):
    model,med,sc,_=m
    return model.predict_proba(transform(x,med,sc))[:,1]
def event_metrics(y,s,selected):
    hit=selected.any(1);pos=y==1;neg=~pos
    first=np.where(hit,selected.argmax(1),-1)
    return {"n":len(y),"positive":int(pos.sum()),"control":int(neg.sum()),"auc":float(roc_auc_score(y,s[:,-1])),"ap":float(average_precision_score(y,s[:,-1])),"event_recall":float(hit[pos].mean()),"control_review_rate":float(hit[neg].mean()),"precision":float(y[hit].mean()) if hit.any() else None,"review_count":int(hit.sum()),"median_detection_day":float(np.median(np.array(WINDOWS)[first[pos&hit]])) if (pos&hit).any() else None,"recall_by_day":[float(selected[:,:j+1].any(1)[pos].mean()) for j in range(len(WINDOWS))],"control_rate_by_day":[float(selected[:,:j+1].any(1)[neg].mean()) for j in range(len(WINDOWS))]}
def top_metrics(y,s):
    order=np.argsort(-s[:,-1],kind="stable");out={}
    for frac in (.1,.2,.3):
        k=max(1,math.ceil(len(y)*frac));ix=order[:k]
        out[str(frac)]={"reviews":k,"precision":float(y[ix].mean()),"recall":float(y[ix].sum()/y.sum())}
    return out
def bootstrap(y,a,b):
    rng=np.random.default_rng(392);pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);delta=[]
    for _ in range(500):
        ix=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
        delta.append(average_precision_score(y[ix],a[ix])-average_precision_score(y[ix],b[ix]))
    return {"ap_delta":float(average_precision_score(y,a)-average_precision_score(y,b)),"ci95":np.quantile(delta,[.025,.975]).tolist()}
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("datasets/discovery/nuclear_alerts"));p.add_argument("--out",type=Path,default=Path("outputs/benchmark/discovery-v5"));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    X,y,m,excluded=load(a.root);years=np.array([o["year"] for o in m]);tr=np.flatnonzero(years==2020);val=np.flatnonzero(years==2021);te=np.flatnonzero(years==2022)
    # Validation controls are randomly split into reference and calibration; no test selection.
    rng=np.random.default_rng(20261129);vc=rng.permutation(val[y[val]==0]);ref=vc[:len(vc)//2];cal=vc[len(vc)//2:]
    if min(len(ref),len(cal),sum(y[te]==0),sum(y[te]==1))<15:raise ValueError("insufficient independent controls")
    proto={"source_protocol_sha256":sha(a.root/"protocol.json"),"features":list(FEATURES),"windows":list(WINDOWS),"training_year":2020,"reference_year":2021,"calibration_year":2021,"test_year":2022,"reference_control_count":len(ref),"calibration_control_count":len(cal),"primary_alpha":.1,"alphas":[.05,.1,.2],"fixed_model":"80 trees depth 2 min leaf 10 learning rate .05","reference_split_seed":20261129,"primary_comparison":"horizon standardized max vs pooled GBT max, both calibrated at event level","scope":"retrospective catalog SN/TDE vs catalog AGN control, not survey-wide completeness; calendar shift may violate exchangeability","objects":len(y),"excluded":excluded}
    pp=a.out/"protocol.json"
    if pp.exists() and json.loads(pp.read_text())!=proto:raise ValueError("protocol mismatch")
    pp.write_text(json.dumps(proto,indent=2))
    N,H,D=X.shape;pooled=fit_boost(X[tr].reshape(-1,D),np.repeat(y[tr],H))
    raw_pool=predict(pooled,X.reshape(-1,D)).reshape(N,H)
    models=[fit_boost(X[tr,j],y[tr]) for j in range(H)]
    raw=np.column_stack([predict(mod,X[:,j]) for j,mod in enumerate(models)])
    # Additional strong conventional baselines, fit on the same training prefix.
    med,sc=scale_fit(X[tr].reshape(-1,D));z=transform(X.reshape(-1,D),med,sc).reshape(N,H,-1)
    lr=LogisticRegression(C=.3,max_iter=700).fit(z[tr].reshape(-1,z.shape[-1]),np.repeat(y[tr],H))
    raw_lr=lr.predict_proba(z.reshape(-1,z.shape[-1]))[:,1].reshape(N,H)
    iso=IsolationForest(n_estimators=160,random_state=391,n_jobs=2).fit(z[tr[y[tr]==0]].reshape(-1,z.shape[-1]))
    raw_iso=-iso.score_samples(z.reshape(-1,z.shape[-1])).reshape(N,H)
    raw_mag=-X[:,:,FEATURES.index("best_mag")];raw_drb=X[:,:,FEATURES.index("max_drb")]
    raw_v3=np.minimum(np.expm1(X[:,:,FEATURES.index("log_n_positive")]),4)*.8
    risk=TrajectoryRisk.fit(raw[ref],raw[cal]);score,pv=risk.evaluate(raw)
    # Native serializable checkpoint frozen before evaluation.
    checkpoint={"schema":"astroscout-nuclear-trajectory-v1","features":list(FEATURES),"windows":list(WINDOWS),"models":[x[3] for x in models],"risk":risk.to_dict(),"scope":proto["scope"]}
    cp=a.out/"trajectory-model.json";cp.write_text(json.dumps(checkpoint,indent=2))
    result={"protocol_sha256":sha(pp),"model_sha256":sha(cp),"split_counts":{"train":len(tr),"reference_controls":len(ref),"calibration_controls":len(cal),"test":len(te)},"test_labels":dict(collections.Counter(m[i]["catalog_class"] for i in te)),"alphas":{},"ranks":{},"models":{}}
    schemes={"trajectory_risk":(score,pv)}
    # Each conventional baseline gets the same object-level calibration opportunity.
    for name,rs in {"pooled_gbt":raw_pool,"horizon_gbt_raw":raw,"logistic":raw_lr,"isolation_forest":raw_iso,"brightness":raw_mag,"drb":raw_drb,"v3_count_proxy":raw_v3}.items():
        cumulative=np.maximum.accumulate(rs,axis=1);pval=empirical_tail(cumulative[cal,-1],cumulative)
        schemes[name]=(cumulative,pval)
    # Per-look nominal p-values, without repeated-look correction.
    look=np.column_stack([empirical_tail(raw[cal,j],raw[:,j]) for j in range(H)])
    schemes["uncorrected_per_look"]=(score,look)
    for alpha in proto["alphas"]:
        result["alphas"][str(alpha)]={name:event_metrics(y[te],s[te],v[te]<=alpha) for name,(s,v) in schemes.items()}
        print("ALPHA",alpha,[(k,round(v["event_recall"],3),round(v["control_review_rate"],3),v["median_detection_day"]) for k,v in result["alphas"][str(alpha)].items()],flush=True)
    for name,(s,v) in schemes.items():
        result["ranks"][name]={"auc":float(roc_auc_score(y[te],s[te,-1])),"ap":float(average_precision_score(y[te],s[te,-1])),"top":top_metrics(y[te],s[te])}
    result["paired_vs_pooled"]=bootstrap(y[te],score[te,-1],schemes["pooled_gbt"][0][te,-1])
    result["predictions"]=[{**m[i],"raw":raw[i].tolist(),"evidence":score[i].tolist(),"risk_p":pv[i].tolist()} for i in te]
    print("RANK",[(k,round(v["auc"],3),round(v["ap"],3),v["top"]["0.2"]) for k,v in result["ranks"].items()],"CI",result["paired_vs_pooled"],flush=True)
    (a.out/"metrics.json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(a.out/"features.npz",x=X,y=y,ids=np.array([o["oid"] for o in m]),years=years,train=tr,reference=ref,calibration=cal,test=te)
if __name__=="__main__":main()
