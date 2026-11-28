"""Freeze bright-peak ranking on 2020?24; evaluate 2025 and new 2026 cohort."""
import argparse,collections,hashlib,html,json,math,re
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_fscore_support,balanced_accuracy_score,brier_score_loss
from astroscout.ztf_priority import BrightPriority,FEATURES,extract
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def catalog(path):
    raw=path.read_text(encoding="utf8",errors="replace");result={}
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>",raw,re.S|re.I):
        c=[html.unescape(re.sub("<[^>]+>","",x)).strip() for x in re.findall(r"<td\b[^>]*>(.*?)</td>",row,re.S|re.I)]
        if len(c)==15:
            try:
                key=(c[0],c[1]);m=float(c[6]);t=float(c[4])+58000
                if 5<m<35:result[key]=(m,t)
            except ValueError:pass
    return result
def load(root,cat,horizon):
    objs=json.loads((root/"objects.json").read_text());raws=collections.defaultdict(list)
    for f in (root/"raw").glob("*.request.json"):
        m=json.loads(f.read_text())
        if m["status"]!="ok":continue
        p=f.with_name(f.name.replace(".request.json",".json"));assert sha(p)==m["sha256"]
        for row in json.loads(p.read_text()):raws[row["i:objectId"]].append(row)
    x=[];y=[];meta=[]
    for o in objs:
        k=(o["oid"],o["tns"])
        if k not in cat:continue
        peak,t=cat[k]
        # Freeze maturity rule before test evaluation: ignore recent reported peaks.
        if o["year"]==2026 and t>61299:continue # 2026-09-16 UTC; at least 70 days before snapshot
        t0=o["trigger_mjd"]+2400000.5
        v=extract(raws[o["oid"]],t0+horizon,horizon,t0)
        if v is None:continue
        x.append(v);y.append(peak<=18.5);meta.append({"oid":o["oid"],"year":o["year"],"label":int(peak<=18.5),"peak":peak,"trigger_mjd":o["trigger_mjd"]})
    return np.array(x),np.array(y,int),meta
def scale_fit(x):
    med=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in x.T])
    scale=np.array([max(.01,1.4826*np.median(np.abs(v[np.isfinite(v)]-m))) if np.isfinite(v).any() else 1. for v,m in zip(x.T,med)])
    scale[scale<=.01]=1.
    return med,scale
def transform(x,m,s):
    miss=~np.isfinite(x);return np.column_stack([np.clip((np.where(miss,m,x)-m)/s,-10,10),miss.astype(float)])
def serialize(model,med,scale,h,kind):
    d={"schema":"astroscout-bright-priority-v1","features":list(FEATURES),"horizon":h,"kind":kind,"median":med.tolist(),"scale":scale.tolist()}
    if kind=="logistic":d.update(coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]))
    else:
        p=float(model.init_.class_prior_[1]);d.update(intercept=float(np.log(p/(1-p))),learning_rate=model.learning_rate,trees=[])
        for e in model.estimators_.ravel():
            t=e.tree_;d["trees"].append({"left":t.children_left.tolist(),"right":t.children_right.tolist(),"feature":t.feature.tolist(),"threshold":t.threshold.tolist(),"value":t.value.ravel().tolist()})
    return d
def metrics(y,p,threshold):
    p=np.asarray(p);pr=p>=threshold;pre,rec,f1,_=precision_recall_fscore_support(y,pr,average="binary",zero_division=0)
    n=max(1,math.ceil(len(y)*.2));top=np.argsort(-p,kind="stable")[:n]
    return {"n":len(y),"positive":int(y.sum()),"auc":float(roc_auc_score(y,p)),"ap":float(average_precision_score(y,p)),"precision":float(pre),"recall":float(rec),"f1":float(f1),"balanced_accuracy":float(balanced_accuracy_score(y,pr)),"recall_top20pct":float(y[top].sum()/max(1,y.sum()))}
def bootstrap(y,p,q,seed=391):
    rng=np.random.default_rng(seed);groups=[np.flatnonzero(y==i) for i in (0,1)];v=[]
    for _ in range(500):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        v.append(roc_auc_score(y[ix],p[ix])-roc_auc_score(y[ix],q[ix]))
    return {"auc_delta":float(roc_auc_score(y,p)-roc_auc_score(y,q)),"ci95":np.quantile(v,[.025,.975]).tolist()}
def main():
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,default=Path("outputs/benchmark/ztf-priority-v4"));a.add_argument("--test-2026",action="store_true");a=a.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    base=Path("datasets/aea");snapshot=Path("outputs/live-survey/20261128T102002Z/new_exposure_review/independent/prior_reports/bts.raw")
    cat=catalog(snapshot)
    protocol={"schema":"ztf-bright-v1","target":"BTS catalog peak <=18.5, conditional on known extragalactic transient","features":list(FEATURES),"train_years":[2020,2021,2022,2023],"val_year":2024,"development_test":2025,"new_test":2026,"2026_peak_mjd_max":61299,"horizons":[0,3],"selection":"max validation average precision, tie by AUC; thresholds selected by validation F1, no test tuning","candidates":["logistic C=.1,1,10","gradient boosting depth2 n80, depth3 n100"],"baselines":["first magnitude","brightest observed magnitude"],"bts_snapshot_sha256":sha(snapshot)}
    pp=a.out/"protocol.json"
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError("protocol mismatch")
    pp.write_text(json.dumps(protocol,indent=2))
    output={"protocol_sha256":sha(pp),"horizons":{}}
    for h in (0,3):
        x,y,m=load(base/"ztf_bts_expanded",cat,h);yr=np.array([a["year"] for a in m]);tr=yr<=2023;va=yr==2024
        med,sc=scale_fit(x[tr]);z=transform(x,med,sc);fit=[]
        for c in (.1,1.,10.):
            fit.append(("logistic",str(c),LogisticRegression(C=c,max_iter=800).fit(z[tr],y[tr])))
        for depth,n in ((2,80),(3,100)):
            fit.append(("gbt",f"{depth}/{n}",GradientBoostingClassifier(max_depth=depth,n_estimators=n,learning_rate=.05,min_samples_leaf=12,random_state=391).fit(z[tr],y[tr])))
        cand=[]
        for kind,name,mod in fit:
            p=mod.predict_proba(z[va])[:,1]
            cand.append((average_precision_score(y[va],p),roc_auc_score(y[va],p),kind,name,mod))
        _,_,kind,name,model=max(cand,key=lambda t:(t[0],t[1]))
        cfg=serialize(model,med,sc,h,kind);pr=model.predict_proba(z[va])[:,1]
        cfg["threshold"]=float(max(np.linspace(.05,.95,91),key=lambda t:metrics(y[va],pr,t)["f1"]))
        cfg["training_scope"]="known extragalactic objects, not real/bogus classification"
        cp=a.out/f"priority-day{h}.json"
        if a.test_2026:
            if not cp.exists():raise ValueError("freeze models first")
            cfg=json.loads(cp.read_text())
        else:cp.write_text(json.dumps(cfg,indent=2))
        runtime=BrightPriority(cfg)
        if not a.test_2026:np.testing.assert_allclose(runtime.predict(x[va]),pr,atol=1e-7)
        out={"model":cfg["kind"],"model_sha256":sha(cp),"threshold":cfg["threshold"],"train":int(tr.sum()),"val":int(va.sum()),"validation_candidates":[{"kind":k,"name":n,"ap":float(ap),"auc":float(auc)} for ap,auc,k,n,_ in cand],"tests":{}}
        sets=[("validation",x[va],y[va],[v for v,b in zip(m,va) if b]),("2025",*load(base/"ztf_bts_holdout2025",cat,h))]
        if a.test_2026:sets.append(("2026",*load(base/"ztf_bts_bright2026",cat,h)))
        for label,xx,yy,mm in sets:
            if not len(yy) or len(set(yy))<2:raise ValueError("empty or single-class test "+label)
            if label!="validation":assert not {o["oid"] for o in m}&{o["oid"] for o in mm}
            p=runtime.predict(xx);first=-xx[:,0];best=-xx[:,FEATURES.index("best_mag")]
            out["tests"][label]={"learned":metrics(yy,p,cfg["threshold"]),"first_mag":metrics(yy,first,-18.5),"best_mag":metrics(yy,best,-18.5),"paired_vs_best":bootstrap(yy,p,best),"predictions":[{**o,"score":float(v),"first_mag":float(-f),"best_mag":float(-b)} for o,v,f,b in zip(mm,p,first,best)]}
            print(h,label,cfg["kind"],len(yy),[(k,round(v["auc"],4),round(v["ap"],4),round(v["recall_top20pct"],4)) for k,v in out["tests"][label].items() if isinstance(v,dict) and "auc" in v],flush=True)
        output["horizons"][str(h)]=out
    (a.out/("metrics-2026.json" if a.test_2026 else "metrics-dev.json")).write_text(json.dumps(output,indent=2))
if __name__=="__main__":main()
