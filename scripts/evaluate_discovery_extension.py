"""Pre-declared V5.1 revision, tested only on the disjoint 2022 extension."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.train_discovery_rank import load,fit_boost,predict,sha,event_metrics,top_metrics,bootstrap
from scripts.train_ztf_priority import scale_fit,transform
from astroscout.discovery_rank import FEATURES,WINDOWS,ConditionalTrajectoryRisk,empirical_tail,logit,native_boost

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("outputs/benchmark/discovery-v5.1"));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    b=Path("datasets/discovery");d0=b/"nuclear_alerts";d1=b/"nuclear_extension"
    x0,y0,m0,e0=load(d0);x1,y1,m1,e1=load(d1)
    assert not {o["oid"] for o in m0}&{o["oid"] for o in m1}
    X=np.concatenate([x0,x1]);y=np.r_[y0,y1];m=m0+m1;years=np.array([o["year"] for o in m]);ext=np.arange(len(y))>=len(y0)
    tr=np.flatnonzero(years==2020);vc=np.flatnonzero((years==2021)&(y==0));dev=np.flatnonzero((years==2022)&~ext);te=np.flatnonzero((years==2022)&ext)
    vc=np.random.default_rng(20261130).permutation(vc);ref=vc[:len(vc)//2];cal=vc[len(vc)//2:]
    assert len(set(tr)&set(te))==0 and len(set(ref)&set(cal))==0
    if min(len(ref),len(cal),sum(y[te]==0),sum(y[te]==1))<25:raise ValueError("insufficient fresh cohort")
    protocol={"schema":"v5.1-fixed-before-evaluation","data_protocols":[sha(d0/"protocol.json"),sha(d1/"protocol.json")],"train_year":2020,"reference_and_calibration_year":2021,"development_test":"original 2022 subset (already observed)","new_test":"remaining 2022 objects, disjoint by ZTF ID","primary_alpha":.1,"alphas":[.05,.1,.2],"method":"equal logit fusion of pooled and horizon-specific GBTs; robust reference normalization per initial brightness stratum; object-level max conformal risk; continuous score tie-break","fixed_gbt":"80 trees depth2 minleaf10 lr.05","reference_split_seed":20261130,"comparison":"same calibration controls for all models, plus brightness-stratified pooled and brightness baselines","primary_metric":"recall and control review rate at nominal 0.10; no superiority claim based only on alpha; report AP/early curves","scope":"catalog nuclear SN/TDE vs catalog AGN controls, not arbitrary negatives; conditional exchangeability required"}
    pp=a.out/"protocol.json"
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise ValueError("protocol mismatch")
    pp.write_text(json.dumps(protocol,indent=2))
    N,H,D=X.shape;pooled=fit_boost(X[tr].reshape(-1,D),np.repeat(y[tr],H));models=[fit_boost(X[tr,j],y[tr]) for j in range(H)]
    pooled_raw=native_boost(pooled[3],X.reshape(-1,D)).reshape(N,H)
    horizon_raw=np.column_stack([native_boost(mod[3],X[:,j]) for j,mod in enumerate(models)])
    # Verify native tree inference equivalence on development fit only.
    np.testing.assert_allclose(1/(1+np.exp(-pooled_raw[tr])),predict(pooled,X[tr].reshape(-1,D)).reshape(len(tr),H),atol=1e-8)
    for j,mod in enumerate(models):np.testing.assert_allclose(1/(1+np.exp(-horizon_raw[tr,j])),predict(mod,X[tr,j]),atol=1e-8)
    fusion=(pooled_raw+horizon_raw)/2;mag=X[:,0,FEATURES.index("best_mag")]
    risk=ConditionalTrajectoryRisk.fit(fusion[ref],mag[ref],fusion[cal],mag[cal])
    checkpoint={"schema":"astroscout-discovery-v5.1","features":list(FEATURES),"windows":list(WINDOWS),"pooled":pooled[3],"horizons":[x[3] for x in models],"risk":risk.to_dict(),"scope":protocol["scope"]}
    cp=a.out/"model.json";cp.write_text(json.dumps(checkpoint,indent=2))
    # All model and risk choices frozen; evaluate heldout object predictions.
    def global_cal(rs):
        s=np.maximum.accumulate(rs,axis=1);return s,empirical_tail(s[cal,-1],s)
    def strat_cal(rs):
        q=ConditionalTrajectoryRisk.fit(rs[ref],mag[ref],rs[cal],mag[cal]);s,p,r=q.evaluate(rs,mag);return r,p
    s,p,rank=risk.evaluate(fusion,mag)
    med,sc=scale_fit(X[tr].reshape(-1,D));z=transform(X.reshape(-1,D),med,sc).reshape(N,H,-1)
    lr=LogisticRegression(C=.3,max_iter=700).fit(z[tr].reshape(-1,z.shape[-1]),np.repeat(y[tr],H))
    raw_lr=lr.decision_function(z.reshape(-1,z.shape[-1])).reshape(N,H)
    iso=IsolationForest(n_estimators=160,random_state=391,n_jobs=2).fit(z[tr[y[tr]==0]].reshape(-1,z.shape[-1]))
    raw_iso=-iso.score_samples(z.reshape(-1,z.shape[-1])).reshape(N,H)
    brightness=-X[:,:,FEATURES.index("best_mag")]
    raw_count=np.minimum(np.expm1(X[:,:,FEATURES.index("log_n_positive")]),4)*.8
    schemes={"conditional_trajectory":(rank,p),"fusion_global":global_cal(fusion),"pooled_gbt":global_cal(pooled_raw),"horizon_gbt":global_cal(horizon_raw),"pooled_stratified":strat_cal(pooled_raw),"brightness":global_cal(brightness),"brightness_stratified":strat_cal(brightness),"logistic":global_cal(raw_lr),"isolation_forest":global_cal(raw_iso),"v3_count_proxy":global_cal(raw_count)}
    perlook=np.column_stack([empirical_tail(fusion[cal,j],fusion[:,j]) for j in range(H)])
    schemes["uncorrected_per_look"]=(schemes["fusion_global"][0],perlook)
    out={"protocol_sha256":sha(pp),"model_sha256":sha(cp),"splits":{"train":len(tr),"reference":len(ref),"calibration":len(cal),"development":len(dev),"fresh_test":len(te)},"classes":dict(collections.Counter(m[i]["catalog_class"] for i in te)),"brightness_boundary":risk.boundary,"calibration_stratum_counts":[len(a) for a in risk.calibration_max],"excluded":{"initial":e0,"extension":e1},"results":{}}
    for key,ix in (("development",dev),("fresh",te)):
        yy=y[ix];group=mag[ix]>risk.boundary;res={"counts":{"positive":int(yy.sum()),"control":int((1-yy).sum()),"faint_positive":int((group&(yy==1)).sum()),"faint_control":int((group&(yy==0)).sum())},"alphas":{},"ranks":{}}
        for alpha in protocol["alphas"]:
            d={}
            for name,(rs,rv) in schemes.items():
                r=event_metrics(yy,rs[ix],rv[ix]<=alpha);r["groups"]={}
                for g in (0,1):
                    jj=np.flatnonzero(group==g);hit=(rv[ix][jj]<=alpha).any(1);gy=yy[jj]
                    r["groups"][str(g)]={"n":len(jj),"positive":int(gy.sum()),"control":int((1-gy).sum()),"recall":float(hit[gy==1].mean()) if (gy==1).any() else None,"control_rate":float(hit[gy==0].mean()) if (gy==0).any() else None}
                d[name]=r
            res["alphas"][str(alpha)]=d
        for name,(rs,rv) in schemes.items():
            res["ranks"][name]={"auc":float(roc_auc_score(yy,rs[ix,-1])),"ap":float(average_precision_score(yy,rs[ix,-1])),"top":top_metrics(yy,rs[ix]),"early_ap":[float(average_precision_score(yy,rs[ix,j])) for j in range(H)]}
        res["paired_vs_pooled"]=bootstrap(yy,rank[ix,-1],schemes["pooled_gbt"][0][ix,-1])
        res["paired_vs_brightness"]=bootstrap(yy,rank[ix,-1],schemes["brightness"][0][ix,-1])
        out["results"][key]=res
        print(key,res["counts"],"alpha .1",[(k,round(v["event_recall"],3),round(v["control_review_rate"],3),v["median_detection_day"]) for k,v in res["alphas"]["0.1"].items()],flush=True)
        print("AP",[(k,round(v["ap"],3),[round(z,3) for z in v["early_ap"]]) for k,v in res["ranks"].items()],"CI",res["paired_vs_pooled"],flush=True)
    out["predictions"]=[{**m[i],"initial_mag":float(mag[i]),"evidence":s[i].tolist(),"risk":p[i].tolist(),"rank":rank[i].tolist(),"pooled":pooled_raw[i].tolist(),"fusion":fusion[i].tolist()} for i in te]
    (a.out/"metrics.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(a.out/"features.npz",x=X,y=y,ids=np.array([o["oid"] for o in m]),years=years,train=tr,reference=ref,calibration=cal,development=dev,test=te)
if __name__=="__main__":main()
