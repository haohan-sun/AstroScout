"""External retrospective nuclear ZTF benchmark; chronological, object-disjoint.

Data: Anilkumar et al. (2026), doi:10.5281/zenodo.21628415.
No baseline-corrected flux, class probabilities, host features or later
measurements enter the model. The parent sample itself is selected retrospectively.
"""
import argparse,csv,hashlib,io,json,math,zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from astroscout.innovation import contrast,nightly
from astroscout.early_evidence import score

FILES={"agn_sources.zip":("7254d2e2c9f26a247673e7bd32cf1b6c",0,5113),
       "sne_sources.zip":("348b785380296743e0bf589241cb88f5",1,1042)}
CUTOFF=2459215.5 # 2021 Jan 1 UTC, fixed before scoring
FEATURES=("snr","prior_count","span","baseline_z","mad_noise","median_abs_snr","anchor_contrast","independent_ratio","independent_conditional","ou_ratio","ou_conditional","ou_z")
def md5(path):
    h=hashlib.md5()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def find_anchor(bands):
    eligible=[]
    for band,values in bands.items():
        values.sort()
        times=np.asarray([x[0] for x in values])
        for i,a in enumerate(values):
            t,y,e=a
            if y<=5*e:continue
            lo=int(np.searchsorted(times,t-365))
            hi=int(np.searchsorted(times,math.floor(t)))
            if hi-lo<6:continue
            prior=nightly(values[lo:hi])[-64:]
            if len(prior)>=6 and prior[-1][0]-prior[0][0]>=20:
                eligible.append((a,band,prior));break
    return min(eligible,key=lambda x:(x[0][0],x[1])) if eligible else None
def extract(z,name,label):
    bands={}
    with z.open(name) as f:
        reader=csv.DictReader(line for line in io.TextIOWrapper(f,encoding="utf-8") if not line.startswith("#"))
        for r in reader:
            try:
                t,y,e=map(float,(r["JD"],r["flux_org"],r["flux_unc_org"]))
                if not all(map(math.isfinite,(t,y,e))) or e<=0 or not 2458000<t<2461000:continue
                bands.setdefault(r["filter"],[]).append((t,y,e))
            except (TypeError,ValueError):continue
    selected=find_anchor(bands)
    if selected is None:return None
    a,band,p=selected;t,y,e=a
    x=np.asarray(p);noise=np.median(x[:,2]);median=np.median(x[:,1])
    ind=contrast(p,a,threshold=5*e,correlated=False)
    ou=contrast(p,a,threshold=5*e)
    base=score(y,e,[(f,s,False) for _,f,s in p[-16:]])["log_likelihood_ratio"]
    feat=[y/e,len(p),p[-1][0]-p[0][0],(y-median)/math.hypot(e,noise),
          np.median(np.abs(x[:,1]-median))/noise,np.median(np.abs(x[:,1]/x[:,2])),
          base,ind["log_predictive_ratio"],ind["trigger_conditioned_ratio"],
          ou["log_predictive_ratio"],ou["trigger_conditioned_ratio"],ou["predictive_z"]]
    if not all(map(math.isfinite,feat)):raise ValueError("nonfinite features")
    return {"oid":Path(name).stem,"label":label,"anchor_jd":t,"band":band,"features":feat}
def build(root):
    records=[];coverage={}
    for file,(digest,label,count) in FILES.items():
        path=root/file
        if md5(path)!=digest:raise ValueError("dataset checksum mismatch")
        with zipfile.ZipFile(path) as z:
            names=sorted(n for n in z.namelist() if n.endswith(".csv"))
            if len(names)!=count or len({Path(n).stem for n in names})!=count:raise ValueError("unexpected cohort identity")
            c=Counter()
            for i,name in enumerate(names):
                try:r=extract(z,name,label)
                except (ArithmeticError,ValueError,KeyError):c["invalid"]+=1;continue
                if r is None:c["no_eligible_anchor"]+=1
                else:records.append(r);c["eligible"]+=1
                if (i+1)%500==0:print(file,i+1,dict(c),flush=True)
            coverage[file]={"total":count,**c}
    if len({r["oid"] for r in records})!=len(records):raise ValueError("cross-class identity collision")
    return records,coverage
def evaluate(records):
    from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score,brier_score_loss
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    x=np.asarray([r["features"] for r in records]);y=np.array([r["label"] for r in records])
    train=np.array([r["anchor_jd"]<CUTOFF for r in records]);test=~train
    if min(np.bincount(y[train],minlength=2))<20 or min(np.bincount(y[test],minlength=2))<20:
        return {"state":"insufficient_temporal_class_support","train":np.bincount(y[train],minlength=2).tolist(),"test":np.bincount(y[test],minlength=2).tolist()}
    # Fixed transforms and endpoints, not tuned on test labels.
    x=np.sign(x)*np.log1p(np.abs(x))
    models={"logistic_basic":(list(range(6)),make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))),
            "logistic_previous_witness":(list(range(7)),make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))),
            "logistic_independent":(list(range(9)),make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))),
            "logistic_correlated":(list(range(12)),make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))),
            "random_forest_basic":(list(range(6)),RandomForestClassifier(n_estimators=200,min_samples_leaf=10,random_state=29,n_jobs=4)),
            "random_forest_correlated":(list(range(12)),RandomForestClassifier(n_estimators=200,min_samples_leaf=10,random_state=29,n_jobs=4))}
    metrics={};pred={}
    for name,(cols,model) in models.items():
        model.fit(x[train][:,cols],y[train]);pr=model.predict_proba(x[test][:,cols])[:,1];pred[name]=pr
        metrics[name]={"roc_auc":roc_auc_score(y[test],pr),"average_precision":average_precision_score(y[test],pr),
                       "balanced_accuracy_at_0_5":balanced_accuracy_score(y[test],pr>=.5),"brier":brier_score_loss(y[test],pr)}
    for name,col in (("anchor_snr",0),("previous_witness",6),("independent_ratio",7),("ou_ratio",9),("ou_trigger_conditioned",10)):
        pr=x[test,col];metrics[name]={"roc_auc":roc_auc_score(y[test],pr),"average_precision":average_precision_score(y[test],pr)}
    rng=np.random.default_rng(20261203);yt=y[test];a=np.where(yt==0)[0];b=np.where(yt==1)[0]
    comparisons={}
    for baseline in ("logistic_basic","logistic_independent","random_forest_basic"):
        candidate="random_forest_correlated" if baseline.startswith("random") else "logistic_correlated"
        ds=[]
        for _ in range(400):
            ix=np.r_[rng.choice(a,len(a),replace=True),rng.choice(b,len(b),replace=True)]
            ds.append(roc_auc_score(yt[ix],pred[candidate][ix])-roc_auc_score(yt[ix],pred[baseline][ix]))
        comparisons[candidate+"_minus_"+baseline]={"delta_auc":metrics[candidate]["roc_auc"]-metrics[baseline]["roc_auc"],
                      "paired_stratified_object_bootstrap_95":np.quantile(ds,[.025,.975]).tolist()}
    return {"state":"evaluated","train":np.bincount(y[train],minlength=2).tolist(),"test":np.bincount(y[test],minlength=2).tolist(),
            "metrics":metrics,"comparisons":comparisons}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--features-cache",type=Path,required=True);a=p.parse_args()
    if a.features_cache.exists():
        raise ValueError("choose new feature cache for this experiment; no unverified reuse")
    records,coverage=build(a.input)
    a.features_cache.write_text(json.dumps(records,allow_nan=False),encoding="utf-8")
    r={"source":"https://doi.org/10.5281/zenodo.21628415","files":FILES,"coverage":coverage,"cutoff_jd":CUTOFF,
       "features":FEATURES,"result":evaluate(records),
       "scope":"retrospective nuclear-source cohort, SN vs catalogue AGN; pseudo-trigger not actual alert, no full stream performance or future discovery guarantee"}
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(r),flush=True)
if __name__=="__main__":main()
