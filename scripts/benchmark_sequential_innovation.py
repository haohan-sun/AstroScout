"""Sequential signed-history budget with calibrated selective decisions.

Retrospective exposure-value budget, not actual network requests.
Each stage reads additional prior nights, newest first. All anchor metadata
and the complete prior time/error inventory are assumed available.
"""
import argparse,csv,io,json,math,hashlib,zipfile
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import beta
from astroscout.innovation import contrast
from astroscout.early_evidence import score
from scripts.benchmark_innovation import FILES,CUTOFF,md5,find_anchor

STAGES=(6,12,24,64)
CAL_START=2458849.5 # 2020-01-01 UTC
MARGINS=(0.,.05,.10,.15,.20,.25,.30,.35,.40,.45,.48,.49,.495,.499)
POLICIES=("fixed6","fixed12","fixed24","fixed64","sequential")
RISK=.10
ALPHA=.05

def stage_features(a,p):
    t,y,e=a;x=np.asarray(p);noise=np.median(x[:,2]);median=np.median(x[:,1])
    ind=contrast(p,a,threshold=5*e,correlated=False)
    ou=contrast(p,a,threshold=5*e)
    base=score(y,e,[(f,s,False) for _,f,s in p[-16:]])["log_likelihood_ratio"]
    f=[y/e,len(p),p[-1][0]-p[0][0],(y-median)/math.hypot(e,noise),
       np.median(np.abs(x[:,1]-median))/noise,np.median(np.abs(x[:,1]/x[:,2])),
       base,ind["log_predictive_ratio"],ind["trigger_conditioned_ratio"],
       ou["log_predictive_ratio"],ou["trigger_conditioned_ratio"],ou["predictive_z"]]
    if not np.all(np.isfinite(f)):raise ValueError("nonfinite features")
    return f

def read_anchor(z,name):
    bands={}
    with z.open(name) as f:
        reader=csv.DictReader(line for line in io.TextIOWrapper(f,encoding="utf-8") if not line.startswith("#"))
        for r in reader:
            try:
                t,y,e=map(float,(r["JD"],r["flux_org"],r["flux_unc_org"]))
                if not all(map(math.isfinite,(t,y,e))) or e<=0 or not 2458000<t<2461000:continue
                bands.setdefault(r["filter"],[]).append((t,y,e))
            except (TypeError,ValueError):continue
    return find_anchor(bands)

def build(root,reference):
    refs={r["oid"]:r for r in reference};seen=set();out=[]
    for file,(checksum,label,count) in FILES.items():
        path=root/file
        if md5(path)!=checksum:raise ValueError("data checksum mismatch")
        with zipfile.ZipFile(path) as z:
            names=sorted(n for n in z.namelist() if n.endswith(".csv"))
            if len(names)!=count:raise ValueError("data size mismatch")
            for i,name in enumerate(names):
                oid=Path(name).stem
                if oid not in refs:continue
                r=refs[oid];selected=read_anchor(z,name)
                if selected is None:raise ValueError("anchor coverage changed")
                a,band,p=selected
                if oid in seen or r["label"]!=label or a[0]!=r["anchor_jd"] or band!=r["band"]:
                    raise ValueError("cohort identity changed")
                seen.add(oid);memo={}
                for b in STAGES:
                    n=min(b,len(p))
                    if n not in memo:memo[n]=stage_features(a,p[-n:])
                f=[memo[min(b,len(p))] for b in STAGES]
                if not np.allclose(f[-1],r["features"],rtol=1e-10,atol=1e-10):
                    raise ValueError("full-budget features changed")
                out.append({"oid":oid,"label":label,"anchor_jd":a[0],"features":f,"costs":[min(b,len(p)) for b in STAGES]})
                if (i+1)%500==0:print(file,i+1,flush=True)
    if seen!=set(refs):raise ValueError("cohort mismatch")
    return out

def decisions(probs,costs,policy,margin):
    n=len(probs);choice=np.full(n,-1,dtype=int);used=np.zeros(n,dtype=int)
    if margin is None:
        return choice,used
    indices=range(len(STAGES)) if policy=="sequential" else (STAGES.index(int(policy[5:])),)
    for j in indices:
        waiting=choice==-1;used[waiting]=costs[waiting,j]
        choice[waiting & (probs[:,j]>.5+margin)]=1
        choice[waiting & (probs[:,j]<.5-margin)]=0
    return choice,used
def cp_upper(k,n,alpha):
    if n<=0:return 1.
    if k>=n:return 1.
    return float(beta.ppf(1-alpha,k+1,n-k))
def metrics(y,choice,cost):
    accepted=choice>=0;wrong=accepted & (choice!=y)
    by={}
    for j in (0,1):
        x=y==j;n=int(x.sum());a=int((x&accepted).sum());e=int((x&wrong).sum())
        by[str(j)]={"n":n,"accepted":a,"wrong":e,"wrong_admission_fraction":e/n if n else None,
                    "conditional_error":e/a if a else None}
    return {"coverage":float(accepted.mean()),"selective_error":float(wrong.sum()/accepted.sum()) if accepted.any() else None,
            "mean_prior_nights":float(cost.mean()),"by_true_class":by}
def calibrate(y,p,c,policy,family_size):
    best=None
    for margin in MARGINS:
        d,used=decisions(p,c,policy,margin)
        m=metrics(y,d,used)
        upper=[cp_upper(m["by_true_class"][str(j)]["wrong"],m["by_true_class"][str(j)]["n"],ALPHA/family_size) for j in (0,1)]
        if max(upper)<=RISK:
            candidate=(m["coverage"],-m["mean_prior_nights"],-margin)
            if best is None or candidate>best[0]:best=(candidate,margin,m,upper)
    if best is None:return None
    return {"margin":best[1],"metrics":best[2],"upper":best[3]}
def evaluate(records):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    x=np.asarray([r["features"] for r in records]);x=np.sign(x)*np.log1p(abs(x))
    y=np.asarray([r["label"] for r in records]);t=np.asarray([r["anchor_jd"] for r in records]);c=np.asarray([r["costs"] for r in records])
    train=t<CAL_START;cal=(t>=CAL_START)&(t<CUTOFF);test=t>=CUTOFF
    if any(min(np.bincount(y[m],minlength=2))<20 for m in (train,cal,test)):raise ValueError("insufficient split classes")
    prob={};family=2*len(MARGINS)*len(POLICIES)*2
    for mode,cols in (("basic",list(range(6))),("physical",list(range(12)))):
        stages=[]
        for j in range(len(STAGES)):
            mod=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight="balanced"))
            mod.fit(x[train,j][:,cols],y[train])
            stages.append(mod.predict_proba(x[:,j][:,cols])[:,1])
        p=np.column_stack(stages)
        out={"auc_by_budget":{str(b):roc_auc_score(y[test],p[test,j]) for j,b in enumerate(STAGES)},"policies":{}}
        for policy in POLICIES:
            selected=calibrate(y[cal],p[cal],c[cal],policy,family)
            d,used=decisions(p[test],c[test],policy,None if selected is None else selected["margin"])
            out["policies"][policy]={"calibration":selected,"test":metrics(y[test],d,used)}
        prob[mode]=out
    return {"splits":{name:np.bincount(y[m],minlength=2).tolist() for name,m in (("train",train),("cal",cal),("test",test))},
            "risk_target":RISK,"alpha":ALPHA,"family_size":family,"models":prob,
            "scope":"calibration upper bounds assume independent identically distributed objects within each class; no guarantee under temporal drift; budget counts prior nightly flux values, not API costs; wrong admission among all class members differs from selective error"}
def main():
    p=argparse.ArgumentParser();p.add_argument("--input",type=Path,required=True);p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,required=True);a=p.parse_args()
    raw=a.reference.read_bytes();r=build(a.input,json.loads(raw))
    a.cache.write_text(json.dumps(r,allow_nan=False),encoding="utf-8")
    out={"reference_sha256":hashlib.sha256(raw).hexdigest(),"stages":STAGES,"cal_start":CAL_START,"test_start":CUTOFF,
         "margins":MARGINS,"result":evaluate(r)}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8");print(json.dumps(out),flush=True)
if __name__=="__main__":main()
