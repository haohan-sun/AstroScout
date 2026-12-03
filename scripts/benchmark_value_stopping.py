"""Stronger prefix comparators and learned stopping on the OBSERVED ZTF cohort.

This is exploratory follow-on evaluation, not a new independent test.
"""
import argparse,json,math,re,zipfile,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from astroscout.prefix_features import features
from astroscout.research_stopping import StopPolicy
from scripts.benchmark_innovation import FILES,md5,CUTOFF
from scripts.benchmark_sequential_innovation import read_anchor,STAGES,CAL_START,MARGINS,decisions,metrics,cp_upper

POLICY_START=2458484.5 # 2019-01-01
PRICES=(0.,.001,.003,.008)
RISK=.10
ALPHA=.05
OBJECTIVE_COST=.005
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def coordinates(z,name):
    ra=dec=None
    with z.open(name) as f:
        for raw in f:
            line=raw.decode("utf-8")
            if not line.startswith("#"):break
            if line.startswith("# RA (in degrees)"):ra=float(line.split(":")[1])
            if line.startswith("# Dec (in degrees)"):dec=float(line.split(":")[1])
    if ra is None or dec is None or not (0<=ra<360 and -90<=dec<=90):raise ValueError("missing coordinates")
    return [ra,dec]
def build(root,reference):
    refs={r["oid"]:r for r in reference};out=[];seen=set()
    for fn,(checksum,label,count) in FILES.items():
        path=root/fn
        if md5(path)!=checksum:raise ValueError("archive checksum mismatch")
        with zipfile.ZipFile(path) as z:
            names=sorted(n for n in z.namelist() if n.endswith(".csv"))
            if len(names)!=count:raise ValueError("cohort size mismatch")
            for i,name in enumerate(names):
                oid=Path(name).stem
                if oid not in refs:continue
                r=refs[oid];a,band,prior=read_anchor(z,name)
                if oid in seen or a[0]!=r["anchor_jd"] or label!=r["label"] or [min(b,len(prior)) for b in STAGES]!=r["costs"]:
                    raise ValueError("cohort changed")
                seen.add(oid)
                f=[features(a,prior[-min(b,len(prior)):]) for b in STAGES]
                out.append(dict(r,rich=f,position=coordinates(z,name)))
                if (i+1)%1000==0:print(fn,i+1,flush=True)
    if seen!=set(refs):raise ValueError("cohort incomplete")
    return out

def spatial_audit(rows):
    # Keep earliest anchor per <=1 arcsec connected component. Conservative
    # grouping; this is not proof of physical identity.
    coords=np.deg2rad(np.asarray([r["position"] for r in rows]))
    a,d=coords.T
    xyz=np.column_stack((np.cos(d)*np.cos(a),np.cos(d)*np.sin(a),np.sin(d)))
    pairs=cKDTree(xyz).query_pairs(2*math.sin(math.radians(1/3600)/2))
    parent=list(range(len(rows)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,j in pairs:parent[root(i)]=root(j)
    groups={}
    for i in range(len(rows)):groups.setdefault(root(i),[]).append(i)
    keep=[];conflicts=0;cross=0
    def epoch(t):return int(t>=POLICY_START)+int(t>=CAL_START)+int(t>=CUTOFF)
    for g in groups.values():
        if len({epoch(rows[i]["anchor_jd"]) for i in g})>1:cross+=1
        if len({rows[i]["label"] for i in g})>1:
            conflicts+=1;continue
        keep.append(min(g,key=lambda i:(rows[i]["anchor_jd"],rows[i]["oid"])))
    return [rows[i] for i in sorted(keep)],{"pairs":len(pairs),"cross_partition_groups":cross,"conflicting_groups_removed":conflicts,"excluded":len(rows)-len(keep)}

def model(x,y,mask):
    m=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=2.,random_state=47,class_weight="balanced")
    m.fit(x[mask],y[mask]);return m.predict_proba(x)[:,1]

def select(y,p,c,cal,test,policy,stop=None,family=1):
    best=None
    for margin in MARGINS:
        d,u=stop.predict(p[cal],c[cal],margin) if stop else decisions(p[cal],c[cal],policy,margin)
        m=metrics(y[cal],d,u)
        ub=[cp_upper(v["wrong"],v["n"],ALPHA/family) for v in m["by_true_class"].values()]
        if max(ub)>RISK:continue
        obj=m["coverage"]-OBJECTIVE_COST*m["mean_prior_nights"]
        rank=(obj,m["coverage"],-margin)
        if best is None or rank>best[0]:best=(rank,margin,m,ub)
    if best is None:
        return {"calibration":None,"test":metrics(y[test],np.full(test.sum(),-1),np.zeros(test.sum()))}
    _,margin,m,ub=best
    d,u=stop.predict(p[test],c[test],margin) if stop else decisions(p[test],c[test],policy,margin)
    return {"margin":margin,"calibration":m,"upper":ub,"test":metrics(y[test],d,u)}

def evaluate(rows):
    rows,audit=spatial_audit(rows)
    t=np.array([r["anchor_jd"] for r in rows]);y=np.array([r["label"] for r in rows])
    c=np.array([r["costs"] for r in rows]);x=np.array([r["features"] for r in rows]);rich=np.array([r["rich"] for r in rows])
    # Training class models in 2018; policy fitting on 2019 only. Both see no 2020+ labels.
    fit=t<POLICY_START;policy=(t>=POLICY_START)&(t<CAL_START);cal=(t>=CAL_START)&(t<CUTOFF);test=t>=CUTOFF
    splits={n:np.bincount(y[m],minlength=2).tolist() for n,m in (("fit",fit),("policy",policy),("calibration",cal),("test",test))}
    if min(min(v) for v in splits.values())<20:raise ValueError("insufficient chronological support")
    x=np.sign(x)*np.log1p(np.abs(x));rich=np.sign(rich)*np.log1p(np.abs(rich))
    modes={"metadata":x[:,:,[1,2]],"rich":np.concatenate([x[:,:,:6],rich],axis=2),"rich_physical":np.concatenate([x,rich],axis=2)}
    family=2*len(MARGINS)*2*(10+len(PRICES))
    out={}
    for name,xx in modes.items():
        p=np.column_stack([model(xx[:,j],y,fit) for j in range(4)])
        result={"auc":{str(b):roc_auc_score(y[test],p[test,j]) for j,b in enumerate(STAGES)},
                "ap":{str(b):average_precision_score(y[test],p[test,j]) for j,b in enumerate(STAGES)}}
        if name=="metadata":
            out[name]=result;continue
        result["policies"]={}
        for base in ("fixed6","fixed12","fixed24","fixed64","sequential"):
            result["policies"][base]=select(y,p,c,cal,test,base,family=family)
        from astroscout.research_stopping import state
        for price in PRICES:
            stop=StopPolicy(price=price).fit(p[policy],c[policy],y[policy])
            result["policies"]["learned_"+str(price)]=select(y,p,c,cal,test,"learned",stop,family)
            if price==PRICES[0]:
                calibrated=np.column_stack([m.predict_proba(state(p,c,j))[:,1] for j,m in enumerate(stop.stop)])
                for base in ("fixed6","fixed12","fixed24","fixed64","sequential"):
                    result["policies"]["recalibrated_"+base]=select(y,calibrated,c,cal,test,base,family=family)
        # Select the price/policy by the predeclared calibration objective, not test.
        feasible={k:v for k,v in result["policies"].items() if v.get("calibration")}
        if feasible:
            best=max(feasible,key=lambda k:feasible[k]["calibration"]["coverage"]-OBJECTIVE_COST*feasible[k]["calibration"]["mean_prior_nights"])
            result["calibration_selected"]=best
        out[name]=result
    return {"spatial_audit":audit,"splits":splits,"models":out,"family_size":family,
            "objective":"calibration coverage - 0.005 * prior-night count; class-conditional wrong-admission CP upper <= 0.10",
            "scope":"observed retrospective cohort; temporal shift invalidates future risk guarantee; no comparison with published checkpoint; prior-night counts not network cost"}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.cache.exists() or a.output.exists():raise ValueError("output exists")
    rows=build(a.input,json.loads(a.reference.read_text(encoding="utf-8")))
    a.cache.write_text(json.dumps(rows,allow_nan=False),encoding="utf-8")
    result={"source":"https://doi.org/10.5281/zenodo.21628415","reference_sha256":digest(a.reference),"cache_sha256":digest(a.cache),"result":evaluate(rows)}
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result),flush=True)
if __name__=="__main__":main()
