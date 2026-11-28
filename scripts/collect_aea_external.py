"""Bounded per-provider acquisition on class-stratified known BTS sources.

Only 2024 objects are used for learning; 2025 objects are held out. Acquisition
is retrospective: catalog releases and exact first-alert stamps are specified.
"""
import argparse,concurrent.futures,json,hashlib,collections
from pathlib import Path
import numpy as np
from astroscout.aea_external import ACTIONS,SIZES,fetch_features
from scripts.collect_aea_real import CLASSES

def cohort(root,year,cap,seed):
    data=json.loads((root/"objects.json").read_text());rng=np.random.default_rng(seed);out=[]
    for c in CLASSES:
        a=sorted((r for r in data if r["year"]==year and r["label"]==c),key=lambda r:r["oid"])
        order=rng.permutation(len(a))[:cap];out.extend(a[i] for i in order)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--dev",type=Path,default=Path("datasets/aea/ztf_bts_expanded"));p.add_argument("--test",type=Path,default=Path("datasets/aea/ztf_bts_holdout2025"));p.add_argument("--out",type=Path,default=Path("datasets/aea/external_pilot"));p.add_argument("--dev-cap",type=int,default=18);p.add_argument("--test-cap",type=int,default=12);p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    if not 1<=a.workers<=3:raise ValueError("per-service concurrency bound")
    a.out.mkdir(parents=True,exist_ok=True);dev=cohort(a.dev,2024,a.dev_cap,391);test=cohort(a.test,2025,a.test_cap,392);objs=dev+test
    assert len({r["oid"] for r in objs})==len(objs)
    protocol={"dev_objects":len(dev),"test_objects":len(test),"seed_dev":391,"seed_test":392,"classes":CLASSES,"actions":ACTIONS,
              "selection":"2024 development and 2025 test, capped by class; no unidentified sources",
              "sizes":SIZES,"ids":[r["oid"] for r in objs]}
    pp=a.out/"protocol.json"
    if pp.exists() and json.loads(pp.read_text())!=json.loads(json.dumps(protocol)):raise ValueError("cohort protocol mismatch")
    pp.write_text(json.dumps(protocol,indent=2))
    print("EXTERNAL",len(dev),len(test),dict(collections.Counter(r["label"] for r in dev)),dict(collections.Counter(r["label"] for r in test)),flush=True)
    # Each provider has its own bounded worker pool.
    def service(action):
        def get(r):
            try:
                e,m=fetch_features(a.out/"cache",action,r)
                return r["oid"],e,m
            except Exception as exc:
                from astroscout.aea_runtime import EvidenceResult
                return r["oid"],EvidenceResult("failed",detail=str(exc)),{"status":"failed","action":action,"seconds":12.,"error":str(exc)}
        out={}
        with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
            for i,(oid,e,m) in enumerate(ex.map(get,objs)):
                out[oid]=(e,m)
                if (i+1)%20==0:print(action,i+1,len(objs),sum(z[0].status=="ok" for z in out.values()),flush=True)
        return out
    with concurrent.futures.ThreadPoolExecutor(3) as ex:results=dict(zip(ACTIONS,ex.map(service,ACTIONS)))
    # Initial evidence contains only the day-3 g/r summaries and first-alert context.
    bases={}
    for root in (a.dev,a.test):
        d=np.load(root/"groups.npz",allow_pickle=False)
        for oid,x in zip(d["ids"],d["x"]):bases[str(oid)]=x[:30]
    X=[];failed=[];cost=[];records=[]
    for obj in objs:
        oid=obj["oid"];xx=[bases[oid]];f=[];c=[];rr=[]
        for k,size in zip(ACTIONS,SIZES):
            e,m=results[k][oid];f.append(e.status!="ok");c.append(float(m.get("seconds",12.)))
            xx.append(np.asarray(e.values,np.float32) if e.status=="ok" else np.full(size,np.nan,np.float32))
            rr.append({**m,"feature_status":e.status})
        X.append(np.concatenate(xx));failed.append(f);cost.append(c);records.append({"oid":oid,"providers":rr})
    edges=np.cumsum([0,30,*SIZES]);slices=np.column_stack([edges[:-1],edges[1:]])
    np.savez_compressed(a.out/"external.npz",x=np.array(X),failed=np.array(failed,bool),seconds=np.array(cost),y=np.array([CLASSES.index(r["label"]) for r in objs]),ids=np.array([r["oid"] for r in objs]),years=np.array([r["year"] for r in objs]),slices=slices)
    (a.out/"records.json").write_text(json.dumps(records,indent=2))
    (a.out/"objects.json").write_text(json.dumps(objs,indent=2))
    for j,k in enumerate(ACTIONS):print("RESULT",k,len(objs)-sum(np.array(failed)[:,j]),"/",len(objs),"median_s",round(float(np.median(np.array(cost)[:,j])),3),flush=True)
    print("COMPLETE",len(objs),flush=True)
if __name__=="__main__":main()
