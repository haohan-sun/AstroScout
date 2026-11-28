"""Temporally held-out real BTS experiment, with strict day-3 and day-30 modes."""
import argparse,itertools,json,hashlib,time
from collections import Counter
from pathlib import Path
import numpy as np
from astroscout.aea import Encoder,MLP,COSTS,softmax,entropy,status_for
from scripts.collect_aea_real import CLASSES
from scripts.prepare_aea_real import ACTIONS
from astroscout.aea_conditional import train_conditional

def splits(y,years,seed):
    rng=np.random.default_rng(seed);cl=[];po=[]
    for c in range(len(CLASSES)):
        a=rng.permutation(np.flatnonzero((years<=2022)&(y==c)))
        cut=int(len(a)*.65);cl.extend(a[:cut]);po.extend(a[cut:])
    return tuple(np.array(a,dtype=int) for a in (cl,po,np.flatnonzero(years==2023),np.flatnonzero(years==2024)))

def allowed(mask,budget,n):
    return [j for j in range(n) if not mask&(1<<j) and COSTS[j]<=budget]

def qtargets(ls,budget,n,penalty=.025):
    nm,N=ls.shape;v=np.zeros((budget+1,nm,N),np.float32);q=np.full((budget+1,nm,N,4),np.nan,np.float32)
    for b in range(1,budget+1):
        for m in range(nm):
            aa=allowed(m,b,n)
            for j in aa:
                k=m|(1<<j);c=int(COSTS[j]);q[b,m,:,j]=ls[m]-ls[k]-penalty*c+v[b-c,k]
            if aa:v[b,m]=np.maximum(0,np.nanmax(q[b,m],axis=-1))
    return q

def balanced(v,y):
    return float(np.mean([v[y==c].mean() for c in np.unique(y)]))
def loss(p,y):
    return -np.log(np.maximum(p[:,np.arange(len(y)),y],1e-8))
def metrics(p,y,spent):
    pred=p.argmax(1);correct=pred==y;f1=[];rec=[]
    for c in range(len(CLASSES)):
        tp=np.sum((pred==c)&(y==c));fp=np.sum((pred==c)&(y!=c));fn=np.sum((pred!=c)&(y==c))
        f1.append(float(2*tp/max(1,2*tp+fp+fn)));rec.append(float(tp/max(1,tp+fn)))
    conf=p.max(1)>=.8
    return dict(macro_f1=float(np.mean(f1)),accuracy=float(correct.mean()),balanced_logloss=balanced(-np.log(np.maximum(p[np.arange(len(y)),y],1e-8)),y),
        mean_cost=float(spent.mean()),coverage_p80=float(conf.mean()),error_p80=float((~correct[conf]).mean()) if conf.any() else None,
        per_class_f1=dict(zip(CLASSES,f1)),per_class_recall=dict(zip(CLASSES,rec)))

def all_states(model,enc,x,fail,n,temp):
    zs=np.array([enc.transform(x,status_for(m,len(x),fail)) for m in range(1<<n)])
    return softmax(model.predict(zs)/temp),zs
def state_input(z,p,b,n):
    return np.concatenate([z,p,entropy(p)[:,None],np.full((len(z),1),b/COSTS[:n].sum(),np.float32)],axis=1).astype(np.float32)
def rollout(ps,zs,y,budget,n,kind,model=None,order=None,seed=0):
    rng=np.random.default_rng(seed);N=len(y);m=np.zeros(N,int);sp=np.zeros(N,int);active=np.ones(N,bool);counts=Counter()
    for _ in range(n):
        old=m.copy();rem=budget-sp
        for mask in np.unique(old[active]):
            for b in np.unique(rem[active&(old==mask)]):
                ix=np.flatnonzero(active&(old==mask)&(rem==b));aa=allowed(int(mask),int(b),n)
                if not aa:active[ix]=False;continue
                if kind=="fixed":choice=np.full(len(ix),next(j for j in order if j in aa))
                elif kind=="random":choice=rng.choice(aa,len(ix))
                else:
                    q=model.predict(state_input(zs[mask,ix],ps[mask,ix],b,n));q[:,[j for j in range(4) if j not in aa]]=-np.inf
                    choice=q.argmax(1);stop=q[np.arange(len(ix)),choice]<=0;active[ix[stop]]=False;ix=ix[~stop];choice=choice[~stop]
                for j in aa:
                    jj=ix[choice==j];m[jj]|=1<<j;sp[jj]+=int(COSTS[j]);counts[ACTIONS[j]]+=len(jj)
    assert (sp<=budget).all() and (m<(1<<n)).all()
    return {**metrics(ps[m,np.arange(N)],y,sp),"actions":dict(counts)}

def experiment(x,y,idx,slices,n,seed,out,conditional=False,classifier_kind="mlp"):
    tr,po,va,te=idx;rng=np.random.default_rng(seed);enc=Encoder(x,slices,tr)
    nm=1<<n;B=int(COSTS[:n].sum());costmask=[sum(int(COSTS[j]) for j in range(n) if m&(1<<j)) for m in range(nm)]
    def masks(a,reps):
        zz=[]
        for _ in range(reps):
            s=rng.integers(0,2,(len(a),4),dtype=np.int8);s[:,n:]=0
            s=np.where((s==1)&(rng.random(s.shape)<.15),2,s)
            zz.append(enc.transform(x[a],s))
        return np.concatenate(zz),np.tile(y[a],reps)
    z,t=masks(tr,24);vz,vt=masks(va,12)
    w=(np.bincount(y[tr],minlength=len(CLASSES))+1)**(-.5)
    if classifier_kind=="boost":
        from astroscout.aea_boost import fit_boost
        classifier=fit_boost(z,t,vz,vt,w,seed,len(CLASSES))
    else:
        classifier=MLP(z.shape[1],len(CLASSES),48,seed).fit(z,t,classification=True,weights=w[t],epochs=80,batch=128,seed=seed,validation=(vz,vt,w[vt]),patience=10)
    raw=np.array([classifier.predict(enc.transform(x[va],status_for(m,len(va)))) for m in range(nm)])
    temp=min([.7,1.,1.3,1.8,2.2,3.,4.,5.],key=lambda t:balanced(loss(softmax(raw/t),y[va]).mean(0),y[va]))
    features=[];targets=[];myop=[];ent=[];state_arrays=[];loss_arrays=[]
    for rate in (0.,.25):
        fail=rng.random((len(po),4))<rate
        ps,zs=all_states(classifier,enc,x[po],fail,n,temp);ls=loss(ps,y[po]);q=qtargets(ls,B,n)
        state_arrays.append(np.concatenate([zs,ps,entropy(ps)[...,None]],axis=-1))
        loss_arrays.append(ls)
        for m in range(nm):
            for b in range(1,B-costmask[m]+1):
                aa=allowed(m,b,n)
                if not aa:continue
                features.append(state_input(zs[m],ps[m],b,n));targets.append(q[b,m])
                one=np.full((len(po),4),np.nan,np.float32);e=one.copy()
                for j in aa:
                    k=m|(1<<j);one[:,j]=ls[m]-ls[k]-.025*COSTS[j];e[:,j]=entropy(ps[m])-entropy(ps[k])-.025*COSTS[j]
                myop.append(one);ent.append(e)
    f=np.concatenate(features);policies={}
    for k,t in [("aea",targets),("myopic",myop),("entropy",ent)]:
        policies[k]=MLP(f.shape[1],4,32,seed+len(policies)+1).fit(f,np.concatenate(t),epochs=20,batch=256,seed=seed+1)
    conditional_states=0
    if conditional:
        policies["conditional"],conditional_states=train_conditional(state_arrays,loss_arrays,COSTS[:n],seed+400)
    zero=np.zeros((len(va),4),bool)
    pv,zv=all_states(classifier,enc,x[va],zero,n,temp);budgets=list(range(1,B+1))
    orders={b:min(itertools.permutations(range(n)),key=lambda o:rollout(pv,zv,y[va],b,n,"fixed",order=o)["balanced_logloss"]) for b in budgets}
    static={b:min([m for m in range(nm) if costmask[m]<=b],key=lambda m:balanced(-np.log(np.maximum(pv[m,np.arange(len(va)),y[va]],1e-8)),y[va])) for b in budgets}
    result={"classifier_kind":classifier_kind,"actions":list(ACTIONS[:n]),"max_budget":B,"temp":temp,"validation_history":classifier.validation_history,"policy_states":len(f),"conditional_states":conditional_states,"runs":{}}
    for rate in (0.,.25):
        fail=np.random.default_rng(seed+101).random((len(te),4))<rate
        ps,zs=all_states(classifier,enc,x[te],fail,n,temp)
        run={"initial":metrics(ps[0],y[te],np.zeros(len(te))),"full":metrics(ps[-1],y[te],np.full(len(te),B)),"budgets":{}}
        for b in budgets:
            rr={k:rollout(ps,zs,y[te],b,n,"learned",model=model) for k,model in policies.items()}
            rr["fixed"]=rollout(ps,zs,y[te],b,n,"fixed",order=orders[b]);rr["random"]=rollout(ps,zs,y[te],b,n,"random",seed=seed+9)
            mask=static[b]
            rr["static_subset"]={**metrics(ps[mask],y[te],np.full(len(te),costmask[mask])),"actions":{ACTIONS[j]:len(te) for j in range(n) if mask&(1<<j)}}
            run["budgets"][str(b)]=rr
        result["runs"][str(rate)]=run
    if classifier_kind=="boost":classifier.save(out.with_suffix(".classifier.json"))
    np.savez_compressed(out,mean=enc.mean,scale=enc.scale,slices=slices,temp=np.array(temp),classes=np.array(CLASSES),actions=np.array(ACTIONS[:n]),
        **{f"{k}_{j}":v for k,m in {"classifier":classifier,**policies}.items() if k!="conditional" and hasattr(m,"params") for j,v in enumerate(m.params)},
        **({f"conditional_b{b}_{j}":v for b,m in policies["conditional"].models.items() for j,v in enumerate(m.params)} if conditional else {}))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,default=Path("datasets/aea/ztf_bts_pilot/groups.npz"));p.add_argument("--out",type=Path,default=Path("outputs/aea/phase2"));p.add_argument("--conditional",action="store_true");p.add_argument("--classifier",choices=["mlp","boost"],default="mlp");a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);d=np.load(a.data);x=d["x"];y=d["y"];years=d["years"];ids=d["ids"]
    results=[]
    for seed in (20261128,20261129,20261130):
        idx=splits(y,years,seed)
        assert len(np.unique(np.concatenate(idx)))==len(y)
        assert all(len(np.unique(y[i]))==len(CLASSES) for i in idx)
        res={"seed":seed,"splits":dict(zip(("classifier","policy","validation","test"),map(len,idx))),"test_classes":dict(Counter(CLASSES[i] for i in y[idx[-1]])),"modes":{}}
        for name,n in [("day3",3),("day30",4)]:
            # In day3, drop the entire future feature block even from training statistics.
            sl=d["slices"][:n+1];xx=x[:,:sl[-1,1]]
            res["modes"][name]=experiment(xx,y,idx,sl,n,seed,a.out/f"model-{name}-{seed}.npz",conditional=a.conditional,classifier_kind=a.classifier)
            for rate,run in res["modes"][name]["runs"].items():
                print(seed,name,rate,"initial",round(run["initial"]["macro_f1"],3),"full",round(run["full"]["macro_f1"],3),"budget3",[(k,round(v["macro_f1"],3),round(v["mean_cost"],2)) for k,v in run["budgets"]["3"].items()],flush=True)
        np.savez_compressed(a.out/f"splits-{seed}.npz",**dict(zip(("classifier","policy","validation","test"),(ids[i] for i in idx))))
        results.append(res)
    (a.out/"metrics.json").write_text(json.dumps({"simulation":False,"dataset_sha256":hashlib.sha256(a.data.read_bytes()).hexdigest(),"scope":"BTS selected objects; strict chronological test 2024, validation 2023, training 2020-22; same test objects across seeds; simulated evidence costs and independent failure injection","classifier":a.classifier,"classes":CLASSES,"runs":results},indent=2))
    print("COMPLETE",results[0]["splits"],results[0]["test_classes"],flush=True)
if __name__=="__main__":main()
