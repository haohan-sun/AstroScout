"""Train and evaluate AEA on object-disjoint evidence replay splits."""
import argparse,json,time,itertools,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from astroscout.aea import (ACTIONS,COSTS,CLASSES,ACQUIRED,FAILED,MLP,Encoder,softmax,entropy,
    status_for,eligible,counterfactual_targets,risk_decision)

N_MASK=1<<len(ACTIONS)
MAX_B=int(COSTS.sum())
MASK_COST=np.array([sum(int(COSTS[a]) for a in range(len(ACTIONS)) if m&(1<<a)) for m in range(N_MASK)])

def split_objects(y,seed):
    rng=np.random.default_rng(seed);out=[[],[],[],[]]
    for c in np.unique(y):
        idx=rng.permutation(np.flatnonzero(y==c));n=len(idx)
        bounds=[0,int(.55*n),int(.75*n),int(.85*n),n]
        for j in range(4):out[j].extend(idx[bounds[j]:bounds[j+1]])
    return [rng.permutation(np.asarray(a,dtype=int)) for a in out]

def make_status(rng,n,fail_rate):
    s=rng.integers(0,2,(n,len(ACTIONS)),dtype=np.int8)
    return np.where((s==ACQUIRED)&(rng.random(s.shape)<fail_rate),FAILED,s).astype(np.int8)

def predict_all(model,enc,x,fail,temp):
    ps=[];zs=[]
    for m in range(N_MASK):
        z=enc.transform(x,status_for(m,len(x),fail));zs.append(z)
        ps.append(softmax(model.predict(z)/temp))
    return np.asarray(ps),np.asarray(zs)

def losses(p,y):
    return -np.log(np.maximum(p[:,np.arange(len(y)),y],1e-7))

def balanced_mean(v,y):
    return float(np.mean([v[y==c].mean() for c in np.unique(y)]))

def metrics(p,y,spent,fail_count):
    pred=p.argmax(1);good=(pred==y)
    f1=[]
    for c in range(len(CLASSES)):
        tp=np.sum((pred==c)&(y==c));fp=np.sum((pred==c)&(y!=c));fn=np.sum((pred!=c)&(y==c))
        f1.append(float(2*tp/max(1,2*tp+fp+fn)))
    confident=p.max(1)>=.8
    return {"accuracy":float(good.mean()),"macro_f1":float(np.mean(f1)),
            "balanced_logloss":balanced_mean(-np.log(np.maximum(p[np.arange(len(y)),y],1e-7)),y),
            "mean_cost":float(spent.mean()),"mean_failed_queries":float(fail_count.mean()),
            "coverage_p80":float(confident.mean()),"error_p80":float((~good[confident]).mean()) if confident.any() else None,
            "per_class_f1":dict(zip(CLASSES,f1))}

def policy_input(z,p,b):
    return np.concatenate([z,p,entropy(p)[:,None],np.full((len(z),1),b/MAX_B,np.float32)],axis=1).astype(np.float32)

def rollout(ps,zs,y,fail,budget,kind,order=None,model=None,seed=42):
    n=len(y);m=np.zeros(n,dtype=int);spent=np.zeros(n,dtype=int);fc=np.zeros(n,dtype=int)
    rng=np.random.default_rng(seed);active=np.ones(n,dtype=bool);action_counts=Counter()
    for _ in range(len(ACTIONS)):
        # Snapshot states so each object gets at most one action per round.
        orig=m.copy();remain=budget-spent
        for mask in np.unique(orig[active]):
            for b in np.unique(remain[active&(orig==mask)]):
                ids=np.flatnonzero(active&(orig==mask)&(remain==b))
                allowed=eligible(int(mask),int(b))
                if not allowed:active[ids]=False;continue
                if kind=="fixed":
                    a=next(a for a in order if a in allowed);chosen=np.full(len(ids),a)
                elif kind=="random":
                    chosen=rng.choice(allowed,len(ids))
                else:
                    inp=policy_input(zs[mask,ids],ps[mask,ids],b)
                    q=model.predict(inp);q[:,[a for a in range(len(ACTIONS)) if a not in allowed]]=-np.inf
                    chosen=q.argmax(1)
                    stop=q[np.arange(len(ids)),chosen]<=0
                    active[ids[stop]]=False;ids=ids[~stop];chosen=chosen[~stop]
                for a in allowed:
                    ix=ids[chosen==a];m[ix]|=1<<a;spent[ix]+=int(COSTS[a]);fc[ix]+=fail[ix,a]
                    action_counts[ACTIONS[a]]+=len(ix)
    assert (spent<=budget).all()
    p=ps[m,np.arange(n)]
    return {**metrics(p,y,spent,fc),"actions":dict(action_counts)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,default=Path("datasets/aea/plasticc_groups.npz"))
    ap.add_argument("--output",type=Path,default=Path("outputs/aea/phase1"))
    ap.add_argument("--seed",type=int,default=20261128);ap.add_argument("--epochs",type=int,default=45)
    ap.add_argument("--policy-epochs",type=int,default=12);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);t0=time.perf_counter()
    data=np.load(a.data);x=data["x"].astype(np.float32);y=data["y"];ids=data["ids"];slices=data["slices"]
    tr,po,va,te=split_objects(y,a.seed);enc=Encoder(x,slices,tr);rng=np.random.default_rng(a.seed)
    weights=(np.bincount(y[tr],minlength=len(CLASSES))[y[tr]]+1)**(-.5)
    classifier=MLP(enc.transform(x[tr[:1]],status_for(0,1)).shape[1],len(CLASSES),96,a.seed)
    # Generate several masks per object. Include an explicit failed-action state.
    zz=[];yy=[];ww=[]
    for _ in range(12):
        z=enc.transform(x[tr],make_status(rng,len(tr),.15));zz.append(z);yy.append(y[tr]);ww.append(weights)
    zz=np.concatenate(zz);yy=np.concatenate(yy);ww=np.concatenate(ww)
    vz=np.concatenate([enc.transform(x[va],make_status(rng,len(va),.15)) for _ in range(6)])
    vy=np.tile(y[va],6)
    vw=(np.bincount(y[tr],minlength=len(CLASSES))[vy]+1)**(-.5)
    classifier.fit(zz,yy,classification=True,weights=ww,epochs=a.epochs,batch=512,seed=a.seed,
                   validation=(vz,vy,vw))
    del zz,yy,ww
    print("classifier trained",round(time.perf_counter()-t0,2),flush=True)
    # Temperature chosen on validation only, using class-balanced NLL across
    # both clean and failed acquisition states.
    raw=[]
    for rate in (0.,.25):
        vf=rng.random((len(va),len(ACTIONS)))<rate
        for mask in range(N_MASK):
            raw.append(classifier.predict(enc.transform(x[va],status_for(mask,len(va),vf))))
    raw=np.array(raw)
    temps=[.5,.7,.85,1.,1.15,1.3,1.5,1.8,2.2,2.6,3.,4.,5.]
    temp=min(temps,key=lambda t:balanced_mean(losses(softmax(raw/t),y[va]).mean(axis=0),y[va]))
    print("temperature",temp,flush=True)
    feats=[];targets=[];greedy=[];entropy_targets=[]
    # Policy training has no access to classifier training or test labels.
    for rate in (0.,.25):
        fail=rng.random((len(po),len(ACTIONS)))<rate
        ps,zs=predict_all(classifier,enc,x[po],fail,temp);ls=losses(ps,y[po])
        q=counterfactual_targets(ls,MAX_B)
        for m in range(N_MASK):
            for b in range(1,MAX_B-int(MASK_COST[m])+1):
                allowed=eligible(m,b)
                if not allowed:continue
                feats.append(policy_input(zs[m],ps[m],b));targets.append(q[b,m])
                one=np.full((len(po),len(ACTIONS)),np.nan,np.float32)
                for j in allowed:one[:,j]=ls[m]-ls[m|(1<<j)]-.025*COSTS[j]
                greedy.append(one)
                et=np.full((len(po),len(ACTIONS)),np.nan,np.float32)
                for j in allowed:
                    et[:,j]=entropy(ps[m])-entropy(ps[m|(1<<j)])-.025*COSTS[j]
                entropy_targets.append(et)
    xx=np.concatenate(feats);target=np.concatenate(targets);one=np.concatenate(greedy);ent=np.concatenate(entropy_targets)
    print("policy states",len(xx),flush=True)
    policy=MLP(xx.shape[1],len(ACTIONS),64,a.seed+1)
    policy.fit(xx,target,epochs=a.policy_epochs,batch=1024,seed=a.seed+1)
    myopic=MLP(xx.shape[1],len(ACTIONS),64,a.seed+2)
    myopic.fit(xx,one,epochs=a.policy_epochs,batch=1024,seed=a.seed+2)
    entropy_policy=MLP(xx.shape[1],len(ACTIONS),64,a.seed+3)
    entropy_policy.fit(xx,ent,epochs=a.policy_epochs,batch=1024,seed=a.seed+3)
    del xx,target,one,ent,feats,targets,greedy,entropy_targets
    print("policy trained",round(time.perf_counter()-t0,2),flush=True)
    # Tune a strong fixed acquisition order on validation, separately per budget.
    pv,zv=predict_all(classifier,enc,x[va],np.zeros((len(va),len(ACTIONS)),bool),temp)
    budgets=[1,2,3,4,5,8];orders={}
    for b in budgets:
        orders[b]=min(itertools.permutations(range(len(ACTIONS))),key=lambda o:rollout(pv,zv,y[va],np.zeros((len(va),len(ACTIONS)),bool),b,"fixed",order=o)["balanced_logloss"])
    report={"source_sha256":hashlib.sha256(a.data.read_bytes()).hexdigest(),"seed":a.seed,"simulation":True,"costs":dict(zip(ACTIONS,map(int,COSTS))),
            "split_counts":dict(zip(["classifier","policy","validation","test"],map(len,(tr,po,va,te)))),
            "test_classes":dict(Counter(CLASSES[i] for i in y[te])),"temperature":temp,"classifier_validation_history":classifier.validation_history,"budgets":budgets,"runs":{},
            "policy_target":"optimistic hindsight subset utility; learned on disjoint policy objects",
            "scope":"retrospective evidence availability through trigger+30d; cost units hypothetical, not measured network latency"}
    for rate in (0.,.25):
        fail=np.random.default_rng(a.seed+100).random((len(te),len(ACTIONS)))<rate
        ps,zs=predict_all(classifier,enc,x[te],fail,temp)
        run={"initial":metrics(ps[0],y[te],np.zeros(len(te)),np.zeros(len(te))),
             "full":metrics(ps[-1],y[te],np.full(len(te),MAX_B),fail.sum(1)),"budgets":{}}
        for b in budgets:
            rows={}
            for name,kind,kwargs in [("fixed_tuned","fixed",{"order":orders[b]}),("random","random",{}),("entropy","learned",{"model":entropy_policy}),("myopic","learned",{"model":myopic}),("aea_lookahead","learned",{"model":policy})]:
                rows[name]=rollout(ps,zs,y[te],fail,b,kind,seed=a.seed+200,**kwargs)
            run["budgets"][str(b)]=rows
            print("failure",rate,"budget",b,[(k,round(v["macro_f1"],3),round(v["balanced_logloss"],3),round(v["mean_cost"],2)) for k,v in rows.items()],flush=True)
        report["runs"][str(rate)]=run
    report["elapsed_seconds"]=time.perf_counter()-t0
    (a.output/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    np.savez_compressed(a.output/"models.npz",mean=enc.mean,scale=enc.scale,slices=slices,temperature=np.array(temp),
        **{f"{name}_{i}":p for name,model in [("classifier",classifier),("policy",policy),("myopic",myopic),("entropy_policy",entropy_policy)] for i,p in enumerate(model.params)})
    np.savez_compressed(a.output/"splits.npz",classifier=ids[tr],policy=ids[po],validation=ids[va],test=ids[te])
    print("COMPLETE",a.output,round(report["elapsed_seconds"],2),flush=True)
if __name__=="__main__":main()
