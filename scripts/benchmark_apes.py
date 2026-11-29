"""Paired controlled benchmark. Development is explicitly separate from holdout.
Full precision CSVs, deterministic bootstrap, censor-aware tails.
"""
import argparse,csv,json,random,statistics,hashlib,math,itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
from astroscout.apes import Target,select
SCENARIOS=('sparse','bursty','outage','overload')
POLICIES=('round_robin','event_only','event_backoff','wfq','maxweight','pes','apes')
STEPS=84; CADENCE=2; HORIZONS=(6,12,24)

def workload(seed,scenario,pfail=.08):
    # Preserve original generator call order, including outage short-circuit.
    rng=random.Random(seed); n=48 if scenario=='overload' else 24
    priority=[rng.uniform(.1,5) for _ in range(n)]; arrivals=[]; failures=[]
    for t in range(STEPS):
        a=[]; f=[]
        for i in range(n):
            p=.08 if scenario=='overload' else (.25 if (t//7+i//6)%5==0 else .015) if scenario=='bursty' else .035
            a.append(rng.random()<p)
            outage=scenario=='outage' and (16<=t<23 or 48<=t<55)
            f.append(outage or rng.random()<pfail)
        arrivals.append(a);failures.append(f)
    return priority,arrivals,failures

def simulate(trace,policy,B=2,tr=12,to=24,variant='count'):
    priority,arrivals,failures=trace;n=len(priority)
    xs=[Target(f'{i:03}',p) for i,p in enumerate(priority)]
    pending=[[] for _ in xs]; events=[]; attempted=failed=idle=pth=0; starved=set(); starved_rounds=0
    for k in range(STEPS):
        t=k*CADENCE
        for i,x in enumerate(xs):
            if arrivals[k][i]:
                x.version+=1; x.pending.append(t); ev=[t,None]; pending[i].append(ev);events.append(ev)
        chosen=select(xs,t,B,tr,to,policy,CADENCE,variant)
        for x in chosen:
            i=int(x.oid);attempted+=1;idle+=not x.pending;ok=not failures[k][i];failed+=not ok
            if policy=='wfq':
                ready=[y for y in xs if y.eligible(t,tr)]
                v=min((y.virtual_finish for y in ready),default=0)
                x.virtual_finish=max(v,x.virtual_finish)+1/(1+max(0,x.priority/(1+abs(x.priority))))
            x.attempt(t,ok,policy!='event_only')
            if ok:
                for ev in pending[i]:ev[1]=t
                pending[i].clear();x.pending.clear()
        pth+=sum(bool(x.pending) for x in xs)*CADENCE
        s=[x.oid for x in xs if x.age(t)>48];starved.update(s);starved_rounds+=len(s)
    end=(STEPS-1)*CADENCE
    r={'queries':attempted,'failed_calls':failed,'idle_calls':idle,'pending_target_hours':pth,'starvation_rate':len(starved)/n,'starved_target_round_fraction':starved_rounds/(n*STEPS)}
    for h in HORIZONS:
        es=[e for e in events if e[0]+h<=end]; vals=[min(h,e[1]-e[0]) if e[1] is not None else h for e in es]
        hit=sum(e[1] is not None and e[1]-e[0]<=h for e in es)
        r.update({f'n_{h}h':len(es),f'hits_{h}h':hit,f'coverage_{h}h':hit/len(es) if es else float('nan'),f'rmst_{h}h':statistics.mean(vals) if vals else float('nan')})
    # Tail quantiles with right-censoring: common 48h follow-up cohort, cap at 48h.
    es=[e for e in events if e[0]+48<=end]; vals=[min(48,e[1]-e[0]) if e[1] is not None else 48 for e in es];vals.sort()
    for q in (90,95):r[f'p{q}_restricted_48h']=vals[math.ceil(q/100*len(vals))-1] if vals else float('nan')
    r['tail_censored_fraction']=sum(e[1] is None or e[1]-e[0]>48 for e in es)/len(es) if es else float('nan')
    return r

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['development','holdout'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--freeze',type=Path);p.add_argument('--sensitivity',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.phase=='development':
        rows=[]
        for s,seed,v in itertools.product(SCENARIOS,range(100,130),('count','recent','age','event')):
            rows.append(dict(scenario=s,seed=seed,variant=v,**simulate(workload(seed,s),'apes',variant=v)))
        write_csv(a.out/'development.csv',rows)
        # Fixed selection: equal scenario and horizon weighting, no holdout access.
        scores={v:statistics.mean(r[f'coverage_{h}h'] for r in rows if r['variant']==v for h in HORIZONS) for v in ('count','recent','age','event')}
        winner=max(scores,key=lambda v:(scores[v],v)); freeze={'variant':winner,'development_scores':scores,'development_seeds':[100,129],'holdout_seeds':[200,229],'selection':'mean 6/12/24h coverage over equal scenario/seed weight','code_sha256':hashlib.sha256(Path('astroscout/apes.py').read_bytes()).hexdigest()};(a.out/'freeze.json').write_text(json.dumps(freeze,indent=2));print(freeze);return
    freeze=json.loads(a.freeze.read_text()); assert freeze['code_sha256']==hashlib.sha256(Path('astroscout/apes.py').read_bytes()).hexdigest()
    variant=freeze['variant']; rows=[]
    for s,seed in itertools.product(SCENARIOS,range(200,230)):
        trace=workload(seed,s)
        for policy in POLICIES:rows.append(dict(scenario=s,seed=seed,policy=policy,**simulate(trace,policy,variant=variant)))
    write_csv(a.out/'holdout_raw.csv',rows)
    metrics=list(rows[0])[3:]; aggregate=[];cis=[]
    for s in SCENARIOS:
        by={p:[r for r in rows if r['scenario']==s and r['policy']==p] for p in POLICIES}
        for p,rr in by.items():aggregate.append(dict(scenario=s,policy=p,**{k:statistics.mean(r[k] for r in rr) for k in metrics}))
        for p in POLICIES[:-1]:
            rng=np.random.default_rng(7001);idx=rng.integers(0,30,(2000,30))
            for m in metrics:
                delta=np.array([r[m]-b[m] for r,b in zip(by['apes'],by[p])]); boot=delta[idx].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975]);cis.append(dict(scenario=s,baseline=p,metric=m,delta=delta.mean(),ci_low=lo,ci_high=hi,resamples=2000))
    write_csv(a.out/'holdout_summary.csv',aggregate);write_csv(a.out/'paired_ci.csv',cis)
    if a.sensitivity:
        # 3x3 threshold grid and independent budget/failure sweeps. No tuning on holdout.
        configs=sorted(set([(2,tr,to,.08) for tr in (6,12,24) for to in (12,24,48)]+[(b,12,24,.08) for b in (1,2,4)]+[(2,12,24,p) for p in (.02,.08,.20)]))
        sens=[]
        for B,tr,to,pfail in configs:
            for s,seed in itertools.product(SCENARIOS,range(200,230)):
                trace=workload(seed,s,pfail)
                for p in ('apes','pes','event_backoff','maxweight'):
                    sens.append(dict(B=B,Tr=tr,To=to,pfail=pfail,scenario=s,seed=seed,policy=p,**simulate(trace,p,B,tr,to,variant)))
        write_csv(a.out/'sensitivity_raw.csv',sens); groups=defaultdict(list)
        keys=['B','Tr','To','pfail','scenario','policy']
        for r in sens:groups[tuple(r[k] for k in keys)].append(r)
        write_csv(a.out/'sensitivity_summary.csv',[dict(zip(keys,k),**{m:statistics.mean(r[m] for r in rr) for m in metrics}) for k,rr in groups.items()])
    for s in SCENARIOS:print(s,[(r['policy'],round(r['coverage_12h'],4),round(r['rmst_12h'],3)) for r in aggregate if r['scenario']==s],flush=True)
if __name__=='__main__':main()
