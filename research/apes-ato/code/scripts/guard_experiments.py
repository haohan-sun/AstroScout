"""Frozen guard comparison and paired cost/availability sweep. Run from code/."""
import itertools,hashlib,json,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scripts.benchmark_apes import workload,simulate,SCENARIOS,write_csv
from scripts.replay_trace import load,replay
ROOT=Path('../results'); OUT=ROOT/'extension'; OUT.mkdir(exist_ok=True)
POLICIES=('round_robin','event_only','event_backoff','wfq','maxweight','pes','apes','guard36','guard48','guard_proactive48','guard_proactive50','guard_proactive60')
REPLAY_POLICIES=POLICIES

def aggregate(rows,keys,prefix):
 d=pd.DataFrame(rows);d.to_csv(OUT/(prefix+'_raw.csv'),index=False)
 s=d.groupby(keys+['policy'],sort=True).mean(numeric_only=True).drop(columns='seed').reset_index();s.to_csv(OUT/(prefix+'_summary.csv'),index=False)
 ci=[]; metrics=[c for c in d.columns if c not in keys+['seed','policy']]
 for key,g in d.groupby(keys,sort=True):
  key=(key,) if len(keys)==1 else key
  idx=np.random.default_rng(7001).integers(0,30,(2000,30))
  for p in [x for x in g.policy.unique() if x=='apes' or x.startswith('guard')]:
   a=g[g.policy==p].set_index('seed').sort_index()
   for b in g.policy.unique():
    if b==p:continue
    z=g[g.policy==b].set_index('seed').sort_index();assert a.index.equals(z.index)
    for m in metrics:
     v=(a[m].to_numpy()-z[m].to_numpy()).astype(float);q=np.quantile(v[idx].mean(axis=1),[.025,.975]);ci.append(dict(zip(keys,key),policy=p,baseline=b,metric=m,delta=v.mean(),ci_low=q[0],ci_high=q[1],resamples=2000))
 pd.DataFrame(ci).to_csv(OUT/(prefix+'_ci.csv'),index=False)
DATA=None
def work(task):
 global DATA
 seed,B,profile,endpoint=task
 if DATA is None:DATA=load(ROOT/'trace_rest')
 rows=[];leads=[]
 for p in REPLAY_POLICIES:
  r,l,_=replay(DATA,p,seed,'recent',B,15*B,6*B,endpoint=endpoint,availability=None if profile=='measured' else float(profile),collect_records=False)
  tag=dict(B=B,profile=profile,endpoint=endpoint);rows.append({**tag,**r});leads.extend({**tag,**x} for x in l)
 return rows,leads
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['development','holdout','replay']);a=p.parse_args()
 files=[Path('astroscout/apes.py'),Path('scripts/guard_experiments.py'),Path('scripts/replay_trace.py'),Path('scripts/benchmark_apes.py')]
 hashes={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
 if a.phase=='development':
  rows=[dict(scenario=s,seed=i,policy=p,**simulate(workload(i,s),p,variant='recent')) for s,i,p in itertools.product(SCENARIOS,range(100,130),POLICIES)]
  write_csv(OUT/'guard_development.csv',rows)
  (OUT/'guard_freeze.json').write_text(json.dumps({'hashes':hashes,'dev':[100,129],'eval':[200,229],'policy_variants':POLICIES,'selection':'report all frozen variants; no held-out selection','availability':['measured',.70,.85,.95],'block_hours':8},indent=2))
  print('DEVELOPMENT FREEZE',hashes,flush=True)
 else:
  assert json.loads((OUT/'guard_freeze.json').read_text())['hashes']==hashes
  if a.phase=='holdout':
   rows=[dict(scenario=s,seed=i,policy=p,**simulate(workload(i,s),p,variant='recent')) for s,i,p in itertools.product(SCENARIOS,range(200,230),POLICIES)]
   aggregate(rows,['scenario'],'guard');print('HOLDOUT COMPLETE',len(rows),flush=True)
  else:
   tasks=list(itertools.product(range(200,230),[1,2,4,8],['measured'],['context','strict']))+list(itertools.product(range(200,230),[1,2,4,8],['0.70','0.85','0.95'],['strict']))
   rows=[];leads=[]
   with ProcessPoolExecutor(max_workers=5) as ex:
    for i,(rr,ll) in enumerate(ex.map(work,tasks,chunksize=2)):
     rows.extend(rr);leads.extend(ll)
     if i%20==0:print('REPLAY',i,len(tasks),flush=True)
   aggregate(rows,['B','profile','endpoint'],'replay');pd.DataFrame(leads).to_csv(OUT/'replay_signed_leads.csv.gz',index=False,compression='gzip');print('REPLAY COMPLETE',len(rows),flush=True)
