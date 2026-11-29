"""Freeze on development seeds; evaluate separate paired cost resamples."""
import argparse,hashlib,json,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,numpy as np
from scripts.replay_trace import load,replay
from scripts.replay_ato import replay_ato
ROOT=Path('../results');OUT=ROOT/'ato';OUT.mkdir(exist_ok=True)
MODES={'apes_fixed':('apes','fixed'),'apes_routing':('apes','routing'),'apes_ato':('apes','ato'),'maxweight_ato':('maxweight','ato')}
FILES=['astroscout/ato.py','scripts/replay_ato.py','scripts/ato_experiments.py','astroscout/apes.py','scripts/replay_trace.py','scripts/benchmark_apes.py']
DATA=None
def work(task):
 global DATA
 seed,B,profile,endpoint=task
 if DATA is None:DATA=load(ROOT/'trace_rest')
 rows=[];leads=[]
 for name,(policy,mode) in MODES.items():
  kw=dict(endpoint=endpoint,availability=None if profile=='measured' else float(profile),collect_records=False)
  args=(DATA,policy,seed,'recent',B,15*B,6*B)
  r,l,_=replay(*args,**kw) if mode=='fixed' else replay_ato(*args,**kw,mode=mode)
  tag=dict(B=B,profile=profile,endpoint=endpoint,policy=name)
  rows.append({**r,**tag});leads.extend({**x,**tag} for x in l)
 return rows,leads
def aggregate(d):
 keys=['B','profile','endpoint'];metrics=[m for m in d.columns if m not in keys+['policy','seed'] and not d[m].isna().any()]
 s=d.groupby(keys+['policy'],sort=True).mean(numeric_only=True).drop(columns='seed').reset_index();s.to_csv(OUT/'summary.csv',index=False)
 idx=np.random.default_rng(7001).integers(0,30,(2000,30));ci=[]
 for key,g in d.groupby(keys,sort=True):
  for b,p in itertools.combinations(MODES,2):
   a=g[g.policy==p].set_index('seed').sort_index();z=g[g.policy==b].set_index('seed').sort_index();assert a.index.equals(z.index)
   for m in metrics:
    v=(a[m].to_numpy()-z[m].to_numpy()).astype(float);q=np.quantile(v[idx].mean(axis=1),[.025,.975]);ci.append(dict(zip(keys,key),policy=p,baseline=b,metric=m,delta=v.mean(),ci_low=q[0],ci_high=q[1],resamples=2000))
 pd.DataFrame(ci).to_csv(OUT/'paired_ci.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['development','holdout']);a=p.parse_args()
 hashes={x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in FILES}
 profiles=[('measured','context'),('measured','strict'),('0.70','strict'),('0.85','strict'),('0.95','strict')]
 if a.phase=='holdout':assert json.loads((OUT/'freeze.json').read_text())['hashes']==hashes
 seeds=range(100,130) if a.phase=='development' else range(200,230)
 tasks=[(s,B,p,e) for s in seeds for B in [1,2,4,8] for p,e in profiles];rows=[];leads=[]
 with ProcessPoolExecutor(max_workers=6) as ex:
  for i,(rr,ll) in enumerate(ex.map(work,tasks,chunksize=4)):
   rows.extend(rr);leads.extend(ll)
   if i%100==0:print(a.phase,i,len(tasks),flush=True)
 d=pd.DataFrame(rows)
 if a.phase=='development':
  d.to_csv(OUT/'development.csv',index=False)
  (OUT/'freeze.json').write_text(json.dumps({'hashes':hashes,'dev':[100,129],'eval':[200,229],'selection':'fixed gamma=0.9, latency prior=1s, K=12, epsilon=.01; all variants evaluated without selecting on holdout','profiles':profiles},indent=2))
  print(d[(d.B==1)&(d.profile=='measured')&(d.endpoint=='context')].groupby('policy').multinight_coverage_6h.mean(),flush=True)
 else:
  d.to_csv(OUT/'raw.csv',index=False);pd.DataFrame(leads).to_csv(OUT/'signed_leads.csv.gz',index=False,compression='gzip');aggregate(d)
 print('COMPLETE',len(d),flush=True)
