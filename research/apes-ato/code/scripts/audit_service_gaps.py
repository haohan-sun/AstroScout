"""Secondary metric: check age before service as well as after; no policy tuning."""
from pathlib import Path
from itertools import product
import pandas as pd
from astroscout.apes import Target,select
from scripts.benchmark_apes import workload,SCENARIOS,STEPS,CADENCE
from scripts.guard_experiments import POLICIES,aggregate

def gaps(trace,policy):
 priority,arrivals,failures=trace;xs=[Target(f'{i:03}',p) for i,p in enumerate(priority)];pre=set();post=set()
 for k in range(STEPS):
  t=k*CADENCE
  for i,x in enumerate(xs):
   if arrivals[k][i]:x.version+=1;x.pending.append(t)
  pre.update(x.oid for x in xs if x.age(t)>48)
  for x in select(xs,t,2,12,24,policy,CADENCE,'recent'):
   if policy=='wfq':
    ready=[y for y in xs if y.eligible(t,12)];v=min((y.virtual_finish for y in ready),default=0);x.virtual_finish=max(v,x.virtual_finish)+1/(1+max(0,x.priority/(1+abs(x.priority))))
   ok=not failures[k][int(x.oid)];x.attempt(t,ok,policy!='event_only')
   if ok:x.pending.clear()
  post.update(x.oid for x in xs if x.age(t)>48)
 return dict(starvation_rate=len(post)/len(xs),pre_service_gap_rate=len(pre)/len(xs))
if __name__=='__main__':
 rows=[dict(scenario=s,seed=i,policy=p,**gaps(workload(i,s),p)) for s,i,p in product(SCENARIOS,range(200,230),POLICIES)]
 a=pd.DataFrame(rows);b=pd.read_csv('../results/extension/guard_raw.csv');z=a.merge(b[['scenario','seed','policy','starvation_rate']],on=['scenario','seed','policy'],suffixes=('_new','_old'));assert (abs(z.starvation_rate_new-z.starvation_rate_old)<1e-12).all()
 aggregate(rows,['scenario'],'gap_audit');print(a.groupby(['scenario','policy']).mean(numeric_only=True).loc['overload'].to_string())
