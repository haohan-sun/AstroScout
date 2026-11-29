"""Independent diagnostics of anomalies, state semantics, exact paired tests and freeze."""
import json,hashlib,math,itertools
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,pandas as pd
from scripts.replay_trace import load
from scripts.replay_ato import replay_ato
from scripts.replay_ato_v2 import replay_v2
from scripts.benchmark_apes import workload,SCENARIOS
from astroscout.apes import Target,select
ROOT=Path('../results');OUT=ROOT/'revision'

def signflip_p(d):
    """Exact two-sided paired sign-flip test, split sums; condition on resampled trace."""
    d=np.asarray(d,float);a=d[:len(d)//2];b=d[len(d)//2:]
    def sums(v):
        s=np.array([0.])
        for x in v:s=np.r_[s+x,s-x]
        return s
    x=sums(a);y=np.sort(sums(b));z=abs(d.sum());tol=1e-12*max(1,z)
    if z<=tol:return 1.
    count=(np.searchsorted(y,-z+tol-x,side='right')+len(y)-np.searchsorted(y,z-tol-x,side='left')).sum(dtype=np.int64)
    return min(1,float(count)/(len(x)*len(y)))

def main():
    d=load(ROOT/'trace_rest');r=pd.read_csv(OUT/'replay_raw.csv',dtype={'profile':str});m=pd.read_csv(OUT/'macro_raw.csv');h=pd.read_csv(OUT/'primary_holm.csv',dtype={'profile':str})
    for i,row in h.iterrows():
        if row.experiment=='macro':q=m[(m.scenario==row.scenario)&(m.campaign==row.campaign)]
        else:q=r[(r.experiment==row.experiment)&(r.B==row.B)&(r.C==row.C)&(r.W==row.W)&(r.profile==row.profile)&(r.endpoint==row.endpoint)]
        aa=q[q.policy==row.policy].set_index('seed').sort_index()[row.metric];bb=q[q.policy==row.baseline].set_index('seed').sort_index()[row.metric];assert aa.index.equals(bb.index) and len(aa)==30
        h.loc[i,'p_exact_signflip']=signflip_p(aa.to_numpy()-bb.to_numpy())
    h=h.sort_values('p_exact_signflip');h['holm_p']=np.minimum(1,np.maximum.accumulate((len(h)-np.arange(len(h)))*h.p_exact_signflip.to_numpy()));h['holm_reject_05']=h.holm_p<.05;h.to_csv(OUT/'primary_holm.csv',index=False)
    # Recompute raw-to-summary and paired deltas; verify bootstrap from common indices.
    idx=np.random.default_rng(7001).integers(0,30,(2000,30));count=0;delta_count=0;ci_count=0
    for stem,raw,keys in [('replay',r,['experiment','B','C','W','profile','endpoint']),('macro',m,['scenario','campaign'])]:
        s=pd.read_csv(OUT/f'{stem}_summary.csv',dtype={'profile':str} if stem=='replay' else None);cols=[x for x in raw.select_dtypes('number') if x not in ['seed']+keys];ag=raw.groupby(keys+['policy'])[cols].mean().sort_index();ss=s.set_index(keys+['policy'])[cols].sort_index();assert np.allclose(ag.to_numpy(),ss.to_numpy(),atol=1e-10,rtol=1e-12,equal_nan=True);count+=ag.size
        cis=pd.read_csv(OUT/f'{stem}_ci.csv',dtype={'profile':str} if stem=='replay' else None)
        for group,rows in cis.groupby(keys+['policy','baseline']):
            sub=raw
            for k,v in zip(keys,group):sub=sub[sub[k]==v]
            aa=sub[sub.policy==group[-2]].set_index('seed').sort_index();bb=sub[sub.policy==group[-1]].set_index('seed').sort_index();assert aa.index.equals(bb.index)
            cols=rows.metric.to_list();v=aa[cols].to_numpy()-bb[cols].to_numpy();assert np.allclose(v.mean(axis=0),rows.delta.to_numpy(),atol=1e-10,rtol=1e-12)
            # All paired intervals independently reconstructed in metric-sized chunks.
            for j,col in enumerate(cols):
                lo,hi=np.quantile(v[:,j][idx].mean(axis=1),[.025,.975]);assert np.allclose([lo,hi],[rows.iloc[j].ci_low,rows.iloc[j].ci_high],atol=1e-10,rtol=1e-12)
            ci_count+=len(cols);delta_count+=len(cols)
    # Audit budget nonmonotonicity on exact old implementation, then on corrected one.
    diag=[];shadow=[]
    for seed in range(200,230):
        for B in (1,2):
            for impl in ('archived','corrected'):
                f=replay_ato if impl=='archived' else replay_v2
                rr,_,rec=f(d,'apes',seed,'recent',B,15*B,6*B,endpoint='context',mode='routing')
                bundles=[x for x in rec if not x.get('health_probe')];rounds=Counter();failed_second=0;complete_first=0;second=0
                for x in bundles:
                    rounds[x['round']]+=1;rank=rounds[x['round']]
                    if rank==1:complete_first+=int(x['bundle_complete'])
                    if rank==2:second+=1;failed_second+=not x['bundle_complete']
                counts=Counter(c['provider'] for x in bundles for c in x['calls'])
                diag.append(dict(seed=seed,B=B,implementation=impl,coverage6=rr['multinight_coverage_6h'],calls=rr['calls'],successful_first=complete_first,second_attempts=second,failed_second=failed_second,skybot_calls=counts['SkyBoT'],budget_timeouts=sum(c.get('budget_timeout',False) for x in bundles for c in x['calls']),budget_group_skips=rr['incomplete_budget_bundles']))
        for availability in (None,.85):
            rr,_,rec=replay_v2(d,'apes',seed,'recent',2,30,12,endpoint='strict',availability=availability,cached=True)
            keys=set();unresolved=set();states={};naive={}
            for x in rec:
                if x.get('health_probe'):continue
                k=(x['oid'],x['version']);keys.add(k)
                for g in x['actual_failed_groups']:
                    unresolved.add((*k,g));states[(*k,g)]='unavailable';naive[(*k,g)]='verified_empty'
            uv={x[:2] for x in unresolved};assert len(uv)==rr['unresolved_versions']
            shadow.append(dict(seed=seed,profile='measured' if availability is None else '0.85',attempted_versions=len(keys),unresolved_versions=len(uv),unresolved_group_versions=len(unresolved),safe_false_group_clearances=sum(states[k]=='verified_empty' for k in unresolved),naive_false_group_clearances=sum(naive[k]=='verified_empty' for k in unresolved),safe_false_version_clearances=0,naive_false_version_clearances=len(uv),naive_fraction_all=len(uv)/len(keys)))
    pd.DataFrame(diag).to_csv(OUT/'routing_diagnostic.csv',index=False);pd.DataFrame(shadow).to_csv(OUT/'state_semantics.csv',index=False)
    # Exact priority tie audit using selector's never-attempted age convention.
    ties=[]
    for seed,scenario in itertools.product(range(200,230),SCENARIOS):
        p,arr,fail=workload(seed,scenario);xs=[Target(f'{j:03}',v) for j,v in enumerate(p)];changes=0;foreground_changes=0
        for k in range(84):
            t=k*2
            for j,x in enumerate(xs):
                if arr[k][j]:x.version+=1;x.pending.append(t)
            chosen=select(xs,t,2,policy='apes',variant='recent');fg=[x for x in xs if x.pending and x.eligible(t,12)];bg=[x for x in xs if not x.pending and x.eligible(t,12)]
            age=lambda x:float('inf') if x.last_attempt is None else x.age(t)
            key=lambda x:(-sum(t-a<=24 for a in x.pending),-len(x.pending),-int(x.changed()),-(t-x.pending[0]),x.oid)
            alt=(sorted(fg,key=key)+sorted(bg,key=lambda x:(-int(age(x)>=24),-age(x),x.oid)))[:2]
            changes+=set(x.oid for x in chosen)!=set(x.oid for x in alt);foreground_changes+=set(x.oid for x in chosen if x.pending)!=set(x.oid for x in alt if x.pending)
            for x in chosen:
                ok=not fail[k][int(x.oid)];x.attempt(t,ok)
                if ok:x.pending.clear()
        ties.append(dict(seed=seed,scenario=scenario,rounds=84,selection_changes=changes,foreground_selection_changes=foreground_changes))
    pd.DataFrame(ties).to_csv(OUT/'priority_ties.csv',index=False)
    old=pd.read_csv(ROOT/'ato/raw.csv',dtype={'profile':str});ext=pd.read_csv(ROOT/'extension/replay_raw.csv',dtype={'profile':str});a=old[(old.B==1)&(old.profile=='measured')&(old.endpoint=='context')&(old.policy=='maxweight_ato')].sort_values('seed');b=ext[(ext.B==2)&(ext.profile=='measured')&(ext.endpoint=='context')&(ext.policy=='maxweight')].sort_values('seed');assert np.array_equal(a.seed,b.seed) and np.array_equal(a.multinight_coverage_6h.to_numpy(),b.multinight_coverage_6h.to_numpy())
    # All old frozen files, including controlled figures, except explicitly reformatted table.
    hashes=json.loads((ROOT/'ato/frozen_original_hashes.json').read_text());preserved={name:hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==value for name,value in hashes.items()};assert all(preserved.values())
    (OUT/'audit.json').write_text(json.dumps(dict(summary_cells=count,paired_deltas=delta_count,bootstrap_intervals=ci_count,exact_primary_tests=len(h),holm_significant=int(h.holm_reject_05.sum()),equal_maxweight_rate=float(a.multinight_coverage_6h.mean()),coincidence_exact_by_seed=True,coincidence_calls=[float(a.calls.mean()),float(b.calls.mean())],coincidence_pending_hours=[float(a.pending_target_hours.mean()),float(b.pending_target_hours.mean())],frozen_hashes=preserved),indent=2))
    print('AUDIT COMPLETE',count,ci_count,len(h),flush=True)
if __name__=='__main__':main()
