"""Predeclared development/evaluation configurations; paired bootstrap and Holm."""
from pathlib import Path
import argparse,hashlib,json,itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scripts.replay_trace import load
from scripts.replay_ato_v2 import replay_v2
from scripts.macro_revision import run_macro,SCENARIOS
from scipy.stats import ttest_1samp
ROOT=Path('../results');OUT=ROOT/'revision';OUT.mkdir(exist_ok=True)
FILES=['astroscout/ato.py','astroscout/ato_v2.py','astroscout/apes.py','scripts/replay_ato_v2.py','scripts/replay_trace.py','scripts/macro_revision.py','scripts/revision_experiments.py','scripts/benchmark_apes.py']
MODES={'fixed':('apes','fixed',.9,12,False),'routing':('apes','routing',.9,12,False),'req_only':('apes','required',.9,0,False),'static_pilot':('apes','static',.9,0,False),'ts':('apes','ts',.9,0,False),'ato':('apes','ato',.9,12,False),'ato_cached':('apes','ato',.9,12,True),'mw_ato':('maxweight','ato',.9,12,False),'no_discount':('apes','ato',1.,12,False),'no_probe':('apes','ato',.9,0,False)}
MAIN=tuple(MODES)[:8];DRIFT=('ato','no_discount','no_probe','static_pilot','ts');DATA=None

def work(task):
    global DATA
    if DATA is None:DATA=load(ROOT/'trace_rest')
    seed,B,C,W,profile,endpoint,experiment,names=task;rows=[];leads=[]
    for name in names:
        policy,mode,gamma,probe,cached=MODES[name]
        r,l,_=replay_v2(DATA,policy,seed,'recent',B,W,C,endpoint=endpoint,availability=None if profile=='measured' else float(profile),collect_records=False,mode=mode,gamma=gamma,probe_period=probe,cached=cached,drift=experiment=='drift')
        tag=dict(seed=seed,B=B,C=C,W=W,profile=profile,endpoint=endpoint,experiment=experiment,policy=name);rows.append({**r,**tag})
        if experiment=='main' and endpoint=='context' and B==8:leads.extend({**x,**tag} for x in l)
    return rows,leads

def configs(seeds,phase):
    for seed in seeds:
        for B in ((1,2) if phase=='dev' else (1,2,4,8)):
            for p,e in ([('measured','context'),('0.85','strict')] if phase=='dev' else [('measured','context'),('measured','strict'),('0.70','strict'),('0.85','strict'),('0.95','strict')]):
                yield(seed,B,B*6,B*15,p,e,'main',MAIN)
        if phase=='eval':
            for C,W in [(8,30),(18,30),(12,15),(12,60)]:
                for p,e in [('measured','context'),('0.85','strict')]:yield(seed,2,C,W,p,e,'independent',MAIN)
        for p,e in [('measured','context'),('0.85','strict')]:yield(seed,2,12,30,p,e,'drift',DRIFT)

def aggregate(df,keys,prefix,comparators):
    df.to_csv(OUT/f'{prefix}_raw.csv',index=False)
    means=df.groupby(keys+['policy'],sort=True).mean(numeric_only=True).drop(columns='seed').reset_index();means.to_csv(OUT/f'{prefix}_summary.csv',index=False)
    metrics=[m for m in df.select_dtypes('number').columns if m not in keys+['seed']]
    idx=np.random.default_rng(7001).integers(0,30,(2000,30));ci=[]
    for key,g in df.groupby(keys,sort=True):
        key=(key,) if len(keys)==1 else key
        for a,b in comparators:
            if a not in g.policy.values or b not in g.policy.values:continue
            aa=g[g.policy==a].set_index('seed').sort_index();bb=g[g.policy==b].set_index('seed').sort_index();assert aa.index.equals(bb.index) and len(aa)==30
            for m in metrics:
                d=(aa[m]-bb[m]).to_numpy(float)
                if not np.isfinite(d).all():continue
                lo,hi=np.quantile(d[idx].mean(axis=1),[.025,.975]);pv=1. if np.all(d==0) else 0. if np.ptp(d)<1e-14 else float(ttest_1samp(d,0).pvalue)
                ci.append(dict(zip(keys,key),policy=a,baseline=b,metric=m,delta=d.mean(),ci_low=lo,ci_high=hi,p_paired_t=pv,resamples=2000))
    out=pd.DataFrame(ci);out.to_csv(OUT/f'{prefix}_ci.csv',index=False);return means,out

def holm(rows):
    z=rows.copy().sort_values('p_paired_t');n=len(z);z['holm_p']=np.minimum(1,np.maximum.accumulate((n-np.arange(n))*z.p_paired_t.to_numpy()));z['holm_reject_05']=z.holm_p<.05;return z

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['dev','eval']);a=p.parse_args();seeds=range(100,130) if a.phase=='dev' else range(200,230)
    hashes={x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in FILES}
    if a.phase=='eval':assert json.loads((OUT/'freeze.json').read_text())['hashes']==hashes
    rows=[];leads=[];tasks=list(configs(seeds,a.phase))
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i,(r,l) in enumerate(ex.map(work,tasks,chunksize=2)):
            rows.extend(r);leads.extend(l)
            if i%100==0:print(a.phase,i,len(tasks),flush=True)
    d=pd.DataFrame(rows);macro=[]
    for s,seed,policy in itertools.product(SCENARIOS,seeds,('apes','event_only','event_backoff','pending_fifo','foreground_fifo','total_count','no_background','priority_first','maxweight','pes')):
        macro.append(dict(scenario=s,seed=seed,policy=policy,campaign='7d',**run_macro(seed,s,policy)))
    for seed,policy in itertools.product(seeds,('apes','maxweight','pes','foreground_fifo','total_count')):
        macro.append(dict(scenario='overload',seed=seed,policy=policy,campaign='21d_warmup7d',**run_macro(seed,'overload',policy,252,84)))
    m=pd.DataFrame(macro)
    if a.phase=='dev':
        d.to_csv(OUT/'development_replay.csv',index=False);m.to_csv(OUT/'development_macro.csv',index=False)
        (OUT/'freeze.json').write_text(json.dumps(dict(hashes=hashes,dev=[100,129],eval=[200,229],protocol='all predeclared settings retained; no holdout tuning',drift='SIMBAD and Gaia primary p=.15 then .90; alternate .90 then .15; independent 8h route blocks; measured latency retained',primary='B1/B2 contextual 6h and strict .85 12h: ato vs fixed, req_only, static_pilot, ts, mw_ato; cached vs ato strict; drift ato vs no_discount,no_probe,static_pilot,ts; macro overload apes vs maxweight and variants'),indent=2));print('DEV COMPLETE',len(d),len(m),flush=True)
    else:
        _,ci=aggregate(d,['experiment','B','C','W','profile','endpoint'],'replay',[(x,b) for x in ('ato','ato_cached','routing') for b in MODES if b!=x]);pd.DataFrame(leads).to_csv(OUT/'signed_leads.csv.gz',index=False,compression='gzip')
        _,mc=aggregate(m,['scenario','campaign'],'macro',[('apes',b) for b in m.policy.unique() if b!='apes']+[('pending_fifo','event_only'),('foreground_fifo','event_backoff')])
        primary=ci[(ci.experiment=='main')&(ci.B.isin([1,2]))&(((ci.profile=='measured')&(ci.endpoint=='context')&(ci.metric=='multinight_coverage_6h'))|((ci.profile=='0.85')&(ci.endpoint=='strict')&(ci.metric=='multinight_coverage_12h')))&(((ci.policy=='ato')&ci.baseline.isin(['fixed','req_only','static_pilot','ts','mw_ato']))|((ci.policy=='ato_cached')&(ci.baseline=='ato')&(ci.endpoint=='strict')))]
        drift=ci[(ci.experiment=='drift')&(ci.policy=='ato')&ci.baseline.isin(['no_discount','no_probe','static_pilot','ts'])&(((ci.endpoint=='context')&(ci.metric=='multinight_coverage_6h'))|((ci.endpoint=='strict')&(ci.metric=='multinight_coverage_12h')))]
        macro_primary=mc[(mc.scenario=='overload')&(mc.policy=='apes')&(mc.metric=='coverage_12h')&mc.baseline.isin(['maxweight','foreground_fifo','total_count','no_background','priority_first'])].assign(experiment='macro')
        holm(pd.concat([primary,drift,macro_primary],ignore_index=True)).to_csv(OUT/'primary_holm.csv',index=False);print('EVAL COMPLETE',len(d),len(m),flush=True)
