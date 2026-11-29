"""Replay timestamped ZTF detections with empirical sampled tool availability/costs.
No future TNS label, observation or sampled tool outcome enters selection.
This is a retrospective cohort replay, not actual retrospective provider answers
or scientific confirmation of a transient. A complete bundle is a service-level
proxy; real pre-report verification needs contemporaneous evidence.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,random,statistics
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from astroscout.apes import Target,select
from scripts.benchmark_apes import write_csv,HORIZONS

TOOLS=('TNS','Gaia','SIMBAD','NED','Pan-STARRS','SkyBoT')
OK={'match','no_match','nearby_objects','outside_nominal_coverage'}
POLICIES=('round_robin','event_only','event_backoff','wfq','maxweight','pes','apes')
def stamp(s):return datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()/3600

def load(root):
    manifest=json.loads((root/'manifest.json').read_text());lo,hi=stamp(manifest['start']),stamp(manifest['end'])
    for f,h in manifest.get('files',{}).items():
        if hashlib.sha256((root/f).read_bytes()).hexdigest()!=h:raise ValueError('manifest checksum mismatch: '+f)
    labels={r['oid']:r for r in json.loads((root/'labels.json').read_text())}
    obs={}; dropped=0
    with (root/'observations.csv').open() as f:
        for r in csv.DictReader(f):
            try:
                oid=r['oid'];c=r['candid'];t=(float(r['mjd'])-40587)*24
                if not c.isdecimal() or not lo<=t<hi:raise ValueError()
                if str(r['isdiffpos']).lower() not in {'1','t','true'} or float(r['rb'])<.65 or float(r['drb'])<.9 or not 0<float(r['sigmapsf'])<=.22:raise ValueError()
                mag=float(r['magpsf']);dec=float(r['dec']);ra=float(r['ra'])
                if not all(map(math.isfinite,(mag,ra,dec))):raise ValueError()
                event=(t,oid,c,mag,dec,ra)
                key=(oid,c)
                if key in obs and obs[key]!=event:raise RuntimeError('conflicting source identity')
                obs[key]=event
            except (ValueError,KeyError,TypeError):dropped+=1
    observations=sorted(obs.values()); ids={e[1] for e in observations}
    probes=json.loads((root/'provider-probes.json').read_text()); profile=defaultdict(list)
    for r in probes:
        if r['provider'] in (*TOOLS,'Gaia_VizieR','SIMBAD_mirror') and math.isfinite(float(r['seconds'])) and float(r['seconds'])>=0:profile[r['provider']].append(r)
    if any(not profile[p] for p in TOOLS):raise ValueError('missing empirical samples; cannot impute provider availability')
    fits=json.loads((root/'fits-cost.json').read_text()) if (root/'fits-cost.json').exists() else []
    manifest={**manifest,'fits_kernel_cost_samples':[r for r in fits if r.get('state')=='completed']}
    return lo,hi,observations,{k:v for k,v in labels.items() if k in ids},profile,dropped,manifest

def probe_sample(profile,tool,seed,tick,oid,block):
    # Block-resample measured trial index across providers; per-object hash
    # preserves common random numbers without exposing future results.
    rows=profile[tool]; ids=sorted({r['probe'] for r in rows});
    key=f'{seed}:{tick//block}'
    j=int(hashlib.sha256(key.encode()).hexdigest()[:16],16)%len(ids)
    eligible=[r for r in rows if r['probe']==ids[j]]
    r=eligible[int(hashlib.sha256(f'{seed}:{tick}:{oid}:{tool}'.encode()).hexdigest()[:16],16)%len(eligible)]
    return float(r['seconds']),r['state'] in OK and r.get('error') is None,r

def replay(data,policy,seed,variant,B,wall,call_budget,cadence=2,block=4,endpoint='strict',availability=None,collect_records=True):
    start,end,obs,labels,profile,_,_=data; xs={}; events=[]; pending=defaultdict(list); nights=defaultdict(set); first_eligible={}; completions={}; attempts=failures=wasted=partial=0; pth=0.; starved=set(); i=0; records=[]; first_seen={}
    nrounds=math.ceil((end-start)/cadence)
    for k in range(nrounds):
        t=start+k*cadence
        while i<len(obs) and obs[i][0]<=t:
            at,oid,c,mag,dec,ra=obs[i];i+=1
            x=xs.setdefault(oid,Target(oid,first=at));first_seen.setdefault(oid,at)
            # Only causal brightness, not retrospective class/host information.
            x.priority=max(.1,min(5,(22-mag)/2));x.version+=1;x.pending.append(at);x.dec=dec
            nights[oid].add(math.floor(at/24+.5))
            ev=[at,None,oid,c,len(nights[oid])>=2];events.append(ev);pending[oid].append(ev)
            if len(nights[oid])>=2:first_eligible.setdefault(oid,at)
        if not xs:continue
        order=select(list(xs.values()),t,min(B,call_budget),policy=policy,cadence=cadence,variant=variant)
        used=0.;calls=0
        for x in order:
            if calls>=call_budget or used>=wall:break
            had_pending=bool(x.pending); success=True; actual=[]; num=0; outcomes={}
            # Charge measured local kernel time for optional cutout operations.
            # The archived alert trace does not include actual per-object FITS.
            for method in ('psf','zogy'):
                pool=[r for r in data[-1].get('fits_kernel_cost_samples',[]) if r.get('method')==method]
                if pool:
                    j=int(hashlib.sha256(f'{seed}:{k}:{x.oid}:{method}'.encode()).hexdigest()[:16],16)%len(pool)
                    cost=float(pool[j]['seconds']);used+=min(cost,max(0,wall-used));actual.append({'provider':'local_'+method,'seconds':cost,'ok':used<wall,'probe':pool[j]['repeat']})
            for tool in TOOLS:
                if tool=='Pan-STARRS' and x.dec<-30:
                    outcomes[tool]=True;continue
                candidates=[tool]+({'Gaia':['Gaia_VizieR'],'SIMBAD':['SIMBAD_mirror']}.get(tool,[]))
                ok=False
                for route in candidates:
                    if route not in profile:continue
                    if calls>=call_budget or used>=wall:
                        partial+=1;break
                    dur,ok,row=probe_sample(profile,route,seed,k,x.oid,block)
                    if availability is not None and route in ('TNS','Gaia'):
                        # Counterfactual: persistent block state, measured duration retained.
                        u=int(hashlib.sha256(f'counterfactual:{seed}:{k//block}:{route}'.encode()).hexdigest()[:16],16)/2**64
                        ok=u<availability
                    allowed=wall-used;realized=min(dur,allowed);used+=realized;calls+=1;attempts+=1;num+=1
                    if dur>allowed:ok=False
                    if not ok:failures+=1
                    if not had_pending or not ok:wasted+=1
                    actual.append({'provider':route,'seconds':realized,'ok':ok,'probe':row['probe'],'budget_timeout':dur>allowed})
                    if ok:break
                outcomes[tool]=ok
            required=TOOLS if endpoint=='strict' else ('SIMBAD','NED','Pan-STARRS')
            success=all(outcomes.get(tool,False) for tool in required)
            completed=t+used/3600
            if num==0:continue
            if policy=='wfq':x.virtual_finish+=1/(1+max(0,x.priority/(1+abs(x.priority))))
            x.attempt(completed,success,policy!='event_only')
            if success:
                for ev in pending[x.oid]:ev[1]=completed
                pending[x.oid].clear();x.pending.clear()
                if x.oid in first_eligible:completions.setdefault(x.oid,completed)
            if collect_records: records.append({'seed':seed,'policy':policy,'round':k,'oid':x.oid,'version':x.version,'attempt_utc_hours':t,'completion_utc_hours':completed,'endpoint':endpoint,'bundle_complete':success,'tool_group_outcomes':outcomes,'had_pending':had_pending,'calls':actual})
        pth+=sum(bool(x.pending) for x in xs.values())*cadence
        starved.update(x.oid for x in xs.values() if x.age(t)>48)
    last_tick=start+(nrounds-1)*cadence
    # Include all eligible observations through last scheduling tick; late events
    # not given a full horizon are excluded only from that horizon denominator.
    r={'policy':policy,'seed':seed,'objects':len(xs),'events':len(events),'calls':attempts,'failed_calls':failures,'wasted_calls':wasted,'incomplete_budget_bundles':partial,'pending_target_hours':pth,'starvation_rate':len(starved)/max(1,len(xs))}
    for h in HORIZONS:
        es=[e for e in events if e[0]+h<=last_tick];hits=sum(e[1] is not None and e[1]-e[0]<=h for e in es)
        r[f'coverage_{h}h']=hits/len(es) if es else float('nan');r[f'n_{h}h']=len(es)
        ms=[e for e in es if e[4]];r[f'multinight_coverage_{h}h']=sum(e[1] is not None and e[1]-e[0]<=h for e in ms)/len(ms) if ms else float('nan');r[f'multinight_n_{h}h']=len(ms)
    lead=[]
    for oid,label in sorted(labels.items()):
        report=stamp(label['report_utc']);complete=completions.get(oid);eligible=first_eligible.get(oid)
        lead.append({'policy':policy,'seed':seed,'oid':oid,'tns_name':label.get('name'),'report_utc':label['report_utc'],'first_eligible_utc_hours':eligible,'completion_utc_hours':complete,'signed_lead_hours':None if complete is None else report-complete,'completed':complete is not None,'opportunity_before_report':eligible is not None and eligible<report,'before_report':complete is not None and complete<report})
    r['matched_confirmed']=len(lead);r['before_report']=sum(x['before_report'] for x in lead);r['before_report_fraction']=r['before_report']/len(lead) if lead else float('nan');r['opportunities']=sum(x['opportunity_before_report'] for x in lead);r['completed_confirmed']=sum(x['completed'] for x in lead)
    return r,lead,records

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--freeze',type=Path,required=True);p.add_argument('--budget',type=int,default=8);p.add_argument('--wall-seconds',type=float,default=120);p.add_argument('--api-calls',type=int,default=48);p.add_argument('--seeds',type=int,default=30);p.add_argument('--endpoint',choices=['strict','context'],default='strict');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    data=load(a.data);variant=json.loads(a.freeze.read_text())['variant'];allr=[];alll=[]
    # 30 paired cost block-resamples; one astronomical cohort, not 30 independent skies.
    import gzip
    with gzip.open(a.out/'attempts.jsonl.gz','wt') as f:
        for seed in range(200,200+a.seeds):
            for policy in POLICIES:
                r,l,rec=replay(data,policy,seed,variant,a.budget,a.wall_seconds,a.api_calls,endpoint=a.endpoint);allr.append(r);alll.extend(l)
                for row in rec:f.write(json.dumps(row,separators=(',',':'))+'\n')
    write_csv(a.out/'replay_raw.csv',allr);write_csv(a.out/'signed_leads.csv',alll)
    summary=[];ci=[]; metrics=[k for k in allr[0] if k not in ('policy','seed')]
    for policy in POLICIES:
        rr=[r for r in allr if r['policy']==policy];summary.append({'policy':policy,**{m:statistics.mean(r[m] for r in rr) for m in metrics}})
        if policy!='apes':
            aa=[r for r in allr if r['policy']=='apes'];idx=np.random.default_rng(7001).integers(0,len(rr),(2000,len(rr)))
            for m in metrics:
                d=np.array([x[m]-y[m] for x,y in zip(aa,rr)]);q=np.quantile(d[idx].mean(axis=1),[.025,.975]);ci.append({'baseline':policy,'metric':m,'delta':d.mean(),'ci_low':q[0],'ci_high':q[1]})
    write_csv(a.out/'replay_summary.csv',summary);write_csv(a.out/'replay_ci.csv',ci)
    (a.out/'replay_manifest.json').write_text(json.dumps({'source_manifest':data[-1],'quality_rejected':data[-2],'quality_observations':len(data[2]),'quality_matched_labels':len(data[3]),'budget_targets':a.budget,'wall_seconds':a.wall_seconds,'api_calls':a.api_calls,'endpoint':a.endpoint,'required_groups':list(TOOLS if a.endpoint=='strict' else ('SIMBAD','NED','Pan-STARRS')),'probe_profile':'paired time-block resample of measured service availability/cost, not actual historical query outcomes','discovery_proxy':'completion of selected modeled service endpoint after >=2 observed nights, evaluated against external TNS report time; NOT actual scientific verification','seeds':a.seeds,'status':'cohort adequate' if len(data[3])>=30 else 'insufficient confirmed labels'},indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
