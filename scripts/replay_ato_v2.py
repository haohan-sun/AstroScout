"""Corrected replay with version-scoped caching and controlled drift."""
from scripts.replay_trace import *
from astroscout.ato_v2 import AdaptiveRouter,CONTEXT

def uniform(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:16],16)/2**64

def replay_v2(data,policy,seed,variant,B,wall,call_budget,cadence=2,block=4,endpoint='strict',availability=None,collect_records=True,mode="ato",gamma=.9,probe_period=12,cached=False,drift=False):
    start,end,obs,labels,profile,_,_=data; xs={}; events=[]; pending=defaultdict(list); nights=defaultdict(set); first_eligible={}; completions={}; attempts=failures=wasted=partial=0; pth=0.; starved=set(); i=0; records=[]; first_seen={}
    if mode not in ('fixed','required','static','ts','routing','ato'):raise ValueError(mode)
    router=AdaptiveRouter(profile,mode,gamma,probe_period,seed);probes=early_stops=success_bundles=0;wall_total=0.
    cache={}; cache_hits=truncated=optional_calls=0; attempted_versions=set(); unresolved_versions=set(); unresolved_group_versions=set(); after_switch_calls=after_switch_usable=0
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
        last_x=None
        required=TOOLS if endpoint=='strict' else CONTEXT
        def invoke(route,x,had_pending,is_probe=False,optional=False):
            nonlocal used,calls,attempts,failures,wasted,probes,truncated,optional_calls,after_switch_calls,after_switch_usable
            dur,ok,row=probe_sample(profile,route,seed,k,x.oid,block)
            if availability is not None and route in ('TNS','Gaia'):
                u=int(hashlib.sha256(f'counterfactual:{seed}:{k//block}:{route}'.encode()).hexdigest()[:16],16)/2**64
                ok=u<availability
            if drift and route in ('SIMBAD','SIMBAD_mirror','Gaia','Gaia_VizieR'):
                primary=route in ('SIMBAD','Gaia');late=k>=nrounds//2
                p=.90 if primary==late else .15
                ok=uniform(f'drift:{seed}:{k//block}:{route}')<p
            allowed=wall-used;realized=min(dur,allowed);used+=realized;calls+=1;attempts+=1
            censored=dur>allowed
            if censored:ok=False;truncated+=1
            elif not ok:failures+=1
            if optional:optional_calls+=1
            if drift and k>=nrounds//2 and route in ('SIMBAD','SIMBAD_mirror','Gaia','Gaia_VizieR') and not censored:
                after_switch_calls+=1;after_switch_usable+=int(ok)
            if is_probe or not had_pending or not ok:wasted+=1
            if is_probe:probes+=1
            router.observe(route,ok,realized,k,censored=censored)
            return {'provider':route,'seconds':realized,'ok':ok,'probe':row['probe'],'budget_timeout':dur>allowed,'health_probe':is_probe}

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
            last_x=x
            groups=TOOLS if mode in ('routing','fixed') else required if mode=='required' else router.groups(required)
            version_key=(x.oid,x.version)
            if x.oid not in cache or cache[x.oid][0]!=x.version:cache[x.oid]=(x.version,set())
            stored=cache[x.oid][1]
            actual_failed_groups=[]
            for tool in groups:
                if tool=='Pan-STARRS' and x.dec<-30:
                    outcomes[tool]=True;continue
                if cached and had_pending and tool in stored:
                    outcomes[tool]=True;cache_hits+=1;continue
                ok=False; completed_failures=0; route_list=router.choose(tool)
                for route in route_list:
                    if calls>=call_budget or used>=wall:
                        partial+=1;break
                    item=invoke(route,x,had_pending,optional=tool not in required);num+=1;actual.append(item);ok=item['ok']
                    if ok:break
                    if not item['budget_timeout']:completed_failures+=1
                outcomes[tool]=ok
                if ok and cached and had_pending:stored.add(tool)
                if tool in required and not ok and route_list and completed_failures==len(route_list):actual_failed_groups.append(tool)
                if mode in ('ato','static','ts') and not ok:
                    early_stops+=1;break
            success=all(outcomes.get(tool,False) for tool in required)
            completed=t+used/3600
            if num==0:continue
            attempted_versions.add(version_key)
            if actual_failed_groups:
                unresolved_versions.add(version_key)
                unresolved_group_versions.update((*version_key,g) for g in actual_failed_groups)
            if policy=='wfq':x.virtual_finish+=1/(1+max(0,x.priority/(1+abs(x.priority))))
            x.attempt(completed,success,policy!='event_only')
            if success:
                success_bundles+=1
                for ev in pending[x.oid]:ev[1]=completed
                pending[x.oid].clear();x.pending.clear()
                if x.oid in first_eligible:completions.setdefault(x.oid,completed)
            if collect_records: records.append({'seed':seed,'policy':policy,'round':k,'oid':x.oid,'version':x.version,'attempt_utc_hours':t,'completion_utc_hours':completed,'endpoint':endpoint,'bundle_complete':success,'tool_group_outcomes':outcomes,'actual_failed_groups':actual_failed_groups,'had_pending':had_pending,'calls':actual})
        # Spare-budget probes update only route beliefs, never target evidence.
        if last_x is not None and calls<call_budget and used<wall:
            route=router.probe_route(TOOLS if mode=='routing' else required,k)
            if route is not None:
                item=invoke(route,last_x,False,True)
                if collect_records:records.append({'seed':seed,'policy':policy,'round':k,'oid':last_x.oid,'health_probe':True,'calls':[item]})
        assert calls<=call_budget and used<=wall+1e-9
        wall_total+=used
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
    r.update(health_probes=probes,early_stops=early_stops,successful_bundles=success_bundles,service_seconds=wall_total,budget_truncated_calls=truncated,optional_calls=optional_calls,cache_hits=cache_hits,attempted_versions=len(attempted_versions),unresolved_versions=len(unresolved_versions),unresolved_group_versions=len(unresolved_group_versions),safe_false_clearances=0,naive_false_clearances=len(unresolved_versions),naive_false_clearance_rate=len(unresolved_versions)/max(1,len(unresolved_versions)),naive_false_clearance_all_attempted=len(unresolved_versions)/max(1,len(attempted_versions)),after_switch_calls=after_switch_calls,after_switch_usable=after_switch_usable)
    r['matched_confirmed']=len(lead);r['before_report']=sum(x['before_report'] for x in lead);r['before_report_fraction']=r['before_report']/len(lead) if lead else float('nan');r['opportunities']=sum(x['opportunity_before_report'] for x in lead);r['completed_confirmed']=sum(x['completed'] for x in lead)
    return r,lead,records
