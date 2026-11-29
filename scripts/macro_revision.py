"""Additional controlled-policy comparisons, retaining the workload generator."""
from scripts.benchmark_apes import *
def select_revision(xs,t,B,policy,to=24,tr=12):
    if policy in POLICIES:return select(xs,t,B,tr,to,policy,2,'recent')
    ready=[x for x in xs if x.eligible(t,tr,policy!='pending_fifo')];fg=[x for x in ready if x.pending];bg=[x for x in ready if not x.pending]
    p=lambda x:x.priority/(1+abs(x.priority));oldest=lambda x:t-x.pending[0]
    if policy in ('pending_fifo','foreground_fifo'):key=lambda x:(-oldest(x),x.oid)
    elif policy=='total_count':key=lambda x:(-len(x.pending),-int(x.changed()),-oldest(x),-p(x),x.oid)
    elif policy=='priority_first':key=lambda x:(-p(x),-sum(t-a<=to for a in x.pending),-len(x.pending),-int(x.changed()),-oldest(x),x.oid)
    elif policy=='no_background':return select(fg,t,B,tr,to,'apes',2,'recent')
    else:raise ValueError(policy)
    return (sorted(fg,key=key)+sorted(bg,key=lambda x:(-x.age(t),-p(x),x.oid)))[:B]
def extended_workload(seed,scenario,steps):
    if steps==STEPS:return workload(seed,scenario)
    assert scenario=='overload';rng=random.Random(seed);n=48;p=[rng.uniform(.1,5) for _ in range(n)];a=[];f=[]
    for k in range(steps):
        aa=[];ff=[]
        for i in range(n):aa.append(rng.random()<.08);ff.append(rng.random()<.08)
        a.append(aa);f.append(ff)
    return p,a,f
def run_macro(seed,scenario,policy,steps=84,warmup=0):
    pri,arr,fail=extended_workload(seed,scenario,steps);xs=[Target(f'{i:03}',p) for i,p in enumerate(pri)]
    pending=defaultdict(list);events=[];starved=set();pth=0;chosen_count=failed=idle=0;tie_decisions=tie_changed=failed_pending=lost_foreground=0
    for k in range(steps):
        t=k*2
        for i,x in enumerate(xs):
            if arr[k][i]:x.version+=1;x.pending.append(t);e=[t,None];events.append(e);pending[x.oid].append(e)
        if k>=warmup:starved.update(x.oid for x in xs if x.age(t)>48)
        chosen=select_revision(xs,t,2,policy)
        if policy=='apes' and k>=warmup:
            fg=[x for x in xs if x.pending and x.eligible(t,12)];bg=[x for x in xs if not x.pending and x.eligible(t,12)]
            key=lambda x:(-sum(t-a<=24 for a in x.pending),-len(x.pending),-int(x.changed()),-(t-x.pending[0]),x.oid)
            alt=(sorted(fg,key=key)+sorted(bg,key=lambda x:(-int(x.age(t)>=24),-x.age(t),x.oid)))[:2]
            tie_decisions+=1;tie_changed+=set(x.oid for x in chosen)!=set(x.oid for x in alt)
        for x in chosen:
            i=int(x.oid);ok=not fail[k][i];had=bool(x.pending)
            if k>=warmup:chosen_count+=1;failed+=not ok;idle+=not had
            if policy=='wfq':
                ready=[y for y in xs if y.eligible(t,12)];v=min((y.virtual_finish for y in ready),default=0);x.virtual_finish=max(v,x.virtual_finish)+1/(1+x.priority/(1+abs(x.priority)))
            x.attempt(t,ok,policy not in ('event_only','pending_fifo'))
            if ok:
                for e in pending[x.oid]:e[1]=t
                pending[x.oid].clear();x.pending.clear()
            elif had and k>=warmup:failed_pending+=1;lost_foreground+=not x.changed()
        if k>=warmup:pth+=sum(bool(x.pending) for x in xs)*2
    end=(steps-1)*2;r=dict(queries=chosen_count,failed_calls=failed,idle_calls=idle,pending_target_hours=pth,pre_service_gap_rate=len(starved)/len(xs),tie_decisions=tie_decisions,tie_changed=tie_changed,failed_pending=failed_pending,lost_changed_flag=lost_foreground)
    for h in HORIZONS:
        es=[e for e in events if e[0]>=warmup*2 and e[0]+h<=end];hits=sum(e[1] is not None and e[1]-e[0]<=h for e in es);r[f'coverage_{h}h']=hits/len(es);r[f'n_{h}h']=len(es);r[f'rmst_{h}h']=statistics.mean(min(h,e[1]-e[0]) if e[1] is not None else h for e in es)
    return r
