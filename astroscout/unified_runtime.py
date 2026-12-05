"""Opt-in persistent shadow dispatch on the Bot SQLite database.

All calls use the actual task adapter contract. No archive grades, reports,
number allocation, or outbox mutation. Costs are logical task tokens, not
HTTP request quotas. The existing runtime writer lock is required for
dispatch; SQLite reservations also enforce budget and receipt integrity.
"""
from contextlib import contextmanager
from datetime import datetime,timezone
import json,re,time
from . import review_agent as review
from . import candidate_review as policy
from .acquisition import TASKS,COSTS,BITS
from .scientific_acquisition import CertificatePlanner,evidence_state,SCENARIO_SCHEMA
from .portfolio_acquisition import Portfolio
from .shared_service import ServiceHealth

COST={"sync":1,**COSTS}
SCHEMA="""
CREATE TABLE IF NOT EXISTS unified_cycles(
  cycle INTEGER PRIMARY KEY, budget INTEGER NOT NULL CHECK(budget BETWEEN 3 AND 64),
  config TEXT NOT NULL, created REAL NOT NULL, model_digest TEXT);
CREATE TABLE IF NOT EXISTS unified_targets(
  alias TEXT PRIMARY KEY REFERENCES targets(alias), oid TEXT NOT NULL,
  survey TEXT NOT NULL, last_service REAL NOT NULL DEFAULT 0,
  last_science REAL NOT NULL DEFAULT 0, snapshot TEXT, results TEXT,
  version TEXT, sync_cycle INTEGER, claim TEXT);
CREATE TABLE IF NOT EXISTS unified_members(
  cycle INTEGER NOT NULL REFERENCES unified_cycles(cycle),
  alias TEXT NOT NULL REFERENCES unified_targets(alias),
  PRIMARY KEY(cycle,alias));
CREATE TABLE IF NOT EXISTS unified_requests(
  id INTEGER PRIMARY KEY AUTOINCREMENT, cycle INTEGER NOT NULL REFERENCES unified_cycles(cycle),
  alias TEXT NOT NULL REFERENCES unified_targets(alias), task TEXT NOT NULL,
  cost INTEGER NOT NULL CHECK(cost>0), version TEXT, row_digest TEXT NOT NULL, state TEXT NOT NULL
  CHECK(state IN ('reserved','complete','interrupted','stale')),
  created REAL NOT NULL, ended REAL, result TEXT, digest TEXT, health INTEGER,
  UNIQUE(cycle,alias,task));
CREATE INDEX IF NOT EXISTS unified_request_cycle ON unified_requests(cycle,state);
CREATE TABLE IF NOT EXISTS unified_aea_observations(
 request_id INTEGER PRIMARY KEY REFERENCES unified_requests(id),alias TEXT NOT NULL,survey TEXT NOT NULL,
 version TEXT NOT NULL,task TEXT NOT NULL,context TEXT NOT NULL,outcome TEXT NOT NULL,observed_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS unified_aea_cycles(
 cycle INTEGER PRIMARY KEY REFERENCES unified_cycles(cycle),model_digest TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS unified_aea_decisions(
 request_id INTEGER PRIMARY KEY REFERENCES unified_requests(id),payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS unified_repair_trials(
 alias TEXT NOT NULL,version TEXT NOT NULL,task TEXT NOT NULL,code TEXT NOT NULL,success INTEGER NOT NULL,cycle INTEGER NOT NULL,
 PRIMARY KEY(alias,version,task,code));
CREATE TABLE IF NOT EXISTS unified_partial_claims(
 alias TEXT NOT NULL,version TEXT NOT NULL,claim TEXT NOT NULL,verified INTEGER NOT NULL CHECK(verified IN (0,1)),
 checked REAL NOT NULL,digest TEXT NOT NULL,PRIMARY KEY(alias,version,claim));
CREATE TABLE IF NOT EXISTS unified_partial_claim_errors(
 alias TEXT NOT NULL,version TEXT NOT NULL,checked REAL NOT NULL,error TEXT NOT NULL,
 PRIMARY KEY(alias,version,checked));
"""
def dump(v):return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False)
def load(v,default):return json.loads(v) if v is not None else default
def utc(t):return datetime.fromtimestamp(t,timezone.utc)

class UnifiedRuntime:
    def __init__(self,store):
        self.store=store;self.db=store.db
        self.db.executescript(SCHEMA)
    @contextmanager
    def tx(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback();raise
    def open(self,cycle,budget,limit,at,*,policy_name="rolling",enrollment_policy="oldest"):
        if type(cycle) is not int or cycle<0 or type(budget) is not int or not 3<=budget<=64 or type(limit) is not int or not 1<=limit<=12:
            raise ValueError("invalid cycle bounds")
        if policy_name not in ("rolling","oldest","calibration") or enrollment_policy not in ("oldest","apes","calibration"):raise ValueError("invalid policy")
        # Reserve space for one synchronization and a cheapest science task
        # per enrolled target; a smaller budget creates a smaller pool.
        count=min(limit,budget//3)
        if policy_name=="calibration":
            if budget<sum(COST.values()) or limit!=1 or enrollment_policy!="calibration":raise ValueError("full-trace calibration requires one target and full task budget")
        cfg=dump({"limit":limit,"policy":policy_name,"schema":1,"costs":COST,**({"enrollment":enrollment_policy} if enrollment_policy!="oldest" else {})})
        with self.tx():
            last=self.db.execute("SELECT max(cycle) FROM unified_cycles").fetchone()[0]
            if last is not None and cycle<last:raise ValueError("past cycle")
            old=self.db.execute("SELECT budget,config FROM unified_cycles WHERE cycle=?",(cycle,)).fetchone()
            if old:
                if tuple(old)!=(budget,cfg):raise ValueError("cycle configuration changed")
                return
            self.db.execute("INSERT INTO unified_cycles(cycle,budget,config,created) VALUES (?,?,?,?)",(cycle,budget,cfg,at))
            # Shadow scheduling is independent of ordinary target grades.
            self.db.execute("""INSERT OR IGNORE INTO unified_targets(alias,oid,survey)
                SELECT alias,oid,lower(survey) FROM targets WHERE lower(survey) IN ('rubin','ztf')""")
            if enrollment_policy=="oldest":
                self.db.execute("""INSERT INTO unified_members
                SELECT ?,u.alias FROM unified_targets u JOIN targets t ON t.alias=u.alias
                WHERE u.oid=t.oid AND u.survey=lower(t.survey)
                ORDER BY u.last_service,u.last_science,u.alias LIMIT ?""",(cycle,count))
            elif enrollment_policy=="calibration":
                self.db.execute("""INSERT INTO unified_members SELECT ?,u.alias FROM unified_targets u
                    WHERE NOT EXISTS (SELECT 1 FROM scientific_cohorts c WHERE c.alias=u.alias)
                    ORDER BY u.last_service,u.alias LIMIT 1""",(cycle,))
            else:
                from .apes import Target,select
                entries=self.db.execute("""SELECT u.*,t.row_json FROM unified_targets u JOIN targets t ON t.alias=u.alias
                     WHERE u.oid=t.oid AND u.survey=lower(t.survey)""").fetchall()
                pool=[]
                for u in entries:
                    claim=load(u["claim"],{});results=load(u["results"],{})
                    last=u["last_service"]/3600 if u["last_service"] else None
                    # Pending observed evidence requests, not hypothetical future arrivals.
                    pending=[] if claim.get("terminal") else [at/3600 for k in TASKS if not review.complete(results.get(k,{})) or k in claim.get("blocked",[])]
                    first=(last if last is not None else at/3600)
                    if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='integration_candidates'").fetchone():
                        discovered=self.db.execute("SELECT first_seen FROM integration_candidates WHERE key=?",(u["survey"]+":"+u["oid"],)).fetchone()
                        if discovered:first=discovered[0]/3600
                    pool.append(Target(oid=u["alias"],first=first,last_attempt=last,last_success=last if u["version"] else None,
                                       attempted_version=0 if u["version"] else -1,version=0,pending=pending))
                # APES selects pending work; overdue targets retain a slot
                # so repeated provider failure cannot monopolize enrollment.
                selected=select(pool,at/3600,count,policy="guard_proactive48")
                self.db.executemany("INSERT INTO unified_members VALUES(?,?)",[(cycle,u.oid) for u in selected])
    def recover(self,at):
        # Caller holds the runtime writer lock. In-flight requests are charged
        # and NOT reissued in their original cycle after an ambiguous crash.
        with self.tx():
            return self.db.execute("UPDATE unified_requests SET state='interrupted',ended=? WHERE state='reserved'",(at,)).rowcount
    def members(self,cycle):
        return self.db.execute("""SELECT u.*,t.row_json FROM unified_members m
          JOIN unified_targets u ON u.alias=m.alias JOIN targets t ON t.alias=u.alias
          WHERE m.cycle=? AND t.oid=u.oid AND lower(t.survey)=u.survey
          ORDER BY u.last_science,u.last_service,u.alias""",(cycle,)).fetchall()
    def remaining(self,cycle):
        return self.db.execute("""SELECT budget-COALESCE((SELECT sum(cost) FROM unified_requests WHERE cycle=c.cycle),0)
          FROM unified_cycles c WHERE cycle=?""",(cycle,)).fetchone()[0]
    def reserve(self,cycle,alias,task,at,*,expected_version=None):
        if task not in COST:raise ValueError("invalid task")
        with self.tx():
            if self.db.execute("SELECT max(cycle) FROM unified_cycles").fetchone()[0]!=cycle:raise ValueError("inactive cycle")
            u=self.db.execute("""SELECT u.*,t.oid AS current_oid,t.survey AS current_survey,t.row_json FROM unified_members m
              JOIN unified_targets u ON u.alias=m.alias JOIN targets t ON t.alias=u.alias WHERE m.cycle=? AND u.alias=?""",(cycle,alias)).fetchone()
            if u is None or u["oid"]!=u["current_oid"] or u["survey"]!=u["current_survey"].lower():raise ValueError("target identity")
            if u["version"]!=expected_version:raise ValueError("stale plan")
            if task!="sync" and (u["sync_cycle"]!=cycle or not u["version"]):raise ValueError("sync required")
            if self.remaining(cycle)<COST[task]:return None
            if self.db.execute("SELECT 1 FROM unified_requests WHERE cycle=? AND alias=? AND task=?",(cycle,alias,task)).fetchone():return None
            if self.db.execute("SELECT 1 FROM unified_requests WHERE state='reserved'").fetchone():raise ValueError("request already in flight")
            cur=self.db.execute("""INSERT INTO unified_requests(cycle,alias,task,cost,version,row_digest,state,created)
              VALUES (?,?,?,?,?,?,'reserved',?)""",(cycle,alias,task,COST[task],expected_version,policy.digest(load(u["row_json"],{})),at))
            # Reserve before calling a provider. Interrupted attempts count as
            # service for fairness, and are charged conservatively.
            self.db.execute("UPDATE unified_targets SET last_service=?,last_science=CASE WHEN ?!='sync' THEN ? ELSE last_science END WHERE alias=?",(at,task,at,alias))
            if task=="sync":
                self.db.execute("UPDATE unified_targets SET sync_cycle=NULL,claim=NULL WHERE alias=?",(alias,))
            return cur.lastrowid
    def finish(self,rid,reply,at):
        reply=review.json_native(reply)
        if not isinstance(reply,dict) or not isinstance(reply.get("state"),str):raise ValueError("invalid reply")
        with self.tx():
            req=self.db.execute("SELECT * FROM unified_requests WHERE id=?",(rid,)).fetchone()
            if req is None:raise ValueError("unknown reservation")
            if req["state"]!="reserved":return False
            u=self.db.execute("""SELECT u.*,t.row_json,t.oid AS current_oid,t.survey AS current_survey FROM unified_targets u
              JOIN targets t ON t.alias=u.alias WHERE u.alias=?""",(req["alias"],)).fetchone()
            if u["version"]!=req["version"] or u["oid"]!=u["current_oid"] or u["survey"]!=u["current_survey"].lower() or policy.digest(load(u["row_json"],{}))!=req["row_digest"]:
                self.db.execute("UPDATE unified_requests SET state='stale',ended=?,result=?,digest=? WHERE id=?",(at,dump(reply),policy.digest(reply),rid))
                self.db.execute("UPDATE unified_targets SET sync_cycle=NULL,claim=NULL WHERE alias=?",(req["alias"],))
                return False
            row=load(u["row_json"],{});snap=load(u["snapshot"],{});results=load(u["results"],{})
            v=u["version"];sync=u["sync_cycle"];task=req["task"]
            before=None
            before_claim=load(u["claim"],{})
            if task!="sync" and v:
                from .evidence_graph import audit
                before,_=audit(row,snap,results,v,utc(at))
            if task=="sync":
                sync=None
                if reply["state"]=="complete":
                    new=reply.get("snapshot",{});nv=review.version(row,new)
                    if nv:
                        if nv!=v:results={}
                        v=nv;snap=new;sync=req["cycle"]
                    else:reply={"state":"unavailable","reason":"invalid_snapshot"}
            # Only task-level resolution is observed. Composite adapter
            # responses cannot identify which endpoint failed.
            status=reply["state"]
            health=1 if review.complete(reply) else 0 if status in ("unavailable","rate_limited","incomplete") else None
            item=dict(reply,version=v,checked_utc=utc(at).isoformat())
            results[task]=item
            claim=None
            if sync==req["cycle"] and v:
                claim=evidence_state(row,snap,results,v,utc(at))
                claim=dict(claim,report_allowed=False)
                if task in TASKS and v==req["version"]:
                    from .live_aea import OUTCOMES,context
                    token=claim["tokens"].get(task)
                    if token in OUTCOMES[task] and status!="privacy_blocked":
                        prior=dict(context(before_claim.get("tokens",{})));prior.pop(task,None)
                        self.db.execute("INSERT OR IGNORE INTO unified_aea_observations VALUES(?,?,?,?,?,?,?,?)",
                            (rid,u["alias"],u["survey"],v,task,dump(prior),token,at))
                from .casa_cold_start import record_partial
                # Learning metadata must not roll back actual scientific
                # evidence if a new provider response has an unusual schema.
                self.db.execute("SAVEPOINT partial_claim_learning")
                try:
                    record_partial(self.db,row,snap,results,v,at)
                except Exception as exc:
                    self.db.execute("ROLLBACK TO partial_claim_learning")
                    self.db.execute("INSERT OR IGNORE INTO unified_partial_claim_errors VALUES(?,?,?,?)",
                                    (u["alias"],v,at,type(exc).__name__))
                finally:self.db.execute("RELEASE partial_claim_learning")
                if before is not None:
                    from .evidence_graph import audit
                    from .repair_memory import observations
                    after,_=audit(row,snap,results,v,utc(at))
                    for trial in observations(before,after):
                        self.db.execute("""INSERT OR IGNORE INTO unified_repair_trials VALUES(?,?,?,?,?,?)""",
                                        (u["alias"],v,trial["task"],trial["code"],trial["success"],req["cycle"]))
            self.db.execute("""UPDATE unified_targets SET snapshot=?,results=?,version=?,sync_cycle=?,claim=? WHERE alias=?""",
              (dump(snap),dump(results),v,sync,dump(claim) if claim is not None else None,req["alias"]))
            self.db.execute("UPDATE unified_requests SET state='complete',ended=?,result=?,digest=?,health=? WHERE id=?",
              (at,dump(item),policy.digest(item),health,rid))
            return True
    def health(self):
        # Bounded history, causal reconstruction. Request ID is the logical
        # clock. No invented endpoint-specific health or real-time recovery.
        h=ServiceHealth()
        rs=self.db.execute("""SELECT r.id,u.survey,r.task,r.health FROM unified_requests r
          JOIN unified_targets u ON u.alias=r.alias WHERE r.state='complete' AND r.health IS NOT NULL
          ORDER BY r.id DESC LIMIT 2048""").fetchall()
        for r in reversed(rs):h.observe((r["survey"],r["task"]),r["id"],bool(r["health"]),str(r["id"]))
        tick=self.db.execute("SELECT COALESCE(max(id),0)+1 FROM unified_requests").fetchone()[0]
        return h,tick
    def models(self,members,at):
        excluded=[u["alias"] for u in members]
        out={}
        if not excluded:return out
        qs=",".join("?" for _ in excluded)
        for survey in sorted({u["survey"] for u in members}):
            sql=f"""SELECT c.scenario,c.digest,c.trace_digest FROM scientific_cohorts c JOIN targets t ON t.alias=c.alias
             WHERE lower(t.survey)=? AND c.schema=? AND c.time<? AND c.alias NOT IN ({qs})
             AND NOT EXISTS (SELECT 1 FROM scientific_cohorts e WHERE e.alias=c.alias AND e.schema=c.schema
             AND (e.time<c.time OR (e.time=c.time AND e.version<c.version)))
             ORDER BY c.time DESC,c.alias,c.version LIMIT 512"""
            traces=[]
            for raw,d,trace in self.db.execute(sql,(survey,SCENARIO_SCHEMA,at,*excluded)):
                item=json.loads(raw)
                if policy.digest(item)!=d or not re.fullmatch(r"[0-9a-f]{64}",trace):raise ValueError("training digest")
                traces.append(item)
            from .casa_cold_start import fit
            cold=fit(self.db,survey,excluded,at)
            if len(traces)>=64:
                portfolio=Portfolio(CertificatePlanner(traces,price=.01))
                portfolio.cold_fallback=cold
                portfolio.training_digest=policy.digest({"full":traces,"fallback":cold.training_digest})
                out[survey]=portfolio
            else:out[survey]=cold
        return out
    def choose(self,cycle,at,models,policy_name,aea=None):
        b=self.remaining(cycle)
        members=self.members(cycle)
        attempted={(r["alias"],r["task"]) for r in self.db.execute("SELECT alias,task FROM unified_requests WHERE cycle=?",(cycle,))}
        # All selected targets synchronize before any dependent action.
        for u in members:
            if (u["alias"],"sync") not in attempted and b>=1:return u,"sync","mandatory_sync"
        if policy_name=="calibration":
            for u in members:
                if u["sync_cycle"]!=cycle or not u["version"]:continue
                for task in TASKS:
                    if (u["alias"],task) not in attempted and COST[task]<=b:return u,task,"calibration_full_trace"
            return None
        h,tick=self.health()
        self._aea_decision=None
        def refine(u,pending,model,st,task,quota):
            # Never displace an explicit conflict repair or a terminal gate.
            live=(aea or {}).get(u["survey"])
            if live is None or model is None or st is None:return task
            row=load(u["row_json"],{});snap=load(u["snapshot"],{});results=load(u["results"],{})
            ev=evidence_state(row,snap,results,u["version"],utc(at))
            if ev["terminal"] or ev["blocked"]:return task
            selected,info=live.select(ev["tokens"],pending,quota,model,st,task)
            self._aea_decision=info
            return selected
        choices=[]
        for u in members:
            if u["sync_cycle"]!=cycle or not u["version"]:continue
            alias=u["alias"];row=load(u["row_json"],{});snap=load(u["snapshot"],{});results=load(u["results"],{})
            a=evidence_state(row,snap,results,u["version"],utc(at))
            if a["terminal"]:continue
            blocked=set(a["blocked"])
            pending=[t for t in TASKS if (alias,t) not in attempted and COST[t]<=b and
                      (t in blocked or not review.complete(results.get(t,{}))) and results.get(t,{}).get("state") !="privacy_blocked"]
            if not pending:continue
            # Semantic task failures are not endpoint failures. Health is
            # used for tie breaking/fallback only; the CASA scenario already
            # models unavailable replies, so multiplying probabilities would
            # double-count failure.
            score=lambda t:(h.probability((u["survey"],t),tick)/COST[t],-TASKS.index(t))
            fallback=max(pending,key=score)
            # Prior minimal support families are used only when the exact
            # observation version matches and the original assessor is still
            # the authority. Unobserved repair probabilities stay neutral.
            if blocked:
                from .evidence_graph import audit
                from .repair_memory import plan as repair_plan
                graph,_=audit(row,snap,results,u["version"],utc(at))
                stats={(r[0],r[1]):(r[2],r[3]) for r in self.db.execute(
                  "SELECT task,code,count(*),sum(success) FROM unified_repair_trials WHERE cycle<? GROUP BY task,code",(cycle,))}
                ordered=repair_plan(pending,graph,stats)
                if ordered and ordered[0] in blocked:fallback=ordered[0]
                if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='integration_receipts'").fetchone():
                    from .support_families import restore_priority
                    previous=self.db.execute("SELECT payload FROM integration_receipts WHERE stage='alternative_supports' AND cycle<? ORDER BY cycle DESC LIMIT 8",(cycle,)).fetchall()
                    prior=next((x["support"]["claims"] for r in previous for x in json.loads(r[0]).get("objects",[]) if x.get("alias")==alias and x.get("version")==u["version"] and "support" in x),{})
                    families={k:v for k,v in prior.items() if not v.get("nonmonotone") and v.get("minimal_supports") and all(v["minimal_supports"])}
                    repairs=set(pending)&blocked
                    available={t for t in TASKS if t not in blocked and review.complete(results.get(t,{}))}
                    yields={}
                    for t in repairs:
                        counts=[stats.get((t,i["code"]),(0,0)) for i in graph.get("issues",[]) if i["task"]==t]
                        yields[t]=max(((k+1)/(n+2) if n>=3 else .5 for n,k in counts),default=.5)
                    if families and repairs:
                        utility=restore_priority(families,available,repairs,yields)
                        best=max(sorted(repairs),key=lambda t:utility[t]/COST[t])
                        if utility[best]>0:fallback=best
            model=models.get(u["survey"]);st=None
            if model is not None:
                observed={t:v for t,v in a["tokens"].items() if t not in pending and t not in blocked and review.complete(results.get(t,{})) and v!="unavailable"}
                if getattr(model,"mode",None)=="partial_prerequisite":
                    observed={t:"resolved" for t in TASKS if t not in pending and t not in blocked and review.complete(results.get(t,{}))}
                st=model.state(observed,pending,actual_utility=.125*len(a["findings"]))
                # Full empirical model can be out of support on new outcomes.
                # Replan explicitly with a neutral prerequisite prior rather
                # than drop the target or silently revert to cheap-first.
                if not st[0]:
                    from .casa_cold_start import ColdStart
                    model=getattr(model,"cold_fallback",None) or ColdStart({})
                    observed={t:"resolved" for t in TASKS if t not in pending and t not in blocked and review.complete(results.get(t,{}))}
                    st=model.state(observed,pending)
            choices.append((u,pending,fallback,model,st))
        if not choices:return None
        # Each feasible target gets one science attempt before allocating
        # additional attempts. The persistent oldest-science ordering also
        # rotates enrollment across cycles. This is attempt fairness, not a
        # bound on completion delay under arbitrary arrival rates/outages.
        unserved=[x for x in choices if not any(a==x[0]["alias"] and t!="sync" for a,t in attempted)]
        if unserved:
            u,pending,fallback,model,st=unserved[0]
            rest=sum(min(COST[t] for t in x[1]) for x in unserved[1:])
            cheapest=min(COST[t] for t in pending)
            quota=max(cheapest,b-rest)
            feasible=[t for t in pending if COST[t]<=quota]
            task=fallback if fallback in feasible else max(feasible,key=lambda t:(h.probability((u["survey"],t),tick)/COST[t],-TASKS.index(t)))
            if model is not None and st[0] and policy_name=="rolling":
                _,t=model.value(st,quota)
                if t in feasible:task=refine(u,feasible,model,st,t,quota)
            return u,task,"fair_first_attempt" if self._aea_decision is None else "fair_first_attempt_aea"
        if policy_name=="oldest":
            u,_,t,_,_=choices[0];return u,t,"oldest"
        # Multiple-choice knapsack with per-survey models. Missing/unsupported
        # models do not receive extrapolated scientific value.
        valid=[x for x in choices if x[3] is not None and x[4][0]]
        dp=[(0.,[]) for _ in range(b+1)]
        for u,pending,_,model,st in valid:
            baseline=model.value(st,0)[0]
            curve=[model.value(st,q) for q in range(b+1)]
            nxt=[]
            for total in range(b+1):
                candidates=[]
                for q in range(total+1):
                    v,t=curve[q]
                    if t is not None and t not in pending:continue
                    candidates.append((dp[total-q][0]+v-baseline,dp[total-q][1]+([(u,t,q,pending,model,st)] if t else [])))
                nxt.append(max(candidates,key=lambda z:z[0]))
            dp=nxt
        if dp[b][1]:
            u,t,q,pending,model,st=max(dp[b][1],key=lambda z:h.probability((z[0]["survey"],z[1]),tick)/COST[z[1]])
            t=refine(u,pending,model,st,t,q)
            reason="rolling_claim_quota" if not any(getattr(x[3],"mode",None)=="partial_prerequisite" for x in choices) else "rolling_prerequisite_quota"
            return u,t,reason if self._aea_decision is None else reason+"_aea"
        u,_,t,_,_=choices[0]
        return u,t,"fallback_pending"
    def run(self,cycle,budget,limit,adapter,*,at=None,wall_seconds=900,policy_name="rolling",models=None,enrollment_policy="oldest"):
        start=time.time() if at is None else at;deadline=time.monotonic()+wall_seconds
        self.open(cycle,budget,limit,start,policy_name=policy_name,enrollment_policy=enrollment_policy)
        interrupted=self.recover(start)
        durable=self.store.allocation_checkpoint
        if durable:durable()
        members=self.members(cycle)
        # Freeze training cutoff at cycle creation; candidate cohort excluded.
        created=self.db.execute("SELECT created FROM unified_cycles WHERE cycle=?",(cycle,)).fetchone()[0]
        injected=models is not None
        models=({} if policy_name=="calibration" else self.models(members,created)) if not injected else models
        # Explicit injected models exist only in controlled programmatic replay.
        model_digest=policy.digest({"controlled_injection":injected,"models":{k:getattr(v,"training_digest","controlled") for k,v in models.items()}})
        with self.tx():
            old=self.db.execute("SELECT model_digest FROM unified_cycles WHERE cycle=?",(cycle,)).fetchone()[0]
            if old is not None and old!=model_digest:raise ValueError("frozen cycle model changed")
            self.db.execute("UPDATE unified_cycles SET model_digest=? WHERE cycle=?",(model_digest,cycle))
        from .live_aea import fit as fit_aea
        aea={k:fit_aea(self.db,k,[u["alias"] for u in members],created) for k in sorted(models)} if policy_name=="rolling" and not injected else {}
        aea_digest=policy.digest({k:v.training_digest for k,v in aea.items()})
        with self.tx():
            self.db.execute("INSERT OR IGNORE INTO unified_aea_cycles VALUES(?,?)",(cycle,aea_digest))
            if self.db.execute("SELECT model_digest FROM unified_aea_cycles WHERE cycle=?",(cycle,)).fetchone()[0]!=aea_digest:
                raise ValueError("frozen AEA model changed")
        trace=[]
        while self.remaining(cycle)>0 and time.monotonic()<deadline:
            t=time.time() if at is None else at
            self._aea_decision=None
            choice=self.choose(cycle,t,models,policy_name,aea)
            if choice is None:break
            u,task,reason=choice
            rid=self.reserve(cycle,u["alias"],task,t,expected_version=u["version"])
            if rid is None:break
            info=self._aea_decision
            if info is not None:
                with self.tx():self.db.execute("INSERT INTO unified_aea_decisions VALUES(?,?)",(rid,dump(info)))
            if durable:durable()
            try:
                item=review.json_native(adapter(task,load(u["row_json"],{}),load(u["snapshot"],{})))
                if not isinstance(item,dict) or not isinstance(item.get("state"),str):raise ValueError("adapter contract")
            except Exception as exc:item={"state":"unavailable","error":type(exc).__name__}
            self.finish(rid,item,time.time() if at is None else at)
            if durable:durable()
            trace.append({"id":rid,"alias":u["alias"],"task":task,"selection":reason,**({"aea":info} if info is not None else {})})
        return {"cycle":cycle,"budget":budget,"remaining":self.remaining(cycle),"interrupted":interrupted,
                "members":len(members),"trace":trace,"trained_surveys":sorted(k for k,v in models.items() if getattr(v,"mode",None)!="partial_prerequisite"),"planning_modes":{k:getattr(v,"mode","empirical_certificate") for k,v in models.items()},"enrollment_policy":enrollment_policy,"aea_modes":{k:{"mode":v.mode,"training_observations":len(v.rows),"digest":v.training_digest} for k,v in aea.items()},"aea_decisions":self.db.execute("SELECT count(*) FROM unified_aea_decisions d JOIN unified_requests r ON d.request_id=r.id WHERE r.cycle=?",(cycle,)).fetchone()[0],"report_allowed":False,
                "scope":"shadow logical task budget; actual adapter; no archive decisions"}
