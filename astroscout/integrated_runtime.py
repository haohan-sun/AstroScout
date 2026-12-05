"""Integrated read-only discovery and scientific investigation runner.

Research namespace only. No archive writes, credentials for submission, or
production numbering. Each stage has a durable receipt; failed stages are
explicit. Public alerts and local image candidates share a queue, while the
scientific planner applies to public alert contracts; local image candidates have a bounded native review scheduler.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,json,time,hashlib,os
from contextlib import contextmanager
from . import survey_engine as se,review_agent as review
from .bot_runtime import Store
from .unified_runtime import UnifiedRuntime
from .network_budget import NetworkBudget
from .candidate_review import digest
from .production_live import ProductionLive

@contextmanager
def lock(root):
    p=root/"integration.lock"
    # OS releases advisory lock on exit/crash. Never delete lock file.
    with p.open("a+b") as f:
        f.seek(0)
        if not f.read(1):f.write(b"0");f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            try:yield
            finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:yield
            finally:fcntl.flock(f,fcntl.LOCK_UN)

def setup(store):
    store.db.executescript("""
      CREATE TABLE IF NOT EXISTS integration_candidates(
       key TEXT PRIMARY KEY,survey TEXT NOT NULL,first_seen REAL NOT NULL,last_seen REAL NOT NULL,
       payload TEXT NOT NULL, state TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS integration_receipts(
       cycle INTEGER NOT NULL,stage TEXT NOT NULL, payload TEXT NOT NULL,
       PRIMARY KEY(cycle,stage));
      CREATE TABLE IF NOT EXISTS integration_config(
       cycle INTEGER PRIMARY KEY, digest TEXT NOT NULL, config TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS integration_aliases(
       key TEXT PRIMARY KEY, alias TEXT UNIQUE NOT NULL);
    """)
def put(store,key,survey,payload,state,at):
    with store.db:
        store.db.execute("""INSERT INTO integration_candidates VALUES(?,?,?,?,?,?)
          ON CONFLICT(key) DO UPDATE SET last_seen=excluded.last_seen,payload=excluded.payload,state=excluded.state""",
          (key,survey,at,at,json.dumps(payload,allow_nan=False),state))
def public_register(store,survey,oid,at,provider=None):
    oid=se.identifier(oid,survey)
    key=survey+":"+oid
    prior=store.db.execute("SELECT payload FROM integration_candidates WHERE key=?",(key,)).fetchone()
    payload=json.loads(prior[0]) if prior else {"oid":oid,"scope":"public broker seed; not classified","providers":[]}
    if provider:payload["providers"]=sorted(set(payload.get("providers",[])+[provider]))
    put(store,key,survey,payload,"queued",at)
    existing=store.db.execute("SELECT alias FROM integration_aliases WHERE key=?",(key,)).fetchone()
    if existing:return existing[0]
    with store.db:
        # Internal aliases used by the original evaluator. Never export as AS discovery numbers.
        count=store.db.execute("SELECT count(*) FROM integration_aliases").fetchone()[0]+1
        alias=f"AS-{count:08d}"
        row={"AS_alias":alias,"object_id":oid,"survey":survey,"folder":alias+"_"+oid,
             "status":"followup_unresolved","external_TNS":""}
        store._register(row,"integration_research",at)
        store.db.execute("INSERT INTO integration_aliases VALUES(?,?)",(key,alias))
    return alias

def stage(store,cycle,name,fn):
    row=store.db.execute("SELECT payload FROM integration_receipts WHERE cycle=? AND stage=?",(cycle,name)).fetchone()
    if row:return json.loads(row[0])
    try:data=review.json_native(fn())
    except Exception as exc:data={"state":"failed","error":type(exc).__name__,"detail":str(exc)[:200]}
    with store.db:store.db.execute("INSERT INTO integration_receipts VALUES(?,?,?)",(cycle,name,json.dumps(data,allow_nan=False)))
    return data

def discover(store,at,hours,pages,limit,query,seed_files,extra_brokers=False):
    start=datetime.fromtimestamp(at,timezone.utc)-timedelta(hours=hours)
    end=datetime.fromtimestamp(at,timezone.utc)
    groups={}
    for survey,fn in (("rubin",lambda:se.discover_rubin(start,end,limit,query=query)),
                      ("ztf",lambda:se.discover_ztf(start,end,limit,pages,query=query))):
        ids,receipts=fn()
        for oid in sorted(ids):public_register(store,survey,oid,at,"fink_rubin" if survey=="rubin" else "alerce")
        groups[survey]={"objects":len(ids),"receipts":receipts,
                        "scope":"tag_selected" if survey=="rubin" else "recent_object_pages"}
    if extra_brokers:
        from .broker_discovery import discover_fink_ztf,discover_lasair
        for provider,fn in (("fink_ztf",lambda:discover_fink_ztf(start,end,limit,query)),
                            ("lasair_ztf",lambda:discover_lasair(start,end,limit))):
            ids,receipts=fn()
            for oid in sorted(ids):public_register(store,"ztf",oid,at,provider)
            groups[provider]={"objects":len(ids),"receipts":receipts,"scope":"bounded_public_query"}
    inputs=[]
    for p in seed_files:
        raw=p.read_bytes();pairs=se.read_seed_file(p)
        for survey,oid in sorted(pairs):public_register(store,survey,oid,at,"public_export")
        inputs.append({"name":p.name,"sha256":hashlib.sha256(raw).hexdigest(),"objects":len(pairs),
                       "scope":"externally supplied public broker export; coverage not inferred"})
    return {"state":"screened","groups":groups,"seed_exports":inputs}

def record_science(store,cycle):
    # Import complete actually attempted traces from the persistent dispatcher.
    # Partial traces are never turned into training labels.
    from .scientific_acquisition import extract_scenario,SCENARIO_SCHEMA,CertificatePlanner
    from .acquisition import mask,TASKS
    from .unified_runtime import load
    n=0;rejected=[]
    for r in store.db.execute("SELECT u.* FROM unified_targets u JOIN unified_members m ON m.alias=u.alias WHERE m.cycle=?",(cycle,)).fetchall():
        snap=load(r["snapshot"],{});results=load(r["results"],{});v=r["version"]
        attempted={x[0] for x in store.db.execute("SELECT task FROM unified_requests WHERE cycle=? AND alias=? AND state='complete'",(cycle,r["alias"]))}
        if not v or r["sync_cycle"]!=cycle or not set(("sync",*TASKS))<=attempted or not all(t in results and results[t].get("version")==v for t in ("sync",*TASKS)):continue
        row=json.loads(store.db.execute("SELECT row_json FROM targets WHERE alias=?",(r["alias"],)).fetchone()[0])
        try:
            scenario=extract_scenario(row,snap,results,v,datetime.now(timezone.utc))
            CertificatePlanner([scenario])
            raw=json.dumps(scenario,allow_nan=False)
            trace=digest({t:digest(results[t]) for t in ("sync",*TASKS)})
            with store.db:
                n+=store.db.execute("INSERT OR IGNORE INTO scientific_cohorts(alias,version,schema,scenario,digest,trace_digest,time) VALUES(?,?,?,?,?,?,?)",
                    (r["alias"],v,SCENARIO_SCHEMA,raw,digest(scenario),trace,time.time())).rowcount
        except Exception as exc:rejected.append({"alias":r["alias"],"error":type(exc).__name__})
    return {"state":"recorded","new_complete_traces":n,"rejected":rejected}

def support_stage(store,cycle):
    from .support_families import task_supports
    from .unified_runtime import load
    out=[]
    for r in store.db.execute("SELECT u.* FROM unified_targets u JOIN unified_members m ON m.alias=u.alias WHERE m.cycle=?",(cycle,)).fetchall():
        if not r["version"] or r["sync_cycle"]!=cycle:continue
        row=json.loads(store.db.execute("SELECT row_json FROM targets WHERE alias=?",(r["alias"],)).fetchone()[0])
        try:
            f=task_supports(row,load(r["snapshot"],{}),load(r["results"],{}),r["version"])
            out.append({"alias":r["alias"],"version":r["version"],"support":f})
        except Exception as exc:out.append({"alias":r["alias"],"state":"failed","error":type(exc).__name__})
    return {"state":"computed","objects":out}

def freeze_config(store,cycle,cfg):
    d=digest(cfg);raw=json.dumps(cfg,sort_keys=True,allow_nan=False)
    with store.db:
        store.db.execute("INSERT OR IGNORE INTO integration_config VALUES(?,?,?)",(cycle,d,raw))
        prior=store.db.execute("SELECT digest,config FROM integration_config WHERE cycle=?",(cycle,)).fetchone()
        if prior[0]!=d:
            old=json.loads(prior[1])
            if digest(old)!=prior[0]:raise ValueError("cycle configuration integrity")
            old.setdefault("local_budget",12);old.setdefault("local_targets",4)
            if old!=cfg:raise ValueError("cycle configuration changed")
            store.db.execute("UPDATE integration_config SET digest=?,config=? WHERE cycle=?",(d,raw,cycle))

def cycle_run(root,cycle,*,at=None,hours=48,pages=1,limit=25,budget=24,targets=4,
              http_limit=100,per_host=30,seed_files=(),xmo_root=None,xmo_pairs=4,
              checkpoint=None,corona_root=None,adapter=None,query=se.request_json,public=True,extra_brokers=False,fetch_xmo=False,fetch_corona=False,calibration=False,local_budget=12,local_targets=4,mission_budget=None):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    marker=root/"INTEGRATION_RESEARCH_ONLY"
    if not marker.exists():
        if any(root.iterdir()):raise ValueError("refusing existing non-integration state")
        marker.write_text("Research only; never production archive or numbering.")
    at=time.time() if at is None else at
    if fetch_xmo and xmo_root:raise ValueError("fetch_xmo uses a separate local archive")
    if fetch_corona and corona_root:raise ValueError("fetch_corona uses a separate cycle archive")
    if type(local_budget) is not int or not 0<=local_budget<=128 or type(local_targets) is not int or not 1<=local_targets<=32:raise ValueError("local review budget")
    if mission_budget is not None and (type(mission_budget) is not int or not 5<=mission_budget<=128 or calibration):raise ValueError("mission budget or calibration conflict")
    with lock(root):
        store=Store(root);setup(store)
        try:
            cfg={"hours":hours,"pages":pages,"limit":limit,"budget":budget,"targets":targets,
                "http_limit":http_limit,"per_host":per_host,"local_budget":local_budget,"local_targets":local_targets,"public":public,"extra_brokers":extra_brokers,"fetch_xmo":fetch_xmo,"fetch_corona":fetch_corona,"calibration":calibration,
                "seed_files":[{"path":str(p.resolve()),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in seed_files],
                "xmo_root":str(xmo_root.resolve()) if xmo_root else None,"xmo_pairs":xmo_pairs,
                "checkpoint":str(checkpoint.resolve()) if checkpoint else None,
                "corona_root":str(corona_root.resolve()) if corona_root else None}
            if mission_budget is not None:cfg["mission_budget"]=mission_budget
            freeze_config(store,cycle,cfg)
            net=NetworkBudget(store,cycle,total=http_limit,per_host=per_host)
            summary={"cycle":cycle,"started":at,"report_allowed":False,"research_only":True,"stages":{}}
            stages=summary["stages"]
            if mission_budget is not None:
                from .mission import plan
                alert_enabled=bool(public or seed_files or adapter is not None)
                image_enabled=bool(fetch_xmo or fetch_corona or xmo_root or corona_root or store.db.execute("SELECT 1 FROM integration_candidates WHERE survey IN ('xmo','c2','c3','ccor1','ccor2') LIMIT 1").fetchone())
                policy=stage(store,cycle,"mission_plan",lambda:plan(store.db,mission_budget,alert_enabled,image_enabled))
                if policy.get("state")!="planned":raise RuntimeError("mission plan unavailable")
                stages["mission_plan"]=policy
                budget=policy["allocation"]["alerts"]
                local_budget=policy["allocation"]["images"]
            with net.guard():
                if public or seed_files:
                    if public:stages["public_discovery"]=stage(store,cycle,"public_discovery",lambda:discover(store,at,hours,pages,limit,query,seed_files,extra_brokers))
                    else:
                        def ingest():
                            for p in seed_files:
                                for survey,oid in sorted(se.read_seed_file(p)):public_register(store,survey,oid,at)
                            return {"state":"ingested","exports":len(seed_files)}
                        stages["public_discovery"]=stage(store,cycle,"public_discovery",ingest)
                else:stages["public_discovery"]={"state":"not_configured"}
                if public or seed_files or adapter is not None:
                    if adapter is None:
                        from .route_controller import Controller
                        adapter=ProductionLive(root/"raw",{"rubin":"X05","ztf":"I41"},image_budget=4)
                        adapter.route_controller=Controller(store.db,cycle)
                    stages["scientific_dispatch"]=stage(store,cycle,"scientific_dispatch",
                        lambda:UnifiedRuntime(store).run(cycle,budget,targets,adapter,at=at,wall_seconds=240,enrollment_policy="calibration" if calibration else "apes",policy_name="calibration" if calibration else "rolling"))
                    stages["scientific_learning"]=stage(store,cycle,"scientific_learning",lambda:record_science(store,cycle))
                    stages["alternative_supports"]=stage(store,cycle,"alternative_supports",lambda:support_stage(store,cycle))
            if fetch_xmo:
                from .image_acquisition import acquire_xmo
                with net.guard():
                    stages["xmo_acquisition"]=stage(store,cycle,"xmo_acquisition",lambda:acquire_xmo(root/"xmo-source",today=datetime.fromtimestamp(at,timezone.utc).date()))
                if stages["xmo_acquisition"].get("frames_root"):xmo_root=Path(stages["xmo_acquisition"]["frames_root"])
            if xmo_root:
                def xmo():
                    from .xmo_discovery import search
                    d=search(xmo_root,max_pairs=xmo_pairs,checkpoint=checkpoint,device="cpu")
                    for r in d["candidates"]:put(store,"xmo:"+r["id"],"xmo",r,r["state"],at)
                    return d
                stages["xmo_discovery"]=stage(store,cycle,"xmo_discovery",xmo)
            else:stages["xmo_discovery"]={"state":"not_configured"}
            if fetch_corona:
                from .image_acquisition import acquire_corona
                with net.guard():
                    stages["coronagraph_acquisition"]=stage(store,cycle,"coronagraph_acquisition",lambda:acquire_corona(root/"corona-source"/str(cycle),datetime.fromtimestamp(at,timezone.utc).date()))
                if stages["coronagraph_acquisition"].get("frames_root"):corona_root=Path(stages["coronagraph_acquisition"]["frames_root"])
            if corona_root:
                def corona():
                    from .offline_batch import run
                    from .local_review import setup as local_setup,source as local_source
                    local_setup(store.db)
                    result=run(corona_root,root/"corona",limit=12,beam=True,stack=True)
                    for camera,r in result["cameras"].items():
                        if r["state"] not in ("screened","reused"):continue
                        data=json.loads((root/"corona"/r["file"]).read_text())["result"]
                        for g in data["groups"]:
                            for h in g["tracks"]:
                                key=digest({"camera":camera,"observations":h["observations"]})
                                put(store,"corona:"+key,camera,h,"trajectory_review",at)
                                local_source(store.db,"corona:"+key,corona_root)
                            for h in g.get("stack",{}).get("hypotheses",[]):
                                key=digest({"camera":camera,"stack":h.get("observations"),"candidate":h})
                                put(store,"corona:"+key,camera,h,"aggregate_trajectory_review",at)
                                local_source(store.db,"corona:"+key,corona_root)
                    return dict(result,state="screened")
                stages["coronagraph_discovery"]=stage(store,cycle,"coronagraph_discovery",corona)
            else:stages["coronagraph_discovery"]={"state":"not_configured"}
            from .local_review import run as local_review
            stages["local_scientific_review"]=stage(store,cycle,"local_scientific_review",lambda:local_review(store.db,cycle,local_budget,local_targets))
            if mission_budget is not None:
                dispatch=stages.get("scientific_dispatch",{})
                local=stages["local_scientific_review"]
                a=budget-dispatch["remaining"] if "remaining" in dispatch else None if budget else 0
                b=local.get("spent")
                summary["mission_accounting"]={"budget":mission_budget,"alert_spent":a,"image_spent":b,"total_spent":a+b if a is not None and b is not None else None,
                    "complete":a is not None and b is not None,"report_allowed":False}
                if a is not None and b is not None and a+b>mission_budget:raise RuntimeError("mission budget exceeded")
            summary["queue_counts"]={k:n for k,n in store.db.execute("SELECT survey,count(*) FROM integration_candidates GROUP BY survey")}
            summary["http_attempts"]=store.db.execute("SELECT count(*) FROM http_attempts WHERE cycle=?",(cycle,)).fetchone()[0]
            summary["outbox_count"]=store.db.execute("SELECT count(*) FROM outbox").fetchone()[0]
            if summary["outbox_count"]:raise RuntimeError("research outbox must be empty")
            review.atomic(root/"cycles"/f"{cycle}.json",summary)
            return summary
        finally:store.close()

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state",required=True,type=Path);p.add_argument("--cycle",type=int)
    p.add_argument("--hours",type=int,default=48);p.add_argument("--pages",type=int,default=1)
    p.add_argument("--limit",type=int,default=25);p.add_argument("--budget",type=int,default=24)
    p.add_argument("--mission-budget",type=int);p.add_argument("--local-budget",type=int,default=12);p.add_argument("--local-targets",type=int,default=4)
    p.add_argument("--targets",type=int,default=4);p.add_argument("--no-public",action="store_true");p.add_argument("--extra-brokers",action="store_true")
    p.add_argument("--seed",action="append",type=Path,default=[])
    p.add_argument("--xmo-root",type=Path);p.add_argument("--xmo-pairs",type=int,default=4)
    p.add_argument("--checkpoint",type=Path);p.add_argument("--corona-root",type=Path);p.add_argument("--fetch-xmo",action="store_true");p.add_argument("--fetch-corona",action="store_true")
    p.add_argument("--daemon",action="store_true");p.add_argument("--interval",type=int,default=18000);p.add_argument("--calibration-every",type=int,default=0)
    a=p.parse_args(argv)
    if a.interval<300 or a.calibration_every<0 or (a.daemon and a.cycle is not None):p.error("invalid interval or fixed daemon cycle")
    while True:
        c=a.cycle if a.cycle is not None else int(time.time())//a.interval
        calibration=bool(a.calibration_every and c%a.calibration_every==0)
        result=cycle_run(a.state,c,hours=a.hours,pages=a.pages,limit=a.limit,budget=a.budget,targets=1 if calibration else a.targets,
            seed_files=a.seed,xmo_root=a.xmo_root,xmo_pairs=a.xmo_pairs,checkpoint=a.checkpoint,corona_root=a.corona_root,public=not a.no_public,extra_brokers=a.extra_brokers,fetch_xmo=a.fetch_xmo,fetch_corona=a.fetch_corona,calibration=calibration,local_budget=a.local_budget,local_targets=a.local_targets,mission_budget=a.mission_budget)
        print(json.dumps({"cycle":c,"queue_counts":result["queue_counts"],"http_attempts":result["http_attempts"],
             "report_allowed":False,"stages":{k:v.get("state","returned") for k,v in result["stages"].items()}}),flush=True)
        if not a.daemon:break
        time.sleep(a.interval)
if __name__=="__main__":main()
