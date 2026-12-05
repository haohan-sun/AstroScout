"""Bounded multi-round candidate re-review; no production submissions."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit
from . import candidate_review as policy

UTC = timezone.utc
TASKS = ("sync", "broker_crosscheck", "tns", "catalogs", "history", "minor_planet", "image")
CATALOGS = ("gaia", "simbad", "vsx", "ned", "panstarrs")
DONE = {"complete", "match", "no_match", "nearby_objects", "outside_nominal_coverage",
        "earlier_coverage", "earlier_signal_review", "no_pre_discovery_coverage",
        "point_source", "multi_night_point_source", "unverified_or_ambiguous"}

def read(path):
    return policy.read_json(path)

def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("unsafe output")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".review-")
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def audit(root, rows):
    expected = {r["folder"] for r in rows}
    extra = sorted(p.name for p in root.glob("AS-*") if p.is_dir() and p.name not in expected)
    aliases = Counter(r["AS_alias"] for r in rows)
    for name in extra:
        aliases[name.split("_",1)[0]] += 1
    bad, missing_alias = [], []
    for r in rows:
        try:
            t = read(root/r["folder"]/"target.json")
            if t.get("AS_alias") is None:
                missing_alias.append(r["AS_alias"])
            if any(str(t.get(k))!=r[k] for k in ("object_id","folder","survey")) or (t.get("AS_alias") is not None and t["AS_alias"]!=r["AS_alias"]):
                bad.append(r["AS_alias"])
        except (OSError,ValueError,TypeError):
            bad.append(r["AS_alias"])
    legacy=[]
    for name in extra:
        try:
            t=read(root/name/"target.json")
            alias,oid=name.split("_",1)
            if t.get("AS_alias")==alias and t.get("object_id")==oid and t.get("folder")==name:
                legacy.append({"alias":alias,"oid":oid,"survey":t.get("survey"),
                    "archive_disposition":t.get("current_report_disposition"),
                    "status":"unsupported_archive_entry","pending":["index_reconciliation","survey_adapter"]})
        except (OSError,ValueError,TypeError):
            pass
    return {"indexed":len(rows),"unindexed_numbered_folders":extra,"legacy_entries":legacy,
            "duplicate_aliases":sorted(k for k,v in aliases.items() if v>1),
            "metadata_mismatches":bad,"legacy_missing_alias":missing_alias}

def version(row,snap):
    if not isinstance(snap,dict) or snap.get("oid")!=row["object_id"] or not snap.get("rows"):
        return None
    try:
        key = "r:diaObjectId" if row["survey"].lower()=="rubin" else "oid"
        if any(str(x.get(key,""))!=row["object_id"] for x in snap["rows"] if key in x or key=="r:diaObjectId"):
            return None
        return policy.source_version(snap["rows"],row["survey"])
    except (ValueError,TypeError,AttributeError):
        return None

def json_native(value):
    """Convert scientific derived scalars, never round source IDs."""
    def scalar(x):
        if type(x).__module__.split(".")[0]=="numpy":
            import numpy as np
            if isinstance(x,np.generic):
                result=x.item()
                if type(result) in (bool,int,float,str):
                    return result
        raise TypeError("non-JSON value")
    return json.loads(json.dumps(value,default=scalar,allow_nan=False))

def complete(result):
    return result.get("state") in DONE

def order_tasks(pending,advisor,context):
    proposed=[]
    if advisor:
        try:
            proposed=advisor(tuple(pending),context)
        except Exception:
            pass
    if not isinstance(proposed,list):
        proposed=[]
    ordered=list(dict.fromkeys([x for x in proposed if isinstance(x,str) and x in pending]+list(pending)))
    if "sync" in ordered:
        ordered.remove("sync")
        ordered.insert(0,"sync")
    return ordered

def api_advisor(pending,context):
    """Optional HTTPS OpenAI-compatible endpoint; no target IDs or raw private data."""
    url,key,model=(os.environ.get(k) for k in
        ("ASTROSCOUT_ADVISOR_URL","ASTROSCOUT_ADVISOR_KEY","ASTROSCOUT_ADVISOR_MODEL"))
    if not all((url,key,model)):
        return []
    u=urlsplit(url)
    if u.scheme!="https" or not u.hostname or u.username or u.password:
        return []
    import requests
    r=requests.post(url,headers={"Authorization":"Bearer "+key},json={"model":model,"messages":[
        {"role":"system","content":"Return a JSON array of task names in useful execution order. No other actions."},
        {"role":"user","content":json.dumps({"pending":pending,"status":context})}]},
        timeout=(5,15),allow_redirects=False)
    if r.status_code!=200:
        return []
    return json.loads(r.json()["choices"][0]["message"]["content"])

class Live:
    def __init__(self,work,observers):
        self.work,self.observers=work,observers

    def epoch_lookup(self,ra,dec,jd,observer):
        from .data.scientific_lookup import skybot
        return skybot(ra,dec,jd,observer)

    def __call__(self,task,row,snap):
        from . import survey_engine as se
        from .data import scientific_lookup as sl
        from .transient_evidence import inspect_fits,forced_history,combine_image_evidence
        from astropy.time import Time
        import requests
        survey,oid=row["survey"].lower(),row["object_id"]
        if task=="sync":
            now=datetime.now(UTC)
            item=se.inspect(survey,oid,Time(now-timedelta(days=7)).mjd)
            if item.get("state")=="observation_conflict" or not item.get("rows"):
                return {"state":"unavailable","response":item}
            if survey=="ztf":
                item["rows"]=[dict(r,oid=r.get("oid",oid)) for r in item["rows"]]
            item["fetched_utc"]=now.isoformat()
            if isinstance(item.get("review"),dict):
                item["review"]["quality_nights"]=item.get("event_nights",0)
                item["review"]["quality_rows"]=item["review"].get("quality_detections",0)
            return {"state":"complete","snapshot":item}
        if not version(row,snap):
            return {"state":"not_checked","reason":"no_valid_snapshot"}
        review=snap.get("review") or {}
        pos=review.get("position") or snap.get("position") or {}
        ra,dec=pos.get("ra_deg",pos.get("ra")),pos.get("dec_deg",pos.get("dec"))
        if task in ("tns","catalogs","minor_planet") and (ra is None or dec is None):
            return {"state":"not_checked","reason":"no_position"}
        if task=="broker_crosscheck":
            if survey=="ztf":
                from .data.catalogs import fink_object
                other=fink_object(oid)
                if not other:
                    return {"state":"empty_response"}
                ids={str(r.get("i:candid",r.get("candid",""))) for r in other}
                primary={str(r["candid"]) for r in snap["rows"]}
                shared=primary & ids
                return {"state":"complete" if shared and primary<=ids else "incomplete",
                        "shared":len(shared),"primary_only":sorted(primary-ids),"response":other}
            # transients.fyi is an independent broker mirror, not independent imaging.
            mirror=se.mirror_context(survey,oid,se.request_json)
            return {"state":"complete" if mirror["state"] in ("match","mirror_no_match_only") else "unavailable",
                    "response":mirror,"scope":"broker context only"}
        if task=="tns":
            mirror=snap.get("mirror_state") or (snap.get("mirror") or {}).get("state","unavailable")
            result=sl.tns_lookup(ra,dec,mirror_state=mirror)
            return {"state":result["state"],"response":result,
                    "defer_retry":any(x.get("state")=="rate_limited" for x in result.get("attempts",[]))}
        if task=="catalogs":
            controller=getattr(self,"route_controller",None) if survey in ("rubin","ztf") else None
            result=sl.catalogs(ra,dec,extended=survey in ("rubin","ztf"),**({"controller":controller} if controller else {}))
            missing=[k for k in CATALOGS if not any(complete(x) and not x.get("truncated") for x in result.get(k,[]))]
            return {"state":"incomplete" if missing else "complete","response":result,"missing":missing}
        rows=snap["rows"]
        good=[r for r in rows if (se.valid(r) if survey=="rubin" else se.ztf_quality(r))]
        if task=="minor_planet":
            observer=self.observers.get(survey)
            if not observer:
                return {"state":"not_configured","reason":"MPC observatory code required"}
            epochs=set()
            missing_epochs=0
            for r in good:
                mjd=r.get("r:midpointMjdTai" if survey=="rubin" else "mjd")
                if mjd is None:
                    missing_epochs+=1
                    continue
                jd=float(Time(mjd,format="mjd",scale="tai" if survey=="rubin" else "utc").utc.jd)
                xy=(r.get("r:ra"),r.get("r:dec")) if survey=="rubin" else (r.get("ra"),r.get("dec"))
                epochs.add((jd,*xy))
            responses=[dict(self.epoch_lookup(x,y,jd,observer),query_ra_deg=x,query_dec_deg=y)
                       for jd,x,y in sorted(epochs,key=str) if x is not None and y is not None]
            ok=bool(responses) and not missing_epochs and len(responses)==len(epochs) and all(complete(x) for x in responses)
            return {"state":"complete" if ok else "incomplete","response":responses,
                    "observer":observer,"all_no_match":ok and all(x["state"]=="no_match" for x in responses),
                    "epoch_queries":len(epochs),"epoch_cache_hits":sum(x.get("cache_reused") is True for x in responses)}
        if task=="history":
            if survey=="ztf":
                raw=se.request_json("GET",se.ALERCE+"objects/"+oid+"/non_detections")
                non=se.records(raw,"non_detections")
                return {"state":"complete" if non else "no_pre_discovery_coverage","response":non,
                        "historical_baseline":snap.get("history",{})}
            if not good:
                return {"state":"not_checked"}
            fp=se.request_json("POST",se.FINK+"fp",payload={"diaObjectId":oid,"output-format":"json"})
            if not isinstance(fp,list) or any("r:diaObjectId" in r and str(r["r:diaObjectId"])!=oid for r in fp):
                raise ValueError("invalid forced photometry")
            hist=forced_history(fp,min(r["r:midpointMjdTai"] for r in good))
            return {"state":hist["status"],"response":fp,"summary":hist}
        if task=="image":
            import hashlib
            from astropy.io import fits
            from .ztf_stamp import inspect_difference
            from .data.catalogs import fink_cutout
            nights=defaultdict(list)
            for r in good:
                night=int(r["r:visit"])//100000 if survey=="rubin" else int(float(r["mjd"])-.5)
                nights[night].append(r)
            keys=sorted(nights)
            if len(keys)>6:
                keys=[keys[round(i*(len(keys)-1)/5)] for i in range(6)]
            items=[]
            for night in keys:
                r=max(nights[night],key=lambda x:float(x["r:snr"]) if survey=="rubin" else -float(x["sigmapsf"]))
                sid=str(r["r:diaSourceId" if survey=="rubin" else "candid"])
                path=self.work/row["AS_alias"]/(sid+".fits")
                try:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    if not path.exists():
                        if survey=="rubin":
                            resp=requests.post(se.FINK+"cutouts",json={"diaSourceId":sid,"kind":"Difference","output-format":"FITS"},timeout=(6,15))
                            resp.raise_for_status()
                            raw=resp.content
                        else:
                            raw=fink_cutout(oid,"Difference",candid=int(sid),timeout=20)
                        if not raw.startswith(b"SIMPLE") or len(raw)>10_000_000:
                            raise ValueError("invalid FITS")
                        path.write_bytes(raw)
                    if survey=="rubin":
                        diagnostics=inspect_fits(path)
                    else:
                        with fits.open(path,memmap=False) as h:
                            diagnostics=inspect_difference(h[0].data.squeeze())
                    items.append(dict(diagnostics,source_id=sid,visit=r.get("r:visit",sid),night=night,
                                      sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                except Exception as exc:
                    items.append(dict(status="unavailable",source_id=sid,night=night,error=type(exc).__name__))
            summary=combine_image_evidence(items)
            state=summary["state"] if items and all(x["status"]!="unavailable" for x in items) else "incomplete"
            return {"state":state,"response":items,"summary":summary,"available_nights":len(nights),"sampled_nights":len(keys)}
        raise ValueError("unknown task")

def review_one(row,folder,adapter=None,*,rounds=3,advisor=None,prior=None,checkpoint=None,repair_stats=None,acquisition_budget=None,acquisition_stats=None,acquisition_cohorts=None,acquisition_robust=False,certificate_model=None,acquisition_method="exact",stop_on_certificate=False):
    try:
        snap=read(folder/"cloud-followup"/"latest.json")
    except (OSError,ValueError):
        snap={}
    prior=prior or {}
    previous=prior.get("snapshot",{})
    def timestamp(s):
        try:
            return policy.instant(s["fetched_utc"])
        except (KeyError,ValueError,TypeError,AttributeError):
            return datetime.min.replace(tzinfo=UTC)
    if version(row,previous) and timestamp(previous)>=timestamp(snap):
        snap=previous
    initial=version(row,snap)
    results,attempts,checks={},[],{}
    from .evidence_graph import audit as audit_graph
    previous=(prior.get("assessment") or {}).get("evidence_graph") or prior.get("prior_evidence_graph") or {}
    from .repair_memory import observations as repair_observations,plan as repair_plan
    retry_tasks=set(previous.get("retry_tasks",[]))
    current_graph=previous
    repairs=[]
    if initial:
        for task,item in prior.get("results",{}).items():
            if task in retry_tasks:
                continue
            if task=="sync" or task not in TASKS or not isinstance(item,dict) or item.get("version")!=initial or not complete(item):
                continue
            try:
                age=(datetime.now(UTC)-policy.instant(item["checked_utc"])).total_seconds()
                ttl=600 if task=="tns" else 21600 if task=="catalogs" else 86400
                if 0<=age<=ttl:
                    results[task]=item
            except (ValueError,TypeError,KeyError,AttributeError):
                pass
    planner=None
    if certificate_model is not None:
        from .scientific_acquisition import CertificatePlanner
        if not isinstance(certificate_model,CertificatePlanner) or acquisition_budget is None or acquisition_robust:
            raise ValueError("certificate planning requires a bounded experimental acquisition budget")
        from .acquisition import COSTS
        if certificate_model.costs!=COSTS:
            raise ValueError("certificate model and runtime costs must match")
    if acquisition_method not in (("adaptive","open_loop","greedy") if certificate_model is not None else ("exact","fixed","cheap","greedy","success_cost")):
        raise ValueError("invalid acquisition method")
    if stop_on_certificate and acquisition_budget is None:raise ValueError("certificate stopping requires budget")
    if acquisition_robust and acquisition_budget is None:
        raise ValueError('robust acquisition requires a budget')
    robust_meta=None
    acquisition_trace=[]
    acquisition_observation=None
    scientific_observation=None
    scientific_observation_error=None
    attempted=set()
    if acquisition_budget is not None:
        from .acquisition import Planner,estimates,model_selection
        if type(acquisition_budget) is not int or not 0<=acquisition_budget<=100:
            raise ValueError("invalid acquisition budget")
        cohorts=acquisition_cohorts or []
        p,weights,selection=model_selection(cohorts)
        if not cohorts:p=estimates(acquisition_stats or {})
        if acquisition_robust:
            from .robust_acquisition import build
            planner,robust_meta=build(cohorts)
        else:
            planner=Planner(p,scenarios=weights)
        remaining_budget=acquisition_budget
    if adapter:
        for turn in range(rounds):
            pending=[k for k in TASKS if (not complete(results.get(k,{})) or k in retry_tasks)
                     and not results.get(k,{}).get("defer_retry")]
            if not pending:
                break
            # Never spend further review resources on an old snapshot when
            # synchronization is unavailable or explicitly deferred.
            if not complete(results.get("sync",{})) and "sync" not in pending:
                break
            # The experimental planner owns its order. It never calls an advisor
            # unnecessarily, and uses a single bounded attempt per task per cycle.
            ordered=order_tasks(pending,None if planner else advisor,{k:v.get("state") for k,v in results.items()})
            ordered=repair_plan(ordered,current_graph,repair_stats or {},
                prior_claims=previous.get("claims",[]) if previous.get("version")==version(row,snap) else [])
            while ordered:
                if planner and "sync" not in ordered:
                    if not complete(results.get("sync",{})):
                        break
                    current_graph,admissible_results=audit_graph(row,snap,results,version(row,snap))
                    blocked=set(current_graph["retry_tasks"])
                    resolved={t for t in planner.costs if complete(results.get(t,{})) and t not in blocked}
                    for t in planner.costs:
                        if t in blocked and t not in attempted and t not in ordered and not results.get(t,{}).get("defer_retry"):
                            ordered.append(t)
                    observed={t:t in resolved for t in attempted if t in planner.costs}
                    evidence_meta={}
                    if certificate_model is not None or stop_on_certificate:
                        from .scientific_acquisition import evidence_state
                        es=evidence_state(row,snap,results,version(row,snap),datetime.now(UTC),
                                          graph_clean=(current_graph,admissible_results))
                        if es["terminal"] is not None:
                            acquisition_trace.append({"stop":"actual_scientific_certificate","terminal":es["terminal"]})
                            break
                    if certificate_model is not None:
                        context={t:v for t,v in es["tokens"].items() if t in attempted or t in resolved}
                        task,evidence_meta=certificate_model.choose(context,ordered,remaining_budget,acquisition_method)
                        value=evidence_meta.get("expected_net_utility")
                        if evidence_meta["state"]=="out_of_support":
                            task,value=planner.choose(resolved,ordered,remaining_budget,observed=observed)
                            evidence_meta["fallback"]="retrieval_planner"
                    else:
                        task,value=planner.choose(resolved,ordered,remaining_budget,policy=acquisition_method,observed=observed)
                    if task is None:
                        acquisition_trace.append({"stop":"no_selected_task","remaining_budget":remaining_budget,**evidence_meta})
                        break
                    remaining_budget-=planner.costs[task]
                    acquisition_trace.append({"task":task,"remaining_budget":remaining_budget,
                                              "planned_terminal_utility":value,"resolved_before":sorted(resolved),**evidence_meta})
                    ordered.remove(task)
                else:
                    task=ordered.pop(0)
                attempted.add(task)
                from time import monotonic
                started=monotonic()
                try:
                    item=adapter(task,row,snap)
                    if not isinstance(item,dict) or not isinstance(item.get("state"),str):
                        raise ValueError("invalid adapter response")
                    item=json_native(item)
                    policy.digest(item)
                except Exception as exc:
                    item={"state":"unavailable","error":type(exc).__name__}
                if task=="sync" and item["state"]=="complete":
                    new=item.get("snapshot",{})
                    if not version(row,new):
                        item={"state":"unavailable","reason":"invalid_snapshot"}
                    else:
                        if version(row,new)!=version(row,snap):
                            results.clear()
                            ordered.extend(k for k in TASKS if k!=task and k not in ordered)
                        snap=new
                if item.get("state") in ("not_configured","permission_required","rate_limited","privacy_blocked"):
                    item=dict(item,defer_retry=True)
                item=dict(item,checked_utc=datetime.now(UTC).isoformat(),version=version(row,snap))
                results[task]=item
                attempts.append({"round":turn+1,"task":task,"state":item["state"],
                    "version":item["version"],"response_sha256":policy.digest(item),"result":item,
                    "elapsed_seconds":monotonic()-started})
                if checkpoint:
                    checkpoint(snap,results,attempts[-1])
                if task=="sync" and not complete(item):
                    break
            graph,_=audit_graph(row,snap,results,version(row,snap))
            repairs.extend(repair_observations(current_graph,graph))
            current_graph=graph
            retry_tasks=set(graph["retry_tasks"])
            if not planner and turn==0 and complete(results.get("sync",{})):
                from .acquisition import TASKS as ACQ_TASKS,mask
                version_now=version(row,snap)
                first={a["task"] for a in attempts if a["round"]==1 and a["version"]==version_now}
                if version_now and set(ACQ_TASKS)<=first and "sync" in first:
                    resolved=[t for t in ACQ_TASKS if complete(results.get(t,{})) and t not in retry_tasks]
                    acquisition_observation={"version":version_now,"mask":mask(resolved)}
                    try:
                        from .scientific_acquisition import SCENARIO_SCHEMA,extract_scenario
                        scenario=extract_scenario(row,snap,results,version_now,datetime.now(UTC))
                        scientific_observation={"schema":SCENARIO_SCHEMA,"version":version_now,"scenario":scenario,
                            "scenario_digest":policy.digest(scenario),
                            "trace_digest":policy.digest({t:policy.digest(results[t]) for t in TASKS})}
                    except (ValueError,TypeError,KeyError,AttributeError) as exc:
                        scientific_observation_error=type(exc).__name__
            if planner:
                break
    v=version(row,snap)
    from .scientific_assessment import assess
    from .evidence_graph import revision
    assessment=assess(row,snap,results,v)
    graph=assessment["evidence_graph"]
    previous=(prior.get("assessment") or {}).get("evidence_graph") or prior.get("prior_evidence_graph")
    assessment["revision"]=revision(previous,graph)
    checks=assessment["checks"]
    decision=policy.decide(row,snap,{"checks":checks},now=datetime.now(UTC))
    pending=[k for k in TASKS if not complete(results.get(k,{})) or k in graph["retry_tasks"]]
    if pending and decision.get("report_allowed"):
        decision.update(grade="A",decision="followup",report_allowed=False)
        decision["missing"]=sorted(set(decision.get("missing",[])+pending))
    return {"alias":row["AS_alias"],"oid":row["object_id"],"survey":row["survey"],
            "initial_version":initial,"version":v,"snapshot":snap,"decision":decision,
            "results":results,"attempts":attempts,"pending":pending,
            "checks":checks,"assessment":assessment,"repair_observations":repairs,"submitted":0,
            **({"acquisition_observation":acquisition_observation} if acquisition_observation else {}),
            **({"scientific_acquisition_observation":scientific_observation} if scientific_observation else {}),
            **({"scientific_acquisition_observation_error":scientific_observation_error} if scientific_observation_error else {}),
            **({"acquisition":{"budget":acquisition_budget,"remaining":remaining_budget,"probabilities":planner.p,
                               "joint_model":planner.scenarios is not None,"training_cohorts":len(cohorts),
                               "model_selection":selection,"robust":robust_meta,"cost_tokens":planner.costs,"utility_bundles":[[m,w] for m,w in planner.bundles],
                               "trace":acquisition_trace,"method":acquisition_method,
                               "scope":"expected verified-claim utility; never release permission" if certificate_model is not None else "task-resolution utility, not scientific confidence"}} if planner else {})}

def labels(rows,results,historical):
    out=[]
    for r,x in zip(rows,results):
        positive=r.get("status")=="externally_reported" and policy.TNS_NAME.fullmatch(r.get("external_TNS","").strip())
        out.append({"oid":r["object_id"],"survey":r["survey"],"label":"reported_candidate" if positive else None,
                    "source":"archive_external_report" if positive else "unlabeled","group":r["object_id"],"version":x["version"]})
    seen={x["oid"] for x in out}
    for x in historical:
        if x.get("oid") not in seen and x.get("type","").startswith("SN") and x.get("report_utc"):
            out.append({"oid":x["oid"],"survey":"ZTF","label":"classified_supernova","source":"historical_replay_labels",
                        "label_available_utc":x["report_utc"],"group":x["oid"],"version":None})
            seen.add(x["oid"])
    return out

def publish(archive,report,commit=False):
    if report["audit"]["duplicate_aliases"] or report["audit"]["metadata_mismatches"] or report["audit"]["unindexed_numbered_folders"]:
        raise ValueError("numbering/metadata conflicts: refuse archive write")
    base=archive/"autonomous-agent"
    if base.is_symlink() or not base.resolve().is_relative_to(archive.resolve()):
        raise ValueError("unsafe archive path")
    def git(*args):
        return subprocess.run(["git","-C",str(archive),*args],check=True,capture_output=True,text=True).stdout.strip()
    if commit and (git("status","--porcelain") or not git("branch","--show-current")):
        raise ValueError("archive must be clean and on named branch")
    path=base/"latest.json"
    atomic(path,{"as_of":report["as_of"],"audit":report["audit"],
        "targets":[{k:r[k] for k in ("alias","oid","version","decision","pending")} for r in report["targets"]]})
    if commit:
        git("add","--","autonomous-agent/latest.json")
        if git("diff","--cached","--name-only"):
            git("commit","-m","Update autonomous candidate review","--","autonomous-agent/latest.json")
    return path

def run(archive,output,*,live=False,rounds=3,workers=1,advisor=False,observers=None,aliases=None,write_archive=False,commit=False,priority_model=None):
    if output.exists() or output.resolve().is_relative_to(archive.resolve()):
        raise ValueError("new output path outside private archive required")
    if not 1<=rounds<=5 or not 1<=workers<=4:
        raise ValueError("invalid budget")
    rows=policy.index(archive)
    report_audit=audit(archive,rows)
    if aliases:
        if write_archive or commit:
            raise ValueError("partial reviews cannot publish")
        rows=[r for r in rows if r["AS_alias"] in aliases]
        if len(rows)!=len(set(aliases)):
            raise ValueError("unknown alias")
    priorities={}
    if priority_model:
        from .review_priority import predict
        model=read(priority_model)
        for row in rows:
            if row["survey"].lower()!="ztf":
                continue
            snap=read(archive/row["folder"]/"cloud-followup/latest.json")
            obs=snap.get("rows",[])
            if obs and version(row,snap):
                first=min(obs,key=lambda r:float(r.get("mjd",float("inf"))))
                priorities[row["AS_alias"]]=predict(model,first)
        rows.sort(key=lambda r:-(priorities.get(r["AS_alias"]) or 0))
    adapter=Live(output/"raw",observers or {}) if live else None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(lambda r:review_one(r,archive/r["folder"],adapter,rounds=rounds,
                                                  advisor=api_advisor if advisor else None),rows))
    for item in results:
        item["experimental_ztf_priority"]=priorities.get(item["alias"])
    historical=read(Path(__file__).resolve().parent.parent/"research/verification-replay/trace_rest/labels.json")
    dataset=labels(rows,results,historical if isinstance(historical,list) else [])
    report={"policy":"review-agent-v2","as_of":datetime.now(UTC).isoformat(),"audit":report_audit,"targets":results,
            "live":live,"counts":dict(Counter(r["decision"]["grade"] for r in results)),
            "label_counts":dict(Counter(r["label"] or "unlabeled" for r in dataset)),"submitted":0}
    for item in results:
        atomic(output/"targets"/item["alias"]/"latest.json",item)
    atomic(output/"report.json",report)
    atomic(output/"labels.json",dataset)
    if write_archive or commit:
        if not live:
            raise ValueError("publication requires live review")
        publish(archive,report,commit)
    return report

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--live",action="store_true")
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--alias",action="append")
    p.add_argument("--advisor",action="store_true")
    p.add_argument("--priority-model",type=Path)
    p.add_argument("--rubin-observer",default="X05")
    p.add_argument("--ztf-observer",default="I41")
    p.add_argument("--write-archive",action="store_true")
    p.add_argument("--commit-archive",action="store_true")
    a=p.parse_args(argv)
    result=run(a.archive,a.output,live=a.live,rounds=a.rounds,workers=a.workers,advisor=a.advisor,
               observers={"rubin":a.rubin_observer,"ztf":a.ztf_observer},aliases=a.alias,
               write_archive=a.write_archive,commit=a.commit_archive,priority_model=a.priority_model)
    print(json.dumps({k:result[k] for k in ("counts","audit","label_counts","submitted")},ensure_ascii=False))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
