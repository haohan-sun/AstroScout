"""Private persistent runtime for the autonomous survey agent.

One writer per state directory, SQLite transactions, versioned evidence,
fair retry scheduling, explicit scan coverage, and read-only default mode.
No production TNS submission in the daemon.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import re
import signal
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from collections import Counter
from . import candidate_review as policy
from . import review_agent as review

UTC=timezone.utc
SCHEMA=1
XMO=re.compile(r"XMO\d{8}J\d{8}[PN]\d{7,8}")
SCAN_SCOPES={"ztf":"alerce_recent_objects", "rubin":"fink_selected_tags"}
SCAN_OVERLAP=1800
SCAN_LOOKBACK=7*86400
MIN_ZTF_SCAN_SPAN=300
MIN_RUBIN_SCAN_SPAN=60
MAX_RUBIN_LIMIT=1000
def now():
    return time.time()

def dumps(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False)

@contextlib.contextmanager
def exclusive(path):
    """Kernel releases lock even if process is killed. Do not unlink lockfile."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0,2)
        if f.tell()==0:
            f.write(b"0"); f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            try: yield
            finally:
                f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            try: yield
            finally: fcntl.flock(f.fileno(),fcntl.LOCK_UN)

class Store:
    def __init__(self, root):
        self.root=Path(root).resolve()
        self.allocation_checkpoint=None
        self.root.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.root/"state.sqlite3",timeout=30)
        self.db.row_factory=sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA foreign_keys=ON")
        if self.db.execute("PRAGMA user_version").fetchone()[0] not in (0,SCHEMA):
            raise ValueError("unsupported database schema")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS targets(
          alias TEXT PRIMARY KEY, oid TEXT NOT NULL UNIQUE, survey TEXT NOT NULL,
          row_json TEXT NOT NULL, origin TEXT NOT NULL, next_due REAL NOT NULL,
          last_review REAL, grade TEXT NOT NULL DEFAULT 'unreviewed', failures INTEGER NOT NULL DEFAULT 0,
          latest_json TEXT);
        CREATE TABLE IF NOT EXISTS attempts(
          id INTEGER PRIMARY KEY, alias TEXT NOT NULL REFERENCES targets(alias),
          time REAL NOT NULL, task TEXT NOT NULL, version TEXT, state TEXT NOT NULL,
          sha TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS attempts_alias ON attempts(alias,id);
        CREATE TABLE IF NOT EXISTS repair_observations(
          alias TEXT NOT NULL REFERENCES targets(alias), version TEXT NOT NULL,
          task TEXT NOT NULL, code TEXT NOT NULL, success INTEGER NOT NULL CHECK(success IN (0,1)),
          time REAL NOT NULL, PRIMARY KEY(alias,version,task,code));
        CREATE TABLE IF NOT EXISTS scans(
          id INTEGER PRIMARY KEY, provider TEXT NOT NULL, start REAL NOT NULL,
          end REAL NOT NULL, state TEXT NOT NULL, manifest TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS inbox(
          survey TEXT NOT NULL, oid TEXT NOT NULL, first_seen REAL NOT NULL,
          next_due REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
          state TEXT NOT NULL DEFAULT 'pending', payload TEXT,
          PRIMARY KEY(survey,oid));
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS acquisition_cohorts(
          alias TEXT NOT NULL REFERENCES targets(alias), version TEXT NOT NULL,
          mask INTEGER NOT NULL CHECK(mask BETWEEN 0 AND 63), time REAL NOT NULL,
          PRIMARY KEY(alias,version));
        CREATE TABLE IF NOT EXISTS scientific_cohorts(
          alias TEXT NOT NULL REFERENCES targets(alias), version TEXT NOT NULL,
          schema TEXT NOT NULL, scenario TEXT NOT NULL, digest TEXT NOT NULL, trace_digest TEXT NOT NULL, time REAL NOT NULL,
          PRIMARY KEY(alias,version,schema));
        CREATE TABLE IF NOT EXISTS prospective_studies(
          id TEXT PRIMARY KEY, spec TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS prospective_decisions(
          study_id TEXT NOT NULL REFERENCES prospective_studies(id),
          oid TEXT NOT NULL, digest TEXT NOT NULL UNIQUE, payload TEXT NOT NULL,
          PRIMARY KEY(study_id,oid));
        CREATE TABLE IF NOT EXISTS outbox(
          event TEXT PRIMARY KEY, version TEXT NOT NULL, digest TEXT NOT NULL,
          payload TEXT NOT NULL, state TEXT NOT NULL, remote_id TEXT, response TEXT,
          updated REAL NOT NULL);
        PRAGMA user_version=1;
        """)
        self.db.commit()

    def close(self):
        self.db.close()

    def setmeta(self,k,v):
        self.db.execute("INSERT INTO meta VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",(k,dumps(v)))

    def getmeta(self,k,default=None):
        r=self.db.execute("SELECT value FROM meta WHERE key=?",(k,)).fetchone()
        return json.loads(r[0]) if r else default

    def import_archive(self,archive):
        rows=policy.index(archive)
        a=review.audit(archive,rows)
        if a["duplicate_aliases"] or a["metadata_mismatches"]:
            raise ValueError("archive identity conflicts")
        # Import validated legacy XMO folders, not just indexed rows.
        for entry in a["legacy_entries"]:
            if entry["survey"] not in ("XMO","XMO-HMT") or not XMO.fullmatch(entry["oid"]):
                continue
            alias,oid=entry["alias"],entry["oid"]
            if not policy.ALIAS.fullmatch(alias):
                continue
            folder=archive/(alias+"_"+oid)
            if folder.is_symlink() or not folder.resolve().is_relative_to(archive.resolve()):
                raise ValueError("unsafe legacy folder")
            if (folder/"target.json").is_symlink():
                raise ValueError("unsafe legacy target metadata")
            t=review.read(folder/"target.json")
            rows.append({"AS_alias":alias,"object_id":oid,"survey":entry["survey"],
                         "folder":folder.name,"status":t.get("status","followup_unresolved"),
                         "external_TNS":t.get("external_TNS") or ""})
        recognized={r["folder"] for r in rows}
        unknown=set(a["unindexed_numbered_folders"])-recognized
        if unknown:
            raise ValueError("unrecognized numbered folders: "+str(sorted(unknown)))
        imported_aliases={r["AS_alias"] for r in rows}
        archived={r[0] for r in self.db.execute("SELECT alias FROM targets WHERE origin='archive'")}
        if archived-imported_aliases:
            raise ValueError("canonical archive missing previously registered aliases")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            for r in rows:
                self._register(r,"archive",now())
            self.setmeta("archive_audit",a)
            self.setmeta("archive_imported",now())
            self.db.commit()
        except BaseException:
            self.db.rollback(); raise
        return a

    def _register(self,r,origin,due):
        alias,oid,survey=r["AS_alias"],r["object_id"],r["survey"]
        if not policy.ALIAS.fullmatch(alias) or r["folder"]!=alias+"_"+oid:
            raise ValueError("invalid identity")
        if not ((survey.lower() in ("ztf","rubin") and policy.OID.fullmatch(oid)
                 and (survey.lower()=="ztf")==oid.startswith("ZTF")) or
                (survey in ("XMO","XMO-HMT") and XMO.fullmatch(oid))):
            raise ValueError("invalid survey/object")
        existing=self.db.execute("SELECT * FROM targets WHERE alias=? OR oid=?",(alias,oid)).fetchall()
        if existing:
            if len(existing)!=1 or existing[0]["alias"]!=alias or existing[0]["oid"]!=oid or existing[0]["survey"].lower()!=survey.lower():
                raise ValueError("permanent numbering conflict")
            if origin=="archive":
                self.db.execute("UPDATE targets SET row_json=?,origin='archive' WHERE alias=?",(dumps(r),alias))
                if r.get("status")=="externally_reported" and policy.TNS_NAME.fullmatch(r.get("external_TNS") or ""):
                    self.db.execute("UPDATE targets SET grade='R' WHERE alias=?",(alias,))
            return alias
        grade="R" if r.get("status")=="externally_reported" and policy.TNS_NAME.fullmatch(r.get("external_TNS") or "") else "unreviewed"
        self.db.execute("INSERT INTO targets(alias,oid,survey,row_json,origin,next_due,grade) VALUES (?,?,?,?,?,?,?)",
                        (alias,oid,survey,dumps(r),origin,due,grade))
        return alias

    def allocate(self,survey,oid):
        """New aliases require a verified, durable checkpoint lease."""
        if self.allocation_checkpoint is None or not self.getmeta("archive_imported"):
            raise ValueError("numbering blocked: no verified checkpoint and canonical archive")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            old=self.db.execute("SELECT alias,survey FROM targets WHERE oid=?",(oid,)).fetchone()
            if old:
                if old["survey"].lower()!=survey.lower():
                    raise ValueError("object collision")
                alias=old["alias"]
            else:
                maximum=max((int(r[0][3:]) for r in self.db.execute("SELECT alias FROM targets")),default=0)
                alias=f"AS-{maximum+1:03d}"
                r={"AS_alias":alias,"object_id":oid,"survey":survey,"folder":alias+"_"+oid,
                   "status":"followup_unresolved","external_TNS":""}
                self._register(r,"discovery",now())
            self.db.commit()
        except BaseException:
            self.db.rollback(); raise
        if not old:
            # Commit the new number to durable storage before exposing it.
            self.allocation_checkpoint()
        return alias

    def due(self,limit,at=None):
        at=now() if at is None else at
        # Oldest due first; avoids starvation of C-grade entries.
        return self.db.execute("SELECT * FROM targets WHERE next_due<=? ORDER BY next_due,alias LIMIT ?",(at,limit)).fetchall()

    def journal(self,alias,item):
        sha=policy.digest(item)
        with self.db:
            self.db.execute("INSERT INTO attempts(alias,time,task,version,state,sha,payload) VALUES (?,?,?,?,?,?,?)",
                (alias,now(),item["task"],item.get("version"),item["state"],sha,dumps(item)))

    def checkpoint(self,alias,snapshot,results):
        with self.db:
            old=self.db.execute("SELECT latest_json FROM targets WHERE alias=?",(alias,)).fetchone()[0]
            current=json.loads(old) if old else {}
            # A partial review must never inherit a previously approved payload.
            previous=(current.get("assessment") or {}).get("evidence_graph")
            if previous:
                current["prior_evidence_graph"]=previous
            for field in ("decision","checks","assessment","report_payload","report_preparation_error","version"):
                current.pop(field,None)
            current.update(snapshot=snapshot,results=results,review_in_progress=True,
                           pending=["review_in_progress"])
            self.db.execute("UPDATE targets SET latest_json=? WHERE alias=?",(dumps(current),alias))

    def acquisition_cohorts(self,exclude_alias,survey):
        # Full nonbudgeted first rounds only. Never fill unqueried outcomes with
        # negatives. Restrict to same survey and the most recent 1000 cohorts.
        rows=self.db.execute(
            "SELECT c.mask FROM acquisition_cohorts c JOIN targets t ON t.alias=c.alias "
            "WHERE c.alias!=? AND lower(t.survey)=lower(?) AND NOT EXISTS ("
            "SELECT 1 FROM acquisition_cohorts e WHERE e.alias=c.alias AND "
            "(e.time<c.time OR (e.time=c.time AND e.version<c.version))) "
            "ORDER BY c.time DESC,c.alias,c.version LIMIT 1000",
            (exclude_alias,survey)).fetchall()
        return [m for m, in reversed(rows)]

    def scientific_cohorts(self,exclude_alias,survey,*,at=None):
        from .scientific_acquisition import SCENARIO_SCHEMA
        at=now() if at is None else at
        records=self.db.execute(
            "SELECT c.scenario,c.digest,c.trace_digest FROM scientific_cohorts c JOIN targets t ON t.alias=c.alias "
            "WHERE c.alias!=? AND lower(t.survey)=lower(?) AND c.schema=? AND c.time<=? AND NOT EXISTS ("
            "SELECT 1 FROM scientific_cohorts e WHERE e.alias=c.alias AND e.schema=c.schema AND "
            "(e.time<c.time OR (e.time=c.time AND e.version<c.version))) "
            "ORDER BY c.time DESC,c.alias,c.version LIMIT 512",
            (exclude_alias,survey,SCENARIO_SCHEMA,at)).fetchall()
        out=[]
        for raw,digest,trace in reversed(records):
            try:
                item=json.loads(raw)
                if policy.digest(item)!=digest or not re.fullmatch(r"[0-9a-f]{64}",trace):raise ValueError("scientific cohort integrity")
                out.append(item)
            except (TypeError,ValueError,AttributeError):
                # Do not silently train on a damaged cohort.
                raise ValueError("scientific cohort integrity")
        return out

    def repair_stats(self,exclude_alias):
        # One observed repair outcome per object/version/fault, exclude current object.
        # No scientific class labels, and no inference from merely missing data.
        return {(t,c):(n,k) for t,c,n,k in self.db.execute(
            "SELECT task,code,count(*),sum(success) FROM repair_observations WHERE alias!=? GROUP BY task,code",
            (exclude_alias,))}

    def finish(self,alias,result,at=None):
        at=now() if at is None else at
        grade=result["decision"]["grade"]
        pending=result.get("pending",[])
        if grade not in ("R","P","D"):
            pending=list(pending)+list(result["decision"].get("missing",[]))
        failed=bool(pending)
        with self.db:
            prior=self.db.execute("SELECT failures FROM targets WHERE alias=?",(alias,)).fetchone()[0]
            fail=prior+1 if failed else 0
            interval=3600 if grade in ("A","A+","S") else 18000
            if grade in ("R","P","D"): interval=86400
            if failed and grade not in ("R","P","D"):
                interval=min(interval, min(3600,300*2**min(fail,4)))
            observation=result.get("acquisition_observation")
            if observation and observation.get("version")==result.get("version"):
                self.db.execute("INSERT OR IGNORE INTO acquisition_cohorts(alias,version,mask,time) VALUES (?,?,?,?)",
                    (alias,observation["version"],observation["mask"],at))
            scientific=result.get("scientific_acquisition_observation")
            if scientific and scientific.get("version")==result.get("version") and observation and observation.get("version")==result.get("version"):
                from .scientific_acquisition import SCENARIO_SCHEMA,CertificatePlanner
                if scientific.get("schema")==SCENARIO_SCHEMA and policy.digest(scientific["scenario"])==scientific.get("scenario_digest") and re.fullmatch(r"[0-9a-f]{64}",scientific.get("trace_digest","")):
                    # Validate the scenario format before it enters the persistent cohort.
                    CertificatePlanner([scientific["scenario"]])
                    self.db.execute("INSERT OR IGNORE INTO scientific_cohorts(alias,version,schema,scenario,digest,trace_digest,time) VALUES (?,?,?,?,?,?,?)",
                        (alias,scientific["version"],SCENARIO_SCHEMA,dumps(scientific["scenario"]),scientific["scenario_digest"],scientific["trace_digest"],at))
            for trial in result.get("repair_observations",[]):
                if trial.get("version") and trial.get("task") in review.TASKS and type(trial.get("success")) is int and trial["success"] in (0,1):
                    self.db.execute("INSERT OR IGNORE INTO repair_observations(alias,version,task,code,success,time) VALUES (?,?,?,?,?,?)",
                        (alias,trial["version"],trial["task"],trial["code"],trial["success"],at))
            assessment=result.get("assessment") or {}
            graph=assessment.get("evidence_graph")
            if graph:
                event={"task":"evidence_revision","version":result.get("version"),
                       "state":"unresolved" if graph.get("retry_tasks") else "evaluated",
                       "graph":graph,"revision":assessment.get("revision"),"decision":result["decision"]}
                self.db.execute("INSERT INTO attempts(alias,time,task,version,state,sha,payload) VALUES (?,?,?,?,?,?,?)",
                    (alias,at,event["task"],event["version"],event["state"],policy.digest(event),dumps(event)))
            from .prospective import record as record_study
            enrolled=record_study(self,alias,result,at)
            self.db.execute("UPDATE targets SET latest_json=?,grade=?,last_review=?,next_due=?,failures=? WHERE alias=?",
                            (dumps(result),grade,at,at+interval,fail,alias))
        return bool(enrolled)

    def enqueue(self,survey,oids,manifest,start,end,*,coverage=None):
        state="complete_window" if manifest and all(x["state"]=="ok" for x in manifest) else "incomplete_window"
        with self.db:
            self.db.execute("INSERT INTO scans(provider,start,end,state,manifest) VALUES (?,?,?,?,?)",
                            (survey,start,end,state,dumps(manifest)))
            for oid in sorted(oids):
                self.db.execute("INSERT OR IGNORE INTO inbox(survey,oid,first_seen,next_due) VALUES (?,?,?,?)",
                                (survey,oid,now(),now()))
            if state=="complete_window":
                self.setmeta("watermark:"+survey,max(end,self.getmeta("watermark:"+survey,end)))
            if coverage is not None:
                self.setmeta("scan_coverage:"+survey,coverage)
        return state

    def scan_coverage(self,survey):
        saved=self.getmeta("scan_coverage:"+survey)
        if saved is not None:
            return saved
        covered=self.getmeta("watermark:"+survey) if survey=="ztf" else None
        pending=None
        if covered is None:
            pending=self.db.execute("SELECT min(start) FROM scans WHERE provider=?",(survey,)).fetchone()[0]
        return {"scope":SCAN_SCOPES[survey],"covered_through":covered,"current_segment_start":None,
                "oldest_pending":pending,"retention_gaps":[],"latest_attempt":None}

    def pending_inbox(self,limit):
        return self.db.execute("SELECT * FROM inbox WHERE state!='registered' AND next_due<=? ORDER BY next_due,first_seen LIMIT ?",
                               (now(),limit)).fetchall()

    def inbox_result(self,row,state,payload):
        with self.db:
            self.db.execute("UPDATE inbox SET state=?,payload=?,attempts=attempts+1,next_due=? WHERE survey=? AND oid=?",
                            (state,dumps(payload),now()+min(86400,900*2**min(row["attempts"],6)),row["survey"],row["oid"]))

    def summary(self):
        rows=self.db.execute("SELECT alias,oid,survey,origin,grade,last_review,next_due,failures,latest_json FROM targets ORDER BY alias").fetchall()
        items=[]
        for r in rows:
            item=dict(r)
            latest=json.loads(item.pop("latest_json")) if r["latest_json"] else {}
            item["decision"]=latest.get("decision")
            item["pending"]=sorted(set(latest.get("pending",[])+
                                       (latest.get("decision") or {}).get("missing",[])))
            item["review_in_progress"]=bool(latest.get("review_in_progress"))
            item["last_completed_grade"]=item["grade"]
            if item["review_in_progress"]:
                item["grade"]="reviewing"
            elif item["grade"]=="S":
                # A historic S is never presented as current report readiness.
                try:
                    tns=latest["results"]["tns"]
                    age=(datetime.now(UTC)-policy.instant(tns["checked_utc"])).total_seconds()
                    from .evidence_graph import audit
                    original=json.loads(self.db.execute("SELECT row_json FROM targets WHERE alias=?",(item["alias"],)).fetchone()[0])
                    graph,_=audit(original,latest["snapshot"],latest["results"],latest["version"])
                    if not 0<=age<=600 or item["pending"] or graph["retry_tasks"]:
                        item["grade"]="A"
                        item["pending"]=sorted(set(item["pending"]+graph["retry_tasks"]+["refresh_required"]))
                        item["decision"]=dict(item["decision"] or {},grade="A",report_allowed=False,decision="refresh_required")
                except (KeyError,TypeError,ValueError,AttributeError):
                    item["grade"]="A"
                    item["pending"]=sorted(set(item["pending"]+["refresh_required"]))
                    item["decision"]=dict(item["decision"] or {},grade="A",report_allowed=False,decision="refresh_required")
            items.append(item)
        as_of=now()
        coverage={survey:self.scan_coverage(survey) for survey in SCAN_SCOPES}
        for item in coverage.values():
            covered,pending=item["covered_through"],item["oldest_pending"]
            item["covered_lag_seconds"]=max(0,as_of-covered) if covered is not None else None
            item["pending_age_seconds"]=max(0,as_of-pending) if pending is not None else None
        return {"schema":SCHEMA,"as_of":datetime.fromtimestamp(as_of,UTC).isoformat(),
                "targets":items,"counts":dict(Counter(x["grade"] for x in items)),
                "inbox":dict(self.db.execute("SELECT state,count(*) FROM inbox GROUP BY state").fetchall()),
                "scans":[dict(x) for x in self.db.execute("SELECT provider,start,end,state FROM scans ORDER BY id DESC LIMIT 20")],
                "scan_coverage":coverage,
                "last_scan":self.getmeta("last_scan"),"last_cycle":self.getmeta("last_cycle"),
                "allocation_blocked":self.getmeta("allocation_blocked"),
                "checkpoint_generation":self.getmeta("checkpoint_generation"),
                "observed_repair_trials":self.db.execute("SELECT count(*) FROM repair_observations").fetchone()[0],
                "prospective_study":self.getmeta("prospective_study"),
                "prospective_decisions":self.db.execute("SELECT count(*) FROM prospective_decisions WHERE study_id=?",
                    (self.getmeta("prospective_study"),)).fetchone()[0],
                "prospective_error":self.getmeta("prospective_error"),
                "archive_sync":self.getmeta("archive_sync"),"archive_sync_error":self.getmeta("archive_sync_error"),
                "shadow_model":self.getmeta("shadow_model"),"training_error":self.getmeta("training_error"),
                "archive_audit":self.getmeta("archive_audit"),
                "outbox":dict(self.db.execute("SELECT state,count(*) FROM outbox GROUP BY state").fetchall()),
                "submitted":self.db.execute("SELECT count(*) FROM outbox WHERE state='production_confirmed'").fetchone()[0]}

    def export(self):
        review.atomic(self.root/"status.json",self.summary())

    def backup(self):
        target=self.root/"backups"
        target.mkdir(exist_ok=True)
        import uuid
        tag=datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")+"-"+uuid.uuid4().hex[:12]
        path=target/(tag+".sqlite3")
        tmp=target/(tag+".tmp")
        conn=sqlite3.connect(tmp)
        try:
            self.db.backup(conn)
            check=conn.execute("PRAGMA integrity_check").fetchone()[0]
            if check!="ok":
                raise ValueError("backup integrity check failed")
        finally:
            conn.close()
        os.replace(tmp,path)
        review.atomic(target/"latest.json",{"file":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
        return path

    def export_labels(self):
        labels=[]
        for t in self.db.execute("SELECT * FROM targets ORDER BY alias"):
            r=json.loads(t["row_json"])
            latest=json.loads(t["latest_json"]) if t["latest_json"] else {}
            reported=r.get("status")=="externally_reported" and policy.TNS_NAME.fullmatch(r.get("external_TNS") or "")
            labels.append({"oid":t["oid"],"survey":t["survey"],"group":t["oid"],
                           "label":"reported_candidate" if reported else None,
                           "label_source":"archive_external_report" if reported else "unlabeled",
                           "version":latest.get("version")})
        review.atomic(self.root/"labels.json",labels)

def discovery(store, *, hours=6, pages=5, limit=100):
    from . import survey_engine as se
    if not math.isfinite(hours) or not 0<hours<=168 or pages<1 or not 1<=limit<=MAX_RUBIN_LIMIT:
        raise ValueError("invalid discovery budget")
    cycle_end=math.floor(now())
    span=hours*3600
    for survey in SCAN_SCOPES:
        coverage=store.scan_coverage(survey)
        covered=coverage["covered_through"]
        pending=coverage["oldest_pending"]
        span_key=survey+"_scan_span_seconds"
        min_span=MIN_ZTF_SCAN_SPAN if survey=="ztf" else MIN_RUBIN_SCAN_SPAN
        probe_span=min(span,coverage.get(span_key,span))
        overlap=min(SCAN_OVERLAP,probe_span/4)
        desired=pending if pending is not None else covered-overlap if covered is not None else cycle_end-span
        # Provider dates have second precision. Never advance beyond the
        # actual requested end; overlap fractional legacy cursor boundaries.
        start=math.floor(max(cycle_end-SCAN_LOOKBACK,desired))
        end=math.floor(min(cycle_end,start+probe_span))
        if start>=end:
            continue
        a=datetime.fromtimestamp(start,UTC)
        b=datetime.fromtimestamp(end,UTC)
        if survey=="ztf":
            ids,manifest=se.discover_ztf(a,b,100,pages)
        else:
            rubin_limit=max(limit,min(MAX_RUBIN_LIMIT,coverage.get("rubin_request_limit",limit)))
            ids,manifest=se.discover_rubin(a,b,rubin_limit)

        requests=manifest
        states=Counter(entry["state"] for entry in requests)
        successful=bool(states) and set(states)=={"ok"}
        if states.keys() & {"budget_limit","repeated_page"}:
            coverage[span_key]=min(span,max(min_span,(end-start)/2))
            if survey=="rubin" and end-start<=min_span:
                coverage["rubin_request_limit"]=min(MAX_RUBIN_LIMIT,rubin_limit*2)
                coverage["saturation_at_minimum_span"]=rubin_limit>=MAX_RUBIN_LIMIT
        elif successful:
            coverage[span_key]=min(span,probe_span*2)
            if survey=="rubin":
                coverage["rubin_request_limit"]=limit
                coverage["saturation_at_minimum_span"]=False
        if survey=="rubin":
            # Successful tag requests contribute to scoped coverage, not the
            # existing scan state's unfiltered-alert completeness semantics.
            manifest=[*manifest,{"provider":"fink","state":"tag_selected_scope"}]

        missed_from=max(desired,covered) if covered is not None else desired
        if missed_from<start:
            gaps=coverage["retention_gaps"]
            if gaps and gaps[-1]["end"]>=missed_from:
                gaps[-1]["end"]=max(start,gaps[-1]["end"])
            else:
                gaps.append({"start":missed_from,"end":start})
            manifest=[*manifest,{"provider":survey,"state":"older_gap_unresolved","start":missed_from,"end":start}]

        if successful:
            if covered is None or covered<start or coverage["current_segment_start"] is None:
                coverage["current_segment_start"]=start
            coverage["covered_through"]=max(covered,end) if covered is not None else end
            coverage["oldest_pending"]=end if end<cycle_end else None
        else:
            coverage["oldest_pending"]=start
        coverage["latest_attempt"]={"at":cycle_end,"start":start,"end":end,"objects":len(ids),
                                    "state":"ok" if successful else "incomplete",
                                    "states":dict(states) or {"empty_manifest":1},"requests":requests}
        store.enqueue(survey,ids,manifest,start,end,coverage=coverage)
        # An unrecoverable old Rubin burst must not block discovery of new
        # public candidates. A separate bounded probe never advances the
        # contiguous coverage cursor or erases the unresolved older window.
        if survey=="rubin" and coverage.get("saturation_at_minimum_span") and end<cycle_end:
            live_start=max(end,cycle_end-math.ceil(span))
            if live_start<cycle_end:
                live_ids,live_manifest=se.discover_rubin(datetime.fromtimestamp(live_start,UTC),
                    datetime.fromtimestamp(cycle_end,UTC),limit)
                live_states=Counter(x["state"] for x in live_manifest)
                coverage["latest_live_probe"]={"at":cycle_end,"start":live_start,"end":cycle_end,
                    "objects":len(live_ids),"states":dict(live_states) or {"empty_manifest":1},
                    "requests":live_manifest,"advances_contiguous_coverage":False}
                store.enqueue(survey,live_ids,[*live_manifest,{"provider":"fink","state":"tag_selected_live_probe"}],
                    live_start,cycle_end,coverage=coverage)
    with store.db:
        store.setmeta("last_scan",cycle_end)

def qualify(store,adapter,limit=20):
    for x in store.pending_inbox(limit):
        oid,survey=x["oid"],x["survey"]
        old=store.db.execute("SELECT alias FROM targets WHERE oid=?",(oid,)).fetchone()
        if old:
            store.inbox_result(x,"registered",{"alias":old[0]}); continue
        try:
            r=review.json_native(adapter("sync",{"survey":survey,"object_id":oid},{}))
            snap=r.get("snapshot",{})
            rr=snap.get("review",{})
            pos=snap.get("position") or {}
            nights=snap.get("event_nights",rr.get("independent_nights",0))
            if (r.get("state")=="complete" and review.version({"survey":survey,"object_id":oid},snap)
                    and rr.get("disposition")=="review" and nights>=2
                    and isinstance(pos.get("max_offset_arcsec"),(int,float)) and pos["max_offset_arcsec"]<=.8):
                alias=store.allocate(survey,oid)
                store.checkpoint(alias,snap,{})
                store.inbox_result(x,"registered",{"alias":alias,"version":review.version({"survey":survey,"object_id":oid},snap)})
            else:
                store.inbox_result(x,"followup",r)
        except Exception as e:
            if store.allocation_checkpoint is None:
                raise
            store.inbox_result(x,"retry",{"error":type(e).__name__})

def xmo_review(row,folder,prior,image_archive=None,egress=None,milliquas=None):
    """Audit XMO archives and requery TNS/catalogs, but no invented image coverage."""
    from .data import scientific_lookup as sl
    target=review.read(folder/"target.json")
    ra,dec=target.get("ra_deg"),target.get("dec_deg")
    results={}
    if ra is not None and dec is not None:
        from .privacy import permitted
        for name,call in (("tns",lambda:sl.tns_lookup(ra,dec)),("catalogs",lambda:sl.catalogs(ra,dec))):
            if not permitted(egress,row,ra,dec,name):
                results[name]={"state":"privacy_blocked","reason":"private_coordinate_egress_not_authorized"}
                continue
            try:
                result=review.json_native(call())
                results[name]={"state":result.get("state","queried"),"response":result}
            except Exception as e:
                results[name]={"state":"unavailable","error":type(e).__name__}
    if milliquas is not None and ra is not None and dec is not None:
        try:
            results["milliquas_local"]=review.json_native(milliquas.query(float(ra),float(dec)))
        except Exception as e:
            results["milliquas_local"]={"state":"unavailable","error":type(e).__name__}
    if image_archive is not None and ra is not None and dec is not None:
        try:
            results["image_coverage"]=review.json_native(image_archive.review(row["AS_alias"],float(ra),float(dec)))
        except Exception as e:
            results["image_coverage"]={"state":"unavailable","error":type(e).__name__}
    else:
        results["image_coverage"]={"state":"not_configured"}
    # Keep measurement and event reportability separate, even with local coverage.
    return {"alias":row["AS_alias"],"oid":row["object_id"],"survey":row["survey"],
            "version":None,"snapshot":{},"results":results,"pending":["image_coverage","epoch_ephemeris","historical_photometry","event_identity"]+
            [k for k,v in results.items() if v.get("state")=="privacy_blocked"],
            "decision":{"grade":"C","report_allowed":False,"decision":"xmo_followup","archive_disposition":target.get("current_report_disposition")}}

def tick(store,archive,*,live=False,discover=False,limit=10,rounds=2,advisor=False,
         observers=None,adapter=None,wall_seconds=900,report_config=None,xmo_root=None,xmo_egress=None,acquisition_budget=None,acquisition_robust=False,scientific_acquisition=False,unified_budget=None,unified_policy="rolling",http_budget=120,http_per_host=40):
    deadline=time.monotonic()+wall_seconds
    if unified_budget is not None:
        if not live or discover or advisor or report_config or xmo_root or xmo_egress or acquisition_budget is not None or acquisition_robust or scientific_acquisition or store.getmeta("prospective_study"):
            raise ValueError("unified shadow mode must be isolated from discovery, reporting, active studies and other planners")
        store.import_archive(archive)
        if adapter is None:
            from .production_live import ProductionLive
            adapter=ProductionLive(store.root/"fits",observers or {},archive=archive)
        from .unified_runtime import UnifiedRuntime
        from .network_budget import NetworkBudget
        cycle=int(now()//1800)
        network=NetworkBudget(store,cycle,http_budget,http_per_host)
        with network.guard(durable=store.allocation_checkpoint):
            result=UnifiedRuntime(store).run(cycle,unified_budget,limit,adapter,wall_seconds=wall_seconds,policy_name=unified_policy)
        result["http_attempts"]=network.summary()
        return result
    store.import_archive(archive)
    if not live:
        store.export()
        return store.summary()
    if adapter is None:
        from .production_live import ProductionLive
        adapter=ProductionLive(store.root/"fits",observers or {},archive=archive)
    if discover and now()-(store.getmeta("last_scan",0) or 0)>=1800:
        discovery(store)
    if discover:
        if store.allocation_checkpoint is None:
            with store.db:
                store.setmeta("allocation_blocked","verified_durable_checkpoint_required")
        else:
            with store.db:
                store.setmeta("allocation_blocked",None)
            qualify(store,adapter,limit=min(limit,10))
    entries=store.due(limit)
    image_archive=None
    if xmo_root and any(e["survey"].startswith("XMO") for e in entries):
        from .xmo_followup import LocalXMO
        image_archive=LocalXMO(xmo_root,store.root/"xmo")
    local_milliquas=None
    if any(e["survey"].startswith("XMO") for e in entries):
        try:
            from .milliquas import staged
            local_milliquas=staged(store.root/"fits"/"_catalogs")
        except Exception:
            pass
    for entry in entries:
        if time.monotonic()>=deadline:
            break
        row=json.loads(entry["row_json"])
        prior=json.loads(entry["latest_json"]) if entry["latest_json"] else {}
        alias=entry["alias"]
        durable=store.allocation_checkpoint
        try:
            if row["survey"].lower() in ("ztf","rubin"):
                def checkpoint(snap,results,item):
                    store.journal(alias,item)
                    store.checkpoint(alias,snap,results)
                certificate_model=None
                scientific_meta=None
                if scientific_acquisition:
                    from .scientific_acquisition import CertificatePlanner
                    traces=store.scientific_cohorts(alias,row["survey"])
                    scientific_meta={"training_traces":len(traces),"training_digest":policy.digest(traces),
                        "state":"insufficient_training" if len(traces)<64 else "experimental_claim_planning"}
                    if len(traces)>=64:certificate_model=CertificatePlanner(traces,price=.01)
                result=review.review_one(row,archive/row["folder"],adapter,rounds=rounds,
                    advisor=review.api_advisor if advisor else None,prior=prior,checkpoint=checkpoint,
                    repair_stats=store.repair_stats(alias),acquisition_budget=acquisition_budget,
                    acquisition_cohorts=store.acquisition_cohorts(alias,row['survey']) if acquisition_budget is not None else None,
                    acquisition_robust=acquisition_robust,certificate_model=certificate_model,
                    acquisition_method="adaptive" if certificate_model is not None else "exact",
                    stop_on_certificate=scientific_acquisition)
                if scientific_meta is not None:result["scientific_acquisition_model"]=scientific_meta
            else:
                result=xmo_review(row,archive/row["folder"],prior,image_archive,xmo_egress,local_milliquas)
            if report_config and result.get("decision",{}).get("report_allowed") and not result.get("pending"):
                from .report_builder import build_report
                try:
                    result["report_payload"]=build_report(row,result,report_config)
                except Exception as e:
                    result["report_preparation_error"]=type(e).__name__
            enrolled=store.finish(alias,result)
        except Exception as e:
            # Keep last good data, record failure without advancing a scientific grade.
            if durable and store.allocation_checkpoint is None:
                raise
            store.journal(alias,{"task":"runtime","state":"unavailable","error":type(e).__name__})
            with store.db:
                from .prospective import record as record_study
                enrolled=record_study(store,alias,None,now(),runtime_error=type(e).__name__)
                store.db.execute("UPDATE targets SET next_due=?,failures=failures+1 WHERE alias=?",(now()+600,alias))
        if enrolled:
            if store.allocation_checkpoint is None:
                raise ValueError("prospective enrollment requires durable checkpoint")
            store.allocation_checkpoint()
    with store.db:
        store.setmeta("last_cycle",now())
    store.export()
    return store.summary()

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("--live",action="store_true")
    p.add_argument("--discover",action="store_true")
    p.add_argument("--daemon",action="store_true")
    p.add_argument("--advisor",action="store_true")
    p.add_argument("--checkpoint-dir",type=Path,help="Verified private durable shared filesystem; enables numbering")
    p.add_argument("--initialize-checkpoint",action="store_true",help="Explicit one-time bootstrap from verified canonical archive")
    p.add_argument("--canonical-archive-head",help="Exact approved remote private archive commit for initial checkpoint")
    p.add_argument("--archive-remote",help="Explicit private GitHub origin; enables verified fast-forward publication")
    p.add_argument("--archive-branch",default="main")
    p.add_argument("--xmo-root",type=Path,help="Explicit local Xingming FITS archive root")
    p.add_argument("--xmo-egress-policy",type=Path,help="Private per-record coordinate egress authorization; default deny")
    p.add_argument("--report-config",type=Path,help="Operator-verified TNS auxiliary ID mapping; no credentials")
    p.add_argument("--study-config",type=Path,help="Preregister a prospective audit; requires verified durable storage")
    p.add_argument("--train-trace",type=Path,help="Optional frozen labeled replay trace for weekly shadow-candidate training")
    p.add_argument("--limit",type=int,default=10)
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--acquisition-robust",action="store_true",help="Experimental conditional ambiguity planner; requires acquisition budget")
    p.add_argument("--unified-budget",type=int,help="Opt-in shadow review; shared 3..64 logical tokens per UTC half-hour window")
    p.add_argument("--http-budget",type=int,default=120,help="Maximum standard HTTP attempts per unified half-hour window")
    p.add_argument("--http-per-host",type=int,default=40,help="Maximum standard HTTP attempts per host per unified window")
    p.add_argument("--unified-policy",choices=("rolling","oldest"),default="rolling")
    p.add_argument("--scientific-acquisition",action="store_true",help="Experimental claim-aware acquisition; requires budget and >=64 prior full same-survey traces, otherwise retrieval fallback")
    p.add_argument("--acquisition-budget",type=int,help="Experimental per-target evidence cost tokens (excludes mandatory sync)")
    p.add_argument("--interval",type=int,default=60)
    p.add_argument("--rubin-observer",default="X05")
    p.add_argument("--ztf-observer",default="I41")
    a=p.parse_args(argv)
    if a.state.resolve().is_relative_to(a.archive.resolve()):
        p.error("state must be outside private archive")
    if not 1<=a.http_per_host<=a.http_budget<=10000:p.error("invalid HTTP budget")
    if a.unified_budget is not None and (not a.live or not 3<=a.unified_budget<=64 or not 1<=a.limit<=12 or a.discover or a.advisor or a.report_config or a.archive_remote or a.study_config or a.train_trace or a.xmo_root or a.xmo_egress_policy or a.acquisition_budget is not None or a.acquisition_robust or a.scientific_acquisition):
        p.error("unified shadow requires --live, limit <=12, shared budget 3..64, and no other experimental, reporting or discovery mode")
    if a.scientific_acquisition and (a.acquisition_budget is None or a.acquisition_robust):
        p.error("scientific acquisition requires a budget and cannot be combined with robust retrieval planning")
    if a.acquisition_robust and a.acquisition_budget is None:
        p.error('robust acquisition requires --acquisition-budget')
    if a.acquisition_budget is not None and (not a.live or not 0<=a.acquisition_budget<=100):
        p.error("experimental acquisition budget requires live mode and 0..100 tokens")
    if not 1<=a.limit<=100 or not 1<=a.rounds<=5 or a.interval<30:
        p.error("invalid runtime budget")
    if a.study_config and a.acquisition_budget is not None:
        p.error("experimental acquisition treatment is not bound to the prospective study; use default review")
    if a.study_config and (not a.live or not a.checkpoint_dir):
        p.error("prospective study requires live mode and verified durable checkpoints")
    if a.archive_remote and (not a.live or not a.checkpoint_dir):
        p.error("archive publication requires live mode and a verified checkpoint directory")
    if a.initialize_checkpoint and (not a.checkpoint_dir or not a.canonical_archive_head or not a.live):
        p.error("checkpoint initialization requires live mode, durable directory and exact canonical archive commit")
    if a.checkpoint_dir and (a.checkpoint_dir.resolve().is_relative_to(a.state.resolve()) or
        a.state.resolve().is_relative_to(a.checkpoint_dir.resolve()) or
        a.checkpoint_dir.resolve().is_relative_to(a.archive.resolve()) or
        a.archive.resolve().is_relative_to(a.checkpoint_dir.resolve())):
        p.error("checkpoint directory must be separate from runtime and archive")
    if (a.daemon or a.discover) and not a.live:
        p.error("daemon/discovery requires live mode")
    report_config=review.read(a.report_config) if a.report_config else None
    xmo_egress=review.read(a.xmo_egress_policy) if a.xmo_egress_policy else None
    stop=False
    def shutdown(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGINT,shutdown)
    signal.signal(signal.SIGTERM,shutdown)
    with contextlib.ExitStack() as stack:
        if a.checkpoint_dir:
            stack.enter_context(exclusive(a.checkpoint_dir/"writer.lock"))
        stack.enter_context(exclusive(a.state/"runtime.lock"))
        advance=None
        if a.checkpoint_dir and not a.initialize_checkpoint:
            from .checkpoints import verify,restore
            verify(a.checkpoint_dir)
            if not (a.state/"state.sqlite3").exists():
                restore(a.checkpoint_dir,a.state)
        store=Store(a.state)
        try:
            if a.checkpoint_dir:
                from .checkpoints import bind
                advance=bind(store,a.checkpoint_dir,a.archive,initialize=a.initialize_checkpoint,
                             expected_head=a.canonical_archive_head)
            if a.study_config:
                from .prospective import configure
                configure(store,review.read(a.study_config))
                advance()
            if a.live and store.getmeta("prospective_study") and a.acquisition_budget is not None:
                from .prospective import active_spec
                spec=active_spec(store)
                if datetime.fromisoformat(spec["end_utc"].replace("Z","+00:00")).timestamp()>now():
                    p.error("registered prospective study requires the default review treatment")
            if a.live and store.getmeta("prospective_study") and not advance:
                p.error("active prospective study requires verified durable checkpoints")
            while not stop:
                # Refresh private checkout before any number allocation.
                if a.archive_remote:
                    from .archive_sync import sync
                    try:
                        sync(store,a.archive,a.archive_remote,a.archive_branch,push=False)
                    except Exception as e:
                        with store.db:
                            store.setmeta("archive_sync_error",type(e).__name__)
                        raise
                summary=tick(store,a.archive,live=a.live,discover=a.discover,limit=a.limit,
                    rounds=a.rounds,advisor=a.advisor,observers={"rubin":a.rubin_observer,"ztf":a.ztf_observer},
                    report_config=report_config,xmo_root=a.xmo_root,xmo_egress=xmo_egress,acquisition_budget=a.acquisition_budget,acquisition_robust=a.acquisition_robust,scientific_acquisition=a.scientific_acquisition,unified_budget=a.unified_budget,unified_policy=a.unified_policy,http_budget=a.http_budget,http_per_host=a.http_per_host)
                if a.unified_budget is not None:
                    print(dumps(summary),flush=True)
                    if not a.daemon:break
                    end=time.monotonic()+a.interval
                    while not stop and time.monotonic()<end:time.sleep(1)
                    continue
                # Preserve cycle state before any remote publication.
                if advance:
                    advance()
                if a.archive_remote:
                    from .archive_sync import sync
                    try:
                        published=sync(store,a.archive,a.archive_remote,a.archive_branch,push=True)
                        with store.db:
                            store.setmeta("archive_sync",published)
                            store.setmeta("archive_sync_error",None)
                    except Exception as e:
                        with store.db:
                            store.setmeta("archive_sync_error",type(e).__name__)
                # Poll known receipts only. Never auto-send on daemon startup.
                from .tns_outbox import recover,poll
                if a.live and advance:
                    recover(store)
                    for entry in store.db.execute("SELECT event FROM outbox WHERE state='awaiting_reply'").fetchall():
                        poll(store,entry[0])
                store.export_labels()
                if a.live:
                    store.backup()
                if a.train_trace and a.live and now()-(store.getmeta("last_training",0) or 0)>=7*86400:
                    from .model_registry import train
                    try:
                        mid,_=train(a.train_trace,store.root/"models")
                        with store.db:
                            store.setmeta("last_training",now())
                            store.setmeta("shadow_model",mid)
                    except Exception as e:
                        with store.db:
                            store.setmeta("training_error",type(e).__name__)
                if advance:
                    advance()
                store.export()
                summary=store.summary()
                print(dumps({k:summary[k] for k in ("counts","inbox","last_cycle","submitted")}),flush=True)
                if not a.daemon:
                    break
                end=time.monotonic()+a.interval
                while not stop and time.monotonic()<end:
                    time.sleep(1)
        finally:
            store.close()
    return 0

if __name__=="__main__":
    raise SystemExit(main())
